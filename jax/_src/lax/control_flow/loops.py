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
"""Module for the loop primitives."""
from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
import enum
from functools import partial
import inspect
import itertools as it
import math
import operator
from typing import Any
import weakref

from jax._src import ad_checkpoint
from jax._src import ad_util
from jax._src import api
from jax._src import api_util
from jax._src import config
from jax._src import core
from jax._src import dispatch
from jax._src import dtypes
from jax._src import effects
from jax._src import flattree as ft
from jax._src import hijax
from jax._src import linear_util as lu
from jax._src import sharding_impls
from jax._src import source_info_util
from jax._src import state
from jax._src import util
from jax._src import xla_bridge as xb
from jax._src import xla_metadata
from jax._src import xla_metadata_lib
from jax._src.api_util import (
  _check_no_aliased_closed_over_refs, check_no_aliased_ref_args,
  check_no_transformed_refs_args)
from jax._src.core import (AbstractValue, Jaxpr, ShapedArray, typeof)
from jax._src.interpreters import ad
from jax._src.interpreters import batching
from jax._src.interpreters import mlir
from jax._src.interpreters import partial_eval as pe
from jax._src.interpreters import pxla
from jax._src.interpreters import remat
from jax._src.lax import lax
from jax._src.lax import slicing
from jax._src.lax import utils as lax_utils
from jax._src.lax import windowed_reductions
from jax._src.lax.control_flow.common import (
    _avals_short, _make_closed_jaxpr, _prune_zeros, _typecheck_param)
from jax._src.lax.control_flow import conditionals
from jax._src.lax.eval_jaxpr import eval_jaxpr_p
from jax._src.lax.other import logaddexp
from jax._src.lib.mlir import ir
from jax._src.lib.mlir.dialects import chlo
from jax._src.lib.mlir.dialects import hlo
from jax._src.mesh import get_abstract_mesh, use_abstract_mesh
from jax._src.state import AbstractRef, discharge as state_discharge
from jax._src.traceback_util import api_boundary
from jax._src.tree_util import equality_errors
from jax._src.tree_util import (
    keystr, tree_flatten, tree_map, tree_unflatten, tree_leaves,
    treedef_is_leaf, PyTreeDef)
from jax._src.typing import Array, ArrayLike
from jax._src.util import (
    merge_lists, partition_list, safe_map, safe_zip, split_list,
    split_list_checked, subs_list, unzip2, weakref_lru_cache)
import numpy as np

_map = safe_map
zip = safe_zip

BooleanNumeric = Any  # A bool, or a Boolean array.

### Helper functions

def _stack(arrs: Sequence[Array], axis: int=0) -> Array:
  return lax.concatenate([lax.expand_dims(arr, (axis,)) for arr in arrs], dimension=axis)

def _promote_weak_typed_input(
    in_val:Any, in_aval:AbstractValue, out_aval:AbstractValue
    ) -> tuple[Any, bool]:
  if getattr(in_aval, 'weak_type', False) and not core.typematch(in_aval, out_aval):
    new_dtype = dtypes.result_type(in_val, out_aval)
    return lax.convert_element_type(in_val, new_dtype), True
  else:
    return in_val, False

### scan

class Scan3(hijax.HiPrim):

  extensives : list[bool]
  length : int
  jaxpr : Jaxpr
  reverse : bool
  unroll : bool

  def __init__(self, extensives, length, jaxpr, reverse, unroll):
    xs_avals = [core.unmapped_leading_aval(length, aval) if extensive else aval
                for aval, extensive in zip(jaxpr.in_avals, extensives)]
    ys_avals = [core.unmapped_leading_aval(length, aval) for aval in jaxpr.out_avals]
    # TODO(dougalm): validity checks
    self.in_avals = (xs_avals,)
    self.out_aval = ys_avals
    self.params = dict(
        extensives=extensives,
        length=length,
        jaxpr=jaxpr,
        reverse=reverse,  # TODO: don't ignore
        unroll=unroll)    # TODO: don't ignore
    super().__init__()

  def expand(self, args):  # pyrefly: ignore[bad-override]
    # TODO(dougalm): use empty_ref instead of new_ref
    # (requires empty_ref to have an impl rule)
    outs = [core.new_ref(ad_util.zeros_like_aval(aval)) for aval in self.out_aval]
    cond_fun = lambda i: i < self.length
    def body_fun(i):
      def slice_arg(extensive, arg):
        if extensive:
          return arg[i]  # TODO: generalize to hijax slices
        else:
          return arg
      sliced_args = [slice_arg(e, a) for e, a in zip(self.extensives, args)]
      y_tree = core.eval_jaxpr(self.jaxpr, [], *sliced_args)
      for out, y in zip(outs, y_tree):
        out[i] = y
      return i + 1
    while_loop(cond_fun, body_fun, 0)
    return [out[...] for out in outs]

  def jvp(self, primals, tangents):
    primals_ft = ft.flatten(primals)
    tangents_ft = ft.flatten(tangents, is_leaf=lambda x: type(x) is ad.Zero)
    nonzeros = [type(t) is not ad_util.Zero for t in tangents_ft]
    tangent_extensives = keep(nonzeros, self.extensives)
    tangents_nz = keep(nonzeros, tangents_ft)
    jvp_jaxpr, nonzeros_out = ad.jvp_jaxpr(self.jaxpr, nonzeros, False)
    prim = Scan3(self.extensives + tangent_extensives, self.length,
                 jvp_jaxpr, self.reverse, self.unroll)
    outs = prim([*primals_ft, *tangents_nz])
    primals_out, tangents_out = split_list_checked(outs, [len(nonzeros_out), sum(nonzeros_out)])
    tangents_out_iter = iter(tangents_out)
    tangents_out_full = [next(tangents_out_iter) if nz else ad_util.a2tz(aval)
                         for aval, nz in zip(primals_out, nonzeros_out)]
    return primals_out, tangents_out_full

def keep(keeps, xs):
  return [x for x, k in zip(xs, keeps) if k]

@partial(api_boundary, repro_api_name="jax.lax.scan")
def scan_nocarry[X, Y](
    f: Callable[[X], Y],
    xs: X | None = None,
    length: int | None = None,
    reverse: bool = False,
    unroll: int | bool = 1) -> Y:
  dbg_body = api_util.debug_info("scan", f, (xs,), {})
  xs_flat = ft.flatten(xs)
  check_no_transformed_refs_args(lambda: dbg_body, list(xs_flat))
  del xs
  xs_avals = xs_flat.map(core.typeof)
  length = _infer_scan_length(list(xs_flat), list(xs_avals), length)

  # TODO(dougalm): handle disable_jit
  if config.mutable_array_checks.value:
    check_no_aliased_ref_args(lambda: dbg_body, list(xs_avals), list(xs_flat))

  x_avals = xs_avals.map(lambda aval: core.mapped_leading_aval(length, aval))
  # TODO(dougalm): promote away all weak types
  args_avals = ft.pack(((x_avals,), {}))
  jaxpr, y_avals = pe.trace_to_jaxpr(f, args_avals, dbg_body)
  jaxpr, consts = pe.separate_consts(jaxpr)

  if config.mutable_array_checks.value:
    _check_no_aliased_closed_over_refs(dbg_body, consts, list(xs_flat))

  disallowed_effects = effects.control_flow_allowed_effects.filter_not_in(jaxpr.effects)
  if disallowed_effects:
    raise NotImplementedError(
        f'Effects not supported in `scan`: {disallowed_effects}')

  unroll = core.concrete_or_error(
      None, unroll,
      "The `unroll` argument to `scan` expects a concrete `int` or `bool` "
      "value.")
  if isinstance(unroll, bool):
    unroll = max(length, 1) if unroll else 1
  if unroll < 0:
    raise ValueError("`unroll` must be a `bool` or a non-negative `int`.")

  args = list(consts) + list(xs_flat)
  # TODO(dougalm): handle traceable-level forwarding
  out = Scan3(
      extensives = [False] * len(consts) + [True] * len(xs_flat),
      length=length, jaxpr=jaxpr, reverse=reverse, unroll=unroll)(args)

  return y_avals.update(out).unflatten()

@partial(api_boundary, repro_api_name="jax.lax.scan")
def scan3[Carry, X, Y](
    f: Callable[[Carry, X], tuple[Carry, Y]],
    init: Carry,
    xs: X | None = None,
    length: int | None = None,
    reverse: bool = False,
    unroll: int | bool = 1,
    _split_transpose: bool = False) -> tuple[Carry, Y]:
  init_flat = ft.flatten(init)
  carry_avals = init_flat.map(typeof)
  carry_refs = [core.new_ref(x) for x in init_flat]

  def read_carry():
    return carry_avals.update([r[...] for r in carry_refs]).unflatten()

  def write_carry(val):
    carry_flat = ft.flatten(val)
    assert carry_flat.tree == init_flat.tree  # TODO: better error
    for ref, c in zip(carry_refs, carry_flat):
      ref[...] = c

  def body_no_carry(x: X) -> Y:
    carry, y = f(read_carry(), x)
    write_carry(carry)
    return y

  ys = scan_nocarry(
      body_no_carry, xs,
      length=length, reverse=reverse, unroll=unroll)
  return read_carry(), ys


@partial(api_boundary, repro_api_name="jax.lax.scan")
def scan[Carry, X, Y](
    f: Callable[[Carry, X], tuple[Carry, Y]],
    init: Carry,
    xs: X | None = None,
    length: int | None = None,
    reverse: bool = False,
    unroll: int | bool = 1,
    _split_transpose: bool = False) -> tuple[Carry, Y]:
  """Scan a function over leading array axes while carrying along state.

  The `Haskell-like type signature`_ in brief is

  .. code-block:: haskell

    scan :: (c -> a -> (c, b)) -> c -> [a] -> (c, [b])

  where for any array type specifier ``t``, ``[t]`` represents the type with an additional
  leading axis, and if ``t`` is a pytree (container) type with array leaves then ``[t]``
  represents the type with the same pytree structure and corresponding leaves
  each with an additional leading axis.

  When the type of ``xs`` (denoted `a` above) is an array type or None, and the type
  of ``ys`` (denoted `b` above) is an array type, the semantics of :func:`~scan` are
  given roughly by this Python implementation::

    def scan(f, init, xs, length=None):
      if xs is None:
        xs = [None] * length
      carry = init
      ys = []
      for x in xs:
        carry, y = f(carry, x)
        ys.append(y)
      return carry, np.stack(ys)

  Unlike that Python version, both ``xs`` and ``ys`` may be arbitrary pytree
  values, and so multiple arrays can be scanned over at once and produce multiple
  output arrays. ``None`` is actually a special case of this, as it represents an
  empty pytree.

  Also unlike that Python version, :func:`~scan` is a JAX primitive and is
  lowered to a single WhileOp. That makes it useful for reducing
  compilation times for JIT-compiled functions, since native Python
  loop constructs in an :func:`~jax.jit` function are unrolled, leading to large
  XLA computations.

  Finally, the loop-carried value ``carry`` must hold a fixed shape and dtype
  across all iterations (and not just be consistent up to NumPy rank/shape
  broadcasting and dtype promotion rules, for example). In other words, the type
  ``c`` in the type signature above represents an array with a fixed shape and
  dtype (or a nested tuple/list/dict container data structure with a fixed
  structure and arrays with fixed shape and dtype at the leaves).

  .. note::
    :py:func:`scan` compiles ``f``, so while it can be combined with
    :py:func:`jit`, it's usually unnecessary.

  .. note::
    :func:`scan` is designed for iterating with a static number of iterations.
    For iteration with a dynamic number of iterations, use :func:`fori_loop`
    or :func:`while_loop`.

  Args:
    f: a Python function to be scanned of type ``c -> a -> (c, b)``, meaning
      that ``f`` accepts two arguments where the first is a value of the loop
      carry and the second is a slice of ``xs`` along its leading axis, and that
      ``f`` returns a pair where the first element represents a new value for
      the loop carry and the second represents a slice of the output.
    init: an initial loop carry value of type ``c``, which can be a scalar,
      array, or any pytree (nested Python tuple/list/dict) thereof, representing
      the initial loop carry value. This value must have the same structure as
      the first element of the pair returned by ``f``.
    xs: the value of type ``[a]`` over which to scan along the leading axis,
      where ``[a]`` can be an array or any pytree (nested Python
      tuple/list/dict) thereof with consistent leading axis sizes.
    length: optional integer specifying the number of loop iterations, which
      must agree with the sizes of leading axes of the arrays in ``xs`` (but can
      be used to perform scans where no input ``xs`` are needed).
    reverse: optional boolean specifying whether to run the scan iteration
      forward (the default) or in reverse, equivalent to reversing the leading
      axes of the arrays in both ``xs`` and in ``ys``.
    unroll: optional non-negative int or bool specifying, in the underlying
      operation of the scan primitive, how many scan iterations to unroll within
      a single iteration of a loop. If an integer is provided, it determines how
      many unrolled loop iterations to run within a single rolled iteration of
      the loop. `unroll=0` unrolls the entire loop.
      If a boolean is provided, it will determine if the loop is
      completely unrolled (i.e. `unroll=True`) or left completely rolled (i.e.
      `unroll=False`).

  Returns:
    A pair of type ``(c, [b])`` where the first element represents the final
    loop carry value and the second element represents the stacked outputs of
    the second output of ``f`` when scanned over the leading axis of the inputs.

  .. _Haskell-like type signature: https://wiki.haskell.org/Type_signature
  """

  if config.scan3.value:
    return scan3(f, init, xs, length, reverse, unroll)

  if not callable(f):
    raise TypeError("lax.scan: f argument should be a callable.")

  dbg_body = api_util.debug_info("scan", f, (init, xs), {})
  init_flat = ft.flatten(init)
  xs_flat = ft.flatten(xs)
  args = ft.pack((init_flat, xs_flat))
  check_no_transformed_refs_args(lambda: dbg_body, args.vals)
  del init, xs

  args_avals = args.map(core.typeof)
  init_avals, xs_avals = args_avals.unpack()
  length = _infer_scan_length(list(xs_flat), list(xs_avals), length)

  if config.disable_jit.value:
    if length == 0:
      raise ValueError("zero-length scan is not supported in disable_jit() "
                       "mode because the output type is unknown.")
    carry = init_flat.unflatten()
    ys = []
    maybe_reversed = reversed if reverse else lambda x: x
    for i in maybe_reversed(range(length)):
      xs_slice = xs_flat.map(lambda x: slicing.index_in_dim(x, i, keepdims=False))
      carry, y = f(carry, xs_slice.unflatten())
      ys.append(y)
    stack = lambda *ys: _stack(ys)
    stacked_y = tree_map(stack, *maybe_reversed(ys))
    return carry, stacked_y

  if config.mutable_array_checks.value:
    check_no_aliased_ref_args(lambda: dbg_body, list(args_avals), list(args))

  x_avals = xs_avals.map(lambda aval: core.mapped_leading_aval(length, aval))
  def _create_jaxpr(carry_avals):
    new_arg_avals = ft.pack(((carry_avals, x_avals), {}))
    jaxpr, out_avals = pe.trace_to_jaxpr(f, new_arg_avals, dbg_body)
    jaxpr, consts = pe.separate_consts(jaxpr)
    if not out_avals.unpackable or len(out_avals.unpack()) != 2:
      msg = "scan body output must be a pair, got {}."
      raise TypeError(msg.format(out_avals.unflatten()))
    return jaxpr, out_avals, consts

  # The carry input and output avals must match exactly. However, we want to account for
  # the case when init contains weakly-typed values (e.g. Python scalars), with avals that
  # may not match the output despite being compatible by virtue of their weak type.
  # To do this, we compute the jaxpr in two passes: first with the raw inputs, and if
  # necessary, a second time with modified init values.
  # TODO(dougalm): this two-pass stuff is expensive (exponential in scan nesting
  # depth) and incomplete (because in the general case it takes more than two passes).
  # Let's get rid of it, perhaps after getting rid of weak types altogether.
  jaxpr, out_avals, consts = _create_jaxpr(init_avals)
  if config.mutable_array_checks.value:
    _check_no_aliased_closed_over_refs(dbg_body, consts, list(args))
  carry_out_avals, ys_avals = out_avals.unpack()
  if len(carry_out_avals) != len(init_avals):
    _check_carry_type('scan body', f, init_avals, carry_out_avals)
  init_flat, changed = init_flat.map3(
     init_avals, carry_out_avals,
     _promote_weak_typed_input).unzip2()
  num_carry, num_xs, num_ys = len(init_flat), len(xs_flat), len(ys_avals)
  if any(changed):
    init_avals = init_flat.map(core.typeof)
    jaxpr, out_avals, consts = _create_jaxpr(init_avals)
    carry_out_avals, ys_avals = out_avals.unpack()

  _check_carry_type('scan body', f, init_avals, carry_out_avals)

  disallowed_effects = effects.control_flow_allowed_effects.filter_not_in(jaxpr.effects)
  if disallowed_effects:
    raise NotImplementedError(
        f'Effects not supported in `scan`: {disallowed_effects}')

  unroll = core.concrete_or_error(
      None, unroll,
      "The `unroll` argument to `scan` expects a concrete `int` or `bool` "
      "value.")
  if isinstance(unroll, bool):
    unroll = max(length, 1) if unroll else 1
  if unroll < 0:
    raise ValueError("`unroll` must be a `bool` or a non-negative `int`.")

  args_flat = [*init_flat.vals, *xs_flat.vals]

  # If the body forwards an input carry to an output carry, that input is
  # read-only and can be moved to be a const. Doing so can lead to efficiency
  # wins, e.g. if the scan is inside a cond with a batched predicate.
  num_ys = len(jaxpr.out_avals) - num_carry
  carry_fwd, ext_fwd = split_list(pe._jaxpr_forwarding(jaxpr), [num_carry])
  move_to_const = [len(consts) + i == f for i, f in enumerate(carry_fwd)]
  if any(move_to_const):
    jaxpr = pe.prune_closed_jaxpr_outputs(
        jaxpr, [not m for m in move_to_const] + [True] * num_ys)
    jaxpr = pe.move_binders_to_front(
        jaxpr, [False] * len(consts) + move_to_const + [False] * num_xs)
    args_flat, new_consts = partition_list(move_to_const + [False] * num_xs, args_flat)
    consts = [*new_consts, *consts]
    num_carry -= len(new_consts)
  else:
    new_consts = []

  # When an extensive output is forwarded from an extensive input, we can
  # avoid copying it by pruning it from the jaxpr and forwarding manually. We
  # don't need to update the indexing based on the optimization above since it
  # doesn't change the total number of consts and carries combined, and
  # `ext_fwd` already only includes the extensive outputs. But, we do remove
  # the number of consts from the index since we're going to use it to index
  # into `in_flat`, which doesn't include consts.
  ext_to_ext_fwd = [
      in_idx - len(consts) if in_idx is not None and
      in_idx >= num_carry + len(consts) else None for in_idx in ext_fwd]
  ys_keep = [i is None for i in ext_to_ext_fwd]
  jaxpr = pe.prune_closed_jaxpr_outputs(jaxpr, [True] * num_carry + ys_keep)
  ys_g = ft.nones(len(ys_keep)).filter_with_mask(ys_keep)
  out = scan_p.bind(
      *consts, *args_flat, reverse=reverse, length=length, jaxpr=jaxpr,
      ft_in=ft.pack((ft.nones(len(consts)), ft.nones(num_carry),
                     ft.nones(num_xs))),
      ft_out=ft.pack((ft.nones(num_carry), ys_g)), unroll=unroll)

  # Apply input to output forwarding that was computed above.
  carry_out, ys = split_list(out, [num_carry])
  ys = ys_g.update(ys).unfilter().map2(
      ext_to_ext_fwd, lambda y, f: y if f is None else _maybe_put(args_flat[f]))
  out = [*carry_out, *ys]

  if any(move_to_const):
    out = pe.merge_lists(move_to_const + [False] * num_ys, out, new_consts)

  return out_avals.update(out).unflatten()

def _infer_scan_length(
    xs_flat: list[Any], xs_avals: list[AbstractValue],
    length: Any | None) -> int:

  # TODO(dougalm): put this in some sort of `scannable` typeclass
  from jax._src.hijax import HiType
  is_hi = [isinstance(a, HiType) for a in xs_avals]
  if xs_flat and all(is_hi):
    if length is None:
      raise ValueError(
          "must provide `length` to `scan`, since the leading-axis size of "
          "non-array (hijax) types cannot be inferred")
    return length
  xs_flat = [x for x, h in zip(xs_flat, is_hi) if not h]
  xs_avals = [a for a, h in zip(xs_avals, is_hi) if not h]

  try:
    lengths: list[int] = [x.shape[0] for x in xs_flat]
  except AttributeError as err:
    msg = "scan got value with no leading axis to scan over: {}."
    raise ValueError(
      msg.format(', '.join(str(x) for x in xs_flat
                           if not hasattr(x, 'shape')))) from err

  xs_shaped_avals = lax_utils.ensure_shaped(*xs_avals)
  if not all(a.sharding.spec.partitions[0] is None for a in xs_shaped_avals):
    raise ValueError('0th dimension of all xs should be replicated. Got '
                     f'{", ".join(str(a.sharding.spec) for a in xs_shaped_avals)}')

  if length is not None:
    try:
      length = int(length)
    except core.ConcretizationTypeError:
      msg = ('The `length` argument to `scan` expects a concrete `int` value.'
             ' For scan-like iteration with a dynamic length, use `while_loop`'
             ' or `fori_loop`.')
      raise core.ConcretizationTypeError(length, msg) from None
    else:
      if not all(length == l for l in lengths):
        msg = ("scan got `length` argument of {} which disagrees with "
              "leading axis sizes {}.")
        raise ValueError(msg.format(length, [x.shape[0] for x in xs_flat]))
      return length
  else:
    unique_lengths = set(lengths)
    if len(unique_lengths) > 1:
      msg = "scan got values with different leading axis sizes: {}."
      raise ValueError(msg.format(', '.join(str(x.shape[0]) for x in xs_flat)))
    elif len(unique_lengths) == 0:
      msg = "scan got no values to scan over and `length` not provided."
      raise ValueError(msg)
    else:
      return list(unique_lengths)[0]

def _capitalize(s):
  # s.capitalize() converts s[1:] to lowercase which we don't want.
  return s[0].capitalize() + s[1:]

def _check_carry_type(name, body_fun, in_carry, out_carry):
  try:
    sig = inspect.signature(body_fun)
  except (ValueError, TypeError):
    sig = None
  carry_name = sig and list(sig.parameters)[0]
  if carry_name:
    component = lambda p: (f'the input carry component {carry_name}{keystr(p)}'
                           if p else f'the input carry {carry_name}')
  else:
    component = lambda p: (f'the input carry at path {keystr(p)}'
                           if p else 'the input carry')
  if in_carry.tree != out_carry.tree:
    try:
      out_carry_unflat = out_carry.unflatten()
    except:
      out_carry_unflat = None

    if out_carry_unflat is None:
      differences = (f'the input tree structure is:\n{in_carry.tree}\n' +
                     f'the output tree structure is:\n{out_carry.tree}\n')
    else:
      diffs = [f'{component(path)} is a {thing1} but the corresponding component '
               f'of the carry output is a {thing2}, so {explanation}'
               for path, thing1, thing2, explanation
               in equality_errors(in_carry.unflatten(), out_carry.unflatten())]
      if len(diffs) == 0:
        return  # the trees may have different aux data, but structures are same
      elif len(diffs) == 1:
        differences = f'{_capitalize(diffs[0])}.\n'
      else:
        differences = ('\n'.join(f'  * {d};\n' for d in diffs[:-1])
                       + f'  * {diffs[-1]}.\n')
    raise TypeError(
        f"{name} function carry input and carry output must have the same "
        "pytree structure, but they differ:\n\n"
        f"{differences}\n"
        "Revise the function so that the carry output has the same pytree "
        "structure as the carry input.")
  if not all(_map(core.typematch, in_carry, out_carry)):
    diffs = [f'{component(path)} has type {in_aval.str_short()}'
             ' but the corresponding output carry component has type '
             f'{out_aval.str_short()}'
             f'{core.aval_mismatch_extra(in_aval, out_aval)}'
             for path, in_aval, out_aval in zip(in_carry.paths, in_carry, out_carry)
             if not core.typematch(in_aval, out_aval)]

    if len(diffs) == 0:
      return  # seems unreachable but in any case we don't have a good error msg
    if len(diffs) == 1:
      differences = f'{_capitalize(diffs[0])}.\n'
    else:
      differences = ('\n'.join(f'  * {d};\n' for d in diffs[:-1])
                     + f'  * {diffs[-1]}.\n')

    # TODO(rdyro): extend this to also cover reduced and unreduced.
    pvary_applications = [
        f'applying `jax.lax.pcast(..., '
        f"{tuple(out_aval.mat.varying - in_aval.mat.varying)}, to='varying')`, "
        f'to the initial carry value corresponding to {component(path)}'
        for path, in_aval, out_aval in zip(in_carry.paths, in_carry, out_carry)
        if not core.typematch(in_aval, out_aval) and
        isinstance(in_aval, ShapedArray) and isinstance(out_aval, ShapedArray)
        and in_aval.mat.varying != out_aval.mat.varying
        and out_aval.mat.varying - in_aval.mat.varying]

    if not pvary_applications:
      pvary_msg = ''
    elif len(pvary_applications) == 1:
      pvary_msg = f'This might be fixed by {pvary_applications[0]}.\n'
    else:
      pvary_msg = ('This might be fixed by:\n' +
                   '\n'.join(f'  * {d};\n' for d in pvary_applications[:-1])
                   + f'  * {pvary_applications[-1]}.\n')
    if pvary_msg:
      pvary_msg += ("See https://docs.jax.dev/en/latest/201/shard-map.html#scan-vma "
                    "for more information.\n\n")

    raise TypeError(
        f"{name} function carry input and carry output must have equal types, "
        "but they differ:\n\n"
        f"{differences}\n"
        f"{pvary_msg}"
        "Revise the function so that all output types match the corresponding "
        "input types.")

# TODO(mattjj): re-land #19819 version? simpler, but caused ~1 perf regression.
def _scan_impl(*args, reverse, length, ft_in, ft_out, jaxpr,
               unroll):
  consts, carry, xs_ = _map(list, ft_in.update(args).unpack())
  _, y_avals = ft_out.update(jaxpr.out_avals).unpack()
  if unroll == 0:
    num_trips, remainder = 0, length
  else:
    num_trips, remainder = divmod(length, unroll)

  xs_rem: tuple[Array, ...] = ()
  if unroll != 1 and num_trips == 1 and remainder == 0:
    # In that case, we explicitly want to fully unroll the loop. Put everything
    # into the remainder block and avoid lowering to a while loop.
    num_trips, remainder = 0, length
  if unroll == 1:
    xss = xs_
    yss = _map(partial(_empty_array, (length,), (None,)), y_avals)
  else:
    if remainder:
      if not reverse:
        xs_, xs_rem = unzip2(_map(partial(_split_leading, num_trips*unroll), xs_))
      else:
        xs_rem, xs_ = unzip2(_map(partial(_split_leading, remainder), xs_))
    if num_trips:
      xss = [lax.reshape(x, (num_trips, unroll, *x.shape[1:])) for x in xs_]
      yss = _map(partial(_empty_array, (num_trips, unroll), (None, None)), y_avals)
    else:
      yss = _map(partial(_empty_array, (num_trips * unroll,), (None,)), y_avals)

  def inner(n, carry, xs):
    ys = []
    if unroll == 1:
      carry_y = eval_jaxpr_p.bind(*consts, *carry, *xs, call_jaxpr=jaxpr)
      return _map(list, ft_out.update(carry_y).unpack())
    for i_ in range(n):
      i = n - i_ - 1 if reverse else i_
      x = [slicing.index_in_dim(x, i, keepdims=False) for x in xs]
      carry_y = eval_jaxpr_p.bind(*consts, *carry, *x, call_jaxpr=jaxpr)
      carry, y = _map(list, ft_out.update(carry_y).unpack())
      ys.append(y)
    ys = list(reversed(ys)) if reverse else ys
    return carry, _map(_stack, zip(*ys))

  def body_fun(while_carry):
    i_, carry, yss = while_carry
    with use_abstract_mesh(core.typeof(i_).sharding.mesh):
      i = num_trips - i_ - 1 if reverse else i_
    xs = []
    for x in xss:
      with use_abstract_mesh(core.typeof(x).sharding.mesh):
        o = slicing.dynamic_index_in_dim(
            x, i, keepdims=False, allow_negative_indices=False)
      xs.append(o)
    carry, ys = inner(unroll, carry, xs)
    out_yss = []
    for y, upd in zip(yss, ys):
      with use_abstract_mesh(core.typeof(y).sharding.mesh):
        o = slicing.dynamic_update_index_in_dim(
            y, upd, i, 0, allow_negative_indices=False)
      out_yss.append(o)
    return i_ + 1, carry, out_yss

  def cond_fun(while_carry):
    i, _, _ = while_carry
    return i < num_trips

  if num_trips:
    i = lax._const(num_trips, 0)
    _, carry, yss = while_loop(cond_fun, body_fun, (i, carry, yss))
  if unroll != 1 and num_trips != 0:
    ys = [lax.reshape(ys, (num_trips * unroll, *ys.shape[2:])) for ys in yss]
  else:
    ys = yss
  if remainder:
    carry, ys_rem = inner(remainder, carry, xs_rem)
    ys = _map(_concat, ys, ys_rem) if not reverse else _map(_concat, ys_rem, ys)
  return [*carry, *ys]

def _split_leading(sz, x):
  return (slicing.slice_in_dim(x, 0, sz),
          slicing.slice_in_dim(x, sz, x.shape[0]))

def _concat(a, b): return lax.concatenate([a, b], 0)

def _empty_array(prefix, length_spec, aval):
  mesh = get_abstract_mesh() if aval.sharding.mesh.empty else aval.sharding.mesh
  sharding = aval.sharding.update(mesh=mesh, spec=aval.sharding.spec.update(
      partitions=(*length_spec, *aval.sharding.spec.partitions)))
  # TODO(yashkatariya): Replace `lax.empty2` with `lax.empty` once
  # AllocateBuffer issues are fixed. Also delete `empty2` after this usage is
  # removed. Basically uncomment the following 2 lines.
  # lax.empty will also need to take a memory_space argument.
  # empty = lax.empty((*prefix, *aval.shape), aval.dtype, out_sharding=sharding,
  #                   memory_space=aval.memory_space)
  # return core.pvary(empty, tuple(aval.mat.varying))
  empty = core.pvary(lax.empty2(aval.dtype, memory_space=aval.memory_space),
                     tuple(aval.mat.varying))
  with use_abstract_mesh(sharding.mesh):
    out = lax.broadcast(empty, (*prefix, *aval.shape), out_sharding=sharding)
  return out


def _scan_abstract_eval(*args, reverse, length, ft_in, ft_out, jaxpr,
                        unroll):
  if len(args) != len(jaxpr.in_avals):
    raise ValueError("scan number of arguments doesn't match the number "
                     "of jaxpr arguments: {len(args)} vs {len(jaxpr.in_avals)}")
  out_carry_avals, y_avals = ft_out.update(jaxpr.out_avals).unpack()
  _, in_carry_avals, _ = ft_in.update(args).unpack()
  if ([i.mat for i in in_carry_avals if isinstance(i, core.ShapedArray)] !=
      [o.mat for o in out_carry_avals if isinstance(o, core.ShapedArray)]):
    raise ValueError(
        'Scan carry input and output got mismatched varying manual axes '
        f'{in_carry_avals} and {out_carry_avals}. Please open an '
        'issue at https://github.com/jax-ml/jax/issues, and as a '
        'temporary workaround pass the check_vma=False argument to '
        '`jax.shard_map`')
  ys_avals = _map(partial(core.unmapped_leading_aval, length), y_avals)
  return list(out_carry_avals) + list(ys_avals), core.positional_effects(jaxpr)

def _scan_jvp(primals, tangents, reverse, length, jaxpr, ft_in, ft_out, unroll):
  nonzeros = [type(t) is not ad_util.Zero for t in tangents]
  const_nz, init_nz, xs_nz = ft_in.update(nonzeros).unpack()

  # Fixpoint computation of which carry are not ad.zero: either
  # non-zero from init, or the carry out is non-zero. Each iteration promotes
  # at least one carry to non-zero. We need at most len(carry) iterations,
  # but we need one last iteration to prepare the jaxpr based on the final
  # carry_nz.
  carry_nz = init_nz
  for _ in range(1 + len(carry_nz)):
    nonzeros = list(ft.pack((const_nz, carry_nz, xs_nz)))
    jaxpr_jvp, nonzeros_out = ad.jvp_jaxpr(
        jaxpr, nonzeros,
        instantiate=list(carry_nz) + [False] * len(ft_out.unpack()[1]))
    carry_nz_out, _ = ft_out.update(nonzeros_out).unpack()
    if list(carry_nz_out) == list(carry_nz):
      break
    else:
      carry_nz = carry_nz.map2(carry_nz_out, operator.or_)
  else:
    assert False, "Fixpoint not reached"

  tangents = [ad.instantiate_zeros(t) if nz else None
              for t, nz in zip(tangents, nonzeros)]

  args_ft = ft.pack((ft_in.update(primals),
                     ft_in.update(tangents).filter_with_mask(nonzeros)))
  args_ft_zipstar = ft.zipstar(args_ft)
  invars_zipstar = ft.zipstar(args_ft.update(jaxpr_jvp.invars))
  result_ft = ft.pack((ft_out, ft_out.filter_with_mask(nonzeros_out)))
  outvars_zipstar = ft.zipstar(result_ft.update(jaxpr_jvp.outvars))
  jaxpr_jvp_rearranged = jaxpr_jvp.replace(
    invars=invars_zipstar,
    outvars=outvars_zipstar)
  out_flat = scan_p.bind(
      *args_ft_zipstar, jaxpr=jaxpr_jvp_rearranged,
      ft_in=invars_zipstar.void(),
      ft_out=outvars_zipstar.void(),
      reverse=reverse, length=length, unroll=unroll)

  primals_out, tangents_out = ft.zipstar(outvars_zipstar.update(out_flat)).unpack()
  tangents_out_unpruned = tangents_out.unfilter().map3(
      primals_out, nonzeros_out,
      lambda t, p, nz: t if nz else ad_util.p2tz(p))
  return list(primals_out), list(tangents_out_unpruned)

def _scan_linearize(is_vjp, nzs, *primals_in, reverse: bool, length: int,
                    ft_in: ft.FlatTree, ft_out: ft.FlatTree,
                    jaxpr: Jaxpr, unroll: int):
  const_nz, init_nz, xs_nz = _map(list, ft_in.update(nzs).unpack())
  num_consts, num_carry = len(const_nz), len(init_nz)
  num_ys = len(jaxpr.out_avals) - num_carry
  carry_nz = init_nz
  c_ok, k_ok, xs_ok = ft_in.update(
      [not isinstance(x, np.ndarray) for x in primals_in]).unpack()
  allow_fwds = [True] * len(jaxpr.consts) + list(
      ft.pack((c_ok, k_ok.map(lambda _: False), xs_ok)))
  for _ in range(1 + num_carry):
    nzs = const_nz + carry_nz + xs_nz
    primal_jaxpr, out_tree, nzs_out, in_fwd_res, tangent_jaxpr = \
        ad.linearize_jaxpr(jaxpr, nzs, allow_fwds=allow_fwds,
                           instantiate=carry_nz + [False] * num_ys, is_vjp=is_vjp)
    carry_nz_out = nzs_out[:num_carry]
    if carry_nz_out == carry_nz:
      break
    else:
      carry_nz = _map(operator.or_, carry_nz, carry_nz_out)
  else:
    assert False, "Fixpoint not reached"
  primal_out_avals, ures_out_avals, sres_out_avals = out_tree.unpack()
  num_res_in = len(in_fwd_res) + len(sres_out_avals)
  num_primals_out = len(primal_out_avals)

  # Input-to-output forwarding for structured residuals: an sres output that
  # is just a forwarded xs element has stacked value equal to the whole xs
  # argument, so don't return it from the scan; restore it from primals_in
  # after the bind below. (Const-forwards would be unstacked, so they need
  # loop-invariant hoisting treatment instead, and carries change every
  # iteration.)
  fwds = pe._jaxpr_forwarding(primal_jaxpr)
  in_fwd_sres = [f if f is not None and f >= num_consts + num_carry and
                 not isinstance(primals_in[f], np.ndarray) else None
                 for f in fwds[num_primals_out + len(ures_out_avals):]]
  primal_jaxpr = pe.prune_closed_jaxpr_outputs(
      primal_jaxpr, [True] * (num_primals_out + len(ures_out_avals))
      + [f is None for f in in_fwd_sres])
  num_kept_sres = sum(f is None for f in in_fwd_sres)

  # At this point all non-forwarded unstructured residuals produced by
  # primal_jaxpr are at the end. We want to hoist out loop-invariant ones:
  # Before:
  #  [*const_primals_in , *carry_ext_primals_in] -> [*primals_out, *non_fwd_res]
  # After:
  #  [*const_primals_in_, *carry_ext_primals_in] -> [*primals_out, *ext_res]
  # where, modulo hoisted res not being broadcasted by the scan,
  #  non_fwd_res = merge_lists(which_hoisted, ext_res, hoisted_res)
  const_primals_in, carry_ext_primals_in = split_list(primals_in, [num_consts])
  primal_jaxpr, const_primals_in_, which_hoisted, hoisted_res = \
      _scan_known_hoisting(primal_jaxpr, const_primals_in, len(ures_out_avals), num_kept_sres)
  num_ures_out = len(ures_out_avals) - sum(which_hoisted)
  del ures_out_avals

  # To make tangent_jaxpr match the scan calling convention, move to the back
  # binders that don't correspond to hoisted or const-forwarded residuals.
  #   Before: [*res, *tangents_in] -> [*tangents_out]
  #   After: [*int_res, *tangents_in, *ext_res] -> [*tangents_out]
  num_tangents_in = len(tangent_jaxpr.in_avals) - num_res_in
  which_hoisted_ = iter(which_hoisted)
  res_to_move = [not next(which_hoisted_) if f is None else
                 f >= len(jaxpr.consts) + num_consts + num_carry
                 for f in in_fwd_res]
  assert next(which_hoisted_, None) is None
  tangent_jaxpr = pe.move_binders_to_back(
      tangent_jaxpr, res_to_move + [False] * num_tangents_in + [True] * len(sres_out_avals))

  # De-duplicate repeated residual outputs by var: a residual can duplicate a
  # stacked primal ys output or an earlier residual (but not a carry output,
  # which is the final rather than the stacked value), so return one copy of
  # each from the scan and re-duplicate after the bind below.
  primal_jaxpr, res_fwd = pe.dedup_jaxpr_outputs(
      primal_jaxpr, num_primals_out,
      [False] * num_carry + [True] * (num_primals_out - num_carry))
  num_kept_res = sum(f is None for f in res_fwd) - num_primals_out

  # Run the primal scan (if it has any outputs or effects).
  if not primal_jaxpr.out_avals and not primal_jaxpr.effects:
    out = []
  else:
    _, carry_g, xs_g = ft_in.unpack()
    out = scan_p.bind(
        *const_primals_in_, *carry_ext_primals_in, jaxpr=primal_jaxpr,
        reverse=reverse, length=length, unroll=unroll,
        ft_in=ft.pack((ft.nones(len(const_primals_in_)), carry_g, xs_g)),
        ft_out=ft.pack((carry_g, (ft_out.unpack()[1], ft.nones(num_kept_res)))))
  out = subs_list(res_fwd, out, out)
  primals_out, ext_res = split_list(out, [num_primals_out])
  ext_ures, kept_sres = split_list_checked(ext_res, [num_ures_out, num_kept_sres])

  # Complete res using hoisted_res and input forwards.
  ures = subs_list(in_fwd_res, [*jaxpr.consts, *primals_in],
                   merge_lists(which_hoisted, ext_ures, hoisted_res))
  sres_flat = subs_list(in_fwd_sres, primals_in, kept_sres)

  def tangent_fun(ures, sres, *tangents):
    sres_flat = tree_leaves(sres)
    int_res, ext_res = partition_list(res_to_move, ures)
    nz_tangents = [ad.instantiate_zeros(x) for nz, x in zip(nzs, tangents) if nz]
    nz_consts_g, nz_carry_g, nz_xs_g = ft_in.filter_with_mask(nzs).unpack()
    prim = ad.vjp_node(scan_p) if is_vjp else scan_p
    nz_tangents_out = prim.bind(
        *int_res, *nz_tangents, *ext_res, *sres_flat, jaxpr=tangent_jaxpr,
        reverse=reverse, length=length, unroll=unroll,
        ft_in=ft.pack(((ft.nones(len(int_res)), nz_consts_g), nz_carry_g,
                       (nz_xs_g, ft.nones(len(ext_res) + len(sres_flat))))),
        ft_out=ft_out.filter_with_mask(nzs_out))
    tangent_avals_out = [v.aval.to_tangent_aval() for v in jaxpr.outvars]
    return list(ft_out.filter_with_mask(nzs_out).update(nz_tangents_out)
                .unfilter().map3(tangent_avals_out, nzs_out,
                                 lambda t, a, nz: t if nz else ad.Zero(a)))

  sres = sres_out_avals.update(sres_flat).unflatten()
  return primals_out, nzs_out, ures, sres, tangent_fun

def _scan_known_hoisting(jaxpr_known, known_consts, num_ures, num_sres):
  # To disable:
  # return jaxpr_known, known_consts, [False] * num_res, []

  consts = [pe.PartialVal.unknown(a) if isinstance(a := typeof(c), AbstractRef)
            else pe.PartialVal.known(c) for c in known_consts]
  others = _map(pe.PartialVal.unknown, jaxpr_known.in_avals[len(consts):])
  num_known_outs = len(jaxpr_known.out_avals) - num_ures - num_sres
  inst = [True] * num_known_outs + [False] * num_ures + [True] * num_sres
  with source_info_util.reset_name_stack():
    jaxpr_known_, pvals_out, new_known_consts = pe.trace_to_jaxpr_nounits(
        lu.wrap_init(core.jaxpr_as_fun(jaxpr_known),
                     debug_info=jaxpr_known.debug_info),
        consts + others, instantiate=inst)
  jaxpr_known = pe.convert_constvars_jaxpr(jaxpr_known_)
  _, ures_pvals, _ = split_list(pvals_out, [num_known_outs, num_ures])
  which_hoisted = [pval.is_known() for pval in ures_pvals]
  hoisted_res = [pval.get_known() for pval in ures_pvals if pval.is_known()]
  mut_consts = [c for c in known_consts if isinstance(typeof(c), AbstractRef)]
  return jaxpr_known, [*new_known_consts, *mut_consts], which_hoisted, hoisted_res


def _scan_partial_eval(trace, *tracers, reverse: bool,
                       length: int, ft_in: ft.FlatTree, ft_out: ft.FlatTree,
                       jaxpr: Jaxpr, unroll: int):
  unknowns = [not t.pval.is_known() for t in tracers]
  const_uk, init_uk, xs_uk = _map(list, ft_in.update(unknowns).unpack())
  num_consts, num_carry = len(const_uk), len(init_uk)
  num_ys = len(jaxpr.out_avals) - num_carry

  # Fixpoint computation of which carry elements are unknown. Each iteration
  # promotes at least one carry to unknown. We need at most len(carry)
  # iterations to decide carry_uk, plus one to prepare the jaxpr.
  carry_uk = init_uk
  # Don't allow forwarding from the carry or numpy.ndarrays.
  c_ok, k_ok, xs_ok = ft_in.update(
      [not isinstance(t.pval.get_known(), np.ndarray) for t in tracers]).unpack()
  fwd = list(ft.pack((c_ok, k_ok.map(lambda _: False), xs_ok)))
  for _ in range(1 + len(carry_uk)):
    unknowns = const_uk + carry_uk + xs_uk
    jaxpr_known, jaxpr_unknown, out_uk, res_avals, in_fwd_res = \
        pe.partial_eval_jaxpr_nounits_fwd(
            jaxpr, unknowns, instantiate=carry_uk + [False] * num_ys, fwd=fwd)
    carry_uk_out, ys_uk = split_list(out_uk, [num_carry])
    if carry_uk_out == carry_uk:
      break
    else:
      carry_uk = _map(operator.or_, carry_uk, carry_uk_out)
  else:
    assert False, "Fixpoint not reached"
  num_res_out, num_res_in = len(res_avals), len(in_fwd_res)
  num_knowns_out = len(jaxpr_known.out_avals) - num_res_out
  num_consts_known = num_consts - sum(const_uk)
  num_carry_known = num_carry - sum(carry_uk)
  del res_avals, carry_uk_out

  # Instantiate those inputs which must be treated as unknown from the fixpoint.
  tracers = [trace.instantiate_const(t) if uk else t
             for t, uk in zip(tracers, unknowns)]
  known_ins   = [t.pval.get_known() for t in tracers if     t.pval.is_known()]

  # At this point all non-forwarded residuals are treated as extensive outputs
  # of jaxpr_known. Hoist out those that only depend on consts.
  #   Before: jaxpr_known: [*known_ins] -> [*known_outs, *non_fwd_res]
  #   After: jaxpr_known: [*known_consts_, *known_ins] -> [*known_outs, *ext_res]
  # where, modulo hoisted res not being broadcast, we have
  #   non_fwd_res = merge_lists(which_hoisted, ext_res, hoisted_res)
  known_consts, known_ins = split_list(known_ins, [num_consts_known])
  jaxpr_known, known_consts_, which_hoisted, hoisted_res = \
      _scan_known_hoisting(jaxpr_known, known_consts, num_res_out, 0)
  del num_res_out  # changed

  # To make jaxpr_unknown match the scan calling convention, move to the back
  # binders that don't correspond to hoisted or const-forwarded residuals.
  #   Before: jaxpr_unknown: [*res, *unknown_ins] -> [*unkown_outs]
  #   After: jaxpr_unkonwn: [*int_res, *unknown_ins, *ext_res] -> [*unknown_outs]
  num_unk_in = len(jaxpr_unknown.in_avals) - num_res_in
  which_hoisted_ = iter(which_hoisted)
  res_to_move = [not next(which_hoisted_) if f is None else
                 f >= len(jaxpr.consts) + num_consts_known + num_carry_known
                 for f in in_fwd_res]
  assert next(which_hoisted_, None) is None
  jaxpr_unknown = pe.move_binders_to_back(
      jaxpr_unknown, res_to_move + [False] * num_unk_in)

  # Run the known part of the scan (if it has any outputs or effects).
  if not jaxpr_known.out_avals and not jaxpr_known.effects:
    known_outs_ext_res = []
  else:
    assert len(known_consts_) + len(known_ins) == len(jaxpr_known.in_avals)
    _, known_carry_g, known_xs_g = \
        ft_in.filter_with_mask(_map(operator.not_, unknowns)).unpack()
    _, known_ys_g = ft_out.filter_with_mask(_map(operator.not_, out_uk)).unpack()
    known_outs_ext_res = scan_p.bind(
        *known_consts_, *known_ins, jaxpr=jaxpr_known, reverse=reverse,
        length=length, unroll=unroll,
        ft_in=ft.pack((ft.nones(len(known_consts_)), known_carry_g, known_xs_g)),
        ft_out=ft.pack((known_carry_g,
                        (known_ys_g, ft.nones(which_hoisted.count(False))))))
  known_outs, ext_res = split_list(known_outs_ext_res, [num_knowns_out])

  # Complete non_fwd_res and then res, then split to match binders.
  non_fwd_res = merge_lists(which_hoisted, ext_res, hoisted_res)
  non_fwd_res_ = iter(non_fwd_res)
  res = [next(non_fwd_res_) if f is None
         else [*jaxpr.consts, *known_consts, *known_ins][f] for f in in_fwd_res]
  assert next(non_fwd_res_, None) is None
  int_res, ext_res = partition_list(res_to_move, res)

  # Create input tracers for jaxpr_unknown bind.
  unknown_inputs = [t for t in tracers if not t.pval.is_known()]
  int_res = _map(trace.new_instantiated_const, int_res)
  ext_res = _map(trace.new_instantiated_const, ext_res)
  # Create output tracers for jaxpr_unknown bind, adapting extensive shapes.
  ft_out_unk = ft_out.filter_with_mask(out_uk)
  carry_avals, y_avals = ft_out_unk.update(jaxpr_unknown.out_avals).unpack()
  ys_avals = y_avals.map(partial(core.unmapped_leading_aval, length))
  out_tracers = [pe.JaxprTracer(trace, pe.PartialVal.unknown(a), None)
                 for a in it.chain(carry_avals, ys_avals)]
  # Create equation.
  name_stack = source_info_util.current_name_stack()[len(trace.name_stack):]
  source = source_info_util.current().replace(name_stack=name_stack)
  unknown_tracers_in = [*int_res, *unknown_inputs, *ext_res]
  unk_consts_g, unk_carry_g, unk_xs_g = ft_in.filter_with_mask(unknowns).unpack()
  ft_in_unk = ft.pack(((ft.nones(len(int_res)), unk_consts_g), unk_carry_g,
                       (unk_xs_g, ft.nones(len(ext_res)))))
  eqn = pe.new_eqn_recipe(trace, unknown_tracers_in, out_tracers, scan_p,
                          dict(reverse=reverse, length=length, unroll=unroll,
                               jaxpr=jaxpr_unknown,
                               ft_in=ft_in_unk, ft_out=ft_out_unk),
                          core.positional_effects(jaxpr_unknown), source)
  for t in out_tracers: t.recipe = eqn
  if effects.partial_eval_kept_effects.filter_in(jaxpr_unknown.effects):
    trace.effect_handles.append(pe.EffectHandle(unknown_tracers_in, eqn))

  # Merge known and unknown outputs into final result.
  return util.merge_lists(out_uk, known_outs, out_tracers)

def _maybe_put(x):
  if isinstance(x, np.ndarray):
    aval = core.shaped_abstractify(x)
    s = sharding_impls.make_single_device_sharding(
        xb.local_devices(backend='cpu')[0])
    result_handler = pxla.global_aval_to_result_handler(aval, s, False)
    return result_handler(
        pxla.shard_args(
            [s], [None], [dispatch.ArrayCopySemantics.REUSE_INPUT], [x]
        )
    )
  else:
    return x

# How does a transposed scan input's cotangent (if any) get accumulated?
#   * No means not a GradAccum, so no cotangent is needed: residuals,
#     nonlinear plumbing refs, and (e.g. masked) tangents that were
#     instantiated as plain zero Arrays;
#   * Ref means a RefAccum: cotangents are accumulated in place into its ref,
#     which we pass in to the transposed scan;
#   * Val means a ValAccum or NullAccum: cotangents are accumulated in
#     registers of the transposed scan (carries for consts, stacked outputs
#     for xs).
AccumClass = enum.Enum('AccumClass', ['No', 'Ref', 'Val'])

def _scan_accum_class(x: Array | core.Ref | ad.GradAccum) -> AccumClass:
  if isinstance(x, ad.RefAccum):
    return AccumClass.Ref
  elif isinstance(x, ad.GradAccum):
    return AccumClass.Val
  else:
    return AccumClass.No

def _dedup_ref_accums(accums):
  idx: dict[int, int] = {}
  uniq, dups = [], []
  for x in accums:
    if (i := idx.get(id(core.get_referent(x.inst().ref)))) is None:
      i = idx[id(core.get_referent(x.ref))] = len(uniq)
      uniq.append(x)
    dups.append(i)
  return uniq, tuple(dups)

@weakref_lru_cache
def _rearrange_binders_for_transpose(
    jaxpr: Jaxpr, const_cls: tuple[AccumClass, ...], num_carry: int,
    xs_cls: tuple[AccumClass, ...]) -> Jaxpr:
  def rearrange(elts):
    consts, carry, xs = split_list(list(elts), [len(const_cls), num_carry])
    return ([c for c, k in zip(consts, const_cls) if k is AccumClass.No ] +
            [c for c, k in zip(consts, const_cls) if k is AccumClass.Ref] +
            [c for c, k in zip(consts, const_cls) if k is AccumClass.Val] +
            carry +
            [x for x, k in zip(xs, xs_cls) if k is AccumClass.Ref] +
            [x for x, k in zip(xs, xs_cls) if k is AccumClass.Val] +
            [x for x, k in zip(xs, xs_cls) if k is AccumClass.No ])
  new_invars = rearrange(jaxpr.invars)
  if jaxpr.debug_info.arg_names is None:
    new_arg_names = None
  else:
    new_arg_names = rearrange(jaxpr.debug_info.arg_names)
  dbg = jaxpr.debug_info._replace(arg_names=new_arg_names)

  new_jaxpr = jaxpr.replace(invars=new_invars, debug_info=dbg)
  if config.enable_checks.value: core.check_jaxpr(new_jaxpr)
  return new_jaxpr

def _scan_transpose_fancy(cts, *args, reverse, length, ft_in, ft_out, jaxpr,
                          unroll):
  # Group the consts and xs by how their cotangents (if any) get accumulated.
  # We can't rely on positions: residuals, tangents-with-refs, and pure-val
  # tangents can appear interleaved (e.g. when some gradients are masked, some
  # tangent binders hold plain instantiated-zero Arrays that look just like
  # residuals). So we classify each input by its value and rearrange the jaxpr
  # binders with the same classification:
  #   Before: [*consts (ires/T d mixed), T c, *xs (T a/eres mixed)] -> [T c, T b]
  #   After:  [ires, T d_mut, T d_pure, T c, T a_mut, T a_pure, eres] -> [T c, T b]
  # where
  #   * `ires` means intensive (not scanned over / const) inputs needing no
  #     cotangent: residuals, plumbing refs, and instantiated-zero tangents;
  #   * `T d` means the intensive tangents, `_mut` RefAccums, `_pure` Val/Null;
  #   * `T c` means the carry tangents;
  #   * `T a` means the extensive (scanned over) input tangents;
  #   * `eres` means the extensive inputs needing no cotangent;
  #   * `T b` means the extensive tangent outputs.
  consts, carry_dot, xs = _map(list, ft_in.update(args).unpack())
  num_consts, num_carry = len(consts), len(carry_dot)
  const_cls = tuple(_map(_scan_accum_class, consts))
  xs_cls = tuple(_map(_scan_accum_class, xs))
  ires             = [x for x, k in zip(consts, const_cls) if k is AccumClass.No ]
  mut_consts_bar   = [x for x, k in zip(consts, const_cls) if k is AccumClass.Ref]
  immut_consts_dot = [x for x, k in zip(consts, const_cls) if k is AccumClass.Val]
  mut_xs_bar   = [x for x, k in zip(xs, xs_cls) if k is AccumClass.Ref]
  immut_xs_dot = [x for x, k in zip(xs, xs_cls) if k is AccumClass.Val]
  eres         = [x for x, k in zip(xs, xs_cls) if k is AccumClass.No ]
  mut_consts_bar, consts_dups = _dedup_ref_accums(mut_consts_bar)
  mut_xs_bar, xs_dups = _dedup_ref_accums(mut_xs_bar)
  referents = lambda accums: {id(core.get_referent(x.ref)) for x in accums}
  if referents(mut_consts_bar) & referents(mut_xs_bar):
    raise NotImplementedError(
        "Differentiating a scan with respect to an array that is both a "
        "constant and a scanned-over input, with its gradient accumulated into "
        "a Ref (as with `with_refs`), isn't supported yet.")
  jaxpr = _rearrange_binders_for_transpose(jaxpr, const_cls, num_carry, xs_cls)
  del consts, xs, args

  # prepare cotangent values to be passed in to transpose
  ct_carry, ct_ys = split_list(cts, [num_carry])
  ct_carry = _map(ad.instantiate_zeros, ct_carry)  # TODO(mattjj): fixpoint
  ct_ys = [ad.Zero(core.mapped_leading_aval(length, x.aval))
           if isinstance(x, ad.Zero) else x for x in ct_ys]

  # initialize values to be used to accumulate pure constant gradients
  ct_immut_consts = [ad_util.zeros_like_aval(x.aval) for x in immut_consts_dot]

  # prepare transpose inputs, unboxing RefAccums while noting which are linear
  trans_in, trans_tree = tree_flatten([ires, mut_consts_bar, ct_immut_consts,
                                       ct_carry, mut_xs_bar, ct_ys, eres])
  lin_refs = tuple(isinstance(x, ad.RefAccum) for x in trans_in)
  trans_in = [x.inst().ref if l else x for l, x in zip(lin_refs, trans_in)]

  # prepare transposed jaxpr
  accum_typeof = lambda x: (x.aval if isinstance(x, ad.GradAccum)
                            else typeof(x))
  trans_avals, ext_avals = split_list(_map(accum_typeof, trans_in), [num_consts+num_carry])
  trans_avals = trans_avals + [core.mapped_leading_aval(length, a) for a in ext_avals]
  xs_avals = tuple(core.mapped_leading_aval(length, accum_typeof(x)) for x in immut_xs_dot)
  jaxpr_trans, log_tree = _transpose_scan_jaxpr_fancy(
      jaxpr, trans_tree, tuple(trans_avals), lin_refs, xs_avals, consts_dups,
      xs_dups)

  # run it; per-iteration log entries come out as extra ys outputs, stacked
  # index-aligned with the forward scan's iterations
  outs = scan_p.bind(
      *trans_in, reverse=not reverse, length=length, jaxpr=jaxpr_trans,
      ft_in=ft.flatten(((ires, mut_consts_bar), (ct_immut_consts, ct_carry),
                        (mut_xs_bar, ct_ys, eres))).void(),
      ft_out=ft.pack((ft.flatten((ct_immut_consts, ct_carry)).void(),
                      ft.pack((ft.flatten(immut_xs_dot).void(),
                               ft.nones(log_tree.num_leaves))))),
      unroll=unroll)
  outs, log_leaves = split_list(outs, [len(outs) - log_tree.num_leaves])

  for a, x in zip([*immut_consts_dot, *carry_dot, *immut_xs_dot], outs):
    if isinstance(a, ad.GradAccum): a.accum(x)
  return tree_unflatten(log_tree, log_leaves)

# _transpose_scan_jaxpr_fancy converts the jaxpr signature:
#  Before: [(ires,  T d_mut,  T d_pure), T c, ( T a_mut,  T a_pure, eres)] -> [T c, T b]
#           ---------- consts --------        ----------- ext ----------
#
#  After: [(ires, CT d_mut), (CT d_pure,  CT c), (CT a_mut, CT b, eres)] -> [(CT d_pure, CT c), CT a_pure]
#           --- consts ----  ----- carry ------  --------- ext --------
# where the incoming jaxpr's binders must already be grouped by AccumClass as
# shown in Before, via _rearrange_binders_for_transpose. The CT d_mut and
# CT a_mut cotangents are accumulated in place into the passed-in refs, so
# only the pure tangents' cotangents appear as outputs.
@weakref_lru_cache
def _transpose_scan_jaxpr_fancy(
    jaxpr, trans_tree, trans_avals, lin_refs, immut_xs_avals, consts_dups,
    xs_dups) -> tuple[core.Jaxpr, PyTreeDef]:
  cell = lambda: None
  def transposed(*args):
    args = [ad.RefAccum(typeof(x).inner_aval, x) if l else x
            for l, x in zip(lin_refs, args)]
    ires, mut_consts_bar, ct_immut_consts, ct_carry, mut_xs_bar, ct_ys, eres = \
        tree_unflatten(trans_tree, args)
    mut_consts_bar = [mut_consts_bar[i] for i in consts_dups]
    mut_xs_bar = [mut_xs_bar[i] for i in xs_dups]
    immut_consts_dot = [ad.ValAccum(core.typeof(x), x) for x in ct_immut_consts]
    carry_dot = [ad.ValAccum(core.typeof(x)) for x in ct_carry]
    immut_xs_dot = [ad.ValAccum(a) for a in immut_xs_avals]
    primals = (ires + mut_consts_bar + immut_consts_dot + carry_dot + mut_xs_bar
               + immut_xs_dot + eres)
    logs = ad.backward_pass3(jaxpr, False, jaxpr.consts, primals, ct_carry + ct_ys)
    cts_out = [ad.instantiate_zeros(x.freeze()) for x in primals
               if isinstance(x, ad.ValAccum)]
    log_leaves, cell.log_tree = tree_flatten(logs)  # pyrefly: ignore[missing-attribute]
    return [*cts_out, *log_leaves]

  dbg = jaxpr.debug_info.with_unknown_names()
  jaxpr_trans = _make_closed_jaxpr(transposed, trans_avals, dbg)
  return jaxpr_trans, cell.log_tree  # pyrefly: ignore[missing-attribute]


def _scan_batching_rule(axis_data, args, dims, reverse, length, jaxpr,
                        ft_in, ft_out, unroll):
  orig_batched = [d is not None for d in dims]
  _, init_batched, _ = ft_in.update(orig_batched).unpack()
  consts, init, xs = ft_in.update(args).unpack()
  consts_bdims, init_bdims, xs_bdims = ft_in.update(dims).unpack()

  # Batch the body jaxpr along whichever dimension each const already has,
  # rather than moving them all to the front, the same way
  # _while_loop_batching_rule does. A const which is a Ref could not be moved
  # anyway, since that would mean transposing the underlying mutable memory.
  const_axes = list(consts_bdims)

  # An xs which is a Ref is left in place for the same reason. The scan
  # indexes each xs along its leading axis before the body sees it, so a Ref
  # xs batched along axis d is batched along axis d - 1 inside the body. A Ref
  # whose batch axis is the leading axis would need a transposed view of the
  # buffer, which a Ref cannot provide.
  xs_is_ref = [isinstance(typeof(x), AbstractRef) for x in xs]
  if any(r and d == 0 for r, d in zip(xs_is_ref, xs_bdims)):
    raise NotImplementedError(
        "vmap of a scan over a Ref batched along its leading axis is not "
        "supported: that axis is the scan axis, and a Ref cannot be "
        "transposed. Batch the Ref along another axis, or scan over an "
        "array instead.")
  xs_axes = [None if d is None else d - 1 if r else 0
             for d, r in zip(xs_bdims, xs_is_ref)]

  # Fixpoint computation of which carry are batched: either
  # batched from init, or the carry out is batched. Each iteration promotes
  # at least one carry to batched. We need at most len(carry) iterations,
  # but we need one last iteration to prepare the jaxpr based on the final
  # carry_batched.
  carry_batched = init_batched
  for _ in range(1 + len(carry_batched)):
    in_axes = (const_axes + [0 if b else None for b in carry_batched]
               + xs_axes)
    instantiate = list(carry_batched) + [False] * len(ft_out.unpack()[1])
    out_axes_dest = [0 if inst else batching.zero_if_mapped
                     for inst in instantiate]
    jaxpr_batched, batched_out = batching.batch_jaxpr_axes(
        jaxpr, axis_data, in_axes, out_axes_dest)
    carry_batched_out, ys_batched = ft_out.update(batched_out).unpack()
    if list(carry_batched_out) == list(carry_batched):
      break
    else:
      carry_batched = carry_batched.map2(carry_batched_out, operator.or_)
  else:
    assert False, "Fixpoint not reached"

  new_consts = list(consts)
  new_init = [batching.broadcast(x, axis_data.size, 0, axis_data.explicit_mesh_axis)
              if now_batched and not was_batched
              else batching.moveaxis(x, d, 0) if now_batched else x
              for x, d, was_batched, now_batched in
              zip(init, init_bdims, init_batched, carry_batched)]
  new_xs = [x if d is None or d == 1 or is_ref
            else batching.moveaxis(x, d, 1)
            for x, d, is_ref in zip(xs, xs_bdims, xs_is_ref)]
  new_args = new_consts + new_init + new_xs

  outs = scan_p.bind(
      *new_args, reverse=reverse, length=length, jaxpr=jaxpr_batched,
      ft_in=ft_in, ft_out=ft_out, unroll=unroll)
  carry_bdims = [0 if b else None for b in carry_batched]
  ys_bdims = [1 if b else None for b in ys_batched]
  return outs, carry_bdims + ys_bdims

def _scan_dce_rule(used_outputs: list[bool], live_ins: list[bool],
                   eqn: core.JaxprEqn
                   ) -> tuple[list[bool], core.JaxprEqn | None]:
  if not any(used_outputs) and not pe.has_effects(eqn, live_ins):
    return [False] * len(eqn.invars), None
  jaxpr = eqn.params['jaxpr']
  ft_in, ft_out = eqn.params['ft_in'], eqn.params['ft_out']
  used_carry_out, used_extensive_out = ft_out.update(used_outputs).unpack()
  consts_g, _, xs_g = ft_in.unpack()
  live_body_ins = list(live_ins)
  for i in range(1 + len(used_carry_out) + live_ins.count(False)):
    used_outputs = list(ft.pack((used_carry_out, used_extensive_out)))
    jaxpr_dce, used_inputs = pe.dce_jaxpr(
        jaxpr, used_outputs,
        instantiate=list(ft.pack((consts_g, used_carry_out, xs_g)).map(bool)),
        live_inputs=live_body_ins)
    _, used_carry_in, _ = ft_in.update(used_inputs).unpack()
    new_live_body_ins = _map(operator.or_, live_body_ins, used_inputs)
    if (list(used_carry_in) == list(used_carry_out) and
        new_live_body_ins == live_body_ins):
      break
    else:
      used_carry_out = used_carry_out.map2(used_carry_in, operator.or_)
      live_body_ins = new_live_body_ins
  else:
    assert False, "Fixpoint not reached"
  if config.enable_checks.value: core.check_jaxpr(jaxpr)
  if jaxpr_dce is jaxpr and all(used_inputs) and all(used_outputs):
    return used_inputs, eqn

  new_params = dict[str, Any](
      eqn.params,
      ft_in=ft_in.filter_with_mask(used_inputs),
      ft_out=ft_out.filter_with_mask(used_outputs),
      jaxpr=jaxpr_dce
  )
  # TODO(mattjj,sharadmv): don't assume effects are never DCE'd?
  new_invars = [v for v, used in zip(eqn.invars, used_inputs) if used]
  new_outvars = [v for v, used in zip(eqn.outvars, used_outputs) if used]
  _, new_effects = eqn.primitive.abstract_eval(
      *[v.aval for v in new_invars], **new_params)
  new_eqn = pe.new_jaxpr_eqn(
      new_invars,
      new_outvars,
      eqn.primitive, new_params, new_effects, eqn.source_info, eqn.ctx)
  assert len(new_eqn.invars ) == len(new_params['jaxpr'].in_avals )
  assert len(new_eqn.outvars) == len(new_params['jaxpr'].out_avals)
  return used_inputs, new_eqn

# TODO(mattjj): de-duplicate code with _scan_partial_eval
def _scan_partial_eval_custom(saveable, unks_in, inst_in, eqn: core.JaxprEqn):
  jaxpr = eqn.params['jaxpr']
  ft_in, ft_out = eqn.params['ft_in'], eqn.params['ft_out']

  # Fixpoint (trivial on 'inst_in', since we might as well make all inputs
  # available as DCE can subsequently prune any unused ones)
  const_uk, carry_uk, xs_uk = _map(list, ft_in.update(unks_in).unpack())
  for _ in range(1 + len(carry_uk)):
    unks_in = const_uk   + carry_uk   + xs_uk
    jaxpr_known_, jaxpr_staged_, unks_out, inst_out, num_res = \
        pe.partial_eval_jaxpr_custom(
            jaxpr, in_unknowns=unks_in, in_inst=True,
            ensure_out_unknowns=carry_uk + [False] * len(ft_out.unpack()[1]),
            ensure_out_inst=True, saveable=saveable)
    carry_uk_out, ys_uk = _map(list, ft_out.update(unks_out).unpack())
    if carry_uk_out == carry_uk:
      break
    else:
      carry_uk = _map(operator.or_, carry_uk, carry_uk_out)
  else:
    assert False, "Fixpoint not reached"
  jaxpr_known, jaxpr_staged = jaxpr_known_, jaxpr_staged_

  # Move all residual binders to the back of jaxpr_staged so they're extensive.
  # TODO(mattjj): make jaxpr_staged only take instantiated inputs
  res_avals = jaxpr_staged.in_avals[:num_res]
  jaxpr_staged = pe.move_binders_to_back(
      jaxpr_staged, [True] * num_res + [False] * len(jaxpr.in_avals))

  # Instantiate all inputs (b/c jaxpr_staged takes all inputs, corresponding to
  # passing in_inst argument to partial_eval_jaxpr_custom above).
  new_inst = [x for x, inst in zip(eqn.invars, inst_in)
              if type(x) is core.Var and not inst]
  inst_in = [True] * len(inst_in)

  # As an optimization, hoist loop-invariant residuals out of the loop rather
  # than using extensive outputs for them. See _scan_partial_eval for comments.
  num_const_known = len(const_uk) - sum(const_uk)
  num_carry_known = len(carry_uk) - sum(carry_uk)
  num_xs_known    = len(   xs_uk) - sum(   xs_uk)
  const_donthoist = [isinstance(a, state.AbstractRef)
                     for a in jaxpr_known.in_avals[:num_const_known]]
  jaxpr_known_hoist, jaxpr_known_loop, loop_dep, consts_known_lp_avals = \
      pe.partial_eval_jaxpr_nounits(
          jaxpr_known,
          const_donthoist + [True] * (num_carry_known + num_xs_known),
          [True] * (len(unks_out) - sum(unks_out)) + [False] * num_res)
  # jaxpr_known_hoist produces intensive residuals followed by the constants for
  # jaxpr_known_loop. We adjust jaxpr_staged to accept intensive res as consts.
  _, loop_dep_res = split_list(loop_dep, [len(loop_dep) - num_res])
  jaxpr_staged = pe.move_binders_to_front(
      jaxpr_staged, [False] * sum(inst_in) + _map(operator.not_, loop_dep_res))
  num_intensive_res = len(loop_dep_res) - sum(loop_dep_res)
  del loop_dep, num_carry_known, num_xs_known, const_uk

  # Create residual variables.
  intensive_avals, ext_avals_mapped = partition_list(loop_dep_res, res_avals)
  ext_avals = [core.unmapped_leading_aval(eqn.params['length'], a)
               for a in ext_avals_mapped]
  newvar = core.gensym()
  intensive_res = _map(newvar, intensive_avals)
  extensive_res = _map(newvar, ext_avals)

  # Create known eqn, which is a call_p combining evaluation of
  # jaxpr_known_hoist and a scan of jaxpr_known_loop.
  ins_known, _ = partition_list(unks_in, eqn.invars)
  out_binders_known, _ = partition_list(unks_out, eqn.outvars)
  # jaxpr_known_loop takes as input constants output as res by jaxpr_known_hoist
  # (corresponding to consts_known_lp_avals) followed by known carry and xs.
  params_known = dict(eqn.params, jaxpr=jaxpr_known_loop)

  def known(*ins_known):
    consts_known_maybehoist, ins_known_lp = split_list(ins_known, [num_const_known])
    consts_known_hoist, consts_known_donthoist = \
        partition_list(const_donthoist, consts_known_maybehoist)
    out_hoist = core.jaxpr_as_fun(jaxpr_known_hoist)(*consts_known_hoist)
    intensive_res, consts_known_lp = split_list(out_hoist, [num_intensive_res])
    _, known_carry_g, known_xs_g = \
        ft_in.filter_with_mask(_map(operator.not_, unks_in)).unpack()
    _, known_ys_g = ft_out.filter_with_mask(_map(operator.not_, unks_out)).unpack()
    nconsts = len(consts_known_lp) + len(consts_known_donthoist)
    out_loop = scan_p.bind(
        *consts_known_lp, *consts_known_donthoist, *ins_known_lp,
        **dict(params_known,
               ft_in=ft.pack((ft.nones(nconsts), known_carry_g, known_xs_g)),
               ft_out=ft.pack((known_carry_g,
                               (known_ys_g, ft.nones(sum(loop_dep_res)))))))
    return [*intensive_res, *out_loop]

  call_jaxpr, _ = pe.trace_to_jaxpr(
      known,
      ft.flatten_args(*(v.aval for v in ins_known)),
      debug_info=jaxpr_known_hoist.debug_info)

  eqn_known = pe.new_jaxpr_eqn(
      ins_known, [*intensive_res, *out_binders_known, *extensive_res],
      core.eval_jaxpr_p, dict(call_jaxpr=call_jaxpr),
      core.eqn_effects(call_jaxpr, ins_known), eqn.source_info, eqn.ctx)

  # Create the staged eqn.
  _, out_binders_staged = partition_list(inst_out, eqn.outvars)
  staged_invars = [*intensive_res, *eqn.invars, *extensive_res]
  consts_g, carry_g, xs_g = ft_in.unpack()
  ft_in_s = ft.pack(((ft.nones(len(intensive_res)), consts_g), carry_g,
                     (xs_g, ft.nones(len(extensive_res)))))
  params_staged = dict(eqn.params, jaxpr=jaxpr_staged, ft_in=ft_in_s)
  eqn_staged = pe.new_jaxpr_eqn(
      staged_invars, out_binders_staged,
      eqn.primitive, params_staged,
      core.eqn_effects(jaxpr_staged, staged_invars),
      eqn.source_info, eqn.ctx)

  new_vars = [*new_inst, *intensive_res, *extensive_res]
  for e in [eqn_known, eqn_staged]:
    for eff in e.effects:
      if isinstance(eff, effects.JaxprInputEffect):
        assert isinstance(eff.input.aval, AbstractRef)
  return eqn_known, eqn_staged, unks_out, inst_out, new_vars

def _scan_typecheck(bind_time, *in_atoms, reverse, length, ft_in, ft_out,
                    jaxpr, unroll):
  if not bind_time:
    _, *in_atoms = in_atoms
  core.check_distinct_refs(scan_p, in_atoms)
  avals = [x.aval for x in in_atoms]
  tc = partial(_typecheck_param, 'scan')
  tc(reverse, 'reverse', 'bool', type(reverse) is bool)
  tc(ft_in, 'ft_in', 'FlatTree', isinstance(ft_in, ft.FlatTree))
  tc(ft_out, 'ft_out', 'FlatTree', isinstance(ft_out, ft.FlatTree))
  tc(jaxpr, 'jaxpr', 'closed Jaxpr', type(jaxpr) is Jaxpr)
  tc(unroll, 'unroll', 'non-negative int', type(unroll) is int and unroll >= 0)

  tc(length, 'length', 'non-negative int', length >= 0)

  const_avals, init_avals, x_avals = ft_in.update(avals).unpack()
  const_avals_jaxpr, init_avals_jaxpr, x_avals_jaxpr = ft_in.update(jaxpr.in_avals).unpack()
  carry_avals_jaxpr, y_avals_mapped = ft_out.update(jaxpr.out_avals).unpack()
  x_avals_mapped = _map(partial(core.mapped_leading_aval, length), x_avals)
  y_avals = [core.unmapped_leading_aval(length, a) for a in y_avals_mapped]

  if not all(_map(core.typematch, init_avals_jaxpr, carry_avals_jaxpr)):
    raise core.JaxprTypeError(
      f'scan input carry input and output types mismatch: '
      f'\n{_avals_short(init_avals_jaxpr)}\nvs\n{_avals_short(carry_avals_jaxpr)}')
  if not all(_map(core.typecompat, const_avals_jaxpr, const_avals)):
    raise core.JaxprTypeError(
      f'scan jaxpr takes input const types\n{_avals_short(const_avals_jaxpr)},\n'
      f'called with consts of type\n{_avals_short(const_avals)}')
  if not all(_map(core.typecompat, init_avals_jaxpr, init_avals)):
    raise core.JaxprTypeError(
      f'scan jaxpr takes input carry types\n{_avals_short(init_avals_jaxpr)},\n'
      f'called with initial carry of type\n{_avals_short(init_avals)}')
  if not all(_map(core.typecompat, x_avals_jaxpr, x_avals_mapped)):
    raise core.JaxprTypeError(
      f'scan jaxpr takes input sequence types\n{_avals_short(x_avals_jaxpr)},\n'
      f'called with sequence whose items have type\n{_avals_short(x_avals_mapped)}')
  return [*init_avals, *y_avals], core.positional_effects(jaxpr)

def _scan_state_discharge_rule(
    ctx, *args, jaxpr, ft_in, ft_out,
    unroll, reverse, length):
  # jaxpr: [*consts, *pure_carry, *xs] -> [*pure_carry, *pure_ys]
  # jaxpr_: [*consts, *pure_carry, *xs] -> [*pure_carry, *pure_ys, *ref_outs]
  discharged_jaxpr = state_discharge.discharge_state(
      jaxpr, should_discharge=ctx.should_discharge,
      strip_memory_space=ctx.strip_memory_space)

  num_consts, num_carry, num_xs = _map(len, ft_in.unpack())
  is_ref = [isinstance(a, AbstractRef) and s for a, s in zip(jaxpr.in_avals, ctx.should_discharge)]
  is_ref_const, _, is_ref_xs = split_list_checked(is_ref, [num_consts, num_carry, num_xs])
  num_const_refs = sum(is_ref_const)
  num_xs_refs = sum(is_ref_xs)
  num_pure_consts = num_consts - num_const_refs
  num_ys = len(jaxpr.out_avals) - num_carry

  ds = partial(slicing.dynamic_index_in_dim, keepdims=False, allow_negative_indices=False)
  dus = partial(slicing.dynamic_update_index_in_dim, axis=0, allow_negative_indices=False)

  def body(*consts_carry_xs):
    pure_consts, [i_], const_refvals, carry, xs_refvals_, pure_xs = split_list(
        consts_carry_xs, [num_pure_consts, 1, num_const_refs, num_carry, num_xs_refs])
    i = length - i_ - 1 if reverse else i_
    xs_refvals = [ds(x, i) for x in xs_refvals_]
    consts = merge_lists(is_ref_const, pure_consts, const_refvals)
    xs = merge_lists(is_ref_xs, pure_xs, xs_refvals)
    outs = eval_jaxpr_p.bind(*consts, *carry, *xs, call_jaxpr=discharged_jaxpr)
    carry, ys, const_refvals, xs_updates = split_list_checked(
        outs, [num_carry, num_ys, num_const_refs, num_xs_refs])
    xs_refvals = [dus(x, u, i) for x, u in zip(xs_refvals_, xs_updates)]
    return [i_ + 1, *const_refvals, *carry, *xs_refvals, *ys]

  def rearrange(lst):
    consts, carry, xs = split_list_checked(lst, [num_consts, num_carry, num_xs])
    pure_consts, ref_consts = partition_list(is_ref_const, consts)
    pure_xs, ref_xs = partition_list(is_ref_xs, xs)
    return *pure_consts, *ref_consts, *carry, *ref_xs, *pure_xs

  in_avals = rearrange([core.typeof(a) for a in args])
  pure_const_avals, carry_avals, pure_xs_avals = split_list(
      in_avals, [num_pure_consts, num_const_refs + num_carry + num_xs_refs])
  pure_x_avals = [core.mapped_leading_aval(length, a) for a in pure_xs_avals]
  in_avals = [*pure_const_avals, core.typeof(0), *carry_avals, *pure_x_avals]

  if jaxpr.debug_info.arg_names is None:
    arg_names = None
  else:
    arg_names = rearrange(jaxpr.debug_info.arg_names)
    pure_const_names, carry_names, pure_xs_names = split_list(
        arg_names, [num_pure_consts, num_const_refs + num_carry + num_xs_refs])
    arg_names = (*pure_const_names, 'iter', *carry_names, *pure_xs_names)

  dbg = jaxpr.debug_info._replace(arg_names=arg_names, result_paths=None)

  new_jaxpr, _ = pe.trace_to_jaxpr(body,
      ft.flatten_args(*in_avals),
      debug_info=dbg)

  pure_consts, carry, pure_xs = split_list(
      rearrange(args), [num_pure_consts, num_const_refs + num_carry + num_xs_refs])
  cg = (ft.nones(1 + num_const_refs), ft_in.unpack()[1], ft.nones(num_xs_refs))
  _, *outs = scan_p.bind(
      *pure_consts, 0, *carry, *pure_xs, jaxpr=new_jaxpr, length=length,
      unroll=unroll, reverse=reverse,
      ft_in=ft.pack((ft.nones(num_pure_consts), cg, ft.nones(len(pure_xs)))),
      ft_out=ft.pack((cg, ft_out.unpack()[1])))

  const_refvals, carry, xs_refvals, ys = split_list(
      outs, [num_const_refs, num_carry, num_xs_refs])
  refvals_iter = it.chain(const_refvals, xs_refvals)
  refvals_out = [next(refvals_iter) if r else None for r in is_ref]
  assert next(refvals_iter, None) is None
  return refvals_out, [*carry, *ys]

def _scan_remat(trace, *args, jaxpr, ft_in, ft_out, **params):
  # TODO(mattjj): allow forwarding for ys outputs; carry outputs can't be
  # forwarded since residuals ride in the stacked ys position.
  jaxpr_fwd, jaxpr_rem_, fwds = remat.remat_jaxpr(
      jaxpr, trace.policy, trace.custom_vjp_rules, allow_fwds=False)
  # Residuals ride along as extra ys (fwd scan) / extra xs (remnant scan).
  res_g = ft.nones(len(fwds))
  carry_out_g, ys_g = ft_out.unpack()
  all_out = scan_p.bind(*args, jaxpr=jaxpr_fwd, ft_in=ft_in,
                        ft_out=ft.pack((carry_out_g, (ys_g, res_g))), **params)
  primals_out, res = split_list(all_out, [len(jaxpr.outvars)])
  jaxpr_rem = pe.move_binders_to_back(jaxpr_rem_, [True] * len(fwds))
  consts_g, carry_g, xs_g = ft_in.unpack()
  ft_in_rem = ft.pack((consts_g, carry_g, (xs_g, res_g)))
  def rem(res, *args):
    return scan_p.bind(*args, *res, jaxpr=jaxpr_rem, ft_in=ft_in_rem,
                       ft_out=ft_out, **params)
  return primals_out, res, rem

scan_p = core.Primitive("scan")
scan_p.is_effectful = lambda params: bool(params['jaxpr'].effects)
scan_p.multiple_results = True
scan_p.skip_canonicalization = True
scan_p.def_impl(partial(dispatch.apply_primitive, scan_p))
scan_p.def_effectful_abstract_eval(_scan_abstract_eval)
ad.primitive_jvps[scan_p] = _scan_jvp
ad.fancy_transposes[scan_p] = _scan_transpose_fancy
ad.primitive_linearizations[scan_p] = _scan_linearize
pe.custom_partial_eval_rules[scan_p] = _scan_partial_eval
def _scan_partition_rule(in_avals, out_avals, *, jaxpr, **params):
  return pxla.partition_fun(_scan_impl, multiple_results=True)(
      in_avals, out_avals, jaxpr=pxla.partition_jaxpr(jaxpr), **params)

mlir.register_lowering(
    scan_p, mlir.lower_fun(_scan_impl, multiple_results=True))
core.collective_rules[scan_p] = _scan_partition_rule
batching.fancy_primitive_batchers[scan_p] = _scan_batching_rule
core.custom_typechecks[scan_p] = partial(_scan_typecheck, False)
pe.partial_eval_jaxpr_custom_rules[scan_p] = _scan_partial_eval_custom
pe.dce_rules[scan_p] = _scan_dce_rule
state_discharge.register_discharge_rule(scan_p)(_scan_state_discharge_rule)
remat.rules[scan_p] = _scan_remat

def _scan_is_high(*_, jaxpr, **__) -> bool:
  return jaxpr.is_high
scan_p.is_high = _scan_is_high

def _lower_scan_ext(x):
  # f32[L, 8]{U:x} --lojax--> f32[2@x, L, 8] -> f32[L, 2@x, 8]
  a = typeof(x)
  lo_xs = a.lower_val(x)
  if isinstance(a, core.ShapedArray) and a.is_high:
    k = len(a.sharding.spec.unreduced)
    lo_x, = lo_xs
    return [lax.transpose(lo_x, (k, *range(k), *range(k + 1, lo_x.ndim)))]
  return lo_xs

def _raise_scan_ext(length, body_a, y):
  # f32[L, 2@x, 8] -> f32[2@x, L, 8] --raise--> f32[L, 8]{U:x}
  if isinstance(body_a, core.ShapedArray) and body_a.is_high:
    a = core.unmapped_leading_aval(length, body_a)
    k = len(a.sharding.spec.unreduced)  # type: ignore
    lo_y, = y
    lo_y = lax.transpose(lo_y, (*range(1, k + 1), 0, *range(k + 1, lo_y.ndim)))
    return a.raise_val(lo_y)
  return body_a.raise_val2(y)

def _scan_to_lojax(*hi_args, jaxpr, ft_in, ft_out, **params):
  num_consts, num_carry, _ = _map(len, ft_in.unpack())

  const, carry, ext = split_list(hi_args, [num_consts, num_carry])
  const_avals, carry_avals, _ = split_list(jaxpr.in_avals, [num_consts, num_carry])
  const_lol = [a.lower_val(x) for a, x in zip(const_avals, const)]
  carry_lol = [a.lower_val(x) for a, x in zip(carry_avals, carry)]
  ext_lol = [_lower_scan_ext(x) for x in ext]
  num_lo_carry = sum(len(xs) for xs in carry_lol)
  lo_args_lol = [*const_lol, *carry_lol, *ext_lol]
  rrtype = lambda x: core.mapped_leading_aval(params['length'], typeof(x))
  in_avals_lol = [*[[typeof(x) for x in xs] for xs in const_lol],
                  *[[typeof(x) for x in xs] for xs in carry_lol],
                  *[[rrtype(x) for x in xs] for xs in ext_lol]]
  in_avals = ft.flatten((in_avals_lol, {}))

  lo_jaxpr, out_avals = pe.lower_jaxpr(jaxpr, in_avals)

  lo_args = [x for xs in lo_args_lol for x in xs]
  all_outs = scan_p.bind(
      *lo_args, jaxpr=lo_jaxpr,
      ft_in=ft.flatten((const_lol, carry_lol, ext_lol)).void(),
      ft_out=ft.pack((ft.flatten(carry_lol).void(),
                      ft.nones(len(lo_jaxpr.out_avals) - num_lo_carry))),
      **params)

  lo_outs = out_avals.update(all_outs)
  carry_out_avals, ext_out_avals = split_list(jaxpr.out_avals, [num_carry])
  carry_lo_outs, ext_lo_outs = split_list(lo_outs.unpack(), [num_carry])
  carry_hi_outs = [a.raise_val2(y) for a, y in zip(carry_out_avals, carry_lo_outs)]
  ext_hi_outs = [_raise_scan_ext(params['length'], a, y)
                 for a, y in zip(ext_out_avals, ext_lo_outs)]
  return carry_hi_outs + ext_hi_outs
scan_p.to_lojax = _scan_to_lojax

### while_loop

@partial(api_boundary, repro_api_name="jax.lax.while_loop")
def while_loop[T](cond_fun: Callable[[T], BooleanNumeric],
                  body_fun: Callable[[T], T],
                  init_val: T) -> T:
  """Call ``body_fun`` repeatedly in a loop while ``cond_fun`` is True.

  The `Haskell-like type signature`_ in brief is

  .. code-block:: haskell

    while_loop :: (a -> Bool) -> (a -> a) -> a -> a

  The semantics of ``while_loop`` are given by this Python implementation::

    def while_loop(cond_fun, body_fun, init_val):
      val = init_val
      while cond_fun(val):
        val = body_fun(val)
      return val

  Unlike that Python version, ``while_loop`` is a JAX primitive and is lowered
  to a single WhileOp. That makes it useful for reducing compilation times
  for jit-compiled functions, since native Python loop constructs in an ``@jit``
  function are unrolled, leading to large XLA computations.

  Also unlike the Python analogue, the loop-carried value ``val`` must hold a
  fixed shape and dtype across all iterations (and not just be consistent up to
  NumPy rank/shape broadcasting and dtype promotion rules, for example). In
  other words, the type ``a`` in the type signature above represents an array
  with a fixed shape and dtype (or a nested tuple/list/dict container data
  structure with a fixed structure and arrays with fixed shape and dtype at the
  leaves).

  Another difference from using Python-native loop constructs is that
  ``while_loop`` is not reverse-mode differentiable because XLA computations
  require static bounds on memory requirements.

  .. note::
    :py:func:`while_loop` compiles ``cond_fun`` and ``body_fun``, so while it
    can be combined with :py:func:`jit`, it's usually unnecessary.

  Args:
    cond_fun: function of type ``a -> Bool``.
    body_fun: function of type ``a -> a``.
    init_val: value of type ``a``, a type that can be a scalar, array, or any
      pytree (nested Python tuple/list/dict) thereof, representing the initial
      loop carry value.

  Returns:
    The output from the final iteration of body_fun, of type ``a``.

  .. _Haskell-like type signature: https://wiki.haskell.org/Type_signature
  """
  if not (callable(body_fun) and callable(cond_fun)):
    raise TypeError("lax.while_loop: body_fun and cond_fun arguments should be callable.")
  body_ran = False
  if config.disable_jit.value:
    try:
      val = tree_map(lax.asarray, init_val)
      while cond_fun(val):
        body_ran = True
        val = tree_map(lax.asarray, body_fun(val))
      return val
    except core.ConcretizationTypeError:
      # Can't run this while_loop in Python (e.g. because there's a vmap
      # transformation on it), so we fall back to the primitive version.
      pass

  def _create_jaxpr(init_avals):
    args_avals = ft.pack(((init_avals,), {}))
    cond_jaxpr, cond_out_avals = pe.trace_to_jaxpr(cond_fun, args_avals, cond_dbg)
    body_jaxpr, body_out_avals = pe.trace_to_jaxpr(body_fun, args_avals, body_dbg)
    if not treedef_is_leaf(cond_out_avals.tree) or len(cond_jaxpr.out_avals) != 1:
      msg = "cond_fun must return a boolean scalar, but got pytree {}."
      raise TypeError(msg.format(cond_out_avals.tree))

    pred_aval = cond_jaxpr.out_avals[0]
    if (not isinstance(pred_aval, ShapedArray)
        or ShapedArray(pred_aval.shape, pred_aval.dtype) != ShapedArray((), np.bool_)):
      msg = "cond_fun must return a boolean scalar, but got output type(s) {}."
      raise TypeError(msg.format(cond_jaxpr.out_avals))

    return cond_jaxpr, body_jaxpr, body_out_avals

  cond_dbg = api_util.debug_info("while_cond", cond_fun, (init_val,), {})
  body_dbg = api_util.debug_info("while_body", body_fun, (init_val,), {})
  init_val_flat = ft.flatten(init_val)
  check_no_transformed_refs_args(lambda: body_dbg, init_val_flat.vals)
  del init_val
  init_aval = init_val_flat.map(core.typeof)

  # The body input and output avals must match exactly. However, we want to account for
  # the case when init contains weakly-typed values (e.g. Python scalars), with avals that
  # may not match the output despite being compatible by virtue of their weak type.
  # To do this, we compute the jaxpr in two passes: first with the raw inputs, and if
  # necessary, a second time with modified init values.
  cond_jaxpr, body_jaxpr, body_out_avals = _create_jaxpr(init_aval)
  if len(body_out_avals) != len(init_aval):
    _check_carry_type('while_loop body', body_fun, init_aval, body_out_avals)
    assert False, "shouldn't get here"

  init_val_flat, changed = init_val_flat.map3(
      list(init_aval), body_out_avals,
      _promote_weak_typed_input).unzip2()
  if any(changed):
    init_aval = init_val_flat.map(core.typeof)
    cond_jaxpr, body_jaxpr, body_out_avals = _create_jaxpr(init_aval)
  if config.disable_jit.value and (
      _writes_refs(cond_jaxpr) or body_ran and _writes_refs(body_jaxpr)):
    raise NotImplementedError(
        "lax.while_loop under jax.disable_jit() couldn't run as a Python loop "
        "because its predicate isn't concrete, and falling back to the "
        "while_loop primitive would repeat the Ref writes already made by the "
        "Python attempt.")

  cond_jaxpr, cond_consts = pe.separate_consts(cond_jaxpr)
  body_jaxpr, body_consts = pe.separate_consts(body_jaxpr)
  _check_carry_type('while_loop body', body_fun, init_aval, body_out_avals)

  joined_effects = core.join_effects(cond_jaxpr.effects, body_jaxpr.effects)
  disallowed_effects = effects.control_flow_allowed_effects.filter_not_in(joined_effects)
  if disallowed_effects:
    raise NotImplementedError(
        f'Effects not supported in `while`: {disallowed_effects}')

  init_vals = list(init_val_flat)
  carry_pred = _cond_needs_carried_pred(cond_jaxpr, cond_consts, body_consts)
  if carry_pred:
    cond_jaxpr, body_jaxpr, body_consts, init_vals = _carry_pred(
        cond_jaxpr, cond_consts, body_jaxpr, body_consts, init_vals)
    cond_consts = []

  # If the body forwards an input carry to an output carry, *and* it's not used
  # by the cond fun, it can be moved to be a body const. Doing so can lead to
  # efficiency wins: if e.g. we vmap the loop with a batched predicate, we batch
  # the carry too, but not the body consts.
  body_fwd = pe._jaxpr_forwarding(body_jaxpr)
  carry_nofwd = [len(body_consts) + i != f for i, f in enumerate(body_fwd)]
  cond_jaxpr_, keep_cond = pe.dce_jaxpr(
      cond_jaxpr, [True], [True] * len(cond_consts) + carry_nofwd)
  _, keep_cond_carry = split_list(keep_cond, [len(cond_consts)])
  move_to_const = _map(operator.not_, keep_cond_carry)

  new_body_consts: list[Any] = []
  if any(move_to_const):
    cond_jaxpr = cond_jaxpr_
    body_jaxpr = pe.prune_closed_jaxpr_outputs(
        body_jaxpr, [not m for m in move_to_const])
    body_jaxpr = pe.move_binders_to_front(
        body_jaxpr, [False] * len(body_consts) + move_to_const)
    init_vals, new_body_consts = partition_list(move_to_const, init_vals)
    body_consts = [*new_body_consts, *body_consts]

  outs = while_p.bind(*cond_consts, *body_consts, *init_vals,
                      cond_nconsts=len(cond_consts), cond_jaxpr=cond_jaxpr,
                      body_nconsts=len(body_consts), body_jaxpr=body_jaxpr)

  if any(move_to_const):
    outs = pe.merge_lists(move_to_const, outs, new_body_consts)
  if carry_pred:
    _, *outs = outs

  return body_out_avals.update(outs).unflatten()

def _writes_refs(jaxpr) -> bool:
  return any(isinstance(e, (state.WriteEffect, state.AccumEffect))
             for e in jaxpr.effects)

def _cond_needs_carried_pred(cond_jaxpr, cond_consts, body_consts) -> bool:
  if _writes_refs(cond_jaxpr):
    return True
  ref_ids = lambda xs: {id(core.get_referent(x)) for x in xs
                        if isinstance(core.typeof(x), AbstractRef)}
  return bool(ref_ids(cond_consts) & ref_ids(body_consts))

def _carry_pred(cond_jaxpr, cond_consts, body_jaxpr, body_consts, init_vals):
  carry_avals = body_jaxpr.in_avals[len(body_consts):]
  pred_aval, = cond_jaxpr.out_avals

  def new_body(pred, *carry):
    carry = core.eval_jaxpr(body_jaxpr, (), *body_consts, *carry)
    pred, = core.eval_jaxpr(cond_jaxpr, (), *cond_consts, *carry)
    return [pred, *carry]

  new_cond_jaxpr, _ = pe.trace_to_jaxpr(
      lambda pred, *_: pred, ft.flatten_args(pred_aval, *carry_avals),
      debug_info=cond_jaxpr.debug_info.with_unknown_names())
  new_body_jaxpr, _ = pe.trace_to_jaxpr(
      new_body, ft.flatten_args(pred_aval, *carry_avals),
      debug_info=body_jaxpr.debug_info.with_unknown_names())
  new_body_jaxpr, new_consts = pe.separate_consts(new_body_jaxpr)
  pred, = core.eval_jaxpr(cond_jaxpr, (), *cond_consts, *init_vals)
  return new_cond_jaxpr, new_body_jaxpr, new_consts, [pred, *init_vals]


def _join_while_effects(body_jaxpr, cond_jaxpr, body_nconsts, cond_nconsts
                       ) -> effects.Effects:
  joined_effects = set()
  for eff in core.positional_effects(cond_jaxpr):
    if isinstance(eff, effects.JaxprInputEffect):
      index = eff.input
      if index >= cond_nconsts:
        index += body_nconsts
      eff = eff.replace(index)
    joined_effects.add(eff)
  for eff in core.positional_effects(body_jaxpr):
    if isinstance(eff, effects.JaxprInputEffect):
      eff = eff.replace(eff.input + cond_nconsts)
    joined_effects.add(eff)
  return joined_effects

def _while_loop_abstract_eval(*avals, cond_jaxpr, body_jaxpr, body_nconsts,
                              cond_nconsts):
  cond_consts_avals, body_consts_avals, in_avals = \
      util.split_list(avals, [cond_nconsts, body_nconsts])

  if len(cond_jaxpr.in_avals) != len(cond_consts_avals) + len(in_avals):
    raise core.JaxprTypeError(
        f"while_loop {len(cond_jaxpr.in_avals)=} but {len(cond_consts_avals) + len(in_avals)=}")
  if len(body_jaxpr.in_avals) != len(body_consts_avals) + len(in_avals):
    raise core.JaxprTypeError(
        f"while_loop {len(body_jaxpr.in_avals)=} but {len(body_consts_avals) + len(in_avals)=}")
  # TODO(mattjj): check body carry type
  # TODO(mattjj): make these typecompat checks work with bints
  # if not all(_map(core.typecompat, [*cond_consts_avals, *in_avals], cond_jaxpr.in_avals)):
  #   cond_avals = [*cond_consts_avals, *in_avals]
  #   a1, a2 = next((a1, a2) for a1, a2 in zip(cond_avals, cond_jaxpr.in_avals)
  #                 if not core.typecompat(a1, a2))
  #   raise core.JaxprTypeError(f"while_loop cond function input type error: {a1} != {a2}")
  # if not all(_map(core.typecompat, [*body_consts_avals, *in_avals], body_jaxpr.in_avals)):
  #   body_avals = [*body_consts_avals, *in_avals]
  #   a1, a2 = next((a1, a2) for a1, a2 in zip(body_avals, body_jaxpr.in_avals)
  #                 if not core.typecompat(a1, a2))
  #   raise core.JaxprTypeError(f"while_loop body function input type error: {a1} != {a2}")


  joined_effects = _join_while_effects(body_jaxpr, cond_jaxpr, body_nconsts,
                                       cond_nconsts)
  disallowed_effects = effects.control_flow_allowed_effects.filter_not_in(joined_effects)
  if disallowed_effects:
    raise NotImplementedError(
        f'Effects not supported in `while`: {disallowed_effects}')
  return body_jaxpr.out_avals, joined_effects


def _while_loop_batching_rule(axis_data, args, dims, cond_nconsts, cond_jaxpr,
                              body_nconsts, body_jaxpr):
  from jax._src.callback import _IOEffect, _OrderedIOEffect
  if any(_OrderedIOEffect in fn.effects for fn in [body_jaxpr, cond_jaxpr]):
    raise Exception("Ordered IO effects not supported in vmap.")

  orig_batched = [d is not None for d in dims]
  cconst_bat, bconst_bat, init_bat = split_list(orig_batched, [cond_nconsts, body_nconsts])
  cconsts, bconsts, init = split_list(args, [cond_nconsts, body_nconsts])
  cconst_dims, bconst_dims, init_dims = split_list(dims, [cond_nconsts, body_nconsts])

  carry_bat = init_bat
  # Fixpoint computation of which carry are batched: either
  # batched from init, or the carry out is batched. Each iteration promotes
  # at least one carry to batched. We need at most len(carry) iterations to
  # reach a fixpoint.
  for _ in range(1 + len(carry_bat)):
    _, carry_bat_out = batching.batch_jaxpr(
        body_jaxpr, axis_data, bconst_bat + carry_bat, instantiate=carry_bat)
    if carry_bat == carry_bat_out:
      break
    carry_bat = safe_map(operator.or_, carry_bat, carry_bat_out)
  else:
    assert False, "Fixpoint not reached"

  # Knowing how the carry is batched now, we can determine if the predicate is
  # batched.
  _, (pred_bat,) = batching.batch_jaxpr(
      cond_jaxpr, axis_data, cconst_bat + carry_bat, instantiate=False)

  if pred_bat:
    # If the predicate is batched, we have to batch *all* of the carry
    # regardless of if the body needs it.
    if any(_IOEffect in fn.effects for fn in [body_jaxpr, cond_jaxpr]):
      raise Exception("Unordered IO effects not supported in while_loop "
                      "with batched predicate")
    carry_bat = [True] * len(carry_bat)
    carry_dims = [0] * len(carry_bat)
    body_jaxpr_batched, _ = batching.batch_jaxpr_axes(
        body_jaxpr, axis_data, bconst_dims + carry_dims, carry_dims)
    cond_jaxpr_batched, _ = batching.batch_jaxpr_axes(
        cond_jaxpr, axis_data, cconst_dims + carry_dims, [0])
  else:
    # If the predicate is not batched, we can look at the `cond_jaxpr`'s out
    # shape to determine the rank of the predicate. From this rank we pick the
    # dims of the carry to be batched to ensure that the predicate shape is a
    # prefix of the carry in and out shapes. We can then batch the `body_jaxpr`
    # according to these new batch dims.
    cond_rank = len(cond_jaxpr.out_avals[0].shape)
    carry_dims = [cond_rank if b else None for b in carry_bat]
    body_jaxpr_batched, _ = batching.batch_jaxpr_axes(
        body_jaxpr, axis_data, bconst_dims + carry_dims, carry_dims)
    # Now we need to rebatch the `cond_jaxpr` according to the new dims of the
    # carry.
    cond_jaxpr_batched, _ = batching.batch_jaxpr_axes(
        cond_jaxpr, axis_data, cconst_dims + carry_dims, (None,))

  # To prepare the `init` to the `while_p`, we broadcast values if they are
  # unbatched and need to have an out axis. If their current batch axis does not
  # match the one it needs to be for the translation rule to work, we move it
  # into place.
  new_init = []
  for x, old_axis, new_axis in zip(init, init_dims, carry_dims):
    if old_axis is None and new_axis is not None:
      new_init.append(batching.broadcast(x, axis_data.size, new_axis,
                                         axis_data.explicit_mesh_axis))
    elif old_axis is None and new_axis is None:
      new_init.append(x)
    else:
      assert new_axis is not None
      new_init.append(batching.moveaxis(x, old_axis, new_axis))

  outs = while_p.bind(*(cconsts + bconsts + new_init),
                      cond_nconsts=cond_nconsts, cond_jaxpr=cond_jaxpr_batched,
                      body_nconsts=body_nconsts, body_jaxpr=body_jaxpr_batched)
  return outs, carry_dims

def _while_loop_jvp(primals, tangents, cond_nconsts, cond_jaxpr, body_nconsts,
                    body_jaxpr):
  nonzeros = [type(t) is not ad_util.Zero for t in tangents]
  cconst_nz, bconst_nz, init_nz = split_list(nonzeros, [cond_nconsts, body_nconsts])

  carry_nz = init_nz
  for _ in range(1 + len(carry_nz)):
    body_nonzeros = bconst_nz + carry_nz
    body_jvp, nonzeros_out = ad.jvp_jaxpr(
        body_jaxpr, body_nonzeros, instantiate=carry_nz)
    if nonzeros_out == carry_nz:
      break
    carry_nz = _map(operator.or_, carry_nz, nonzeros_out)
  else:
    assert False, "Fixpoint not reached"

  nonzeros = cconst_nz + body_nonzeros
  tangents = [ad.instantiate_zeros(t) if nz else t
              for t, nz in zip(tangents, nonzeros)]

  cconst, bconst, init = split_list(primals, [cond_nconsts, body_nconsts])
  _, bconst_dot, init_dot = split_list(tangents, [cond_nconsts, body_nconsts])
  bconst_dot = _prune_zeros(bconst_dot)
  init_dot = _prune_zeros(init_dot)

  num_carry = len(primals) - cond_nconsts - body_nconsts

  body_jvp_rearranged = ad.rearrange_binders(
      body_jvp,
      [body_nconsts, num_carry], [len(bconst_dot), len(init_dot)],
      [num_carry], [len(init_dot)])

  newvar = core.gensym()
  invars_aug = cond_jaxpr.invars + [newvar(core.typeof(x)) for x in init_dot]
  cond_debug = cond_jaxpr.debug_info
  augmented_debug = cond_debug
  if cond_debug is not None and cond_debug.arg_names is not None:
    augmented_debug = cond_debug._replace(
        arg_names=cond_debug.arg_names + ('',) * len(init_dot))
  cond_jaxpr_augmented = cond_jaxpr.replace(
      invars=invars_aug, debug_info=augmented_debug)

  out = while_p.bind(
      *(cconst + bconst + bconst_dot + init + init_dot),
      cond_nconsts=cond_nconsts,
      cond_jaxpr=cond_jaxpr_augmented,
      body_nconsts=len(bconst) + len(bconst_dot),
      body_jaxpr=body_jvp_rearranged)

  out_carry, out_carry_dot = split_list(out, [num_carry])
  out_tangents_iter = iter(out_carry_dot)
  out_tangents = [next(out_tangents_iter) if nz else ad_util.p2tz(p)
                  for p, nz in zip(out_carry, nonzeros_out)]
  return out_carry, out_tangents

def _while_partial_eval(trace: pe.JaxprTrace, *tracers: pe.Tracer, cond_nconsts: int,
                        cond_jaxpr: pe.Jaxpr, body_nconsts: int,
                        body_jaxpr: pe.Jaxpr) -> Sequence[pe.Tracer]:
  # As long as some carry (and hence output) are known and the output of
  # `cond_jaxpr` is known, we use a portion of the loop body to compute the
  # known outputs of the `while_loop`. For the unknown outputs we generate a
  # jaxpr to run the whole while, including recomputing the known parts,
  # basically like building in checkpointing/rematieralization. This means that
  # we don't actually save any computation by partial evaluation if there are
  # unknown outputs.
  #
  # What this achieves is twofold: jax.linearize works, and we can give a proper
  # error for reverse differentiation of `while`.

  unknowns = [not t.pval.is_known() for t in tracers]
  params = dict(cond_nconsts=cond_nconsts, cond_jaxpr=cond_jaxpr,
                body_nconsts=body_nconsts, body_jaxpr=body_jaxpr)

  cond_consts_uk, body_consts_uk, carry_init_uk = \
      split_list(unknowns, [cond_nconsts, body_nconsts])

  # Fixpoint computation of unknown carry. Each iteration promotes at least one
  # carry to unknown. We need one last iteration to prepare the jaxpr.
  carry_uk = carry_init_uk
  for _ in range(1 + len(carry_uk)):
    body_jaxpr_known, _, carry_out_uk, body_res_avals, _ = pe.partial_eval_jaxpr_nounits_fwd(
        body_jaxpr, body_consts_uk + carry_uk, instantiate=carry_uk)
    if carry_out_uk == carry_uk:
      break
    else:
      carry_uk = _map(operator.or_, carry_uk, carry_out_uk)
  else:
    assert False, "Fixpoint not reached"

  cond_jaxpr_known, _, cond_uk, _, _ = pe.partial_eval_jaxpr_nounits_fwd(
      cond_jaxpr, cond_consts_uk + carry_uk, instantiate=False)

  if cond_uk[0] or all(not uk for uk in unknowns) or all(unknowns):
    # If conditional is unknown, or all inputs are known, or all are unknown,
    # just do the default processing.
    return trace.default_process_primitive(while_p, tracers, params)

  # Run the known part of the while.
  in_consts = [t.pval.get_known() for uk, t in
               zip(cond_consts_uk + body_consts_uk + carry_uk, tracers)
               if not uk]
  cond_nconsts_known = len(cond_consts_uk) - sum(cond_consts_uk)
  body_nconsts_known = len(body_consts_uk) - sum(body_consts_uk)
  num_known_outs = len(carry_uk) - sum(carry_uk)
  # TODO(mattjj): use pe.dce_jaxpr to drop res computations and not just outputs
  body_jaxpr_known = body_jaxpr_known.replace(
    jaxpr=body_jaxpr_known.replace(
      outvars=body_jaxpr_known.outvars[:num_known_outs]))
  out_known = while_p.bind(
      *in_consts, cond_nconsts=cond_nconsts_known, cond_jaxpr=cond_jaxpr_known,
      body_nconsts=body_nconsts_known, body_jaxpr=body_jaxpr_known)
  del body_jaxpr_known

  # Run the whole while_loop to get all the outputs, then merge with known ones
  out_tracers_ = trace.default_process_primitive(while_p, tracers, params)
  out_tracers = [t for t, uk in zip(out_tracers_, carry_uk) if uk]
  return util.merge_lists(carry_uk, out_known, out_tracers)

# TODO(mattjj): de-duplicate code with _while_partial_eval
def _while_partial_eval_custom(saveable, unks_in, inst_in, eqn):
  del saveable  # We can't save any residuals anyway (w/o dynamic shapes)!
  cond_jaxpr = eqn.params['cond_jaxpr']
  cond_nconsts = eqn.params['cond_nconsts']
  body_jaxpr = eqn.params['body_jaxpr']
  body_nconsts = eqn.params['body_nconsts']

  cond_consts_uk, body_consts_uk, carry_init_uk = \
      split_list(unks_in, [cond_nconsts, body_nconsts])

  # Fixpoint to compute known part of the body (trivial on 'inst_in', since we
  # make all inputs available as DCE can subsequently prune any unused ones)
  carry_uk = carry_init_uk
  for _ in range(1 + len(carry_uk)):
    body_unks_in = body_consts_uk + carry_uk
    jaxpr_known_, _, carry_uk_out, _, num_res = \
        pe.partial_eval_jaxpr_custom(
            body_jaxpr, in_unknowns=body_unks_in, in_inst=True,
            ensure_out_unknowns=carry_uk, ensure_out_inst=True,
            saveable=ad_checkpoint.nothing_saveable)
    if carry_uk_out == carry_uk:
      break
    else:
      carry_uk = _map(operator.or_, carry_uk, carry_uk_out)
  else:
    assert False, "Fixpoint not reached"
  assert not num_res
  body_jaxpr_known = jaxpr_known_
  del jaxpr_known_, carry_uk_out, num_res, unks_in

  # Instantiate all inputs (b/c jaxpr_staged will take all inputs).
  new_inst = [x for x, inst in zip(eqn.invars, inst_in)
              if type(x) is core.Var and not inst]

  # Compute the known part of cond_fun (basically pruning inputs on known side).
  cond_unks_in = cond_consts_uk + carry_uk
  cond_jaxpr_known_, _, [cond_uk], _, _ = \
      pe.partial_eval_jaxpr_custom(
          cond_jaxpr, cond_unks_in, in_inst=True,
          ensure_out_unknowns=False, ensure_out_inst=True,
          saveable=ad_checkpoint.nothing_saveable)
  # NOTE(mattjj): I think it should be impossible for the condition to be
  # unknown, but asserting that caused a test failure in diffrax. So
  # we handle it: if it is unknown, stage out the whole cond function.
  if cond_uk:
    return None, eqn, [True] * len(carry_uk), [True] * len(carry_uk), new_inst
  cond_jaxpr_known = cond_jaxpr_known_
  del cond_uk

  # Build the known eqn.
  unks_in = [*cond_consts_uk, *body_consts_uk, *carry_uk]  # fixpoint carry_uk
  ins_known, _ = partition_list(unks_in, eqn.invars)
  out_binders_known, _ = partition_list(carry_uk, eqn.outvars)
  params_known = dict(cond_jaxpr=cond_jaxpr_known, body_jaxpr=body_jaxpr_known,
                      cond_nconsts=len(cond_consts_uk) - sum(cond_consts_uk),
                      body_nconsts=len(body_consts_uk) - sum(body_consts_uk))
  effects_known = _join_while_effects(body_jaxpr_known, cond_jaxpr_known,
                                      params_known['body_nconsts'],
                                      params_known['cond_nconsts'])
  eqn_known = pe.new_jaxpr_eqn(ins_known, out_binders_known, while_p,
                               params_known, effects_known, eqn.source_info,
                               eqn.ctx)
  # Typecheck known eqn.
  _while_loop_abstract_eval(
      *[v.aval for v in eqn_known.invars], cond_jaxpr=cond_jaxpr_known,
      body_jaxpr=body_jaxpr_known, body_nconsts=params_known['body_nconsts'],
      cond_nconsts=params_known['cond_nconsts'])

  # Staged eqn is same as input eqn.
  eqn_staged = eqn

  unks_out = carry_uk
  inst_out = [True] * len(unks_out)
  return eqn_known, eqn_staged, unks_out, inst_out, new_inst

def _while_transpose_error(*_, **kwargs):
  raise ValueError("Reverse-mode differentiation does not work for "
                   "lax.while_loop or lax.fori_loop with dynamic start/stop values. "
                   "Try using lax.scan, or using fori_loop with static start/stop.")

def _while_dce_rule(used_outputs: list[bool], live_ins: list[bool],
                    eqn: core.JaxprEqn
                    ) -> tuple[list[bool], core.JaxprEqn | None]:
  if not any(used_outputs) and not pe.has_effects(eqn, live_ins):
    return [False] * len(eqn.invars), None
  cond_jaxpr, body_jaxpr = eqn.params['cond_jaxpr'], eqn.params['body_jaxpr']
  cond_nconsts = eqn.params['cond_nconsts']
  body_nconsts = eqn.params['body_nconsts']
  cond_consts, body_consts, _ = split_list(
      eqn.invars, [cond_nconsts, body_nconsts])
  num_carry = len(eqn.outvars)

  # A carry element is live if it's used as an output, read by the cond, or
  # needed by the body to compute a live carry element. A Ref is live in the
  # loop if it's live after the loop or used anywhere in it, since the cond and
  # body run repeatedly. The same Ref can be both a cond const and a body const,
  # so we track liveness by Var. We compute both with a fixpoint.
  live_vars = {v for v, l in zip(eqn.invars, live_ins)
               if l and type(v) is core.Var}
  is_live = lambda v: type(v) is not core.Var or v in live_vars
  used_carry = list(used_outputs)
  for _ in range(1 + num_carry + live_ins.count(False)):
    _, cond_used_inputs = pe.dce_jaxpr(
        cond_jaxpr, [True],
        live_inputs=[*_map(is_live, cond_consts), *[True] * num_carry])
    used_cond_consts, cond_used_carry = split_list(
        cond_used_inputs, [cond_nconsts])
    used_carry = _map(operator.or_, used_carry, cond_used_carry)
    body_jaxpr_dce, body_used_inputs = pe.dce_jaxpr(
        body_jaxpr, used_carry, instantiate=[False] * body_nconsts + used_carry,
        live_inputs=[*_map(is_live, body_consts), *[True] * num_carry])
    used_body_consts, used_carry_in = split_list(
        body_used_inputs, [body_nconsts])
    new_live_vars = live_vars | {
        v for v, used in zip([*cond_consts, *body_consts],
                             [*used_cond_consts, *used_body_consts])
        if used and type(v) is core.Var}
    if used_carry_in == used_carry and new_live_vars == live_vars:
      break
    used_carry = _map(operator.or_, used_carry, used_carry_in)
    live_vars = new_live_vars
  else:
    assert False, "Fixpoint not reached"
  cond_jaxpr_dce, cond_used_inputs = pe.dce_jaxpr(
      cond_jaxpr, [True], instantiate=[False] * cond_nconsts + used_carry,
      live_inputs=[*_map(is_live, cond_consts), *[True] * num_carry])
  used_cond_consts, _ = split_list(cond_used_inputs, [cond_nconsts])

  used_inputs = [*used_cond_consts, *used_body_consts, *used_carry]
  if (cond_jaxpr_dce is cond_jaxpr and body_jaxpr_dce is body_jaxpr and
      all(used_inputs) and all(used_carry)):
    return used_inputs, eqn
  new_params = dict(eqn.params, cond_jaxpr=cond_jaxpr_dce,
                    body_jaxpr=body_jaxpr_dce,
                    cond_nconsts=sum(used_cond_consts),
                    body_nconsts=sum(used_body_consts))
  new_invars = [v for v, used in zip(eqn.invars, used_inputs) if used]
  new_outvars = [v for v, used in zip(eqn.outvars, used_carry) if used]
  _, new_effects = eqn.primitive.abstract_eval(
      *[v.aval for v in new_invars], **new_params)
  new_eqn = pe.new_jaxpr_eqn(new_invars, new_outvars, eqn.primitive, new_params,
                             new_effects, eqn.source_info, eqn.ctx)
  return used_inputs, new_eqn

# For a while loop with ordered effects in the cond, we need a special
# lowering. Fundamentally, we'd like to rewrite a while loop that looks like
# this:
# ```
# while cond(x):
#   x = body(x)
# ```
# into something that looks like this:
# ```
# while True:
#   token, pred = cond(token, x)
#   if not pred:
#     break
#   token, x = body(token, x)
# ```
# Unfortunately, with a WhileOp we can't (1) return multiple values
# from a `cond` and (2) can't break a while loop. We thus adopt the
# following rewrite strategy:
# ```
# def new_cond(pred, token, x):
#   return pred
# token, pred = cond(token, x)
# while new_cond(pred, token, x):
#   token, x = body(token, x)
#   token, pred = cond(token, x)
# ```
def _while_with_cond_effects(*args, cond_jaxpr, body_jaxpr, cond_nconsts,
                             body_nconsts):
  pred_aval = cond_jaxpr.out_avals[0]
  batched = bool(pred_aval.shape)
  def cond(args):
    # Pred can be batched
    pred = core.eval_jaxpr(cond_jaxpr, cond_jaxpr.consts, *args)[0]
    if batched:
      pred = lax.reduce_or(pred, tuple(range(len(pred_aval.shape))))
    return pred
  def body(args):
    return core.eval_jaxpr(body_jaxpr, body_jaxpr.consts, *args)
  def new_cond(pred_args):
    pred, *_ = pred_args
    return pred
  def new_body(pred_args):
    _, cond_consts, body_consts, carry = pred_args
    carry = body((*body_consts, *carry))
    pred = cond((*cond_consts, *carry))
    return pred, cond_consts, body_consts, carry
  cond_consts, body_consts, carry = split_list(
      args, [cond_nconsts, body_nconsts])
  pred = cond((*cond_consts, *carry))
  *_, out = while_loop(
      new_cond, new_body, (pred, cond_consts, body_consts, carry))
  return out


def _while_lowering(ctx, *args, cond_jaxpr, body_jaxpr, cond_nconsts,
                    body_nconsts):
  pred_aval = cond_jaxpr.out_avals[0]
  batched = bool(pred_aval.shape)
  if effects.ordered_effects.filter_in(cond_jaxpr.effects):
    return mlir.lower_fun(_while_with_cond_effects)(
        ctx, *args, cond_jaxpr=cond_jaxpr, body_jaxpr=body_jaxpr,
        cond_nconsts=cond_nconsts, body_nconsts=body_nconsts)

  loop_carry_types = _map(partial(mlir._aval_to_ir_types, ctx.module_context), ctx.avals_in)
  body_effects = effects.ordered_effects.filter_in(body_jaxpr.effects)
  num_tokens = len(body_effects)
  tokens = [ctx.tokens_in.get(eff) for eff in body_effects]
  token_types = [mlir.token_type() for _ in tokens]
  loop_carry_types = [*token_types, *loop_carry_types]
  flat_loop_carry_types, loop_carry_treedef = mlir.ir_tree_registry.flatten(loop_carry_types)
  args = [*tokens, *args]

  flat_args, _ = mlir.ir_tree_registry.flatten(args)
  while_op = hlo.WhileOp(flat_loop_carry_types, flat_args)

  # Loop condition
  cond_block = while_op.regions[0].blocks.append(*flat_loop_carry_types)
  name_stack = ctx.name_stack.extend('while')
  with ir.InsertionPoint(cond_block):
    flat_cond_args = [
        cond_block.arguments[i] for i in range(len(flat_loop_carry_types))
    ]
    cond_args = loop_carry_treedef.unflatten(flat_cond_args)
    cond_args = cond_args[num_tokens:]  # Remove tokens from cond args
    x, _, z = util.split_list(cond_args, [cond_nconsts, body_nconsts])
    cond_consts = mlir.ir_consts(
        cond_jaxpr.consts, [v.aval for v in cond_jaxpr.constvars],
        const_lowering=ctx.const_lowering)
    cond_name_stack = name_stack.extend('cond')
    (pred,), _ = mlir.jaxpr_subcomp(
        ctx.module_context,
        cond_jaxpr,
        cond_name_stack,
        mlir.TokenSet(),
        cond_consts,
        *(x + z),
        dim_var_values=ctx.dim_var_values,
        const_lowering=ctx.const_lowering,
        outer_traceback=ctx.traceback,
    )
    if batched:
      pred_ctx = mlir.LoweringRuleContext(
          module_context=ctx.module_context,
          name_stack=cond_name_stack,
          traceback=ctx.traceback,
          primitive=None,
          avals_in=[pred_aval],
          avals_out=[pred_aval.update(
              shape=(), sharding=pred_aval.sharding.update(spec=()))],
          tokens_in=mlir.TokenSet(),
          tokens_out=None,
          dim_var_values=ctx.dim_var_values,
          const_lowering=ctx.const_lowering)
      pred, = lax._unary_reduce_lower(
          hlo.OrOp,
          lambda dtype: np.array(False, dtype),
          pred_ctx,
          pred,
          axes=tuple(range(len(pred_aval.shape))))
    flat_pred, _ = mlir.ir_tree_registry.flatten([pred])
    hlo.return_(flat_pred)

  # Loop body
  body_block = while_op.regions[1].blocks.append(*flat_loop_carry_types)
  with ir.InsertionPoint(body_block):
    flat_body_args = [
        body_block.arguments[i] for i in range(len(flat_loop_carry_types))
    ]
    body_args = loop_carry_treedef.unflatten(flat_body_args)
    # Tokens are at the front of the args list to the while loop
    token_args, body_args = util.split_list(body_args, [num_tokens])
    tokens_in = mlir.TokenSet(dict(zip(body_effects, token_args)))
    x, y, z = util.split_list(body_args, [cond_nconsts, body_nconsts])
    body_name_stack = name_stack.extend('body')
    body_consts = mlir.ir_consts(
        body_jaxpr.consts, [v.aval for v in body_jaxpr.constvars],
        const_lowering=ctx.const_lowering)
    new_z, tokens_out = mlir.jaxpr_subcomp(
        ctx.module_context, body_jaxpr, body_name_stack,
        tokens_in, body_consts, *(y + z),
        dim_var_values=ctx.dim_var_values, const_lowering=ctx.const_lowering,
        outer_traceback=ctx.traceback)
    out_tokens = [tokens_out.get(eff) for eff in body_effects]
    if batched:
      body_pred_name_stack = name_stack.extend('body_pred')
      cond_consts = mlir.ir_consts(
          cond_jaxpr.consts, [v.aval for v in cond_jaxpr.constvars],
          const_lowering=ctx.const_lowering)
      (body_pred,), _ = mlir.jaxpr_subcomp(
          ctx.module_context, cond_jaxpr, body_pred_name_stack,
          mlir.TokenSet(), cond_consts, *(x + z),
          dim_var_values=ctx.dim_var_values, const_lowering=ctx.const_lowering,
          outer_traceback=ctx.traceback)
      new_z = _map(
          partial(_pred_bcast_select_hlo, ctx, pred_aval, body_pred), new_z, z,  # pyrefly: ignore[bad-argument-type]
          body_jaxpr.out_avals)

    flat_out, _ = mlir.ir_tree_registry.flatten([out_tokens, x, y, new_z])
    hlo.return_(flat_out)

  outputs = loop_carry_treedef.unflatten(while_op.results)
  tokens, _, _, z = util.split_list(outputs, [num_tokens, cond_nconsts, body_nconsts])
  z = [mlir.lower_with_sharding_in_types(ctx, op, aval)
       for op, aval in zip(z, ctx.avals_out)]
  if tokens:
    ctx.set_tokens_out(mlir.TokenSet(dict(zip(body_effects, tokens))))
  return z

def _while_typecheck(_, *in_atoms, cond_jaxpr, body_jaxpr, cond_nconsts,
                     body_nconsts):
  # TODO(frostig,mattjj): check cond_jaxpr, body_jaxpr types
  cond_consts, body_consts, init = split_list(
      in_atoms, [cond_nconsts, body_nconsts])
  core.check_distinct_refs(while_p, [*cond_consts, *init])
  core.check_distinct_refs(while_p, [*body_consts, *init])
  joined_effects = _join_while_effects(body_jaxpr, cond_jaxpr, body_nconsts,
                                       cond_nconsts)
  disallowed_effects = effects.control_flow_allowed_effects.filter_not_in(joined_effects)
  if disallowed_effects:
    raise NotImplementedError(
        f'Effects not supported in `while`: {disallowed_effects}')
  return body_jaxpr.out_avals, joined_effects

def _while_discharge_rule(ctx, *args,
    cond_jaxpr, body_jaxpr, cond_nconsts, body_nconsts):
  cond_consts_discharge, body_consts_discharge, carry_discharge = split_list(
      ctx.should_discharge, [cond_nconsts, body_nconsts])
  cond_consts, body_consts, carry = split_list(args, [cond_nconsts, body_nconsts])
  cond_consts_avals, body_consts_avals, carry_avals = split_list(ctx.in_avals,
                                                                 [cond_nconsts,
                                                                  body_nconsts])

  if any(isinstance(e, (state.WriteEffect, state.AccumEffect))
         for e in cond_jaxpr.effects):
    raise NotImplementedError(
        "Discharging a while_p whose cond writes a Ref. (lax.while_loop "
        "carries the predicate instead.)")

  cond_is_ref = [
      isinstance(aval, state.AbstractRef) and should
      for aval, should in zip(cond_consts_avals, cond_consts_discharge)
  ]
  remaining_cond_consts, cond_refs = partition_list(cond_is_ref, cond_consts)
  remaining_cond_const_avals, cond_ref_avals = partition_list(cond_is_ref,
                                                         cond_consts_avals)
  num_cond_refs = sum(cond_is_ref)
  num_remaining_cond_consts = cond_nconsts - num_cond_refs
  body_is_ref = [
      isinstance(aval, state.AbstractRef) and should
      for aval, should in zip(body_consts_avals, body_consts_discharge)
  ]
  remaining_body_consts, body_refs = partition_list(body_is_ref, body_consts)
  remaining_body_const_avals, body_ref_avals = partition_list(body_is_ref,
                                                         body_consts_avals)
  num_body_refs = sum(body_is_ref)
  num_remaining_body_consts = body_nconsts - num_body_refs

  num_carry = len(ctx.in_avals) - body_nconsts - cond_nconsts
  if body_jaxpr.consts:
    raise NotImplementedError("Body jaxpr has consts. If you see this error, "
                              "please open an issue at "
                              "https://github.com/jax-ml/jax/issues")
  if cond_jaxpr.consts:
    raise NotImplementedError("Cond jaxpr has consts. If you see this error, "
                              "please open an issue at "
                              "https://github.com/jax-ml/jax/issues")
  # Clear ambient xla_metadata on while_p while discharging/re-tracing its
  # subjaxprs so loop-level attributes do not bleed into cond/body ops.
  with config.UserContext(config.xla_metadata_context_manager, None):
    discharged_cond_jaxpr = state_discharge.discharge_state(
        cond_jaxpr,
        should_discharge=[*cond_consts_discharge, *carry_discharge],
        strip_memory_space=ctx.strip_memory_space,
    )
  if discharged_cond_jaxpr.consts:
    raise NotImplementedError
  # body_jaxpr has the signature (*body_consts, *carry) -> carry.
  # Some of these body_consts are actually `Ref`s so when we discharge
  # them, they also turn into outputs, effectively turning those consts into
  # carries. However this doesn't fit the expected signature for the body_jaxpr.
  # Therefore we need to rewrite the jaxpr to shuffle around the `Ref`s so that
  # they are part of the carry.
  with config.UserContext(config.xla_metadata_context_manager, None):
    discharged_body_jaxpr = state_discharge.discharge_state(
        body_jaxpr,
        should_discharge=[*body_consts_discharge, *carry_discharge],
        strip_memory_space=ctx.strip_memory_space,
    )
  if discharged_body_jaxpr.consts:
    raise NotImplementedError

  def new_body(*consts_refs_carry):
    body_consts, body_refs, cond_refs, carry = split_list(
        consts_refs_carry,
        [num_remaining_body_consts, num_body_refs, num_cond_refs])
    body_consts_and_refs = merge_lists(body_is_ref, body_consts, body_refs)
    body_carry_refs = core.eval_jaxpr(
        discharged_body_jaxpr,
        discharged_body_jaxpr.consts,
        *body_consts_and_refs,
        *carry,
    )
    carry, body_refs_out = split_list(body_carry_refs, [num_carry])
    return [*body_refs_out, *cond_refs, *carry]

  with config.UserContext(config.xla_metadata_context_manager, None):
    new_body_jaxpr, _ = pe.trace_to_jaxpr(
        new_body,
        ft.flatten_args(
            *remaining_body_const_avals,
            *[
                state_discharge.discharged_aval(
                    a,
                    discharge=True,
                    strip_memory_space=ctx.strip_memory_space,
                )
                for a in body_ref_avals + cond_ref_avals
            ],
            *carry_avals,
        ),
        debug_info=discharged_body_jaxpr.debug_info)
  if new_body_jaxpr.consts: raise NotImplementedError

  # Since some `Ref`s that were previously consts are now carries, we need to
  # deal with them (i.e. ignore them) in the `cond`, so we need to rewrite the
  # cond_jaxpr as well.
  def new_cond(*consts_refs_carry):
    consts, body_refs, cond_refs, carry = split_list(
        consts_refs_carry, [num_remaining_cond_consts, num_body_refs, num_cond_refs])
    # We don't use them here!
    del body_refs
    cond_consts_and_refs = merge_lists(cond_is_ref, consts, cond_refs)
    results = core.eval_jaxpr(
        discharged_cond_jaxpr,
        discharged_cond_jaxpr.consts,
        *cond_consts_and_refs,
        *carry,
    )
    predicate, refs_out = split_list(results, [1])
    assert len(refs_out) == len(cond_refs)
    return predicate

  with config.UserContext(config.xla_metadata_context_manager, None):
    new_cond_jaxpr, _ = pe.trace_to_jaxpr(
        new_cond,
        ft.flatten_args(
            *remaining_cond_const_avals,
            *[
                state_discharge.discharged_aval(
                    a,
                    discharge=True,
                    strip_memory_space=ctx.strip_memory_space,
                )
                for a in body_ref_avals
            ],
            *[
                state_discharge.discharged_aval(
                    a,
                    discharge=True,
                    strip_memory_space=ctx.strip_memory_space,
                )
                for a in cond_ref_avals
            ],
            *carry_avals,
        ),
        debug_info=cond_jaxpr.debug_info.with_unknown_names(),
    )
  if new_cond_jaxpr.consts: raise NotImplementedError

  out = while_p.bind(*remaining_cond_consts, *remaining_body_consts,
                     *body_refs, *cond_refs, *carry,
                     body_jaxpr=new_body_jaxpr,
                     cond_jaxpr=new_cond_jaxpr,
                     body_nconsts=num_remaining_body_consts,
                     cond_nconsts=num_remaining_cond_consts)
  body_refs_out, cond_refs_out, carry_out = split_list(
      out, [num_body_refs, num_cond_refs])
  updated_cond_consts = merge_lists(cond_is_ref,
                                    [None] * num_remaining_cond_consts,
                                    cond_refs_out)
  updated_body_consts = merge_lists(body_is_ref,
                                    [None] * num_remaining_body_consts,
                                    body_refs_out)
  invals_out = [
      *updated_cond_consts,
      *updated_body_consts,
      *[None] * num_carry]
  return invals_out, carry_out

while_p = core.Primitive('while')
while_p.multiple_results = True
while_p.skip_canonicalization = True
while_p.def_impl(partial(dispatch.apply_primitive, while_p))
while_p.def_effectful_abstract_eval(_while_loop_abstract_eval)
ad.primitive_jvps[while_p] = _while_loop_jvp
pe.custom_partial_eval_rules[while_p] = _while_partial_eval
ad.primitive_transposes[while_p] = _while_transpose_error
batching.fancy_primitive_batchers[while_p] = _while_loop_batching_rule
pe.partial_eval_jaxpr_custom_rules[while_p] = _while_partial_eval_custom
core.custom_typechecks[while_p] = _while_typecheck

def _while_partition_rule(in_avals, out_avals, *, cond_jaxpr, body_jaxpr,
                          **params):
  pred_aval, = cond_jaxpr.out_avals
  if any(pred_aval.sharding.spec):
    raise NotImplementedError(
        'Partitioning `while_loop` with a sharded non-scalar predicate is not'
        f' implemented; got {pred_aval.str_short(True)}.')
  if effects.ordered_effects.filter_in(cond_jaxpr.effects):
    return pxla.partition_fun(_while_with_cond_effects)(
        in_avals, out_avals, cond_jaxpr=cond_jaxpr, body_jaxpr=body_jaxpr,
        **params)
  del in_avals, out_avals
  return partial(
      while_p.bind, cond_jaxpr=pxla.partition_jaxpr(cond_jaxpr),
      body_jaxpr=pxla.partition_jaxpr(body_jaxpr), **params)

mlir.register_lowering(while_p, _while_lowering)
core.collective_rules[while_p] = _while_partition_rule
state_discharge.register_discharge_rule(while_p)(_while_discharge_rule)
pe.dce_rules[while_p] = _while_dce_rule

def _while_is_high(*_, cond_jaxpr, body_jaxpr, **__):
  return cond_jaxpr.is_high or body_jaxpr.is_high
while_p.is_high = _while_is_high

def _while_to_lojax(*hi_args, cond_jaxpr, body_jaxpr, cond_nconsts, body_nconsts):
  hi_cconsts, hi_bconsts, hi_carry = split_list(hi_args, [cond_nconsts, body_nconsts])

  # collect input values
  lovals = lambda avals, xs: [lo for a, x in zip(avals, xs)
                              for lo in a.lower_val(x)]
  lo_cconsts = lovals(cond_jaxpr.in_avals[:cond_nconsts], hi_cconsts)
  lo_bconsts = lovals(body_jaxpr.in_avals[:body_nconsts], hi_bconsts)
  lo_carry = lovals(body_jaxpr.in_avals[body_nconsts:], hi_carry)

  # expand cond_nconsts and body_nconsts according to lo types
  cond_nconsts = sum(len(typeof(x).lo_ty()) for x in hi_cconsts)
  body_nconsts = sum(len(typeof(x).lo_ty()) for x in hi_bconsts)

  # lower jaxprs and bind
  in_avals = ft.flatten(([a.lo_ty() for a in body_jaxpr.in_avals], {}))
  lo_body_jaxpr, out_avals = pe.lower_jaxpr(body_jaxpr, in_avals)
  all_outs = while_p.bind(*lo_cconsts, *lo_bconsts, *lo_carry,
                          cond_jaxpr=pe.lower_jaxpr2(cond_jaxpr),
                          body_jaxpr=lo_body_jaxpr,
                          cond_nconsts=cond_nconsts, body_nconsts=body_nconsts)
  lo_outs = out_avals.update(all_outs)
  return [a.raise_val2(y) for a, y in zip(body_jaxpr.out_avals, lo_outs.unpack())]
while_p.to_lojax = _while_to_lojax


def _pred_bcast_select_hlo(ctx,
    pred_aval: core.ShapedArray, pred: ir.Value, x: mlir.IrValues,
    y: mlir.IrValues, x_y_aval: core.AbstractValue) -> Sequence[ir.Value]:
  if x_y_aval is core.abstract_token:
    flat_x_y, _ = mlir.ir_tree_registry.flatten([x, y])
    return [hlo.after_all(flat_x_y)]
  else:
    assert isinstance(x, ir.Value), x
    assert isinstance(y, ir.Value), y
    assert isinstance(x_y_aval, core.ShapedArray), x_y_aval
    assert x.type == y.type, (x.type, y.type)
    assert (pred_aval.shape == x_y_aval.shape[:len(pred_aval.shape)]), (
            pred_aval.shape, x_y_aval)
    x_y_aval = core.physical_aval(x_y_aval)
    bcast_pred = mlir.broadcast_in_dim(
        ctx, pred, core.ShapedArray(x_y_aval.shape, np.dtype(np.bool_)),
        broadcast_dimensions=list(range(len(pred_aval.shape))))
    return [hlo.select(bcast_pred, x, y)]

### fori_loop

def _fori_cond_fun(loop_carry):
  i, upper, _ = loop_carry
  return lax.lt(i, upper)

@weakref_lru_cache
def _fori_body_fun(body_fun: Callable, body_fun_dbg: core.DebugInfo) -> Callable:
  body_fun_ref = weakref.ref(body_fun)

  def while_body_fun(loop_carry):
    i, upper, x = loop_carry
    body_fun = body_fun_ref()
    assert body_fun is not None
    return lax.add(i, lax._const(i, 1)), upper, body_fun(i, x)
  if body_fun_dbg.arg_names is not None:
    arg_names = (body_fun_dbg.arg_names[0],
                 "",  # upper,
                 * body_fun_dbg.arg_names[1:])
  else:
    arg_names = None
  api_util.save_wrapped_fun_debug_info(
      while_body_fun,
      body_fun_dbg._replace(arg_names=arg_names))
  return while_body_fun

@weakref_lru_cache
def _fori_scan_body_fun(body_fun: Callable, body_fun_dbg: core.DebugInfo) -> Callable:
  body_fun_ref = weakref.ref(body_fun)
  def scanned_fun(loop_carry, _):
    i, x = loop_carry
    body_fun = body_fun_ref()
    assert body_fun is not None
    return (i + 1, body_fun(i, x)), None
  api_util.save_wrapped_fun_debug_info(
      scanned_fun, body_fun_dbg._replace(result_paths=None))
  return scanned_fun

@partial(api_boundary, repro_api_name="jax.lax.fori_loop")
def fori_loop(lower, upper, body_fun, init_val,
              *, unroll: int | bool | None = None):
  """Loop from ``lower`` to ``upper`` by reduction to :func:`jax.lax.while_loop`.

  The `Haskell-like type signature`_ in brief is

  .. code-block:: haskell

    fori_loop :: Int -> Int -> ((Int, a) -> a) -> a -> a

  The semantics of ``fori_loop`` are given by this Python implementation::

    def fori_loop(lower, upper, body_fun, init_val):
      val = init_val
      for i in range(lower, upper):
        val = body_fun(i, val)
      return val

  As the Python version suggests, setting ``upper <= lower`` will produce no
  iterations. Negative or custom increments are not supported.

  Unlike that Python version, ``fori_loop`` is implemented in terms of either a
  call to :func:`jax.lax.while_loop` or a call to :func:`jax.lax.scan`. If the
  trip count is static (meaning known at tracing time, perhaps because ``lower``
  and ``upper`` are Python integer literals) then the ``fori_loop`` is
  implemented in terms of :func:`~scan` and reverse-mode autodiff is supported;
  otherwise, a ``while_loop`` is used and reverse-mode autodiff is not
  supported.  See those functions' docstrings for more information.

  Also unlike the Python analogue, the loop-carried value ``val`` must hold a
  fixed shape and dtype across all iterations (and not just be consistent up to
  NumPy rank/shape broadcasting and dtype promotion rules, for example). In
  other words, the type ``a`` in the type signature above represents an array
  with a fixed shape and dtype (or a nested tuple/list/dict container data
  structure with a fixed structure and arrays with fixed shape and dtype at the
  leaves).

  .. note::
    :py:func:`fori_loop` compiles ``body_fun``, so while it can be combined with
    :py:func:`jit`, it's usually unnecessary.

  Args:
    lower: an integer representing the loop index lower bound (inclusive)
    upper: an integer representing the loop index upper bound (exclusive)
    body_fun: function of type ``(int, a) -> a``.
    init_val: initial loop carry value of type ``a``.
    unroll: An optional integer or boolean that determines how much to unroll
      the loop. If an integer is provided, it determines how many unrolled
      loop iterations to run within a single rolled iteration of the loop. If a
      boolean is provided, it will determine if the loop is completely unrolled
      (i.e. `unroll=True`) or left completely unrolled (i.e. `unroll=False`).
      This argument is only applicable if the loop bounds are statically known.

  Returns:
    Loop value from the final iteration, of type ``a``.

  .. _Haskell-like type signature: https://wiki.haskell.org/Type_signature
  """
  if not callable(body_fun):
    raise TypeError("lax.fori_loop: body_fun argument should be callable.")

  # TODO(phawkins): perhaps do more type checking here, better error messages.
  lower_dtype = lax.dtype(lower)
  upper_dtype = lax.dtype(upper)
  if lower_dtype == upper_dtype:
    dtype = lower_dtype
  else:
    # As a special case: allow promotion of weak integers (e.g., Python scalars)
    # This improves the ergonomics if one but not both of the loop bounds is a
    # scalar.
    dtype = None
    if (np.issubdtype(lower_dtype, np.signedinteger) and
        np.issubdtype(upper_dtype, np.signedinteger)):
      lower_weak = dtypes.is_weakly_typed(lower)
      upper_weak = dtypes.is_weakly_typed(upper)
      if lower_weak and not upper_weak:
        dtype = upper_dtype
      elif not lower_weak and upper_weak:
        dtype = lower_dtype

    if dtype is None:
      raise TypeError("lower and upper arguments to fori_loop must have equal "
                      f"types, got {lower_dtype.name} and {upper_dtype.name}")

  # If we can specialize on the trip count, call scan instead of a while_loop
  # to enable efficient reverse-mode differentiation.
  lower_ = upper_ = 0
  if core.is_concrete(lower) and core.is_concrete(upper):
    try:
      lower_ = int(lower)
      upper_ = int(upper)
    except (TypeError, core.InconclusiveDimensionOperation):
      use_scan = False
    else:
      use_scan = True
  else:
    use_scan = False

  body_fun_dbg = api_util.debug_info("fori_loop", body_fun,
                                     (0, init_val), {})

  if use_scan:
    if unroll is None:
      unroll = False
    length = max(upper_ - lower_, 0)
    if config.disable_jit.value and length == 0:
      # non-jit implementation of scan does not support length=0
      return init_val
    scan_body = _fori_scan_body_fun(body_fun, body_fun_dbg)
    (_, result), _ = scan(
        scan_body,
        (lower_, init_val),
        None,
        length=length,
        unroll=unroll,
    )
    return result
  if unroll is not None and unroll is not False and unroll != 1:
    raise ValueError("Can only use `unroll` in `fori_loop` if the loop bounds "
                     "are statically known.")

  if lower_dtype != dtype:
    lower = lax.convert_element_type(lower, dtype)
  if upper_dtype != dtype:
    upper = lax.convert_element_type(upper, dtype)
  while_body_fun = _fori_body_fun(body_fun, body_fun_dbg)
  _, _, result = while_loop(_fori_cond_fun, while_body_fun,
                            (lower, upper, init_val))
  return result

### map and miscellaneous rules

def _scan_leaf(leaf, batch_elems, num_batches, batch_size):
  aval = core.typeof(leaf)
  if aval.sharding.spec.partitions[0] is not None:
    raise ValueError(
        '0th dimension of leaf passed to `jax.lax.map` should be replicated.'
        f' Got {aval.str_short(True, True)}')
  return leaf[:batch_elems].reshape(num_batches, batch_size, *leaf.shape[1:])

def _remainder_leaf(leaf, batch_elems):
  return leaf[batch_elems:]

def _batch_and_remainder(x, batch_size: int):
  leaves, treedef = tree_flatten(x)
  if not leaves:
    return x, None
  if batch_size == 0:
    num_batches, remainder = 0, leaves[0].shape[0]
  else:
    num_batches, remainder = divmod(leaves[0].shape[0], batch_size)
  batch_elems = num_batches * batch_size
  if num_batches == 0:
    remainder_leaves = [_remainder_leaf(leaf, batch_elems) for leaf in leaves]
    return None, treedef.unflatten(remainder_leaves)
  elif remainder:
    scan_leaves, remainder_leaves = unzip2(
        [(_scan_leaf(leaf, batch_elems, num_batches, batch_size),
          _remainder_leaf(leaf, batch_elems)) for leaf in leaves])
    return treedef.unflatten(scan_leaves), treedef.unflatten(remainder_leaves)
  else:
    scan_leaves = tuple(_scan_leaf(leaf, batch_elems, num_batches, batch_size)
                        for leaf in leaves)
    return treedef.unflatten(scan_leaves), None

@api_boundary
def map(f, xs, *, batch_size: int | None = None):
  """Map a function over leading array axes.

  Like Python's builtin map, except inputs and outputs are in the form of
  stacked arrays. Consider using the :func:`~jax.vmap` transform instead, unless you
  need to apply a function element by element for reduced memory usage or
  heterogeneous computation with other control flow primitives.

  When ``xs`` is an array type, the semantics of :func:`~map` are given by this
  Python implementation::

    def map(f, xs):
      return np.stack([f(x) for x in xs])

  Like :func:`~scan`, :func:`~map` is implemented in terms of JAX primitives so
  many of the same advantages over a Python loop apply: ``xs`` may be an
  arbitrary nested pytree type, and the mapped computation is compiled only
  once.

  If ``batch_size`` is provided, the computation is executed in batches of that size
  and parallelized using :func:`~jax.vmap`. This can be used as either a more performant
  version of ``map`` or as a memory-efficient version of ``vmap``. If the axis is not
  divisible by the batch size, the remainder is processed in a separate ``vmap`` and
  concatenated to the result.

  ``batch_size=0`` is equivalent to applying a ``vmap``. That is, it uses a full batch.

    >>> x = jnp.ones((10, 3, 4))
    >>> def f(x):
    ...   print('inner shape:', x.shape)
    ...   return x + 1
    >>> y = lax.map(f, x, batch_size=3)
    inner shape: (3, 4)
    inner shape: (3, 4)
    >>> y.shape
    (10, 3, 4)

  In the example above, "inner shape" is printed twice, once while tracing the batched
  computation and once while tracing the remainder computation.

  Args:
    f: a Python function to apply element-wise over the first axis or axes of
      ``xs``.
    xs: values over which to map along the leading axis.
    batch_size: (optional) integer specifying the size of the batch for each step to execute
      in parallel.

  Returns:
    Mapped values.
  """
  if batch_size is not None:
    scan_xs, remainder_xs = _batch_and_remainder(xs, batch_size)
    g = lambda _, x: ((), api.vmap(f)(x))
    if scan_xs is not None:
      _, scan_ys = scan(g, (), scan_xs)
    else:
      scan_ys = None

    flatten = lambda x: x.reshape(-1, *x.shape[2:])
    if scan_ys is None:
      ys = api.vmap(f)(remainder_xs)
    elif remainder_xs is not None:
      remainder_ys = api.vmap(f)(remainder_xs)
      ys = tree_map(
        lambda x, y: lax.concatenate([flatten(x), y], dimension=0), scan_ys,
        remainder_ys)
    else:
      ys = tree_map(flatten, scan_ys)
  else:
    g = lambda _, x: ((), f(x))
    _, ys = scan(g, (), xs)
  return ys

def _rng_bit_generator_batching_rule(batched_args, batch_dims, *, shape, dtype,
                                     algorithm, out_sharding):
  keys, = batched_args
  bd, = batch_dims
  if bd is None:
    return lax.rng_bit_generator_p.bind(
        keys, shape=shape, dtype=dtype, algorithm=algorithm,
        out_sharding=out_sharding), (None, None)
  keys = batching.moveaxis(keys, bd, 0)
  batch_size = keys.shape[0]
  out_s = (out_sharding.update(spec=(keys.aval.sharding.spec[0], *out_sharding.spec))
           if out_sharding is not None else None)
  key = keys[0]
  new_key, bits = lax.rng_bit_generator_p.bind(
      key, shape=(batch_size, *shape), dtype=dtype, algorithm=algorithm,
      out_sharding=out_s)
  new_keys = slicing.dynamic_update_index_in_dim(keys, new_key, 0, axis=0)
  return (new_keys, bits), (0, 0)

batching.primitive_batchers[lax.rng_bit_generator_p] = _rng_bit_generator_batching_rule

### associative_scan

@api_boundary
def associative_scan(fn: Callable, elems, reverse: bool = False, axis: int = 0):
  """Performs a scan with an associative binary operation, in parallel.

  For an introduction to associative scans, see [BLE1990]_.

  Args:
    fn: A Python callable implementing an associative binary operation with
      signature ``r = fn(a, b)``. Function `fn` must be associative, i.e., it
      must satisfy the equation
      ``fn(a, fn(b, c)) == fn(fn(a, b), c)``.

      The inputs and result are (possibly nested Python tree structures of)
      array(s) matching ``elems``. Each array has a dimension in place
      of the ``axis`` dimension. `fn` should be applied elementwise over
      the ``axis`` dimension (for example, by using :func:`jax.vmap` over the
      elementwise function.)

      The result ``r`` has the same shape (and structure) as the two inputs
      ``a`` and ``b``.
    elems: A (possibly nested Python tree structure of) array(s), each with
      an ``axis`` dimension of size ``num_elems``.
    reverse: A boolean stating if the scan should be reversed with respect to
      the ``axis`` dimension.
    axis: an integer identifying the axis over which the scan should occur.

  Returns:
    A (possibly nested Python tree structure of) array(s) of the same shape
    and structure as ``elems``, in which the ``k``'th element of ``axis`` is the
    result of recursively applying ``fn`` to combine the first ``k`` elements
    of ``elems`` along ``axis``. For example, given ``elems = [a, b, c, ...]``,
    the result would be ``[a, fn(a, b), fn(fn(a, b), c), ...]``.

    If ``elems = [..., x, y, z]`` and ``reverse`` is true, the result is
    ``[..., f(f(z, y), x), f(z, y), z]``.

  Example 1: partial sums of an array of numbers:

  >>> lax.associative_scan(jnp.add, jnp.arange(0, 4))
  Array([0, 1, 3, 6], dtype=int32)

  Example 2: partial products of an array of matrices

  >>> mats = jax.random.uniform(jax.random.key(0), (4, 2, 2))
  >>> partial_prods = lax.associative_scan(jnp.matmul, mats)
  >>> partial_prods.shape
  (4, 2, 2)

  Example 3: reversed partial sums of an array of numbers

  >>> lax.associative_scan(jnp.add, jnp.arange(0, 4), reverse=True)
  Array([6, 6, 5, 3], dtype=int32)

  .. [BLE1990] Blelloch, Guy E. 1990. "Prefix Sums and Their Applications.",
    Technical Report CMU-CS-90-190, School of Computer Science, Carnegie Mellon
    University.
  """
  if not callable(fn):
    raise TypeError("lax.associative_scan: fn argument should be callable.")
  elems_flat, tree = tree_flatten(elems)

  if reverse:
    elems_flat = [lax.rev(elem, [axis]) for elem in elems_flat]

  def combine(a_flat, b_flat):
    # Lower `fn` to operate on flattened sequences of elems.
    a = tree_unflatten(tree, a_flat)
    b = tree_unflatten(tree, b_flat)
    c = fn(a, b)
    c_flat, _ = tree_flatten(c)
    return c_flat

  # Check that all inputs have a consistent leading dimension `num_elems`.
  axis = util.canonicalize_axis(axis, elems_flat[0].ndim)

  if not core.is_constant_dim(elems_flat[0].shape[axis]):
    raise NotImplementedError("associative scan over axis "
        f"of non-constant size: {elems_flat[0].shape[axis]}. You may be "
        "able to avoid this on TPU. See b/274176030.")
  num_elems = int(elems_flat[0].shape[axis])
  if not all(int(elem.shape[axis]) == num_elems for elem in elems_flat[1:]):
    raise ValueError('Array inputs to associative_scan must have the same '
                     'first dimension. (saw: {})'
                     .format([elem.shape for elem in elems_flat]))


  # Summary of algorithm:
  #
  # Consider elements of `_scan(elems)` at odd indices. That's the same as first
  # summing successive pairs of elements of `elems` and performing a scan on
  # that half sized tensor. We perform the latter scan by recursion.
  #
  # Now consider the even elements of `_scan(elems)`. These can be computed
  # from the odd elements of `_scan(elems)` by adding each odd element of
  # `_scan(elems)` to the matching even element in the original `elems`.
  #
  # We return the odd and even elements interleaved.
  #
  # For the base case of the recursion we return the first element
  # of `elems` followed by the sum of the first two elements computed as
  # a (small two-down-to-one) reduction step.
  def _scan(elems):
    """Perform scan on `elems`."""

    num_elems = elems[0].shape[axis]

    if num_elems < 2:
      return elems

    # Combine adjacent pairs of elements.
    reduced_elems = combine(
      [slicing.slice_in_dim(elem, 0, -1, stride=2, axis=axis) for elem in elems],
      [slicing.slice_in_dim(elem, 1, None, stride=2, axis=axis)
       for elem in elems])

    # Recursively compute scan for partially reduced tensors.
    odd_elems = _scan(reduced_elems)

    if num_elems % 2 == 0:
      even_elems = combine(
        [slicing.slice_in_dim(e, 0, -1, axis=axis) for e in odd_elems],
        [slicing.slice_in_dim(e, 2, None, stride=2, axis=axis) for e in elems])
    else:
      even_elems = combine(
        odd_elems,
        [slicing.slice_in_dim(e, 2, None, stride=2, axis=axis) for e in elems])

    # The first element of a scan is the same as the first element
    # of the original `elems`.
    even_elems = [
      lax.concatenate([slicing.slice_in_dim(elem, 0, 1, axis=axis), result],
                      dimension=axis)
      for (elem, result) in zip(elems, even_elems)]
    return list(_map(partial(_interleave, axis=axis), even_elems, odd_elems))

  scans = _scan(elems_flat)

  if reverse:
    scans = [lax.rev(scanned, [axis]) for scanned in scans]

  return tree_unflatten(tree, scans)

def _interleave(a, b, axis):
  """Given two Tensors of static shape, interleave them along the first axis."""
  assert a.shape[axis] == b.shape[axis] or a.shape[axis] == b.shape[axis] + 1
  a_pad = [(0, 0, 0)] * a.ndim
  b_pad = [(0, 0, 0)] * b.ndim
  a_pad[axis] = (0, 1 if a.shape[axis] == b.shape[axis] else 0, 1)
  b_pad[axis] = (1, 0 if a.shape[axis] == b.shape[axis] else 1, 1)
  op = lax.bitwise_or if a.dtype == np.bool_ else lax.add
  return op(lax.pad(a, lax._const(a, 0), a_pad),
            lax.pad(b, lax._const(b, 0), b_pad))

### Cumulative reductions.

def _cumred_chlo_lowering(ctx, x, *, axis, reverse, reducer, identity):
  dtype = ctx.avals_in[0].dtype
  init_shape = x.type.shape[:axis] + x.type.shape[axis + 1 :]
  init_type = ir.RankedTensorType.get(init_shape, x.type.element_type)

  init = mlir.ir_constant(identity(dtype))
  if init_shape:
    dims = ir.DenseI64ArrayAttr.get([])
    init = hlo.BroadcastInDimOp(init_type, init, dims).result

  scan_op = chlo.ScanOp(
      [x.type],
      [init_type],
      [x],
      [init],
      dimension=ir.IntegerAttr.get(ir.IntegerType.get_signless(64), axis),
      is_reverse=ir.BoolAttr.get(reverse),
      is_associative=ir.BoolAttr.get(True),
  )
  body_block = scan_op.body.blocks.append(init_type, init_type)
  with ir.InsertionPoint(body_block):
    x_arg, carry_arg = body_block.arguments
    res = reducer(x_arg, carry_arg)
    hlo.return_([res, res])
  return scan_op.results[:1]


def _is_supported_cumred(inp, axis, reverse):
  return (
      not reverse
      and isinstance(inp, ShapedArray)
      and core.is_constant_shape(inp.shape)
      and inp.shape[axis] > 0
      and inp.sharding.spec[axis] is None
      and inp.dtype != np.bool_
      and not np.issubdtype(inp.dtype, np.complexfloating)
  )

def _cumred_gpu_lowering(
    reduce_window_fn: Callable,
    reducer: Callable,
    identity: Callable,
    ctx,
    x,
    *,
    axis,
    reverse,
):
  if not _is_supported_cumred(ctx.avals_in[0], axis, reverse):
    fun = partial(cumred_reduce_window_impl, reduce_window_fn)
    return mlir.lower_fun(fun, multiple_results=False)(
        ctx, x, axis=axis, reverse=reverse
    )
  return _cumred_chlo_lowering(
      ctx, x, axis=axis, reverse=reverse, reducer=reducer, identity=identity
  )


def cumsum(operand: Array, axis: int = 0, reverse: bool = False) -> Array:
  """Computes a cumulative sum along `axis`."""
  return cumsum_p.bind(operand, axis=axis, reverse=reverse)

def cumprod(operand: Array, axis: int = 0, reverse: bool = False) -> Array:
  """Computes a cumulative product along `axis`."""
  return cumprod_p.bind(operand, axis=axis, reverse=reverse)

def cummax(operand: Array, axis: int = 0, reverse: bool = False) -> Array:
  """Computes a cumulative maximum along `axis`."""
  return cummax_p.bind(operand, axis=axis, reverse=reverse)

def cummin(operand: Array, axis: int = 0, reverse: bool = False) -> Array:
  """Computes a cumulative minimum along `axis`."""
  return cummin_p.bind(operand, axis=axis, reverse=reverse)

def cumlogsumexp(operand: Array, axis: int = 0, reverse: bool = False) -> Array:
  """Computes a cumulative logsumexp along `axis`."""
  return cumlogsumexp_p.bind(operand, axis=axis, reverse=reverse)

def _cumred_shape_rule(x, *, axis: int, reverse: bool):
  if axis < 0:
    raise ValueError("XLA operations do not allow negative axes")
  elif axis >= x.ndim:
    raise ValueError(
        f"axis {axis} is out of bounds for array of shape {x.shape}")
  return x.shape

def _cumred_sharding_rule(x, *, axis: int, reverse: bool):
  if x.sharding.spec[axis] is not None:
    raise core.ShardingTypeError(
        'Input should be unsharded over the axis being reduced. Got input'
        f' type={x} and {axis=}')
  return x.sharding

def _cumsum_transpose_rule(t, operand, *, axis: int, reverse: bool):
  return [cumsum(t, axis=axis, reverse=not reverse)]


def cumred_reduce_window_impl(window_reduce: Callable, x, *, axis: int,
                              reverse: bool):
  n = x.shape[axis]
  if n == 0:
    return x
  padding = [(0, 0)] * x.ndim
  padding[axis] = (0, n - 1) if reverse else (n - 1, 0)
  strides = [1] * x.ndim
  window_dims = [1] * x.ndim
  window_dims[axis] = n
  return window_reduce(x, window_dims, strides, padding)


def _cumred_batch_rule(prim, batched_args, batch_dims, *, axis: int,
                       reverse: bool):
  operand, = batched_args
  bdim, = batch_dims
  axis = axis if axis < bdim else axis + 1
  return prim.bind(operand, axis=axis, reverse=reverse), bdim

def _cumred_dtype_rule(name, operand, *args, **kw):
  if not dtypes.issubdtype(operand.dtype, np.number):
    raise TypeError("{} does not accept dtype {}. Accepted dtypes are subtypes "
                    "of number.".format(name, np.dtype(operand.dtype).name))
  return operand.dtype


def _cumulative_reduction_primitive(name, reduce_fn, reduce_window_fn):
  reducer_p = lax.standard_primitive(
    _cumred_shape_rule, partial(_cumred_dtype_rule, name),
    name, sharding_rule=_cumred_sharding_rule,
    vma_rule=partial(core.standard_vma_rule, name))
  batching.primitive_batchers[reducer_p] = partial(_cumred_batch_rule,
                                                   reducer_p)

  core.collective_rules[reducer_p] = (
      lambda *_, **__: core.PartitioningRule())

  def register_lowering(fn, platform=None):
    mlir.register_lowering(
        reducer_p,
        mlir.lower_fun(fn, multiple_results=False),
        platform=platform,
        inline=False)

  # In XLA, there's a rewriter for an O(N^2) reduce-window implementation.
  register_lowering(
      partial(cumred_reduce_window_impl, reduce_window_fn)
  )

  return reducer_p

cumsum_p = _cumulative_reduction_primitive(
    "cumsum", lax.add, windowed_reductions._reduce_window_sum)
ad.deflinear2(cumsum_p, _cumsum_transpose_rule)

cumlogsumexp_p = _cumulative_reduction_primitive(
    "cumlogsumexp", logaddexp, windowed_reductions._reduce_window_logaddexp)
cumprod_p = _cumulative_reduction_primitive(
    "cumprod", lax.mul, windowed_reductions._reduce_window_prod)
cummax_p = _cumulative_reduction_primitive(
    "cummax", lax.max, windowed_reductions._reduce_window_max)
cummin_p = _cumulative_reduction_primitive(
    "cummin", lax.min, windowed_reductions._reduce_window_min)


def _cumulative_jvp_rule(primals, tangents, *, axis: int, reverse: bool,
                         combine_fn: Callable):
  # Irrespective of backend, we always use the parallel prefix scan
  # implementation when differentiating because reduce_window is not
  # arbitrarily differentiable.
  return api.jvp(partial(associative_scan, combine_fn, axis=axis,
                         reverse=reverse),
                 primals, tangents)

ad.primitive_jvps[cumlogsumexp_p] = partial(_cumulative_jvp_rule, combine_fn=logaddexp)
ad.primitive_jvps[cumprod_p] = partial(_cumulative_jvp_rule, combine_fn=lax.mul)
ad.primitive_jvps[cummin_p] = partial(_cumulative_jvp_rule, combine_fn=lax.min)
ad.primitive_jvps[cummax_p] = partial(_cumulative_jvp_rule, combine_fn=lax.max)

# TODO(csigg): Register lowering for cumprod etc as well. Although those don't
# have a corresponding custom kernel implementation in XLA (like cumsum does
# with CUB), XLA's TryOptimizeAssociativeScan pass will intercept these scans
# and expand them to the same reduce-window tree as if we emitted a
# reduce-window series directly here.
mlir.register_lowering(
    cumsum_p,
    partial(
        _cumred_gpu_lowering,
        windowed_reductions._reduce_window_sum,
        hlo.add,
        lax._get_sum_identity,
    ),
    platform='gpu',
)


### nd_loop, block_slice, and block_update

@dataclasses.dataclass(frozen=True)
class TpuPipelineParams:
  """TPU software-pipelining parameters for `lax.nd_loop`."""

  pipelined: bool = True
  buffering_level: int = 2
  async_pipeliner: bool = True
  pipeline_loop_carried_dus: bool = False
  immediate_revisiting: bool | None = None
  post_fusion_pipelined: bool = False
  scoped_vmem_limit_kib: int | None = None


def _tpu_attrs(params):
  if params is None:
    return {}, {}
  loop_attrs, body_attrs = {}, {}
  if params.pipelined:
    loop_attrs["xla_disable_while_loop_copies"] = "true"
    loop_attrs["xla_while_loop_async_pipelining_levels"] = str(
        params.buffering_level if params.async_pipeliner else 0)
    if params.pipeline_loop_carried_dus:
      loop_attrs["xla_pipeline_loop_carried_dus"] = "true"
    if params.immediate_revisiting is not None:
      loop_attrs["xla_while_loop_async_immediate_revisiting"] = (
          str(params.immediate_revisiting).lower())
    if params.post_fusion_pipelined:
      loop_attrs["xla_post_fusion_pipelined_loop"] = "true"
  if params.scoped_vmem_limit_kib is not None:
    body_attrs["scoped_vmem_limit_kib"] = str(params.scoped_vmem_limit_kib)
  return loop_attrs, body_attrs


def _canonicalize_grid(grid):
  sizes = tuple(_map(operator.index, grid if isinstance(grid, Sequence) else (grid,)))
  if min(sizes, default=0) < 0 or math.prod(sizes) > np.iinfo(np.int32).max:
    raise ValueError(f"Invalid grid: {grid!r}")
  return sizes


def _unravel(flat, grid):
  coords = []
  for n in reversed(grid[1:]):
    n = np.int32(max(n, 1))
    coords.append(lax.rem(flat, n))
    flat = lax.div(flat, n)
  return (*(flat,)[:len(grid)], *reversed(coords))


def _coerce_index(index):
  strong = [dtypes.dtype(i) for i in index if not dtypes.is_weakly_typed(i)]
  return [strong[0].type(i) if strong and type(i) is int else i for i in index]


def block_slice(src: Array | np.ndarray, block_shape: Sequence[int],
                index: Sequence[ArrayLike], *, revisits_tile: bool = True) -> Array:
  """Reads a tile of `src`, tagging `revisits_tile=False`."""
  out = slicing.dynamic_slice(src, _coerce_index(index), block_shape)
  if not revisits_tile:
    out = xla_metadata.set_xla_metadata(
        out, xla_while_loop_async_immediate_revisiting="false")
  return out


def block_update(dst: Array | np.ndarray, tile: ArrayLike,
                 index: Sequence[ArrayLike], *, disjoint: bool = True) -> Array:
  """Writes `tile` into `dst`, tagging `disjoint=True`."""
  out = slicing.dynamic_update_slice(dst, tile, _coerce_index(index))
  if disjoint:
    out = xla_metadata.set_xla_metadata(
        out, xla_disjoint_read_write_regions="true")
  return out


@api_boundary
def nd_loop(
    grid: int | Sequence[int],
    body_fun: Callable[..., Any] | None = None,
    init: Any = None,
    *,
    compiler_params: TpuPipelineParams | None = None) -> Any:
  """Runs `body_fun` over a static 0-based `grid` in row-major order.

  Works as a call or a decorator (when `body_fun` is omitted). When `init` is
  `None`, `body_fun(*coords)` returns `None` (for `Ref`-based bodies); otherwise
  `body_fun(*coords, carry)` threads and returns `carry`.
  """
  if body_fun is None:
    return partial(nd_loop, grid, init=init, compiler_params=compiler_params)
  grid_ = _canonicalize_grid(grid)
  loop_attrs, body_attrs = _tpu_attrs(compiler_params)
  trip_count = math.prod(grid_)
  outer_meta = xla_metadata_lib.current_xla_metadata() or {}

  def _run(use_tpu_attrs: bool) -> Any:
    @xla_metadata.clear_xla_metadata()
    @xla_metadata.set_xla_metadata(**outer_meta)
    def cond(state):
      return state[0] < np.int32(trip_count)

    @xla_metadata.clear_xla_metadata()
    @xla_metadata.set_xla_metadata(**{**outer_meta, **(body_attrs if use_tpu_attrs else {})})
    def step(state):
      flat, carry = state
      coords = _unravel(flat, grid_)
      next_carry = body_fun(*coords) if init is None else body_fun(*coords, carry)
      return flat + np.int32(1), next_carry

    merged_loop = {**outer_meta, **(loop_attrs if use_tpu_attrs else {})}
    with xla_metadata.clear_xla_metadata(), xla_metadata.set_xla_metadata(**merged_loop):
      _, out = while_loop(cond, step, (np.int32(0), init))
    return out

  if not loop_attrs and not body_attrs:
    return _run(False)
  return conditionals.platform_dependent(
      tpu=lambda: _run(True), default=lambda: _run(False))
