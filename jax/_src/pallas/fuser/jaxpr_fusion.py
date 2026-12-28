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

"""Fuses a function."""

from collections.abc import Iterable, Sequence
import functools

import jax
from jax._src import api_util
from jax._src import core as jax_core
from jax._src import flattree as ft
from jax._src import hijax
from jax._src import shard_map
from jax._src import source_info_util
from jax._src import tree_util
from jax._src import util
from jax._src.interpreters import partial_eval as pe
from jax._src.lax import lax as lax_internal
from jax._src.pallas.fuser import fusible_dtype
from jax._src.pallas.fuser import fusion as fusion_lib
from jax._src.pallas.fuser.fusible import disable_nested_fuse
from jax._src.pallas.fuser.fusible import Fusible
from jax._src.state import types as state_types
from jax._src.traceback_util import api_boundary


@functools.partial(api_boundary, repro_api_name="fuser.fuse")
def fuse(
    f=None,
    *,
    resolve_fusion_dtypes: bool = True,
    debug: bool = False,
    strict_mode: bool = True,
    static_argnums: int | Sequence[int] | None = None,
    static_argnames: str | Iterable[str] | None = None,
):
  """Fuses a function into a single fusible.

  There should be a single call to a :func:`fusible` inside the body of ``f``.
  ``fuse`` returns a transformed function that will fuse the surrounding
  computation into the fusible and invoke it. The fused function cannot take
  :class:`jax.ref.Ref` objects as arguments (it must close over refs instead).

  Args:
    f: The function to fuse.
    resolve_fusion_dtypes: (experimental) whether or not to resolve fusion
      dtypes (which don't correspond to physical dtypes)
    debug: Whether to print debug information.
    strict_mode: Whether to verify block index map equality in collisions during
      block spec propagations in output fusions (see :func:`pull_block_spec`).
    static_argnums: An optional int or collection of ints that specify which
      positional arguments to treat as static (compile-time constant).
    static_argnames: An optional string or collection of strings specifying
      which named arguments to treat as static (compile-time constant).

  Returns:
    A fused version of ``f``.
  """

  def decorator(f):
    sig = api_util.fun_signature(f)
    _, _, static_argnums_, static_argnames_ = api_util.resolve_argnums(
        f,
        sig,
        donate_argnums=None,
        donate_argnames=None,
        static_argnums=static_argnums,
        static_argnames=static_argnames,
    )

    @functools.wraps(f)
    def wrapper(*args, **kwargs):
      in_ft = ft.flatten_static_argnums_argnames(
          args, kwargs, static_argnums_, static_argnames_
      )
      flat_args = in_ft.vals
      debug_info = api_util.debug_info(
          "fuse",
          f,
          args,
          kwargs,
          static_argnums=static_argnums_,
          static_argnames=static_argnames_,
      )
      ref_arg = next((v for v in flat_args if isinstance(v, jax.ref.Ref)), None)
      if ref_arg is not None:
        raise NotImplementedError(
            f"Fused function {debug_info.func_src_info} was passed an argument "
            f"of type {ref_arg}.  Fused functions cannot take Refs as "
            "arguments -- they must close over such Refs, instead.")
      in_avals_ft = in_ft.map(jax_core.typeof)
      # Disable nested fuse so the outer fuse captures the full (unfused) jaxpr.
      with disable_nested_fuse(True):
        closed_jaxpr, out_avals_ft = pe.trace_to_jaxpr(
            f, in_avals_ft, debug_info
        )
      jaxpr = closed_jaxpr
      consts = closed_jaxpr.consts
      if debug:
        print("Jaxpr before fusion:")
        print(jaxpr)
      out_tree = out_avals_ft.tree
      fuse_fn = functools.partial(
          fuse_jaxpr, jaxpr, consts, strict_mode=strict_mode
      )
      if resolve_fusion_dtypes and (
          fusible_dtype.has_fusion_dtypes(jaxpr)
          or any(
              "jaxpr" not in e.params["_prim"].params
              for e in _fusible_eqns(jaxpr)
          )
      ):
        fuse_fn = fusible_dtype.physicalize(fuse_fn)
      out_flat = fuse_fn(*flat_args)
      return tree_util.tree_unflatten(out_tree, out_flat)

    @functools.wraps(f)
    def outer_wrapper(*args, **kwargs):
      if disable_nested_fuse.value:
        return f(*args, **kwargs)
      return wrapper(*args, **kwargs)

    return outer_wrapper

  if f is not None:
    return decorator(f)
  return decorator


def _construct_fusion_jaxpr(
    candidate_values, jaxpr: jax_core.Jaxpr, outvars, *invars, **kwargs
):
  flat_outvars, out_tree = tree_util.tree_flatten(outvars)
  flat_invars, in_tree = tree_util.tree_flatten((invars, kwargs))
  new_jaxpr_no_dce = jaxpr.replace(
      outvars=flat_outvars,
      constvars=jaxpr.constvars + jaxpr.invars,
      invars=flat_invars,
      debug_info=jaxpr.debug_info.with_unknown_names(),
      consts=tuple(candidate_values),
  )
  new_jaxpr, used_consts, used_invars = pe.dce_jaxpr_consts(
      new_jaxpr_no_dce,
      [True] * len(new_jaxpr_no_dce.outvars),
      instantiate=[False] * len(new_jaxpr_no_dce.constvars)
      + [True] * len(new_jaxpr_no_dce.invars),
  )
  assert all(used_invars), new_jaxpr_no_dce
  new_values = tuple(
      c for used, c in zip(used_consts, candidate_values, strict=True) if used
  )
  flat_in_type = [x.aval for x in flat_invars]
  in_type = tree_util.tree_unflatten(in_tree, flat_in_type)
  out_type = tree_util.tree_unflatten(
      out_tree,
      [x.aval for x in flat_outvars],
  )
  return new_jaxpr, new_values, in_type, out_type, out_tree


def construct_input_fusion(
    candidate_values, jaxpr: jax_core.Jaxpr, outvars
) -> fusion_lib.Fusion:
  new_jaxpr, new_values, in_type, out_type, out_tree = _construct_fusion_jaxpr(
      candidate_values, jaxpr, outvars,
  )

  def _fn():
    out_flat = jax_core.eval_jaxpr(new_jaxpr, new_values)
    return tree_util.tree_unflatten(out_tree, out_flat)

  return fusion_lib.Fusion(_fn, in_type, out_type)


_RO_EFFECTS = (state_types.ReadEffect, jax_core.NamedAxisEffect)
_WRITE_EFFECTS = (state_types.WriteEffect, state_types.AccumEffect)


def _ref_rw(
    eqn: jax_core.JaxprEqn, ref_ids: dict[jax_core.Var, int]
) -> tuple[set[int], set[int]]:
  reads, writes = set(), set()
  for e in eqn.effects:
    if isinstance(e, state_types.ReadEffect):
      reads.add(ref_ids[e.input])
    elif isinstance(e, _WRITE_EFFECTS):
      writes.add(ref_ids[e.input])
  return reads, writes


def _construct_output_permutation(
    used: list[tuple[bool, ...]],
) -> list[int]:
  order = []
  for u in used:
    true_vals = [i for i in range(len(u)) if u[i]]
    order.extend(true_vals)
  return [order.index(i) for i in range(len(order))]


def _check_output_fusion_inputs(in_type, args, kwargs):
  actual = (
      args[0]
      if len(args) == 1 and not kwargs
      else (args if not kwargs else (args, kwargs))
  )
  expected_flat, expected_tree = tree_util.tree_flatten(in_type)
  actual_flat, actual_tree = tree_util.tree_flatten(actual)
  if actual_tree != expected_tree or not all(
      jax_core.typematch(expected, jax_core.typeof(arg))
      for expected, arg in zip(expected_flat, actual_flat, strict=True)
  ):
    raise TypeError(
        f"Fusible `out_type` mismatch: declared {in_type}, got "
        f"{tree_util.tree_map(jax_core.typeof, actual)}."
    )


def _construct_output_fusions(
    candidate_values,
    jaxpr_out_src,
    dep_outvars,
    fusion_eqn_outvars,  # Flat list of vars output by the fusible eqn
    fusion_eqn_out_tree,  # Tree structure of the fusible eqn outputs
    output_fusion_prefix,  # Pytree defining output groups
    *,
    strict_mode: bool = True,
    check_in_type: bool = False,
):
  # 1. Create jaxpr_out: represents computation *after* the fusible
  #    Inputs: fusion_eqn_outvars
  #    Outputs: dep_outvars
  unflat_fusible_outvars = jax.tree.unflatten(
      fusion_eqn_out_tree, fusion_eqn_outvars
  )
  jaxpr_out, all_values, _, _, _ = _construct_fusion_jaxpr(
      candidate_values,
      jaxpr_out_src,
      dep_outvars,
      unflat_fusible_outvars,
  )

  # 2. Group fusible outputs and verify disjointness across groups
  partial_flat = jax.tree.structure(output_fusion_prefix).flatten_up_to(
      unflat_fusible_outvars
  )
  if sum(bool(jax.tree.leaves(g)) for g in partial_flat) > 1:
    if any(
        e is lax_internal.no_dce_effect or isinstance(e, _WRITE_EFFECTS)
        for e in jaxpr_out.effects
    ):
      raise ValueError(
          "Multiple output fusions are not currently supported for fusions"
          " with Ref writes or non-DCEable epilogue effects."
      )
    n_out = len(dep_outvars)
    used_in = [
        pe.dce_jaxpr(jaxpr_out, [j == i for j in range(n_out)])[1]
        for i in range(n_out)
    ]
    downstream_outputs_used_masks = [
        tuple(any(u and v in gv for u, v in zip(ui, jaxpr_out.invars))
              for ui in used_in)
        for gv in (set(jax.tree.leaves(g)) for g in partial_flat)
    ]
    if any(sum(col) > 1 for col in zip(*downstream_outputs_used_masks)):
      raise ValueError(
          "Outputs must be disjoint in order to use separate output fusions")
  else:
    downstream_outputs_used_masks = [
        (bool(jax.tree.leaves(g)),) * len(dep_outvars) for g in partial_flat
    ]

  # 3. Construct output permutation needed to restore original output order
  output_permutation = _construct_output_permutation(
      downstream_outputs_used_masks
  )

  # Construct fusions for each group by DCEing the jaxpr_out
  output_fusions: list[fusion_lib.Fusion | None] = []
  for outvars_group, downstream_used_mask in zip(
      partial_flat, downstream_outputs_used_masks, strict=True
  ):
    flat_group_vars = tree_util.tree_leaves(outvars_group)
    if not flat_group_vars:
      output_fusions.append(None)
      continue

    used_jaxpr_invars = [False] * len(all_values) + [
        v in flat_group_vars for v in jaxpr_out.invars
    ]
    jaxpr_out_for_group, used_consts, _ = pe.dce_jaxpr_consts(
        jaxpr_out, downstream_used_mask, instantiate=used_jaxpr_invars
    )
    values_for_jaxpr = tuple(
        c for used, c in zip(used_consts, all_values, strict=True) if used
    )

    if (
        not jaxpr_out_for_group.eqns
        and jaxpr_out_for_group.outvars == jaxpr_out_for_group.invars
    ):
      output_fusions.append(None)
      continue

    in_type = jax.tree.map(lambda x: x.aval, outvars_group)
    out_type = tuple(v.aval for v in jaxpr_out_for_group.outvars)

    def _fn(jaxpr, vals, expected_in_type, *args, **kwargs):
      if check_in_type:
        _check_output_fusion_inputs(expected_in_type, args, kwargs)
      flat_args, _ = tree_util.tree_flatten((args, kwargs))
      out_flat = jax_core.eval_jaxpr(jaxpr, vals, *flat_args)
      return tuple(out_flat)

    fn = functools.partial(
        _fn, jaxpr_out_for_group, values_for_jaxpr, in_type
    )
    fusion = fusion_lib.Fusion(
        fn,
        (in_type, {}),
        out_type,
        strict_mode=strict_mode,
    )
    output_fusions.append(fusion)

  return (
      tree_util.tree_unflatten(
          tree_util.tree_structure(output_fusion_prefix), output_fusions
      ),
      output_permutation,
  )


def _is_fusible_eqn(eqn: jax_core.JaxprEqn) -> bool:
  return eqn.primitive is hijax.call_hi_primitive_p and isinstance(
      eqn.params.get("_prim"), Fusible
  )


def _fusible_eqns(jaxpr: jax_core.Jaxpr) -> list[jax_core.JaxprEqn]:
  return [
      found
      for eqn in jaxpr.eqns
      for found in (
          _fusible_eqns(eqn.params["jaxpr"])
          if eqn.primitive is shard_map.shard_map_p
          else ([eqn] if _is_fusible_eqn(eqn) else ())
      )
  ]


def fuse_jaxpr(
    jaxpr: jax_core.Jaxpr, consts, *args, strict_mode: bool = True,
):
  match _fusible_eqns(jaxpr):
    case []:
      raise ValueError("No fusible found")
    case [_]:
      pass
    case eqns:
      call_sites = "\n  ".join(
          source_info_util.summarize(eqn.source_info) for eqn in eqns
      )
      raise ValueError(
          "Only a single fusible is allowed in a fused function, but found"
          f" {len(eqns)} at:\n  {call_sites}"
      )

  fusion_eqn_index = next(
      (i for i, eqn in enumerate(jaxpr.eqns) if _is_fusible_eqn(eqn)), None
  )
  if fusion_eqn_index is None:
    # The fusible is inside a `shard_map`. Imported here because
    # `shard_map_fusion` depends on this module.
    from jax._src.pallas.fuser import shard_map_fusion

    return shard_map_fusion.fuse_shard_map_jaxpr(
        jaxpr, consts, args, strict_mode=strict_mode
    )
  fusion_eqn = jaxpr.eqns[fusion_eqn_index]
  fusible: Fusible = fusion_eqn.params["_prim"]
  pre_eqns = jaxpr.eqns[:fusion_eqn_index]
  post_eqns = jaxpr.eqns[fusion_eqn_index + 1 :]
  if any(isinstance(v.aval, state_types.AbstractRef)
         for e in jaxpr.eqns for v in e.outvars):
    raise NotImplementedError(
        "Equations producing Refs inside fuser.fuse are not supported.")
  ref_ids = {
      v: id(val) for v, val in zip(jaxpr.constvars, consts, strict=True)
      if isinstance(v.aval, state_types.AbstractRef)
  }
  f_reads, f_writes = _ref_rw(fusion_eqn, ref_ids)
  epi_effs = (*_RO_EFFECTS, *_WRITE_EFFECTS)

  def _check_non_epilogue(eqn: jax_core.JaxprEqn, where: str) -> set[int]:
    reads, writes = _ref_rw(eqn, ref_ids)
    if writes:
      raise ValueError(
          "A write to a Ref in a fusion must depend on an output of the fusible"
      )
    if not all(isinstance(e, _RO_EFFECTS) for e in eqn.effects):
      raise ValueError(f"Side effects {where} are not supported.")
    return reads

  for eqn in pre_eqns:
    if _check_non_epilogue(eqn, "before the fusible") & f_writes:
      raise ValueError("Cannot read a Ref before a fusible that mutates it.")

  if post_eqns:
    # DCE post_eqns so higher-order ops like jit_p drop unused fusible deps.
    post_invars = [
        *jaxpr.invars, *(v for e in pre_eqns for v in e.outvars),
        *fusion_eqn.outvars,
    ]
    post_eqns = pe.dce_jaxpr(
        jaxpr.replace(
            eqns=post_eqns, invars=post_invars,
            effects=jax_core.join_effects(*(e.effects for e in post_eqns)),
            debug_info=jaxpr.debug_info.with_unknown_names(),
        ),
        [True] * len(jaxpr.outvars), instantiate=True,
    )[0].eqns

  dep_vars = set(fusion_eqn.outvars)
  # Derived from reading a fusible-written Ref; valid after fusible, illegal
  # inside the per-block epilogue.
  post_write_vars: set[jax_core.Var] = set()
  post_indep: list[jax_core.JaxprEqn] = []
  epilogue_writes: set[int] = set()
  epilogue_no_dce = False
  for eqn in post_eqns:
    in_vars = {v for v in eqn.invars if isinstance(v, jax_core.Var)}
    uses_post_write = bool(in_vars & post_write_vars)
    if in_vars & dep_vars:
      reads, writes = _ref_rw(eqn, ref_ids)
      if not all(e is lax_internal.no_dce_effect or isinstance(e, epi_effs)
                 for e in eqn.effects):
        raise ValueError("Side effects in the epilogue are not supported.")
      if (writes & (f_reads | f_writes)
          or reads & f_writes or uses_post_write):
        raise ValueError(
            "Cannot fuse an epilogue that accesses a Ref touched by the"
            " fusible.")
      dep_vars.update(eqn.outvars)
      epilogue_writes |= writes
      epilogue_no_dce |= lax_internal.no_dce_effect in eqn.effects
    else:
      reads = _check_non_epilogue(eqn, "outside the epilogue")
      post_indep.append(eqn)
      if (reads & f_writes) or uses_post_write:
        post_write_vars.update(eqn.outvars)

  uses_fusible = [
      isinstance(v, jax_core.Var) and v in dep_vars for v in jaxpr.outvars
  ]
  indep_outvars, dep_outvars = util.partition_list(uses_fusible, jaxpr.outvars)
  candidate_values = [*consts, *args]

  indep_jaxpr = None
  if indep_outvars:
    indep_jaxpr, _ = pe.dce_jaxpr(
        jaxpr.replace(
            eqns=pre_eqns + post_indep, outvars=indep_outvars,
            debug_info=jaxpr.debug_info.with_unknown_names(),
        ),
        [True] * len(indep_outvars), instantiate=True,
    )
    if any(_ref_rw(e, ref_ids)[0] & epilogue_writes for e in indep_jaxpr.eqns):
      raise ValueError(
          "Cannot return a Ref read across an epilogue write to that Ref."
      )

  def _eval_indep():
    return ([] if indep_jaxpr is None
            else jax_core.eval_jaxpr(indep_jaxpr, consts, *args))

  if not (dep_outvars or fusion_eqn.effects
          or epilogue_writes or epilogue_no_dce):
    return _eval_indep()

  # Construct fusions for non-constant inputs to the fusible.
  pre_jaxpr = jaxpr.replace(eqns=pre_eqns)
  in_fusions = tree_util.tree_unflatten(fusible.args_tree, [
      construct_input_fusion(candidate_values, pre_jaxpr, var)
      for var in fusion_eqn.invars[fusible.num_consts :]
  ])
  is_lazy = "jaxpr" not in fusible.params
  output_fusions, output_permutation = _construct_output_fusions(
      candidate_values, jaxpr.replace(eqns=pre_eqns + post_eqns), dep_outvars,
      fusion_eqn.outvars, fusible.out_tree, fusible.output_fusion_prefix,
      strict_mode=strict_mode,
      check_in_type=is_lazy,
  )
  raw_out = fusible.func(*in_fusions, output_fusions)
  flat_out = jax.tree.leaves(raw_out)
  if is_lazy:
    prefix_tree = tree_util.tree_structure(fusible.output_fusion_prefix)
    try:
      raw_groups = prefix_tree.flatten_up_to(raw_out)
    except ValueError as e:
      raise TypeError(
          f"Fusible `out_type` mismatch: output structure {raw_out} does not "
          f"match `output_fusion_prefix` {fusible.output_fusion_prefix}."
      ) from e
    for of, raw_group, expected_group in zip(
        prefix_tree.flatten_up_to(output_fusions),
        raw_groups,
        prefix_tree.flatten_up_to(fusible.out_aval),
        strict=True,
    ):
      if of is None and tree_util.tree_structure(
          raw_group
      ) != tree_util.tree_structure(expected_group):
        raise TypeError(
            f"Fusible `out_type` mismatch: declared {fusible.out_aval}, got "
            f"{tree_util.tree_map(jax_core.typeof, raw_out)}."
        )
    if len(flat_out) != len(output_permutation):
      raise TypeError(
          "Fusible `out_type` mismatch: expected "
          f"{len(output_permutation)} output leaves, got {len(flat_out)}."
      )
    dep_outs = [flat_out[i] for i in output_permutation]
    for expected_var, out in zip(dep_outvars, dep_outs, strict=True):
      actual_aval = jax_core.typeof(out)
      if not jax_core.typematch(expected_var.aval, actual_aval):
        raise TypeError(
            f"Fusible `out_type` mismatch: expected {expected_var.aval}, got "
            f"{actual_aval}."
        )
  else:
    dep_outs = [flat_out[i] for i in output_permutation]
    assert len(dep_outs) == len(dep_outvars), (len(dep_outs), len(dep_outvars))
  return util.merge_lists(uses_fusible, _eval_indep(), dep_outs)
