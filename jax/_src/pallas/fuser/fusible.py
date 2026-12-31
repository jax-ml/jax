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

"""Fusible primitive."""
from functools import cached_property, partial
from typing import Any, Callable

import jax
from jax._src import api_util
from jax._src import config
from jax._src import core as jax_core
from jax._src import flattree as ft
from jax._src import hijax
from jax._src import tree_util
from jax._src.interpreters import ad
from jax._src.interpreters import partial_eval as pe
from jax._src.lax.control_flow.loops import eval_jaxpr_p
from jax._src.pallas.fuser import fusible_dtype
from jax._src.pallas.fuser import fusion as fusion_lib
from jax._src.state import types as state_types
from jax._src.traceback_util import api_boundary


disable_nested_fuse = config.State[bool](
    "pallas_fuser_disable_nested_fuse",
    False,
    "Prevents nested fuse calls from fusing.",
    include_in_jit_key=True,
    include_in_trace_context=True,
)


class Fusible(hijax.HiPrim):
  output_fusion_prefix: Any
  func: Callable
  num_consts: int
  args_tree: tree_util.PyTreeDef

  def __init__(
      self,
      jaxpr: jax_core.Jaxpr | None,
      in_avals,
      out_aval,
      output_fusion_prefix,
      func,
      num_consts,
      args_tree,
  ):
    assert jaxpr is None or isinstance(jaxpr, jax_core.Jaxpr)
    assert jaxpr is not None or num_consts == 0

    self.in_avals = tuple(in_avals)
    self.out_aval = out_aval
    self.params = {
        "output_fusion_prefix": output_fusion_prefix,
        "func": func,
        "num_consts": num_consts,
        "args_tree": args_tree,
    }
    if jaxpr is not None:
      self.params["jaxpr"] = jaxpr
      self.effects = frozenset(jax_core.positional_effects(jaxpr))
    super().__init__()

  @cached_property
  def jaxpr(self) -> jax_core.Jaxpr:
    args_avals = tree_util.tree_unflatten(
        self.args_tree, self.in_avals[self.num_consts :]
    )
    jaxpr, out_avals_ft = _trace_trivial(
        self.func,
        self.output_fusion_prefix,
        ft.flatten_args(*args_avals),
        args_avals,
    )
    if any(isinstance(c, jax_core.Tracer) for c in jaxpr.consts):
      raise ValueError(
          "A `fusible` with `out_type` cannot capture traced JAX values from "
          "an enclosing scope when it is not fused by `fuser.fuse` (for "
          "example, when transformed by `jax.grad` or `jax.jvp`). Pass those "
          "values as explicit arguments to the `fusible` function, or omit "
          "`out_type`."
      )
    if out_avals_ft.tree != self.out_tree or not all(
        jax_core.typematch(expected, actual)
        for expected, actual in zip(
            self.out_avals_flat, out_avals_ft.vals, strict=True
        )
    ):
      raise TypeError(
          f"Fusible `out_type` mismatch: declared {self.out_aval}, got "
          f"{out_avals_ft.unflatten()}."
      )
    return jaxpr

  def inline(self, *consts_and_args):
    args_flat = tree_util.tree_leaves(consts_and_args)
    out_flat = eval_jaxpr_p.bind(*args_flat, call_jaxpr=self.jaxpr)
    return tree_util.tree_unflatten(self.out_tree, out_flat)

  expand = inline

  def vjp_fwd(self, in_nzs, *args):
    out, vjp_fun = jax.vjp(self.inline, *args)
    return out, vjp_fun

  def vjp_bwd(self, vjp_fun, outgrad, *arg_accums):
    vjp_fun.with_refs(*arg_accums)(outgrad)

  def jvp(self, primals, tangents):
    ps_ft = ft.flatten(primals)
    ts_ft = ft.flatten(tangents, is_leaf=lambda x: isinstance(x, ad.Zero))
    out_primals, out_tangents = ad.jvp(
        self.expand, ps_ft, ts_ft, instantiate=False
    )
    return out_primals.unflatten(), out_tangents.unflatten()

  def batch(self, axis_data, args, dims):
    if axis_data.size != 1:
      raise NotImplementedError("Fusible does not support non-trivial batching")

    def unbatch_leaf(a, d):
      if d is None:
        return a
      return jax.lax.squeeze(a, (d,))

    unbatched_args = tree_util.tree_map(unbatch_leaf, args, dims)
    out_unbatched = self(*unbatched_args)

    def batch_leaf(o):
      return o[None]

    out = tree_util.tree_map(batch_leaf, out_unbatched)
    out_dims = tree_util.tree_map(lambda _: 0, self.out_aval)

    return out, out_dims

  def physicalize(self, ctx, *args):
    del ctx
    jaxpr = self.jaxpr
    if self.num_consts:
      jaxpr = jaxpr.with_consts(args[: self.num_consts])
    new_jaxpr = fusible_dtype.physicalize_closed_jaxpr(jaxpr)

    const_avals = tuple(map(jax_core.typeof, new_jaxpr.consts))
    flat_avals = tree_util.tree_map(jax_core.typeof, args[self.num_consts :])

    out_avals_flat = [v.aval for v in new_jaxpr.outvars]
    _, out_tree = tree_util.tree_flatten(self.out_aval)
    new_out_aval = tree_util.tree_unflatten(out_tree, out_avals_flat)

    new_jaxpr, consts = pe.separate_consts(new_jaxpr)

    new_prim = Fusible(
        jaxpr=new_jaxpr,
        in_avals=const_avals + flat_avals,
        out_aval=new_out_aval,
        output_fusion_prefix=self.output_fusion_prefix,
        func=self.func,
        num_consts=len(consts),
        args_tree=self.args_tree,
    )
    out = new_prim(*consts, *args[self.num_consts :])
    return jax.tree.leaves(out)


def _make_trivial_fusion(x: jax.Array) -> fusion_lib.Fusion:
  return fusion_lib.Fusion(
      func=lambda: x,
      in_type=((), {}),
      out_type=jax.typeof(x),
  )


def _trace_trivial(
    func: Callable,
    output_fusion_prefix: Any,
    in_avals_ft: ft.FlatTree,
    debug_args: tuple[Any, ...],
) -> tuple[jax_core.Jaxpr, ft.FlatTree]:
  def wrapped(*args):
    in_fusions = tree_util.tree_map(_make_trivial_fusion, args)
    output_fusions = tree_util.tree_unflatten(
        tree_util.tree_structure(output_fusion_prefix),
        [None] * len(tree_util.tree_leaves(output_fusion_prefix)),
    )
    return func(*in_fusions, output_fusions)

  debug_info = api_util.debug_info("fusible", wrapped, debug_args, {})
  # Trace with nested fusion enabled, like the retrace in `fuse_jaxpr`, so
  # both traces share the jit trace cache. An enclosing `fuse` disables
  # nested fusion only to find this fusible, which already exists.
  with disable_nested_fuse(False):
    return pe.trace_to_jaxpr(wrapped, in_avals_ft, debug_info)


def _convert_out_type_to_aval(x: Any) -> jax_core.AbstractValue:
  if isinstance(x, jax_core.ShapeDtypeStruct):
    if config._check_vma.value:
      if x.manual_axis_type is None:
        raise ValueError(
            "When `check_vma=True` on `jax.shard_map`, `manual_axis_type` on"
            " `jax.ShapeDtypeStruct` must not be `None`. Please specify how"
            " the output should be varying across mesh axes using the"
            " `manual_axis_type` argument of `jax.ShapeDtypeStruct` or set"
            " `check_vma=False` on `jax.shard_map`."
        )
    elif x.manual_axis_type is not None:
      x = x.update(manual_axis_type=None)
    if x.sharding is None:
      x = x.update(sharding=jax_core.get_cur_mesh_sharding())
  return jax_core.shaped_abstractify(x)


@partial(api_boundary, repro_api_name="fuser.fusible")
def fusible(
    f=None,
    *,
    output_fusion_prefix: Any = True,
    out_type: Any = None,
):
  """Marks a kernel wrapper as a fusible, so :func:`fuse` can fuse ops into it.

  Args:
    f: The fusible kernel function to decorate. It is called as
      ``f(*in_fusions, out_fusions, **kwargs)``:

      - ``in_fusions`` mirror the positional arguments, with each array
        replaced by a :class:`Fusion` that computes it. This lets the kernel
        run the ops that produce its inputs (the input fusions) block by block.
      - ``out_fusions`` are the ops applied to ``f``'s results (the output
        fusions), grouped as described by ``output_fusion_prefix``. A group
        with no ops after it gets ``None``.
      - ``kwargs`` are passed through unchanged, as static values.

      Outside of :func:`fuse`, each input fusion just returns its array and
      all output fusions are ``None``.
    output_fusion_prefix: How the results of ``f`` are split into output
      fusions. Its tree structure must be a prefix of the structure of ``f``'s
      results, and each leaf gets its own output fusion that takes the
      matching part of the results; leaf values are ignored. The default
      gives a single output fusion for all results.

      For example, if ``f`` returns ``(x, y)``, passing ``(True, True)`` gives
      ``out_fusions = (x_fusion, y_fusion)``, so the kernel can apply the ops
      that follow ``x`` and ``y`` separately. Each output of the fused function
      must then depend on only one group; e.g. returning ``x + y`` is an
      error.
    out_type: Optional output type specification for pure fusibles, as a PyTree
      of :class:`jax.ShapeDtypeStruct` or :class:`jax.core.AbstractValue`. When
      provided inside :func:`fuse`, tracing ``f`` with trivial fusions is
      deferred and skipped during fusion. Omit ``out_type`` if ``f`` has side
      effects, mutates a closed-over :class:`jax.ref.Ref`, or captures traced
      JAX values from an enclosing scope and may run without being fused.
  """

  def decorator(f):
    def wrapper(*args, **kwargs):
      f_bound = partial(f, **kwargs) if kwargs else f
      args_ft = ft.flatten(args)
      args_avals = tree_util.tree_map(jax_core.typeof, args)
      in_avals_ft = ft.flatten_args(*args_avals)
      if (
          disable_nested_fuse.value
          and out_type is not None
          and not any(
              isinstance(a, state_types.AbstractRef) for a in in_avals_ft.vals
          )
      ):
        out_aval = tree_util.tree_map(_convert_out_type_to_aval, out_type)
        tree_util.tree_structure(output_fusion_prefix).flatten_up_to(out_aval)
        jaxpr, consts = None, ()
      else:
        jaxpr, out_avals_ft = _trace_trivial(
            f_bound, output_fusion_prefix, in_avals_ft, args
        )
        jaxpr, consts = pe.separate_consts(jaxpr)
        out_aval = out_avals_ft.unflatten()
      prim = Fusible(
          jaxpr=jaxpr,
          in_avals=(*map(jax_core.typeof, consts), *in_avals_ft.vals),
          out_aval=out_aval,
          output_fusion_prefix=output_fusion_prefix,
          func=f_bound,
          num_consts=len(consts),
          args_tree=args_ft.tree,
      )
      return prim(*consts, *args_ft.vals)

    return wrapper

  if f is not None:
    return decorator(f)
  return decorator
