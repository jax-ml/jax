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

# pyrefly: ignore-errors

# TODO(sharadmv): Enable type checking.
#
# The vast majority of type errors are due to ``block_spec.index_map`` and
# ``block_spec.block_shape`` being optional.

"""Utilities for pull block specs through a fusion."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import contextlib
import dataclasses
import enum
import functools
import threading
from typing import Any, NamedTuple, Protocol, cast

from jax._src import ad_util
from jax._src import api
from jax._src import checkify
from jax._src import config
from jax._src import core
from jax._src import custom_derivatives
from jax._src import flattree as ft
from jax._src import hijax
from jax._src import linear_util as lu
from jax._src import mesh as mesh_lib
from jax._src import numpy as jnp
from jax._src import pjit
from jax._src import sharding as jax_sharding
from jax._src import source_info_util
from jax._src import tree
from jax._src import tree_util
from jax._src import typing
from jax._src import util
from jax._src.interpreters import partial_eval as pe
from jax._src.lax import lax
from jax._src.lax import slicing
from jax._src.pallas import core as pallas_core
from jax._src.pallas import primitives as pallas_primitives
from jax._src.pallas import utils as pallas_utils
from jax._src.pallas.fuser import fuser_utils
from jax._src.random import core as random
from jax._src.random import prng
from jax._src.state import indexing
from jax._src.state import primitives as state_primitives
from jax._src.state import types as state_types
from jax._src.traceback_util import api_boundary
import numpy as np


type ShapedAbstractValue = pallas_utils.ShapedAbstractValue
type ExtraIndexMaps = Mapping[str, Callable[..., int | typing.Array]]


pull_block_spec_rules: dict[core.Primitive, PullBlockSpecRuleFn] = {}
stateful_primitives: set[core.Primitive] = {
    slicing.dynamic_update_slice_p,
}


def _null_block_index_trafo(*block_indices):
  del block_indices
  return None


@dataclasses.dataclass
class BlockIndexTransform:
  block_shape: Sequence[pallas_core.BlockDim | int | None] | None
  block_index_transform: Callable[..., Any] = _null_block_index_trafo
  # NOTE(levskaya): for "terminal" transforms to mark MemorySpace.KEY
  # there are no propagation rules for this.
  memory_space: Any | None = dataclasses.field(kw_only=True, default=None)
  # This value must be propagated to the output BlockSpec.
  pipeline_mode: pallas_core.Buffered | None = dataclasses.field(
      kw_only=True, default=None)

  def replace(self, **kwargs):
    return dataclasses.replace(self, **kwargs)


def _select_block_indices(i):
  def block_transform(*block_indices):
    return block_indices[i]
  return block_transform


def _init_block_transforms(
    block_specs: tuple[pallas_core.BlockSpec, ...],
    block_idxs_avals: tuple[Any, ...],
) -> tuple[BlockIndexTransform | None, ...]:
  out = []

  equivalent_bs_argnums = []
  for i, bs in enumerate(block_specs):
    for j, equiv_idx in enumerate(equivalent_bs_argnums):
      # Equal specs on different output shapes can fold different single-block
      # dims to 0.
      if (
          _block_specs_equal(bs, block_specs[equiv_idx])
          and block_idxs_avals[i] == block_idxs_avals[equiv_idx]
      ):
        equivalent_bs_argnums.append(equiv_idx)
        break
    else:
      equivalent_bs_argnums.append(i)

  for i, bs in enumerate(block_specs):
    if bs is pallas_core.no_block_spec:
      out.append(None)
    else:
      out.append(
          BlockIndexTransform(
              block_shape=bs.block_shape,
              block_index_transform=_select_block_indices(
                  equivalent_bs_argnums[i]
              ),
              memory_space=bs.memory_space,
              pipeline_mode=bs.pipeline_mode,
          )
      )
  return tuple(out)


def _eval_block_spec_index_map(
    bs: pallas_core.BlockSpec | pallas_core.NoBlockSpec, args
):
  if bs is pallas_core.no_block_spec or bs.block_shape is None:
    return None
  if bs.index_map is None:
    return (0,) * len(bs.block_shape)
  return bs.index_map(*args)


def _apply_block_transform(
    block_specs: tuple[pallas_core.BlockSpec, ...],
    block_index_transform: BlockIndexTransform | None,
) -> pallas_core.BlockSpec | pallas_core.NoBlockSpec:

  def make_new_idx_map(block_index_transform):
    if block_index_transform.block_shape is None:
      return None

    def new_idx_map(*args):
      # Cache by id so duplicate specs (e.g. primal + tangent outputs)
      # evaluate effectful index maps (like checkify.check) once.
      cache: dict[int, Any] = {}
      block_indices = []
      for bs in block_specs:
        key = id(bs)
        if key not in cache:
          cache[key] = _eval_block_spec_index_map(bs, args)
        block_indices.append(cache[key])
      return block_index_transform.block_index_transform(*block_indices)

    return new_idx_map

  if block_index_transform is None:
    return pallas_core.no_block_spec
  valid_block_specs = [
      bs for bs in block_specs if bs is not pallas_core.no_block_spec
  ]
  assert len(valid_block_specs) >= 1
  return valid_block_specs[0].replace(
      block_shape=block_index_transform.block_shape,
      index_map=make_new_idx_map(block_index_transform),
      memory_space=block_index_transform.memory_space,
      pipeline_mode=block_index_transform.pipeline_mode,
  )


@dataclasses.dataclass
class PullRuleContext:
  prim: core.Primitive
  avals_in: tuple[ShapedAbstractValue, ...]
  avals_out: tuple[ShapedAbstractValue, ...]
  invars: tuple[core.Atom, ...]
  out_usages: tuple[set[Usage], ...]
  block_idxs_avals: tuple[Any, ...]
  scalar_prefetch_avals: tuple[ShapedAbstractValue, ...]
  scalar_prefetch_fn: Any = dataclasses.field(default=None, init=False)
  strict_mode: bool = True
  grid_len: int | None = None
  extra_index_maps: ExtraIndexMaps = dataclasses.field(default_factory=dict)
  constvars: frozenset[core.Var] = frozenset()


@dataclasses.dataclass
class PushRuleContext:
  prim: core.Primitive
  avals_in: tuple[ShapedAbstractValue, ...]
  avals_out: tuple[ShapedAbstractValue, ...]
  invars: tuple[core.Atom, ...]
  scalar_prefetch_fn: Any = dataclasses.field(default=None, init=False)
  strict_mode: bool = True


@functools.partial(api_boundary, repro_api_name="fuser.make_scalar_prefetch_handler")
def make_scalar_prefetch_handler(*args):
  """Selects one fusion's scalar prefetch values from a kernel's shared ones.

  When a kernel has several fusions, it typically passes all of their scalar
  prefetch values together as a single nested structure. The handler tells
  each fusion where to find its own. For example, if the kernel's scalar
  prefetch arguments are ``(x_scalars, y_scalars)``, pass
  ``scalar_prefetch_handler=make_scalar_prefetch_handler(1)`` when pulling
  block specs for ``y``'s fusion.

  Args:
    *args: The indices to follow, one level at a time, to reach this fusion's
      values.
  """
  def scalar_prefetch_getter(*sp_inputs):
    result = sp_inputs
    for i in args:
      result = result[i]
    return result

  return scalar_prefetch_getter


def _identity_scalar_prefetch_handler(*scalar_prefetch):
  return scalar_prefetch


def _is_squeezed(dim: pallas_core.BlockDim | int | None) -> bool:
  return dim is None or isinstance(dim, pallas_core.Squeezed)


def _ref_block_shape(
    block_shape: Sequence[pallas_core.BlockDim | int | None],
) -> tuple[int, ...]:
  return pallas_core._get_ref_block_shape(
      pallas_core._canonicalize_block_shape(block_shape)
  )


def _ref_block_axis(
    block_shape: Sequence[pallas_core.BlockDim | int | None], axis: int
) -> int:
  return axis - sum(map(_is_squeezed, block_shape[:axis]))


@dataclasses.dataclass
class UsageRuleContext:
  prim: core.Primitive
  avals_in: tuple[ShapedAbstractValue, ...]
  avals_out: tuple[ShapedAbstractValue, ...]
  prefetchable_in: tuple[bool, ...]


def _is_scalar_array_aval(aval: core.AbstractValue) -> bool:
  return (
      isinstance(aval, core.ShapedArray)
      and not aval.shape
      and (jnp.issubdtype(aval.dtype, jnp.number) or aval.dtype == jnp.bool_)
  )


def compute_usage(
    jaxpr: core.Jaxpr,
    jaxpr_out_usages,
    *,
    prefetchable_invars: set[core.Var] | None = None,
):
  # TODO(sharadmv): maybe simplify this by only identifying scalar prefetch
  # and then DCEing it out.
  # Vars derivable solely from scalar constvars or literals can be hoisted as
  # SCALAR_PREFETCH; vars depending on fusion invars or non-scalar arrays must
  # stay REGULAR.
  prefetchable: set[core.Var] = {
      v for v in jaxpr.constvars if _is_scalar_array_aval(v.aval)
  }
  if prefetchable_invars:
    prefetchable |= prefetchable_invars
  for eqn in jaxpr.eqns:
    if (
        not eqn.effects
        and all(
            isinstance(v, core.Literal) or v in prefetchable for v in eqn.invars
        )
        and all(_is_scalar_array_aval(v.aval) for v in eqn.outvars)
        and all(not sub.constvars for sub in core.jaxprs_in_params(eqn.params))
    ):
      prefetchable.update(eqn.outvars)

  usage_env: dict[core.Atom, set[Usage]] = {}

  def read_usage_env(atom: core.Atom) -> set[Usage]:
    assert not isinstance(atom, core.Literal)
    return usage_env.get(atom, set())

  def write_usage_env(atom: core.Atom, usage: set[Usage]):
    if isinstance(atom, core.Literal):
      return
    if atom not in usage_env:
      usage_env[atom] = set()
    usage_env[atom] |= usage

  util.foreach(write_usage_env, jaxpr.outvars, jaxpr_out_usages)

  for eqn in reversed(jaxpr.eqns):
    out_usages = util.safe_map(read_usage_env, eqn.outvars)
    rule = usage_rules.get(eqn.primitive, None)
    if rule:
      usage_rule_ctx = UsageRuleContext(
          prim=eqn.primitive,
          avals_in=tuple(v.aval for v in eqn.invars),
          avals_out=tuple(v.aval for v in eqn.outvars),
          prefetchable_in=tuple(
              isinstance(v, core.Literal) or v in prefetchable
              for v in eqn.invars
          ),
      )
      if eqn.primitive.multiple_results:
        in_usages = rule(usage_rule_ctx, out_usages, **eqn.params)
      else:
        in_usages = rule(usage_rule_ctx, out_usages[0], **eqn.params)
    else:
      # Usages are forwarded
      all_usages = set().union(*out_usages)
      in_usages = [all_usages] * len(eqn.invars)
    util.foreach(write_usage_env, eqn.invars, in_usages)
  return read_usage_env


def _nested_call_usage_env(jaxpr: core.Jaxpr, jaxpr_out_usages):
  # ``SCALAR_PREFETCH`` vars must depend only on ``constvars``, but a call
  # receives all inputs via ``invars``, so collapse live usage to ``REGULAR``.
  raw_usage_env = compute_usage(jaxpr, jaxpr_out_usages)
  return lambda v: {Usage.REGULAR} if raw_usage_env(v) else set()


@dataclasses.dataclass(frozen=True)
class KernelEvalContext:
  prim: core.Primitive
  scalar_prefetch: Any | None
  program_ids: tuple[int | typing.Array, ...]
  avals_in: tuple[ShapedAbstractValue, ...]
  avals_out: tuple[ShapedAbstractValue, ...]
  in_block_specs: tuple[pallas_core.BlockSpec, ...]
  out_block_specs: tuple[pallas_core.BlockSpec, ...]
  out_usages: tuple[set[Usage], ...]
  extra_index_maps: ExtraIndexMaps = dataclasses.field(default_factory=dict)
  strict_mode: bool = True

  def get_program_ids(self):
    return self.program_ids

  def _block_indices(
      self, block_specs: tuple[pallas_core.BlockSpec, ...]
  ):
    with _sp_context(*self.scalar_prefetch, program_ids=self.program_ids):
      return tuple(
          _eval_block_spec_index_map(bs, self.program_ids) for bs in block_specs
      )

  def get_in_block_indices(self):
    return self._block_indices(self.in_block_specs)

  def get_out_block_indices(self):
    return self._block_indices(self.out_block_specs)


# Sentinel for pull rules that do not constrain an invar (unlike None, which
# marks it unblocked).
_unused: Any = object()


class _SpEnv(threading.local):

  def __init__(self):
    self.scalar_prefetch = None
    self.program_ids = None
    self.extra_indices = None
    self.preselected = False
    self.skip_checkify = False


_sp_env = _SpEnv()


@contextlib.contextmanager
def _sp_context(
    *scalar_prefetch,
    program_ids=None,
    extra_indices: Mapping[str, Any] | None = None,
    preselected: bool = False,
    skip_checkify: bool = False,
):
  prev = (
      _sp_env.scalar_prefetch,
      _sp_env.program_ids,
      _sp_env.extra_indices,
      _sp_env.preselected,
      _sp_env.skip_checkify,
  )
  _sp_env.scalar_prefetch = scalar_prefetch
  _sp_env.program_ids = program_ids
  _sp_env.extra_indices = extra_indices
  _sp_env.preselected = preselected
  _sp_env.skip_checkify = skip_checkify
  try:
    yield
  finally:
    (
        _sp_env.scalar_prefetch,
        _sp_env.program_ids,
        _sp_env.extra_indices,
        _sp_env.preselected,
        _sp_env.skip_checkify,
    ) = prev


def _get_scalar_prefetch():
  return _sp_env.scalar_prefetch


# TPU metadata (SMEM scalar prefetch) uses rank 1 (shape=(1,)), GPU uses rank 0.
def _load_scalar_prefetch(a: Any) -> Any:
  return a[0] if a.ndim > 0 else a[...]


# Caching guarantees identity preservation for identical index maps across
# branching DAGs, enabling exact block spec equality on reconverged branches.
@functools.lru_cache(maxsize=None)
def _wrap_index_map(
    index_map: Callable[..., Any],
    num_grid_args: int,
) -> Callable[..., Any]:
  def new_index_map(*args_and_scalar_prefetch):
    args, scalar_prefetch = util.split_list(
        args_and_scalar_prefetch,
        [num_grid_args],
    )
    with _sp_context(*scalar_prefetch, program_ids=tuple(args)):
      return index_map(*args)

  return new_index_map


# Reusing cached unwrapped callables prevents creating distinct function objects
# during propagation, preserving structural equality for converging push rules.
@functools.lru_cache(maxsize=None)
def _unwrap_index_map(index_map: Callable[..., Any]) -> Callable[..., Any]:
  def new_index_map(*args):
    scalar_prefetch = _get_scalar_prefetch()
    if scalar_prefetch is None:
      scalar_prefetch = ()
    return index_map(*args, *scalar_prefetch)

  return new_index_map


def _wrap_block_spec_scalar_prefetch(
    block_spec: pallas_core.BlockSpec,
    num_grid_args: int | None,
) -> pallas_core.BlockSpec:
  if (
      block_spec is pallas_core.no_block_spec
      or block_spec.index_map is None
      or num_grid_args is None
  ):
    return block_spec

  return block_spec.replace(
      index_map=_wrap_index_map(block_spec.index_map, num_grid_args)
  )


def _unwrap_block_spec_scalar_prefetch(
    block_spec: pallas_core.BlockSpec,
) -> pallas_core.BlockSpec:
  if block_spec is pallas_core.no_block_spec or block_spec.index_map is None:
    return block_spec

  return block_spec.replace(
      index_map=_unwrap_index_map(block_spec.index_map)
  )


def _types_without_refs(x: Any) -> Any:
  if isinstance(x, (jax.ref.Ref, state_types.TransformedRef)):
    return core.ShapedArray(x.shape, x.dtype)
  aval = core.typeof(x)
  if isinstance(aval, state_types.AbstractRef):
    return aval.inner_aval
  return x


@functools.partial(api_boundary, repro_api_name="fuser.pull_block_spec")
def pull_block_spec(
    f: Callable,
    out_block_specs: pallas_core.BlockSpec | tuple[pallas_core.BlockSpec, ...],
    *,
    scalar_prefetch_handler: Any | None = None,
    grid_len: int | None = None,
    strict_mode: bool = True,
    extra_index_maps: ExtraIndexMaps | None = None,
):
  """Derives the input block specs of ``f`` from the block specs of its outputs.

  "Pulling" works backward from the output: given which block of ``f``'s
  output a kernel computes at each grid step, it finds which blocks of
  ``f``'s inputs are needed to compute it. For example, if ``f`` is
  ``lambda x: x.T`` and ``out_block_specs`` is
  ``BlockSpec((8, 128), lambda i, j: (i, j))``, the pulled input spec is
  ``BlockSpec((128, 8), lambda i, j: (j, i))``.

  Args:
    f: The function to pull block specs through, usually an input fusion.
    out_block_specs: Block specs matching the output structure of ``f``.
    scalar_prefetch_handler: Selects this fusion's scalar prefetch values in a
      kernel with several fusions; see :func:`make_scalar_prefetch_handler`. If
      not given, the kernel's scalar prefetch arguments must contain only this
      fusion's values.
    grid_len: The number of grid dimensions in the kernel. Required if block
      indices depend on scalar prefetch values or ``extra_index_maps``.
    strict_mode: Controls how DAGs in ``f`` are checked when a value (an input
      or intermediate) reaches the output along more than one path, so each
      path pulls its own ``BlockSpec`` for it:

      - If ``True`` (default), all paths to a shared value must pull both the
        same ``block_shape`` and equivalent ``index_map``s (loading the same
        block indices at every grid step), raising ``ValueError`` otherwise.
        For example, ``lambda x: x + jnp.exp(x)`` succeeds, whereas
        ``lambda x: x + x.T`` with square blocks ``(128, 128)`` raises because
        grid step ``(i, j)`` would need both block ``(i, j)`` and block
        ``(j, i)`` of ``x``.
      - If ``False``, only ``block_shape``s are checked and ``index_map``
        comparison is skipped (used e.g. by :func:`push_pull_block_spec`, where
        paths from different outputs do not share output block indices).
    extra_index_maps: Mapping from name to kernel-provided index map
      ``(*program_ids, *scalar_prefetch) -> scalar_index``, accessible inside
      ``custom_fusion.def_pull_block_spec_with_ctx`` via
      ``ctx.get_extra_index(name)``.

  Returns:
    A function that takes the arguments of ``f`` and returns
    ``(kernel_fn, arg_specs, kwarg_specs)``. ``arg_specs`` and ``kwarg_specs``
    are the pulled input block specs, and
    ``kernel_fn(program_ids, scalar_prefetch, *args, **kwargs)`` computes one
    output block of ``f`` inside the kernel.
  """
  if extra_index_maps and grid_len is None:
    raise ValueError(
        'grid_len must be provided to pull_block_spec when extra_index_maps'
        ' is set.'
    )
  if scalar_prefetch_handler is None:
    scalar_prefetch_handler = _identity_scalar_prefetch_handler

  def wrapped(*args, **kwargs):
    args = jax.tree.map(_types_without_refs, args)
    kwargs = jax.tree.map(_types_without_refs, kwargs)
    jaxpr, consts, in_tree, out_tree_ = fuser_utils.make_jaxpr(
        f, *args, **kwargs
    )
    del out_tree_
    jaxpr_out_usages = [{Usage.REGULAR}] * len(jaxpr.outvars)
    block_specs_ = tree.map(
        _unwrap_block_spec_scalar_prefetch, out_block_specs
    )
    flat_block_specs, out_tree = tree.flatten(block_specs_)
    jaxpr, used_consts, used_invars = pe.dce_jaxpr_consts(
        jaxpr,
        used_outputs=[True] * len(jaxpr.outvars),
        instantiate=True,
    )
    assert all(used_invars)
    assert all(used_consts)
    read_usage_env = compute_usage(jaxpr, jaxpr_out_usages)
    in_block_specs, env = _pull_block_spec(
        jaxpr,
        tuple(flat_block_specs),
        scalar_prefetch_handler=scalar_prefetch_handler,
        read_usage_env=read_usage_env,
        grid_len=grid_len,
        strict_mode=strict_mode,
        extra_index_maps=extra_index_maps,
    )
    kernel_fn = make_kernel_function(
        jaxpr,
        consts,
        in_tree,
        out_tree,
        read_usage_env,
        env,
        scalar_prefetch_handler,
        extra_index_maps=extra_index_maps,
        strict_mode=strict_mode,
    )
    # The scalars this fusion prefetches, in the order its index maps and body
    # expect to be handed them back.
    kernel_fn.scalar_prefetch = tuple(
        c for c, sp in zip(consts, _scalar_prefetch_mask(jaxpr, read_usage_env),
                           strict=True) if sp)
    if non_scalars := [c for c in kernel_fn.scalar_prefetch if np.ndim(c) != 0]:
      raise ValueError(
          f'Fusion {jaxpr.debug_info.func_name} computes a block index from'
          f' non-scalar values of shapes {[np.shape(c) for c in non_scalars]}.'
          ' Only scalars can be prefetched; index into the array outside the'
          ' fusion and close over the resulting scalar instead.')
    in_block_specs = tree.unflatten(in_tree, in_block_specs)
    in_block_specs = tree.map(
        functools.partial(
            _wrap_block_spec_scalar_prefetch,
            num_grid_args=grid_len,
        ),
        in_block_specs,
    )
    in_block_arg_specs, in_block_kwarg_specs = in_block_specs
    return kernel_fn, in_block_arg_specs, in_block_kwarg_specs

  return wrapped


def _block_shapes_equal(
    bs1: Sequence[int | pallas_core.BlockDim | None] | None,
    bs2: Sequence[int | pallas_core.BlockDim | None] | None,
) -> bool:
  if bs1 is None or bs2 is None:
    return bs1 == bs2
  return (
      pallas_core._canonicalize_block_shape(bs1)
      == pallas_core._canonicalize_block_shape(bs2)
  )


# BlockSpec wraps index_map in _IndexMapFunc, so use == to check underlying
# callable identity.
def _block_specs_equal(
    bs1: pallas_core.BlockSpec | pallas_core.NoBlockSpec,
    bs2: pallas_core.BlockSpec | pallas_core.NoBlockSpec,
    *,
    strict_mode: bool = True,
) -> bool:
  if bs1 is pallas_core.no_block_spec or bs2 is pallas_core.no_block_spec:
    return bs1 is bs2
  msg = (f'We can only compare {bs1=} and {bs2=} if their index_map is None.or'
         ' already wrapped in _IndexMapFunc.')
  assert (bs1.index_map is None
          or isinstance(bs1.index_map, pallas_core._IndexMapFunc)), msg
  assert (bs2.index_map is None
          or isinstance(bs2.index_map, pallas_core._IndexMapFunc)), msg
  return (
      _block_shapes_equal(bs1.block_shape, bs2.block_shape)
      and (not strict_mode or bs1.index_map == bs2.index_map)
      and bs1.memory_space == bs2.memory_space
      and bs1.pipeline_mode == bs2.pipeline_mode
  )


def _trace_index_map(
    idx_map, arg_avals, sp_avals, pid_avals, extra_avals, *, preselected: bool
):
  """Traces `idx_map` on placeholders, preserving `_SpEnv` without checks."""
  def traced(idxs, scalar_prefetch, program_ids, extra_indices):
    with _sp_context(
        *scalar_prefetch,
        program_ids=program_ids,
        extra_indices=extra_indices,
        preselected=preselected,
        skip_checkify=True,
    ):
      return idx_map(*idxs)

  return api.make_jaxpr(traced)(arg_avals, sp_avals, pid_avals, extra_avals)


def _compare_index_transforms(
    idx_map1,
    idx_map2,
    block_idxs_avals,
    scalar_prefetch_avals=(),
    *,
    grid_len: int | None = None,
    extra_index_maps: ExtraIndexMaps | None = None,
    preselected: bool = False,
) -> bool:
  if idx_map1 is idx_map2:
    return True

  program_ids_avals = (
      (core.ShapedArray((), jnp.int32),) * grid_len
      if grid_len is not None
      else None
  )
  extra_indices_avals = (
      {k: core.ShapedArray((), jnp.int32) for k in extra_index_maps}
      if extra_index_maps
      else None
  )

  # `None` marks a block index that is always 0 (see `_block_idxs_avals`).
  def _wrap(idx_map):
    return lambda *idxs: idx_map(*(
        None if idx is None else tuple(0 if i is None else i for i in idx)
        for idx in idxs
    ))

  def _trace(idx_map):
    return _trace_index_map(
        _wrap(idx_map), block_idxs_avals, scalar_prefetch_avals,
        program_ids_avals, extra_indices_avals, preselected=preselected,
    )

  return fuser_utils.compare_jaxprs(_trace(idx_map1), _trace(idx_map2))


def _block_idxs_avals(
    block_spec: pallas_core.BlockSpec | pallas_core.NoBlockSpec,
    shape: tuple[int, ...],
) -> tuple[core.ShapedArray | None, ...] | None:
  """Abstract block indices of `block_spec`, with `None` for those always 0."""
  if block_spec is pallas_core.no_block_spec or block_spec.block_shape is None:
    return None
  block_shape = pallas_core._canonicalize_block_shape(block_spec.block_shape)
  idx_aval = core.ShapedArray((), jnp.int32)
  if len(block_shape) != len(shape):
    return (idx_aval,) * len(block_shape)
  # A dimension covered by a single block can only have block index 0.
  return tuple(
      None
      if isinstance(d, pallas_core.Blocked) and d.block_size >= n
      or isinstance(d, pallas_core.Squeezed) and n == 1
      else idx_aval
      for d, n in zip(block_shape, shape, strict=True)
  )


def _block_transforms_equal(
    bs1: BlockIndexTransform | None,
    bs2: BlockIndexTransform | None,
    block_idxs_avals: tuple[tuple[ShapedAbstractValue, ...], ...],
    scalar_prefetch_avals: tuple[ShapedAbstractValue, ...] = (),
    strict_mode: bool = True,
    *,
    grid_len: int | None = None,
    extra_index_maps: ExtraIndexMaps | None = None,
) -> bool:
  if bs1 is bs2:
    return True
  if isinstance(bs1, BlockIndexTransform) and isinstance(
      bs2, BlockIndexTransform
  ):
    if not _block_shapes_equal(bs1.block_shape, bs2.block_shape):
      return False
    if strict_mode:
      return _compare_index_transforms(
          bs1.block_index_transform,
          bs2.block_index_transform,
          block_idxs_avals,
          scalar_prefetch_avals,
          grid_len=grid_len,
          extra_index_maps=extra_index_maps,
          preselected=True,
      )
    return True
  return False


def _scalar_prefetch_mask(jaxpr, read_usage_env) -> list[bool]:
  """Which of `jaxpr.constvars` are scalars prefetched for block indices."""
  return [Usage.SCALAR_PREFETCH in read_usage_env(v) for v in jaxpr.constvars]


def _select_scalar_prefetch(scalar_prefetch_handler, scalar_prefetch,
                            num_expected: int, fusion_name: str):
  """Picks one fusion's scalars out of `scalar_prefetch`.

  Two calling conventions are supported. With the identity handler, the fusion
  was handed only its own scalars and they are used as is. With any other
  handler, `scalar_prefetch` is shared by every fusion in the kernel and the
  handler selects this fusion's group out of it.
  """
  # Placeholders are already pre-selected during `_block_transforms_equal`.
  if not _sp_env.preselected:
    scalar_prefetch = scalar_prefetch_handler(*scalar_prefetch)
  if len(scalar_prefetch) != num_expected:
    raise ValueError(
        f'Fusion {fusion_name} prefetches {num_expected} scalars but was'
        f' given {len(scalar_prefetch)}')
  return scalar_prefetch


def _make_scalar_prefetch_fn(
    jaxpr: core.Jaxpr,
    eqn_idx: int,
    eqn_invar_usages: Sequence[set[Usage]],
    read_usage_env: Callable[[core.Var], set[Usage]],
    scalar_prefetch_handler: Callable,
    grid_len: int | None,
    caller_name: str,
) -> Callable[[], list[Any]]:
  eqn = jaxpr.eqns[eqn_idx]
  needed_invars = [
      v
      for v, u in zip(eqn.invars, eqn_invar_usages)
      if Usage.SCALAR_PREFETCH in u or isinstance(v, core.Literal)
  ]
  allowed = [
      *_scalar_prefetch_mask(jaxpr, read_usage_env),
      *([False] * len(jaxpr.invars)),
  ]
  sp_jaxpr = core.Jaxpr(
      (),
      [*jaxpr.constvars, *jaxpr.invars],
      needed_invars,
      jaxpr.eqns[:eqn_idx],
      debug_info=jaxpr.debug_info.with_unknown_names(),
  )
  sp_jaxpr, used_inputs = pe.dce_jaxpr(
      sp_jaxpr, [True] * len(needed_invars), instantiate=allowed
  )
  if used_inputs != allowed:
    raise NotImplementedError(
        'Scalar prefetch values in a fusion cannot depend on the'
        ' fusion inputs.'
    )
  sp_fn = make_kernel_function(
      sp_jaxpr,
      (),
      tree_util.tree_structure(((0,) * len(sp_jaxpr.invars), {})),
      tree_util.tree_structure(list(sp_jaxpr.outvars)),
      lambda _: {Usage.REGULAR},
      ({}, {}),
      _identity_scalar_prefetch_handler,
  )

  def _scalar_prefetch_fn():
    if grid_len is None:
      raise ValueError(f'Grid must be provided to {caller_name}.')
    args = _select_scalar_prefetch(
        scalar_prefetch_handler,
        _get_scalar_prefetch(),
        len(sp_jaxpr.invars),
        sp_jaxpr.debug_info.func_name,
    )
    return sp_fn((), (), *map(_load_scalar_prefetch, args))

  return _scalar_prefetch_fn


def pvary_operands(vals: Sequence[Any]) -> list[Any]:
  if not config._check_vma.value or len(vals) <= 1:
    return list(vals)
  vma = frozenset().union(*(
      a.mat.varying
      for v in vals
      if v is not None and isinstance(a := core.typeof(v), core.ShapedArray)
  ))
  if not vma:
    return list(vals)
  return [
      core.pvary(v, tuple(vma - a.mat.varying))
      if v is not None
      and isinstance(a := core.typeof(v), core.ShapedArray)
      and (vma - a.mat.varying)
      else v
      for v in vals
  ]


class _AliasedDus(NamedTuple):
  """In-place tile-domain contract for top-level `dynamic_update_slice`.

  `DUS(y, u, s)` equals `u` on `[s, s + u.shape)`, so pulling output tiles
  within `[s, s + u.shape)` is sound iff `y_out` is an unconsumed top-level
  output, `y` is not also returned directly, and all reads of `y` match the
  same output window.
  """
  out_bt: BlockIndexTransform
  update_bt: BlockIndexTransform
  window: tuple[tuple[int, int], ...]


def _is_zero_atom(v: core.Atom, zero_consts: set[core.Var]) -> bool:
  if not isinstance(v, core.Literal):
    return v in zero_consts
  return (
      isinstance(v.aval, core.ShapedArray)
      and jnp.issubdtype(v.aval.dtype, jnp.number)
      and bool(np.all(v.val == 0))
  )


def _static_slice_window(starts, operand_shape, sizes):
  """Returns canonical static `(start, size)` window, or None if dynamic."""
  if not all(isinstance(s, core.Literal) for s in starts):
    return None
  return tuple(
      (min(max(int(s.val), 0), d - sz), sz)
      for s, d, sz in zip(starts, operand_shape, sizes, strict=True)
  )


def _maybe_cancel_aliased_read(
    eqn: core.JaxprEqn,
    read_bt: BlockIndexTransform,
    aliased: _AliasedDus,
    block_idxs_avals,
    scalar_prefetch_avals,
    *,
    grid_len: int | None = None,
    extra_index_maps: ExtraIndexMaps | None = None,
):
  """Returns cancelled `out_bt` if `eqn` reads the exact window of `aliased`.

  Short-circuits `(idx - s) + s` back to `idx` so syntactic `compare_jaxprs`
  (and downstream index-map equality checks) succeed.
  """
  if eqn.primitive is slicing.slice_p:
    read_window = tuple(
        (int(s), int(e - s))
        for s, e in zip(
            eqn.params['start_indices'], eqn.params['limit_indices'],
            strict=True,
        )
    )
  else:
    operand, *starts = eqn.invars
    read_window = _static_slice_window(
        starts, operand.aval.shape, eqn.params['slice_sizes']
    )
  if read_window != aliased.window or read_bt.block_shape is None:
    return None
  # Scalar-indexed reads squeeze size-1 axes (`Squeezed()`) where the aliased
  # update carries a size-1 block dim (`Squeezed()`/`Blocked(1)`/`Element(1)`).
  read_shape = pallas_core._canonicalize_block_shape(read_bt.block_shape)
  update_shape = pallas_core._canonicalize_block_shape(
      aliased.update_bt.block_shape
  )
  squeezed_mask = tuple(
      sz == 1
      and isinstance(read_dim, pallas_core.Squeezed)
      and update_dim in (
          pallas_core.Squeezed(),
          pallas_core.Blocked(1),
          pallas_core.Element(1),
      )
      for read_dim, update_dim, (_, sz) in zip(
          read_shape, update_shape, aliased.window, strict=True
      )
  )
  if not all(
      masked or read_dim == update_dim
      for masked, read_dim, update_dim in zip(
          squeezed_mask, read_shape, update_shape, strict=True
      )
  ):
    return None
  read_fn, update_fn = (
      read_bt.block_index_transform, aliased.update_bt.block_index_transform
  )
  if any(squeezed_mask):
    # On size-1 squeezed axes (`[s, s+1)`), `_check_in_window` forces `g == s`
    # so `update_fn == 0`, while `read_fn` is `0` (scalar squeeze) or `g - s`
    # (size-1 slice); zeroing both equates both valid forms.
    def _mask(fn, *args):
      return tuple(
          0 if m else x for m, x in zip(squeezed_mask, fn(*args), strict=True)
      )
    read_fn = functools.partial(_mask, read_fn)
    update_fn = functools.partial(_mask, update_fn)
  if _compare_index_transforms(
      read_fn,
      update_fn,
      block_idxs_avals,
      scalar_prefetch_avals,
      grid_len=grid_len,
      extra_index_maps=extra_index_maps,
      preselected=True,
  ):
    operand_shape = eqn.invars[0].aval.shape

    def _checked_idx(*args):
      idx = aliased.out_bt.block_index_transform(*args)
      # Preserve static in-window checks when the RHS has no other blocked
      # input (e.g. `ref[2:4] += 1.0`), without emitting extra jaxpr ops.
      for b, x, (start, size), dim in zip(
          aliased.out_bt.block_shape, idx, aliased.window, operand_shape,
          strict=True,
      ):
        if size != dim and not any(
            isinstance(v, (core.Tracer, typing.Array)) for v in tree.leaves(x)
        ):
          shifted = _offset_indexer(b, x, start, size, negate=True)
          _check_in_window(b, shifted, size)
      return idx

    return aliased.out_bt.replace(block_index_transform=_checked_idx)
  return None


# Shape-indexing primitives whose pull rules require a tuple `block_shape`.
_REQUIRE_BLOCK_SHAPE_PRIMITIVES: frozenset[core.Primitive] = frozenset({
    slicing.slice_p,
    slicing.dynamic_slice_p,
    slicing.dynamic_update_slice_p,
    lax.concatenate_p,
    lax.stack_p,
    lax.unstack_p,
    lax.split_p,
    lax.squeeze_p,
    lax.broadcast_in_dim_p,
    lax.transpose_p,
    lax.tile_p,
    lax.reshape_p,
    lax.reduce_sum_p,
    lax.dot_general_p,
    lax.iota_p,
    prng.random_bits_p,
})


def _pull_block_transform(
    jaxpr: core.Jaxpr,
    out_block_transforms: tuple[BlockIndexTransform | None, ...],
    *,
    read_usage_env: Callable[[core.Var], set[Usage]],
    scalar_prefetch_handler: Callable = _identity_scalar_prefetch_handler,
    grid_len: int | None = None,
    strict_mode: bool = True,
    block_idxs_avals: tuple[Any, ...],
    scalar_prefetch_avals: tuple[ShapedAbstractValue, ...],
    extra_index_maps: ExtraIndexMaps | None = None,
    outer_constvars: frozenset[core.Var] = frozenset(),
) -> tuple[
    tuple[BlockIndexTransform | None, ...],
    tuple[
        dict[core.Var, BlockIndexTransform | None],
        dict[int, Any],
    ],
]:
  env: dict[core.Var, BlockIndexTransform | None] = {}
  scalar_prefetch_fn_env = {}
  extra_index_maps_dict = extra_index_maps or {}
  jaxpr_invars = set(jaxpr.invars)
  consumed_vars = {
      v for e in jaxpr.eqns for v in e.invars if isinstance(v, core.Var)
  }
  # Allow zero-constant bases (e.g. `DUS(zeros, res, starts)`).
  # TODO(rdyro): Remove once callers migrate from DUS(zeros, ...) to
  # `ref[idx] += res`.
  zero_consts: set[core.Var] = set()
  for e in jaxpr.eqns:
    if e.primitive in (lax.broadcast_in_dim_p, lax.convert_element_type_p):
      (invar,) = e.invars
      (outvar,) = e.outvars
      if _is_zero_atom(invar, zero_consts):
        zero_consts.add(outvar)
  aliased_dus: dict[core.Var, _AliasedDus] = {}

  def _read_block_spec(
      atom: core.Atom,
  ) -> BlockIndexTransform | None:
    if isinstance(atom, core.Literal):
      return None
    return env.get(atom, None)

  def _merge_block_spec(
      atom: core.Atom,
      block_transform: BlockIndexTransform | None,
  ):
    if isinstance(atom, core.Literal):
      return
    if atom in env and not _block_transforms_equal(
        env[atom],
        block_transform,
        block_idxs_avals,
        scalar_prefetch_avals=scalar_prefetch_avals,
        strict_mode=strict_mode or atom in aliased_dus,
        grid_len=grid_len,
        extra_index_maps=extra_index_maps_dict,
    ):
      raise ValueError(
          f'Fusion contains a DAG, cannot uniquely pull block specs:\n{jaxpr}'
      )
    env[atom] = block_transform

  for outvar, bs in zip(jaxpr.outvars, out_block_transforms, strict=True):
    assert isinstance(outvar, core.Var)
    if bs is not _unused:
      _merge_block_spec(outvar, bs)

  constvars = frozenset(jaxpr.constvars) | outer_constvars
  for i, eqn in reversed(list(enumerate(jaxpr.eqns))):
    eqn_out_block_transforms = tuple(util.safe_map(_read_block_spec, eqn.outvars))
    if all(bs is None for bs in eqn_out_block_transforms):
      if not any(Usage.REGULAR in read_usage_env(v) for v in eqn.outvars):
        continue
      if eqn.primitive is slicing.dynamic_update_slice_p:
        y, update, *_ = eqn.invars
        if y.aval.shape != update.aval.shape:
          raise NotImplementedError(
              'Unblocked partial dynamic_update_slice is not supported.'
          )
      rule = _unblocked_pull_rule
    elif not (rule := pull_block_spec_rules.get(eqn.primitive, None)):
      raise NotImplementedError(eqn.primitive, eqn_out_block_transforms)
    if (
        rule is not _unblocked_pull_rule
        and any(
            bs is not None and bs.block_shape is None
            for bs in eqn_out_block_transforms
        )
        and eqn.primitive in _REQUIRE_BLOCK_SHAPE_PRIMITIVES
    ):
      raise NotImplementedError(
          f'Unblocked {eqn.primitive.name} is not supported.'
      )
    ctx = PullRuleContext(
        prim=eqn.primitive,
        avals_in=tuple(v.aval for v in eqn.invars),
        avals_out=tuple(v.aval for v in eqn.outvars),
        out_usages=tuple(read_usage_env(v) for v in eqn.outvars),
        strict_mode=strict_mode,
        invars=tuple(eqn.invars),
        grid_len=grid_len,
        extra_index_maps=extra_index_maps_dict,
        block_idxs_avals=block_idxs_avals,
        scalar_prefetch_avals=scalar_prefetch_avals,
        constvars=constvars,
    )
    eqn_invar_usages = [
        read_usage_env(v) if not isinstance(v, core.Literal) else set()
        for v in eqn.invars
    ]
    if any(Usage.SCALAR_PREFETCH in usage for usage in eqn_invar_usages):
      ctx.scalar_prefetch_fn = scalar_prefetch_fn_env[i] = (
          _make_scalar_prefetch_fn(
              jaxpr,
              i,
              eqn_invar_usages,
              read_usage_env,
              scalar_prefetch_handler,
              grid_len,
              'pull_block_spec',
          )
      )

    if eqn.primitive.multiple_results:
      in_block_transforms = rule(ctx, eqn_out_block_transforms, **eqn.params)
    else:
      in_block_transforms = rule(ctx, eqn_out_block_transforms[0], **eqn.params)
    if eqn.primitive is slicing.dynamic_update_slice_p:
      (out_bt,) = eqn_out_block_transforms
      if out_bt is not None:
        y, update, *starts = eqn.invars
        (y_out,) = eqn.outvars
        if not _is_zero_atom(y, zero_consts):
          if (
              isinstance(y, core.Var)
              and y in jaxpr_invars
              and y not in jaxpr.outvars
              and jaxpr.outvars.count(y_out) == 1
              and y_out not in consumed_vars
              and y not in aliased_dus
          ):
            window = _static_slice_window(
                starts, y.aval.shape, update.aval.shape
            )
            if window is not None:
              _, update_bt, *rest_bts = in_block_transforms
              aliased_dus[y] = _AliasedDus(out_bt, update_bt, window)
              in_block_transforms = [_unused, update_bt, *rest_bts]
          # Full-shape DUS overwrites all of y (operand 0 unused); reject
          # partial updates.
          elif y.aval.shape != update.aval.shape:
            raise ValueError(
                'dynamic_update_slice must be a single unconsumed top-level'
                f' update of an input:\n{jaxpr}'
            )
    elif eqn.primitive in (slicing.slice_p, slicing.dynamic_slice_p):
      (read_bt,) = eqn_out_block_transforms
      read_y, *_ = eqn.invars
      if (
          read_bt is not None
          and not isinstance(read_y, core.Literal)
          and read_y in aliased_dus
      ):
        cancelled = _maybe_cancel_aliased_read(
            eqn,
            read_bt,
            aliased_dus[read_y],
            block_idxs_avals,
            scalar_prefetch_avals,
            grid_len=grid_len,
            extra_index_maps=extra_index_maps_dict,
        )
        if cancelled is not None:
          _, *rest_bts = in_block_transforms
          in_block_transforms = [cancelled, *rest_bts]
    for v, in_block_transform in zip(eqn.invars, in_block_transforms, strict=True):
      if in_block_transform is _unused:
        continue
      _merge_block_spec(v, in_block_transform)

  for y, aliased in aliased_dus.items():
    if y not in env:
      continue
    if not _block_transforms_equal(
        env[y],
        aliased.out_bt,
        block_idxs_avals,
        scalar_prefetch_avals=scalar_prefetch_avals,
        strict_mode=True,
        grid_len=grid_len,
        extra_index_maps=extra_index_maps_dict,
    ):
      raise ValueError(
          'Aliased input and output block specs of dynamic_update_slice do not'
          f' match:\n{jaxpr}'
      )

  in_block_transforms = tuple(env.get(v) for v in jaxpr.invars)

  return (
      in_block_transforms,
      (env, scalar_prefetch_fn_env),
  )


def _pull_block_spec(
    jaxpr: core.Jaxpr,
    out_block_specs: tuple[pallas_core.BlockSpec, ...],
    *,
    read_usage_env: Callable[[core.Var], set[Usage]],
    scalar_prefetch_handler: Callable = _identity_scalar_prefetch_handler,
    grid_len: int | None = None,
    strict_mode: bool = True,
    extra_index_maps: ExtraIndexMaps | None = None,
    out_usages: tuple[set[Usage], ...] | None = None,
) -> tuple[
    tuple[pallas_core.BlockSpec | pallas_core.NoBlockSpec, ...],
    tuple[dict[core.Var, pallas_core.BlockSpec], dict[int, Any]],
]:
  # Only here do block transforms take the output block indices directly.
  block_idxs_avals = tuple(
      _block_idxs_avals(bs, v.aval.shape)
      for bs, v in zip(out_block_specs, jaxpr.outvars, strict=True)
  )
  scalar_prefetch_avals = tuple(
      v.aval for v, sp in zip(
          jaxpr.constvars,
          _scalar_prefetch_mask(jaxpr, read_usage_env),
          strict=True,
      ) if sp
  )
  # initialize block transforms to identity for each output
  out_block_transforms = _init_block_transforms(
      out_block_specs, block_idxs_avals
  )
  if out_usages is not None:
    out_block_transforms = tuple(
        bt if Usage.REGULAR in u else _unused
        for bt, u in zip(out_block_transforms, out_usages, strict=True)
    )

  in_block_transforms, (env, scalar_prefetch_fn_env) = _pull_block_transform(
      jaxpr,
      out_block_transforms,
      read_usage_env=read_usage_env,
      scalar_prefetch_handler=scalar_prefetch_handler,
      grid_len=grid_len,
      strict_mode=strict_mode,
      block_idxs_avals=block_idxs_avals,
      scalar_prefetch_avals=scalar_prefetch_avals,
      extra_index_maps=extra_index_maps,
  )

  # apply accumulated block transforms to get final block specs
  env = {v: _apply_block_transform(out_block_specs, bt)
         for v, bt in env.items()}
  env = cast(dict[core.Var, pallas_core.BlockSpec], env)
  in_block_specs = tuple(_apply_block_transform(out_block_specs, bt)
                         for bt in in_block_transforms)

  return (
      in_block_specs,
      (env, scalar_prefetch_fn_env),
  )


def make_kernel_function(
    jaxpr: core.Jaxpr,
    consts,
    in_tree,
    out_tree,
    read_usage_env,
    block_spec_env,
    scalar_prefetch_handler,
    extra_index_maps: ExtraIndexMaps | None = None,
    strict_mode: bool = True,
):
  bs_env, scalar_prefetch_fn_env = block_spec_env
  extra_index_maps_dict = extra_index_maps or {}

  def _read_block_spec(atom: core.Atom) -> pallas_core.BlockSpec | Any:
    if isinstance(atom, core.Literal):
      return pallas_core.no_block_spec
    return bs_env.get(atom, pallas_core.no_block_spec)

  def kernel_fn(program_ids, scalar_prefetch, *args, **kwargs):
    flat_args = in_tree.flatten_up_to((args, kwargs))
    env = {}

    def read_env(atom):
      match atom:
        case core.Literal():
          return atom.val
        case core.Var():
          return env.get(atom, None)

    def write_env(var, val):
      env[var] = val

    # Consts are the values the fusion closed over; some are index scalars.
    # If no scalar_prefetch is given, every const is bound as closed over
    # (this happens when another pull traces this function).
    # If scalar_prefetch is given, the index scalars are loaded from it
    # instead. It holds either only this fusion's scalars (identity handler),
    # or every fusion's scalars, and the handler picks this fusion's.
    sp_mask = _scalar_prefetch_mask(jaxpr, read_usage_env)
    bound_consts = consts
    if any(sp_mask) and scalar_prefetch:
      sp = _select_scalar_prefetch(
          scalar_prefetch_handler, scalar_prefetch, sum(sp_mask),
          jaxpr.debug_info.func_name)
      sp = iter(_load_scalar_prefetch(a) for a in sp)
      bound_consts = [next(sp) if is_sp else c
                      for c, is_sp in zip(consts, sp_mask, strict=True)]
    for const, constvar in zip(bound_consts, jaxpr.constvars, strict=True):
      env[constvar] = const
    for invar, arg in zip(jaxpr.invars, flat_args, strict=True):
      env[invar] = arg
    for i, eqn in enumerate(jaxpr.eqns):
      outvar_usages = [
          read_usage_env(v) if not isinstance(v, core.Literal) else set()
          for v in eqn.outvars
      ]
      if any(Usage.REGULAR in usage for usage in outvar_usages):
        in_vals = util.safe_map(read_env, eqn.invars)
        out_block_specs = tuple(util.safe_map(_read_block_spec, eqn.outvars))
        if all(bs is pallas_core.no_block_spec for bs in out_block_specs):
          eval_rule = _unblocked_eval_rule
        elif not (eval_rule := eval_rules.get(eqn.primitive, None)):
          raise NotImplementedError(eqn.primitive)
        in_block_specs = tuple(util.safe_map(_read_block_spec, eqn.invars))
        out_usages = tuple(read_usage_env(v) for v in eqn.outvars)
        # We need to substitute in scalar prefetch values into equation invars.
        if scalar_prefetch_fn := scalar_prefetch_fn_env.get(i, None):
          # Evaluate scalar prefetch function.
          with _sp_context(*scalar_prefetch):
            scalar_prefetch_vals = scalar_prefetch_fn()
          # Some results of the SP function will be literals.
          eqn_invar_usages = [
              read_usage_env(v)
              if not isinstance(v, core.Literal)
              else {Usage.SCALAR_PREFETCH}
              for v in eqn.invars
          ]
          sp_iter = iter(scalar_prefetch_vals)
          for j, usage in enumerate(eqn_invar_usages):
            if Usage.SCALAR_PREFETCH in usage:
              sp_val = next(sp_iter)
              if not isinstance(eqn.invars[j], core.Literal):
                in_vals[j] = sp_val
          assert next(sp_iter, None) is None
        eval_ctx = KernelEvalContext(
            prim=eqn.primitive,
            avals_in=tuple(v.aval for v in eqn.invars),
            avals_out=tuple(v.aval for v in eqn.outvars),
            scalar_prefetch=scalar_prefetch,
            program_ids=tuple(program_ids),
            in_block_specs=in_block_specs,
            out_block_specs=out_block_specs,
            out_usages=out_usages,
            extra_index_maps=extra_index_maps_dict,
            strict_mode=strict_mode,
        )
        name_stack = (
            source_info_util.current_name_stack() + eqn.source_info.name_stack
        )
        with source_info_util.user_context(
            eqn.source_info.traceback, name_stack=name_stack
        ):
          # Eval rules may bind primitives directly, skipping the `pvary`s that
          # `lax` functions insert, so `pvary` all operands to the same manual
          # axes, as `check_vma` requires inside a `shard_map`.
          in_vals = pvary_operands(in_vals)
          outs = eval_rule(eval_ctx, *in_vals, **eqn.params)
        if not eqn.primitive.multiple_results:
          outs = [outs]
        util.foreach(write_env, eqn.outvars, outs)
    out = util.safe_map(read_env, jaxpr.outvars)
    return tree_util.tree_unflatten(out_tree, out)

  return kernel_fn


@functools.partial(api_boundary, repro_api_name="fuser.get_fusion_values")
def get_fusion_values(
    fusion: Callable, *args, **kwargs
) -> tuple[
    Callable, tuple[typing.SupportsShape, ...], tuple[typing.SupportsShape, ...]
]:
  """Splits the values that ``fusion`` closes over into kernel inputs.

  A fusion usually closes over arrays from its surrounding scope, which a
  kernel must receive as explicit inputs. Not every closed-over scalar is a
  scalar prefetch value; ``get_fusion_values`` traces ``fusion`` and classifies
  each closed-over value by how it is used:

  - *Scalar prefetch values* are closed-over 0-D scalars used to compute
    ``BlockSpec`` ``index_map`` block indices (such as the dynamic start
    indices of ``lax.dynamic_slice`` or ``lax.dynamic_update_slice``, and any
    scalars they depend on), as well as 0-D scalars broadcast via
    ``jnp.broadcast_to``. The kernel passes them as scalar prefetch inputs; if
    such a scalar is also used in arithmetic, the kernel body reads it from
    scalar prefetch as well.
  - *Regular values* are all other closed-over values, including arrays and
    0-D scalars used only in elementwise arithmetic (e.g. ``x * scale``). The
    kernel passes them as ordinary inputs (with block specs derived for arrays
    via :func:`pull_block_spec` or :func:`push_pull_block_spec`).

  Args:
    fusion: The pure fusion callable (or :class:`Fusion` object) to trace.
    *args: Positional arguments of ``fusion``.
    **kwargs: Keyword arguments of ``fusion``.

  Returns:
    A tuple ``(new_fusion, regular_values, scalar_prefetch_values)``, where
    ``new_fusion(regular_values, *args, **kwargs)`` computes the same result
    as ``fusion(*args, **kwargs)`` but takes the regular values explicitly.

  Raises:
    ValueError: If ``fusion`` closes over refs or uses stateful primitives.
      Unlike :func:`jax.jit`, ``get_fusion_values`` cannot discharge refs
      transparently because the caller must still unwrap ``Ref`` inputs and
      wire ``output_input_aliases`` into the kernel; use
      :func:`get_stateful_input_fusion_values` or
      :func:`get_stateful_output_fusion_values` instead.
  """
  return _get_fusion_values(fusion, args, kwargs)


@functools.partial(
    api_boundary, repro_api_name='fuser.get_stateful_input_fusion_values')
def get_stateful_input_fusion_values(
    fusion: Callable,
    *args,
    **kwargs,
):
  """Like :func:`get_fusion_values`, for input fusions that read from refs.

  ``fusion`` may read from refs it closes over but must not write into them;
  writing to a ref raises a ``ValueError``. The refs are returned among
  ``regular_values``, and ``new_fusion`` takes their values as arrays.
  """
  return _get_fusion_values(fusion, args, kwargs, discharge_refs=True)


@functools.partial(
    api_boundary, repro_api_name='fuser.get_stateful_output_fusion_values')
def get_stateful_output_fusion_values(
    fusion: Callable,
    *args,
    **kwargs,
):
  """Like :func:`get_fusion_values`, for output fusions that write into refs.

  Refs that ``fusion`` closes over are returned among ``regular_values``, and
  ``new_fusion`` takes their values as arrays. If ``fusion`` writes into any
  of them, ``new_fusion`` returns ``(out, updated_refs)`` instead of ``out``,
  where ``updated_refs`` holds the new values of the written refs.

  Returns:
    A tuple ``(new_fusion, regular_values, scalar_prefetch_values,
    output_input_aliases)``. ``output_input_aliases`` maps the output
    position of each written ref to its input position: keys index into
    ``jax.tree.leaves(out) + updated_refs`` and values index into
    ``jax.tree.leaves((regular_values, args, kwargs))``.
  """
  return _get_fusion_values(
      fusion, args, kwargs, discharge_refs=True, allow_additional_outputs=True)


def _get_fusion_values(
    fusion: Callable,
    args,
    kwargs,
    discharge_refs: bool = False,
    allow_additional_outputs: bool = False
):
  jaxpr, values, _, out_tree = fuser_utils.make_jaxpr(
      fusion, *args, **kwargs
  )
  assert len(values) == len(jaxpr.constvars), (jaxpr, values)

  if any(isinstance(v, core.Ref) for v in values) and not discharge_refs:
    raise ValueError('Ref values are only supported in get_fusion_values when '
                     'discharge_refs is True.')
  if not discharge_refs:
    all_prims = fuser_utils.jaxpr_all_prims(jaxpr)
    stateful_prims_used = all_prims & stateful_primitives
    if stateful_prims_used:
      raise ValueError(
          f'Stateful primitives {stateful_prims_used} are not supported in'
          ' get_fusion_values when discharge_refs is False.'
      )
  output_input_aliases = {}
  if discharge_refs:
    if not allow_additional_outputs and fuser_utils.get_write_indices(jaxpr):
      raise ValueError('Cannot mutate a Ref in an input fusion.')
    jaxpr, used_consts, output_input_aliases = fuser_utils.discharge_state(
        jaxpr, allow_additional_outputs=allow_additional_outputs, dce=True)
    values = [v for used, v in zip(used_consts, values, strict=True) if used]

  out_usages = tuple({Usage.REGULAR} for _ in jaxpr.outvars)
  read_usage_env = compute_usage(jaxpr, out_usages)
  constvar_usages = util.safe_map(read_usage_env, jaxpr.constvars)
  invar_usages = util.safe_map(read_usage_env, jaxpr.invars)
  del invar_usages  # These don't correspond to values
  is_scalar_prefetch = tuple(
      Usage.SCALAR_PREFETCH in usage for usage in constvar_usages
  )
  regular_values, scalar_prefetch_values = util.partition_list(
      is_scalar_prefetch, values
  )
  if any(
      i < len(is_scalar_prefetch) and is_scalar_prefetch[i]
      for i in output_input_aliases.values()
  ):
    raise ValueError(
        'Mutated Ref cannot also be used as scalar prefetch.'
    )
  # When scalar prefetch consts are removed from values during partitioning,
  # output alias mapping indices must be shifted backward by the exact count
  # of prefetch variables removed before them to avoid index out of bounds.
  if output_input_aliases and any(is_scalar_prefetch):
    def _shift(i):
      if i < len(values):
        return i - sum(is_scalar_prefetch[:i])
      return i - sum(is_scalar_prefetch)
    output_input_aliases = {o: _shift(i) for o, i in output_input_aliases.items()}


  def new_kernel_fn(values, *args, **kwargs):
    if discharge_refs:
      values = [
          v[...]
          if isinstance(v, (jax.ref.Ref, state_types.TransformedRef))
          or isinstance(core.typeof(v), state_types.AbstractRef)
          else v
          for v in values
      ]
    values = util.merge_lists(
        is_scalar_prefetch, values, scalar_prefetch_values
    )
    flat_args, _ = tree_util.tree_flatten((args, kwargs))
    out_flat = core.eval_jaxpr(jaxpr, values, *flat_args)
    if discharge_refs and len(out_flat) > out_tree.num_leaves:
      out_flat, extra_out = util.split_list(out_flat, [out_tree.num_leaves])
      out = tree_util.tree_unflatten(out_tree, out_flat)
      return out, tuple(extra_out)
    return tree_util.tree_unflatten(out_tree, out_flat)

  ret = new_kernel_fn, tuple(regular_values), tuple(scalar_prefetch_values)
  if discharge_refs and allow_additional_outputs:
    return (*ret, output_input_aliases)
  return ret


# # Interpreter rules


# ## Usage interpreter rules
class Usage(enum.Enum):
  REGULAR = 0
  SCALAR_PREFETCH = 1


class UsageRuleFn(Protocol):

  def __call__(
      self,
      ctx: UsageRuleContext,
      used_outs: Sequence[set[Usage]] | set[Usage],
      **params: Any,
  ) -> Sequence[set[Usage]]:
    ...


usage_rules: dict[core.Primitive, UsageRuleFn] = {}


def register_usage_rule(
    prim: core.Primitive,
) -> Callable[[Any], UsageRuleFn]:

  def wrapper(
      f: UsageRuleFn,
  ) -> UsageRuleFn:
    usage_rules[prim] = f
    return f

  return wrapper


# ## Eval interpreter rules


class EvalRuleFn(Protocol):

  def __call__(
      self,
      ctx: KernelEvalContext,
      *args: Any,
      **params: Any,
  ) -> Sequence[Any]:
    ...


eval_rules: dict[core.Primitive, EvalRuleFn] = {}


def register_eval_rule(
    prim: core.Primitive,
) -> Callable[[Any], EvalRuleFn]:
  def wrapper(
      f: EvalRuleFn,
  ) -> EvalRuleFn:
    eval_rules[prim] = f
    return f

  return wrapper


# ## Pull block spec interpreter rules


class PullBlockSpecRuleFn(Protocol):

  def __call__(
      self,
      ctx: PullRuleContext,
      block_spec: (
          BlockIndexTransform
          | None
          | tuple[BlockIndexTransform | None, ...]
      ),
      **params: Any,
  ) -> Sequence[BlockIndexTransform | None]:
    ...


def register_pull_block_spec_rule(
    prim: core.Primitive,
) -> Callable[[Any], PullBlockSpecRuleFn]:
  def wrapper(
      f: PullBlockSpecRuleFn,
  ) -> PullBlockSpecRuleFn:
    pull_block_spec_rules[prim] = f
    return f

  return wrapper


# Primitive rule implementations


def _eltwise_eval_rule(ctx: KernelEvalContext, x, **params):
  return ctx.prim.bind(x, **params)


def _eltwise_pull_rule(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform,
    **params,
) -> Sequence[BlockIndexTransform | None]:
  del ctx, params
  return [block_transform]


def _eltwise_usage_rule(
    ctx: UsageRuleContext, used_out: set[Usage], **params
) -> Sequence[set[Usage]]:
  del ctx, params
  return [used_out]


def _pull_bcast_block_spec(
    block_transform: BlockIndexTransform, i: int
) -> BlockIndexTransform:
  if block_transform.block_shape is None:
    return block_transform

  def new_block_index_transform(*idxs):
    idx = block_transform.block_index_transform(*idxs)
    assert len(idx) == len(block_transform.block_shape)
    idx = util.tuple_update(idx, i, 0)
    return idx

  if _is_squeezed(block_transform.block_shape[i]):
    return block_transform.replace(
        block_index_transform=new_block_index_transform)

  # TODO(wdvi): This is a hack needed since lowering rules require block shape
  # to contain either all pl.Element or none
  bcast_dim_block_shape = 1
  if isinstance(block_transform.block_shape[i], pallas_core.Element):
    bcast_dim_block_shape = pallas_core.Element(1)
  new_block_shape = util.tuple_update(
      block_transform.block_shape, i, bcast_dim_block_shape
  )
  return block_transform.replace(
      block_shape=new_block_shape,
      block_index_transform=new_block_index_transform,
  )


def _binop_usage_rule(ctx: UsageRuleContext, used_out: set[Usage], **params):
  del params  # unused
  return [used_out] * len(ctx.avals_in)


def _binop_eval_rule(ctx: KernelEvalContext, x, y, **params):
  return ctx.prim.bind(x, y, **params)


def _binop_pull_rule(ctx: PullRuleContext, block_transform, **params):
  del params  # unused
  l_block_transform = block_transform
  r_block_transform = block_transform
  left_aval, right_aval = ctx.avals_in

  if not right_aval.shape and left_aval.shape:
    return [block_transform, None]
  if not left_aval.shape and right_aval.shape:
    return [None, block_transform]
  for i, (l, r) in enumerate(
      zip(left_aval.shape, right_aval.shape, strict=True)
  ):
    if l == 1 and r != 1:
      l_block_transform = _pull_bcast_block_spec(l_block_transform, i)
    if r == 1 and l != 1:
      r_block_transform = _pull_bcast_block_spec(r_block_transform, i)

  return [l_block_transform, r_block_transform]


def _unblocked_pull_rule(ctx: PullRuleContext, *_, **__):
  # `_unblocked_eval_rule` computes unblocked outputs from full operands.
  return [None] * len(ctx.avals_in)


def _unblocked_eval_rule(ctx: KernelEvalContext, *args, **params):
  if ctx.prim in (
      core.pvary_p,
      pjit.jit_p,
      custom_derivatives.custom_jvp_call_p,
      custom_derivatives.custom_vjp_call_p,
      hijax.call_hi_primitive_p,
  ):
    return eval_rules[ctx.prim](ctx, *args, **params)
  return ctx.prim.bind(*args, **ctx.prim.get_bind_params(params))


@register_eval_rule(lax.select_n_p)
def _select_n_eval_rule(ctx: KernelEvalContext, *args):
  return lax.select_n(*args)


@register_pull_block_spec_rule(lax.select_n_p)
def _select_n_pull_block_spec_rule(
    ctx: PullRuleContext, block_transform: BlockIndexTransform,
) -> Sequence[BlockIndexTransform | None]:
  in_aval = ctx.avals_in[0]
  if in_aval.shape:
    return [block_transform] * len(ctx.avals_in)
  return [None, *[block_transform] * (len(ctx.avals_in) - 1)]


@register_eval_rule(lax.clamp_p)
def _clamp_eval_rule(
    ctx: KernelEvalContext,
    min: typing.Array,
    x: typing.Array,
    max: typing.Array,
):
  return lax.clamp(min, x, max)


@register_pull_block_spec_rule(lax.clamp_p)
def _clamp_pull_block_spec_rule(
    ctx: PullRuleContext, block_transform: BlockIndexTransform,
) -> Sequence[BlockIndexTransform | None]:
  min_aval, _, max_aval = ctx.avals_in
  assert hasattr(min_aval, 'shape')
  assert hasattr(max_aval, 'shape')
  min_block_transform = (
      block_transform if min_aval.shape else None
  )
  max_block_transform = (
      block_transform if max_aval.shape else None
  )
  return [min_block_transform, block_transform, max_block_transform]


@register_eval_rule(lax.squeeze_p)
def _squeeze_eval_rule(ctx: KernelEvalContext, x: typing.Array, **params: Any):
  del ctx, params
  return x


@register_pull_block_spec_rule(lax.squeeze_p)
def _squeeze_block_spec(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform | None,
    *,
    dimensions: tuple[int, ...],
) -> Sequence[BlockIndexTransform | None]:
  del ctx
  if block_transform is None:
    return [None]

  def new_block_index_transform(*idxs):
    idx = block_transform.block_index_transform(*idxs)
    assert len(idx) == len(block_transform.block_shape)
    for dim in dimensions:
      idx = util.tuple_insert(idx, dim, 0)
    return idx

  new_block_shape = tuple(block_transform.block_shape)
  for dim in dimensions:
    new_block_shape = util.tuple_insert(new_block_shape, dim, None)

  return [block_transform.replace(
        block_shape=new_block_shape,
        block_index_transform=new_block_index_transform,
  )]


def _squeeze_to_out_block_shape(ctx: KernelEvalContext, x: typing.Array):
  """Squeezes size-1 input block axes that are `Squeezed()` on the output."""
  in_bs, *_ = ctx.in_block_specs
  (out_bs,) = ctx.out_block_specs
  assert (
      in_bs is not pallas_core.no_block_spec
      and out_bs is not pallas_core.no_block_spec
      and in_bs.block_shape is not None
      and out_bs.block_shape is not None
  )
  dims = tuple(
      _ref_block_axis(in_bs.block_shape, d)
      for d, (ib, ob) in enumerate(
          zip(in_bs.block_shape, out_bs.block_shape, strict=True)
      )
      if not _is_squeezed(ib) and _is_squeezed(ob)
  )
  return lax.squeeze(x, dims) if dims else x


@register_eval_rule(slicing.slice_p)
def _slice_eval_rule(ctx, x, **params):
  del params
  x = _squeeze_to_out_block_shape(ctx, x)
  (out_bs,) = ctx.out_block_specs
  assert len(x.shape) == sum(
      1 for bs in out_bs.block_shape if not _is_squeezed(bs)
  )
  return x


def _maybe_static_check(pred: bool, msg: str, **fmt_kwargs):
  # Tries to emit a static error if possible, otherwise falls back to runtime.

  # NOTE: When `pred` is a traced JAX value, this uses `checkify.check()`.
  # The check is only enforced if the caller wraps execution with
  # `checkify.checkify()`. Without checkify, violations (e.g. misaligned or
  # out-of-bounds slice starts) will silently produce wrong results or
  # undefined behavior. This is a known sharp edge until Fuser has its own
  # validation pass.
  if isinstance(pred, typing.Array):
    # `check_p` embeds callsite line numbers in its Error param, which would
    # cause `compare_jaxprs` to reject identical index maps from two callsites.
    if _sp_env.skip_checkify:
      return
    static_kwargs = {k: v for k, v in fmt_kwargs.items()
                     if not isinstance(v, (typing.Array, np.ndarray))}
    dynamic_kwargs = {k: v for k, v in fmt_kwargs.items()
                      if isinstance(v, (typing.Array, np.ndarray))}
    for k, v in static_kwargs.items():
      msg = msg.replace(f'{{{k}}}', str(v))
    checkify.check(pred, msg, debug=True, **dynamic_kwargs)
  else:
    if not pred:
      raise ValueError(msg.format(**fmt_kwargs))


def _check_slice_alignment(
    bs: pallas_core.BlockDim | int | None,
    slice_start: Any | None,
    slice_size: int,
    skip_divisibility_check: bool = False,
):
  match bs:
    case None | pallas_core.Squeezed():
      return
    case (
        int()
        | pallas_core.Blocked()
        | pallas_core.Element()
        | pallas_core.BoundedSlice()
    ):
      block_size = pallas_core.get_block_size(bs)
      if block_size == 0:
        raise NotImplementedError(
            'Zero-sized block dimensions are not supported.'
        )
      if slice_start is not None:
        _maybe_static_check(
            slice_start % block_size == 0,
            'slice_start={slice_start} is not a multiple of'
            ' block_size={block_size}',
            slice_start=slice_start,
            block_size=block_size,
        )
      if not skip_divisibility_check:
        _maybe_static_check(
            slice_size % block_size == 0,
            'slice_size={slice_size} is not a multiple of'
            ' block_size={block_size}',
            slice_size=slice_size,
            block_size=block_size,
        )
    case _:
      raise ValueError(f'Unsupported block size {bs}')


def _offset_indexer(
    bs: pallas_core.BlockDim | int | None,
    indexer,
    slice_start,
    slice_size,
    skip_divisibility_check: bool = False,
    negate: bool = False,
):
  _check_slice_alignment(
      bs,
      slice_start,
      slice_size,
      skip_divisibility_check=skip_divisibility_check,
  )
  if isinstance(slice_start, int) and slice_start == 0:
    return indexer

  match bs:
    case None | pallas_core.Squeezed() | pallas_core.Element():
      offset = slice_start
    case int() | pallas_core.Blocked():
      # indexer is a block index so we need to offset it by the block offset.
      offset = slice_start // pallas_core.get_block_size(bs)
    case pallas_core.BoundedSlice():
      # Negate inside _offset_indexer to avoid uint32 underflow or alignment
      # mismatch on dynamic starts.
      start = (
          indexer.start - slice_start
          if negate
          else indexer.start + slice_start
      )
      return indexing.ds(start, indexer.size)
    case _:
      raise ValueError(f'Unsupported block size {bs}')
  return indexer - offset if negate else indexer + offset


@register_pull_block_spec_rule(slicing.slice_p)
def _slice_rule(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform,
    *,
    start_indices: tuple[int, ...],
    limit_indices: tuple[int, ...],
    strides: tuple[int, ...] | None,
):
  operand_shape = ctx.avals_in[0].shape

  if strides is not None and not all(stride == 1 for stride in strides):
    raise NotImplementedError('strides are not supported yet')
  slice_sizes = tuple(
      int(end - start) for start, end in zip(start_indices, limit_indices)
  )
  for bs, slice_start, slice_size, full_size in zip(
      block_transform.block_shape,
      start_indices,
      slice_sizes,
      operand_shape,
      strict=True,
  ):
    _check_slice_alignment(
        bs,
        slice_start,
        slice_size,
        skip_divisibility_check=full_size == slice_size,
    )

  def new_block_index_transform(*idxs):
    idx = block_transform.block_index_transform(*idxs)
    assert len(idx) == len(block_transform.block_shape)
    idx = tuple(
        _offset_indexer(
            bs, i, start, size, skip_divisibility_check=full_size == size
        )
        for bs, i, start, size, full_size in zip(
            block_transform.block_shape,
            idx,
            start_indices,
            slice_sizes,
            operand_shape,
            strict=True
        )
    )
    return idx

  return [block_transform.replace(
      block_index_transform=new_block_index_transform,
  )]


def _get_clamped_slice_starts(
    ctx: PullRuleContext | PushRuleContext,
    operand_shape: tuple[int, ...],
    slice_sizes: tuple[int, ...],
    start_idx_offset: int = 2,
) -> tuple[Any, ...]:
  start_invars = ctx.invars[start_idx_offset:]
  if all(isinstance(invar, core.Literal) for invar in start_invars):
    slice_starts = start_invars
  else:
    assert (
        ctx.scalar_prefetch_fn is not None
    ), 'All start indices must be static literals if scalar_prefetch_fn is None'
    slice_starts = ctx.scalar_prefetch_fn()
  return tuple(
      max(0, min(int(invar.val), op_dim - size))
      if isinstance(invar, core.Literal)
      else jnp.clip(start, 0, op_dim - size)
      for invar, start, op_dim, size in zip(
          start_invars, slice_starts, operand_shape, slice_sizes, strict=True
      )
  )


@register_usage_rule(slicing.dynamic_slice_p)
def _dynamic_slice_usage_rule(ctx, used_out: set[Usage], **params):
  del params
  if Usage.SCALAR_PREFETCH in used_out:
    raise NotImplementedError('scalar prefetch not supported yet')
  elif Usage.REGULAR in used_out:
    usage = [used_out] + [{Usage.SCALAR_PREFETCH}] * (len(ctx.avals_in) - 1)
    return usage
  else:
    return [set()] * len(ctx.avals_in)


@register_eval_rule(slicing.dynamic_slice_p)
def _dynamic_slice_eval_rule(ctx, x, *args, **params):
  del args, params
  return _squeeze_to_out_block_shape(ctx, x)


@register_pull_block_spec_rule(slicing.dynamic_slice_p)
def _dynamic_slice_rule(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform,
    *,
    slice_sizes: tuple[int, ...],
):
  operand_aval = ctx.avals_in[0]
  operand_shape = operand_aval.shape

  def new_block_index_transform(*idxs):
    clamped_starts = _get_clamped_slice_starts(
        ctx, operand_shape, slice_sizes, start_idx_offset=1
    )
    if len(clamped_starts) != len(block_transform.block_shape):
      raise ValueError(
          f'Expected {len(block_transform.block_shape)} slice starts, got'
          f' {len(clamped_starts)}'
      )
    idx = block_transform.block_index_transform(*idxs)
    assert len(idx) == len(block_transform.block_shape)

    # Once we have the indices, we need to offset them by the dynamic slice
    # indices. The dynamic slice indices index the full array. For example,
    # let's say we have a [l, m, n] array and are provided 3 dynamic slice
    # start indices [i, j, k] with sizes [s_l, s_m, s_n]. To perform the slice,
    # we need to compute the indices of the block that correspond to that slice
    # in the [l, m, n] array. If we have block sizes [b_l, b_m, b_n], we require
    # that i % b_l == 0, j % b_m == 0, k % b_n == 0 and the slice sizes are
    # multiples of the block sizes. The indices of the block that correspond to
    # the slice are then given by (i // b_l, j // b_m, k // b_n).
    # We then add these block indices to block indices produced by the index
    # map
    block_indices = tuple(
        _offset_indexer(
            s, i, start, size, skip_divisibility_check=full_size == size
        )
        for i, s, start, size, full_size in zip(
            idx,
            block_transform.block_shape,
            clamped_starts,
            slice_sizes,
            operand_shape,
            strict=True,
        )
    )
    return block_indices

  new_block_transform = block_transform.replace(
      block_index_transform=new_block_index_transform,
  )
  return [new_block_transform] + [None] * (len(ctx.avals_in) - 1)


@register_usage_rule(slicing.dynamic_update_slice_p)
def _dynamic_update_slice_usage_rule(ctx, used_out: set[Usage], **params):
  if any(params.values()):
    raise NotImplementedError(
        f'dynamic_update_slice with params={params} not supported yet.'
    )
  if Usage.SCALAR_PREFETCH in used_out:
    raise NotImplementedError('scalar prefetch not supported yet')
  elif Usage.REGULAR in used_out:
    usage = [set(), used_out] + [{Usage.SCALAR_PREFETCH}] * (
        len(ctx.avals_in) - 2
    )
    return usage
  else:
    return [set()] * len(ctx.avals_in)


@register_eval_rule(slicing.dynamic_update_slice_p)
def _dynamic_update_slice_eval_rule(
    ctx, operand, update, *start_indices, **params
):
  del ctx, operand, start_indices
  if any(params.values()):
    raise NotImplementedError(
        f'dynamic_update_slice with params={params} not supported yet.'
    )
  # TODO(rdyro): Dynamic update slice supports a tile-aligned overwrite only.
  # Potentially support masked write with partial tile-misaligned update.
  return update


def _check_in_window(
    bs: pallas_core.BlockDim | int | None, shifted_idx, slice_size: int
):
  """Checks that a shifted update index fits within `slice_size`."""
  fmt_idx = shifted_idx
  match bs:
    case None | pallas_core.Squeezed():
      pred = (0 <= shifted_idx) & (shifted_idx < slice_size)
    case int() | pallas_core.Blocked():
      block_size = pallas_core.get_block_size(bs)
      if block_size == 0:
        raise NotImplementedError(
            'Zero-sized block dimensions are not supported.'
        )
      pred = (0 <= shifted_idx) & (shifted_idx < slice_size // block_size)
    case pallas_core.Element(block_size, _):
      pred = (0 <= shifted_idx) & (shifted_idx <= slice_size - block_size)
    case pallas_core.BoundedSlice():
      fmt_idx = shifted_idx.start
      pred = (0 <= shifted_idx.start) & (
          shifted_idx.start + shifted_idx.size <= slice_size
      )
    case _:
      raise ValueError(f'Unsupported block size {bs}')
  _maybe_static_check(
      pred,
      'dynamic_update_slice shifted index {shifted_idx} is outside update'
      ' window of size {slice_size}',
      shifted_idx=fmt_idx,
      slice_size=slice_size,
  )


@register_pull_block_spec_rule(slicing.dynamic_update_slice_p)
def _dynamic_update_slice_rule(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform,
    **params,
):
  if any(params.values()):
    raise NotImplementedError(
        f'dynamic_update_slice with params={params} not supported yet.'
    )
  if any(
      isinstance(b, pallas_core.Element) and b.padding != (0, 0)
      for b in block_transform.block_shape
  ):
    raise NotImplementedError(
        'dynamic_update_slice with padded Element block dimensions is not'
        ' supported.'
    )
  operand_shape = ctx.avals_in[0].shape
  update_shape = ctx.avals_in[1].shape

  def new_block_index_transform(*args):
    clamped_starts = _get_clamped_slice_starts(
        ctx, operand_shape, update_shape, start_idx_offset=2
    )
    if len(clamped_starts) != len(block_transform.block_shape):
      raise ValueError(
          f'Expected {len(block_transform.block_shape)} start indices, got'
          f' {len(clamped_starts)}'
      )
    idx = block_transform.block_index_transform(*args)
    assert len(idx) == len(block_transform.block_shape)
    out_idx = list(idx)
    bs = block_transform.block_shape
    for i in range(len(out_idx)):
      out_idx[i] = _offset_indexer(
          bs[i],
          out_idx[i],
          clamped_starts[i],
          update_shape[i],
          skip_divisibility_check=operand_shape[i] == update_shape[i],
          negate=True,
      )
      if operand_shape[i] != update_shape[i]:
        _check_in_window(bs[i], out_idx[i], update_shape[i])
    return tuple(out_idx)

  update_block_transform = block_transform.replace(
      block_index_transform=new_block_index_transform,
  )
  return [None, update_block_transform] + [
      None
  ] * (len(ctx.avals_in) - 2)


@register_pull_block_spec_rule(lax.dot_general_p)
def _dot_general_pull_rule(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform | None,
    *,
    dimension_numbers,
    **_,
) -> Sequence[BlockIndexTransform | None]:
  if block_transform is None:
    return [None, None]
  if any(_is_squeezed(bd) for bd in block_transform.block_shape):
    raise NotImplementedError(
        'dot_general with squeezed block dimensions is not supported.'
    )

  lhs_aval, rhs_aval = ctx.avals_in

  # Check assumptions: strictly 2D and no batch dimensions
  if not lhs_aval.ndim == 2 or not rhs_aval.ndim == 2:
    raise NotImplementedError('Only 2D dot_general supported.')
  (lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch) = dimension_numbers
  if lhs_batch or rhs_batch:
    raise NotImplementedError('Batch dimensions not supported')
  if len(lhs_contracting) != 1 or len(rhs_contracting) != 1:
    raise NotImplementedError('Multiple contracting dimensions not supported')

  lc = lhs_contracting[0]
  rc = rhs_contracting[0]
  contraction_shape = lhs_aval.shape[lc]
  assert contraction_shape == rhs_aval.shape[rc]

  def make_transform(block_transform, contraction_index, out_index):
    nc_index = 1 - contraction_index

    def transform(*idxs):
      out_idx = block_transform.block_index_transform(*idxs)
      ret_idx = [None, None]
      # Contraction dimension is full, so we always have block index 0.
      ret_idx[contraction_index] = 0
      ret_idx[nc_index] = out_idx[out_index]
      return tuple(ret_idx)

    block_shape = [None, None]
    # Contraction dimension is full; match Element vs Blocked for Mosaic.
    nc_dim = block_transform.block_shape[out_index]
    block_shape[contraction_index] = (
        pallas_core.Element(contraction_shape)
        if isinstance(nc_dim, pallas_core.Element)
        else contraction_shape
    )
    block_shape[nc_index] = nc_dim
    return block_transform.replace(
        block_shape=tuple(block_shape),
        block_index_transform=transform,
    )

  lhs_block_transform = make_transform(block_transform, lc, 0)
  rhs_block_transform = make_transform(block_transform, rc, 1)
  return [lhs_block_transform, rhs_block_transform]


@register_usage_rule(lax.dot_general_p)
def _dot_general_usage_rule(
    ctx: UsageRuleContext, used_out: set[Usage], **params
):
  del ctx, params
  if Usage.REGULAR in used_out:
    return [{Usage.REGULAR}, {Usage.REGULAR}]
  return [set(), set()]


@register_eval_rule(lax.dot_general_p)
def _dot_general_eval_rule(ctx: KernelEvalContext, x, y, **params):
  del ctx
  return lax.dot_general_p.bind(x, y, **params)


def _as_static_int(x: Any) -> int | None:
  """Unwraps a Python int, numpy integer, or 0-D integer array; else None."""
  if (
      isinstance(x, np.ndarray)
      and not x.ndim
      and np.issubdtype(x.dtype, np.integer)
  ):
    return int(x)
  if isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)):
    return int(x)
  return None


def _check_ref_slice(
    bd: pallas_core.BlockDim | int | None,
    start: Any | None,
    size: int,
    dim: int,
):
  if isinstance(bd, (int, pallas_core.Blocked, pallas_core.Element)):
    block_size = pallas_core.get_block_size(bd)
    if block_size == 0:
      raise NotImplementedError(
          'Zero-sized block dimensions are not supported.'
      )
    if isinstance(bd, (int, pallas_core.Blocked)):
      if start is not None:
        _maybe_static_check(
            start % block_size == 0,
            'slice_start={slice_start} is not a multiple of'
            ' block_size={block_size}',
            slice_start=start,
            block_size=block_size,
        )
      if size != dim:
        _maybe_static_check(
            size % block_size == 0,
            'slice_size={slice_size} is not a multiple of'
            ' block_size={block_size}',
            slice_size=size,
            block_size=block_size,
        )
    elif size != dim:
      _maybe_static_check(
          block_size <= size,
          'block_size={block_size} exceeds slice_size={slice_size}',
          block_size=block_size,
          slice_size=size,
      )
  if start is not None:
    _maybe_static_check(
        (0 <= start) & (start + size <= dim),
        'slice [{slice_start}:{slice_start}+{slice_size}] is outside'
        ' ref dimension={dim}',
        slice_start=start,
        slice_size=size,
        dim=dim,
    )


def _check_ref_block_in_slice(
    bd: pallas_core.BlockDim | int | None,
    idx: Any,
    size: int,
    dim: int,
):
  if size == dim:
    return
  if isinstance(bd, (int, pallas_core.Blocked)):
    extent = pallas_core.get_block_size(bd)
    off = idx * extent
  elif isinstance(bd, pallas_core.Element):
    extent = bd.block_size
    off = idx
  else:
    extent = 1
    off = idx
  _maybe_static_check(
      (0 <= off) & (off + extent <= size),
      'block [{off}:{off}+{extent}] is outside ref slice size={size}',
      off=off,
      extent=extent,
      size=size,
  )


def _normalize_ref_scalar_idx(s: Any, dim: int):
  """Unwraps 0-D integer arrays, wraps negative indices, and bounds-checks."""
  static_s = _as_static_int(s)
  if static_s is not None:
    s = static_s + dim if static_s < 0 else static_s
  else:
    s = jnp.where(s < 0, s + dim, s)
  _maybe_static_check(
      (0 <= s) & (s < dim),
      'index={index} is out of bounds for ref dimension={dim}',
      index=s,
      dim=dim,
  )
  return s


def _unpack_ref_indexer(ref_aval, tree, atoms, op_name: str):
  indexers = tree_util.tree_unflatten(tree, atoms)
  if len(indexers) > 1 or (
      indexers and not isinstance(indexers[0], indexing.NDIndexer)
  ):
    raise NotImplementedError(f'{op_name} not supported yet')
  if not indexers:
    return indexing.NDIndexer.make_trivial_indexer(ref_aval.shape)
  return indexers[0]


def _pull_ref_block_transform(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform,
    tree,
    idx_offset: int,
    op_name: str,
) -> BlockIndexTransform | None:
  if block_transform.block_shape is None:
    return block_transform
  ref_aval, *_ = ctx.avals_in
  indexer_aval = _unpack_ref_indexer(
      ref_aval, tree, ctx.avals_in[idx_offset:], op_name
  )
  indexer_invar = _unpack_ref_indexer(
      ref_aval, tree, ctx.invars[idx_offset:], op_name
  )
  if not all(
      bd is None
      or isinstance(bd, (int, pallas_core.Blocked, pallas_core.Squeezed))
      or (isinstance(bd, pallas_core.Element) and bd.padding == (0, 0))
      for bd in block_transform.block_shape
  ):
    raise NotImplementedError(f'{op_name} not supported yet')

  block_shape_iter = iter(block_transform.block_shape)
  block_shape = []
  # `(start, None)` for scalar-indexed axes, `(start, (bd, size, dim))` for
  # sliced axes (`start is None` marks a dynamic index).
  axis_shifts: list[
      tuple[
          int | None,
          tuple[pallas_core.BlockDim | int | None, int, int] | None,
      ]
  ] = []
  for idx_aval, idx_invar, dim in zip(
      indexer_aval.indices, indexer_invar.indices, ref_aval.shape, strict=True
  ):
    if not isinstance(idx_aval, indexing.Slice):
      # Scalar indexing (e.g. ref[3]) drops the dimension from the output.
      assert isinstance(idx_aval, core.ShapedArray) and not idx_aval.shape
      block_shape.append(pallas_core.Squeezed())
      scalar_idx = (
          _normalize_ref_scalar_idx(idx_invar.val, dim)
          if isinstance(idx_invar, core.Literal)
          else None
      )
      axis_shifts.append((scalar_idx, None))
      continue
    if not isinstance(idx_aval.size, int) or idx_aval.stride != 1:
      raise NotImplementedError(f'{op_name} not supported yet')
    bd = next(block_shape_iter)
    static_start = _as_static_int(
        idx_invar.start.val
        if isinstance(idx_invar.start, core.Literal)
        else idx_invar.start
    )
    _check_ref_slice(bd, static_start, idx_aval.size, dim)
    axis_shifts.append((static_start, (bd, idx_aval.size, dim)))
    block_shape.append(bd)
  assert next(block_shape_iter, None) is None

  # Closed-over VMEM Refs are never blocked by pallas_call (multiple slices of
  # the same local Ref must not collide as a DAG), and dynamic indices cannot
  # be pulled into a static BlockSpec index_map; eval slices them at runtime.
  ref_var = ctx.invars[0]
  if (
      (isinstance(ref_var, core.Var) and ref_var in ctx.constvars)
      or any(start is None for start, _ in axis_shifts)
  ):
    return None

  def new_block_index_transform(*idxs):
    idx = block_transform.block_index_transform(*idxs)
    idx_iter = iter(idx)
    out_indices = []
    for start, slice_info in axis_shifts:
      assert start is not None
      if slice_info is None:
        out_indices.append(start)
      else:
        bd, size, dim = slice_info
        i = next(idx_iter)
        _check_ref_block_in_slice(bd, i, size, dim)
        # Cannot reuse `_offset_indexer`: it checks modulo divisibility on
        # `Element` dims, while Ref slices permit unaligned `Element` tiles.
        if start == 0:
          out_indices.append(i)
        elif isinstance(bd, (int, pallas_core.Blocked)):
          out_indices.append(i + start // pallas_core.get_block_size(bd))
        else:
          out_indices.append(i + start)
    assert next(idx_iter, None) is None
    return tuple(out_indices)

  return block_transform.replace(
      block_shape=tuple(block_shape),
      block_index_transform=new_block_index_transform,
  )


def _eval_ref_block_indexer(
    ctx: KernelEvalContext,
    ref,
    idx,
    tree,
    idx_offset: int,
    op_name: str,
) -> tuple[Any, ...] | None:
  """Returns block indexer for an unblocked Ref, or None if already blocked."""
  ref_aval, *_ = ctx.avals_in
  indexer_aval = _unpack_ref_indexer(
      ref_aval, tree, ctx.avals_in[idx_offset:], op_name
  )
  indexer = _unpack_ref_indexer(ref_aval, tree, idx, op_name)
  ref_block_spec, *_ = ctx.in_block_specs
  if (
      ref_block_spec is not pallas_core.no_block_spec
      and ref_block_spec.block_shape is not None
      and ref.shape != ref_aval.shape
  ):
    # Ref argument was already blocked by the caller (e.g. pallas_call).
    assert ref.shape == _ref_block_shape(ref_block_spec.block_shape)
    return None

  (block_spec,) = ctx.out_block_specs
  assert block_spec.block_shape is not None
  (block_idx,) = ctx.get_out_block_indices()
  block_idx_iter = iter(block_idx)
  block_shape_iter = iter(block_spec.block_shape)
  block_indexer = []
  for idx_aval, s, dim in zip(
      indexer_aval.indices, indexer.indices, ref_aval.shape, strict=True
  ):
    if not isinstance(idx_aval, indexing.Slice):
      assert isinstance(idx_aval, core.ShapedArray) and not idx_aval.shape
      block_indexer.append(_normalize_ref_scalar_idx(s, dim))
      continue
    i = next(block_idx_iter)
    bd = next(block_shape_iter)
    _check_ref_slice(bd, s.start, idx_aval.size, dim)
    _check_ref_block_in_slice(bd, i, idx_aval.size, dim)
    match bd:
      case int() | pallas_core.Blocked():
        block_size = pallas_core.get_block_size(bd)
        block_indexer.append(indexing.ds(s.start + i * block_size, block_size))
      case pallas_core.Element(bs, (0, 0)):
        block_indexer.append(indexing.ds(s.start + i, bs))
      case pallas_core.Squeezed() | None:
        block_indexer.append(s.start + i)
      case _:
        raise NotImplementedError(
            f'{op_name} not supported yet for block shape {bd}'
        )
  assert next(block_idx_iter, None) is None
  assert next(block_shape_iter, None) is None
  return tuple(block_indexer)


@register_pull_block_spec_rule(state_primitives.swap_p)
def _swap_pull_rule(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform,
    *,
    tree,
):
  ref_bt = _pull_ref_block_transform(ctx, block_transform, tree, 2, 'swap')
  # The output and val block spec are the same.
  return [ref_bt, block_transform] + [None] * (len(ctx.avals_in) - 2)


@register_eval_rule(state_primitives.swap_p)
def _swap_eval_rule(ctx: KernelEvalContext, ref, val, *idx, tree):
  (block_spec,) = ctx.out_block_specs
  if block_spec.block_shape is None:
    return state_primitives.swap_p.bind(ref, val, *idx, tree=tree)
  block_indexer = _eval_ref_block_indexer(ctx, ref, idx, tree, 2, 'swap')
  if block_indexer is None:
    return ref.swap(val)
  return ref.swap(val, idx=block_indexer)


@register_pull_block_spec_rule(state_primitives.get_p)
def _get_pull_rule(
    ctx: PullRuleContext, block_transform: BlockIndexTransform, *, tree
):
  ref_bt = _pull_ref_block_transform(ctx, block_transform, tree, 1, 'get')
  return [ref_bt] + [None] * (len(ctx.avals_in) - 1)


@register_eval_rule(state_primitives.get_p)
def _get_eval_rule(ctx: KernelEvalContext, ref, *idx, tree):
  (block_spec,) = ctx.out_block_specs
  if block_spec.block_shape is None:
    return state_primitives.get_p.bind(ref, *idx, tree=tree)
  block_indexer = _eval_ref_block_indexer(ctx, ref, idx, tree, 1, 'get')
  if block_indexer is None:
    return ref.get()
  return ref.get(idx=block_indexer)


@register_eval_rule(lax.concatenate_p)
def _concatenate_eval_rule(ctx: KernelEvalContext, *args, dimension):
  # We now handle the case where each of the concatenated array dimensions
  # divides the block size.
  block_spec = ctx.out_block_specs[0]
  block_shape = block_spec.block_shape
  is_element_block = [isinstance(bd, pallas_core.Element) for bd in block_shape]
  if any(is_element_block):
    raise NotImplementedError(
        'Concatenation with Element indexing is not yet supported.'
    )
  block_dim = pallas_core.get_block_size(block_shape[dimension])

  if (
      not _is_squeezed(block_shape[dimension])
      and block_dim == sum(aval.shape[dimension] for aval in ctx.avals_in)
  ):
    # Handle special case if the block contains all of the concatenated
    # array.
    return lax.concatenate(
        args, dimension=_ref_block_axis(block_shape, dimension)
    )

  num_blocks = []
  for aval in ctx.avals_in:
    if aval.shape[dimension] % block_dim != 0:
      raise ValueError(
          f'Shape along concat dimension {dimension} must be divisible by the'
          f' block shape {block_shape[dimension]} for all children. Got shape'
          f' {aval.shape}.'
      )
    num_blocks.append(aval.shape[dimension] // block_dim)
  ends = np.cumsum(num_blocks).astype(np.int32)
  starts = np.concatenate(([0], ends[:-1])).astype(np.int32)

  block_indices = ctx.get_out_block_indices()[0]
  block_idx = block_indices[dimension]
  valid_index = 0
  for i in range(len(ctx.avals_in)):
    start, end = starts[i], ends[i]
    is_valid = (start <= block_idx) & (block_idx < end)
    valid_index = lax.select(is_valid, i, valid_index)
  out_dtype = args[0].dtype
  args = [a.astype(jnp.float32) if a.dtype == jnp.bfloat16 else a for a in args]
  valid_block = lax.select_n(valid_index, *args)
  return valid_block.astype(out_dtype)


@register_eval_rule(lax.stack_p)
def _stack_eval_rule(ctx: KernelEvalContext, *args, axis):
  block_shape = ctx.out_block_specs[0].block_shape
  if _is_squeezed(block_shape[axis]):
    assert len(args) == 1, len(args)
    return args[0]
  return lax.stack(args, axis=_ref_block_axis(block_shape, axis))


@register_eval_rule(lax.unstack_p)
def _unstack_eval_rule(ctx: KernelEvalContext, x, *, axis):
  return lax.unstack(
      x, axis=_ref_block_axis(ctx.in_block_specs[0].block_shape, axis)
  )


@register_pull_block_spec_rule(lax.concatenate_p)
def _concatenate_rule(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform,
    *,
    dimension: int,
):
  block_shape = block_transform.block_shape
  if any(
      bd is not None
      and not isinstance(bd, (int, pallas_core.Blocked, pallas_core.Squeezed))
      for bd in block_shape
  ):
    raise NotImplementedError(
        f'Concatenation with {block_shape} indexing is not yet supported.'
    )
  num_blocks = []
  block_dim = pallas_core.get_block_size(block_shape[dimension])
  if (
      not _is_squeezed(block_shape[dimension])
      and block_dim == sum(aval.shape[dimension] for aval in ctx.avals_in)
  ):
    # Handle special case if the block contains all of the concatenated
    # array.
    new_shapes = [
        util.tuple_update(
            block_transform.block_shape, dimension, aval.shape[dimension]
        )
        for aval in ctx.avals_in
    ]
    new_block_transforms = [
        block_transform.replace(block_shape=shape) for shape in new_shapes
    ]
    return new_block_transforms

  # We now handle the case where each of the concatenated array dimensions
  # divides the block size.
  for aval in ctx.avals_in:
    if aval.shape[dimension] % block_dim != 0:
      raise ValueError(
          f'Shape along concat dimension {dimension} must be divisible by the'
          f' block shape {block_shape[dimension]} for all children. Got shape'
          f' {aval.shape}.'
      )
    num_blocks.append(aval.shape[dimension] // block_dim)
  ends = np.cumsum(num_blocks).astype(np.int32)
  starts = np.concatenate(([0], ends[:-1])).astype(np.int32)

  def make_block_transform(child_index: int):
    def new_block_index_transform(*idxs):
      idx = block_transform.block_index_transform(*idxs)
      # Clamp out-of-range block indices for inactive concat children; during
      # symbolic containment checks `idx` is a `shape_poly` expression.
      offset = idx[dimension] - int(starts[child_index])
      hi = int(num_blocks[child_index] - 1)
      block_idx = (
          core.max_dim(0, core.min_dim(offset, hi))
          if core.is_symbolic_dim(offset)
          else jnp.clip(offset, 0, hi)
      )
      return util.tuple_update(idx, dimension, block_idx)

    return block_transform.replace(
        block_index_transform=new_block_index_transform
    )
  return [make_block_transform(i) for i in range(len(ctx.avals_in))]


@register_pull_block_spec_rule(lax.stack_p)
def _stack_pull_rule(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform,
    *,
    axis: int,
):
  block_shape = block_transform.block_shape
  if any(
      bd is not None
      and not isinstance(bd, (int, pallas_core.Blocked, pallas_core.Squeezed))
      for bd in block_shape
  ):
    raise NotImplementedError(
        f'Stack with {block_shape} indexing is not yet supported.'
    )
  block_dim = pallas_core.get_block_size(block_shape[axis])

  n = len(ctx.avals_in)
  if block_dim != n:
    raise NotImplementedError(
        "Stacking only supported when the block size along the stack axis "
        f"equals the number of inputs. Got block_dim={block_dim}, expected {n}."
    )

  new_block_shape = list(block_transform.block_shape)
  new_block_shape.pop(axis)

  def make_block_transform(child_index: int):
    def new_block_index_transform(*idxs):
      idx = list(block_transform.block_index_transform(*idxs))
      idx.pop(axis)
      return tuple(idx)

    return block_transform.replace(
        block_shape=tuple(new_block_shape),
        block_index_transform=new_block_index_transform
    )

  return [make_block_transform(i) for i in range(n)]


def _merge_multi_output_transforms(
    ctx: PullRuleContext,
    out_block_transforms: tuple[BlockIndexTransform | None, ...],
    pull_one: Callable[[BlockIndexTransform], BlockIndexTransform],
) -> list[BlockIndexTransform | None]:
  pulled = None
  for bt, usage in zip(out_block_transforms, ctx.out_usages, strict=True):
    if bt is None:
      # At least one sibling is blocked (all-None took _unblocked_pull_rule),
      # so a regularly used None conflicts.
      if Usage.REGULAR in usage:
        raise ValueError(
            'Fusion contains a DAG, cannot uniquely pull block specs.'
        )
      continue
    candidate = pull_one(bt)
    if pulled is None:
      pulled = candidate
    elif not _block_transforms_equal(
        pulled,
        candidate,
        ctx.block_idxs_avals,
        scalar_prefetch_avals=ctx.scalar_prefetch_avals,
        strict_mode=ctx.strict_mode,
        grid_len=ctx.grid_len,
        extra_index_maps=ctx.extra_index_maps,
    ):
      raise ValueError(
          'Fusion contains a DAG, cannot uniquely pull block specs.'
      )
  return [pulled]


def _full_block_dim(
    n: int,
    block_shape: tuple[pallas_core.BlockDim | int | None, ...],
) -> pallas_core.BlockDim:
  if any(isinstance(bd, pallas_core.Element) for bd in block_shape):
    return pallas_core.Element(n)
  return pallas_core.Blocked(n)


@register_pull_block_spec_rule(lax.unstack_p)
def _unstack_pull_rule(
    ctx: PullRuleContext,
    out_block_transforms: tuple[BlockIndexTransform | None, ...],
    *,
    axis: int,
):
  n = len(out_block_transforms)

  def _pull_one(bt: BlockIndexTransform) -> BlockIndexTransform:
    new_block_shape = list(bt.block_shape)
    new_block_shape.insert(axis, _full_block_dim(n, bt.block_shape))

    def new_block_index_transform(*idxs):
      idx = list(bt.block_index_transform(*idxs))
      idx.insert(axis, 0)
      return tuple(idx)

    return bt.replace(
        block_shape=tuple(new_block_shape),
        block_index_transform=new_block_index_transform,
    )

  return _merge_multi_output_transforms(ctx, out_block_transforms, _pull_one)


@register_pull_block_spec_rule(lax.split_p)
def _split_pull_rule(
    ctx: PullRuleContext,
    out_block_transforms: tuple[BlockIndexTransform | None, ...],
    *,
    sizes: Sequence[int],
    axis: int,
):
  aval_in = ctx.avals_in[0]

  # turn numpy ints into ints
  sizes = [int(s) for s in sizes]
  n = sum(sizes)
  if n != aval_in.shape[axis]:
    raise NotImplementedError(
        f'Sum of sizes {n} must be equal to dimension {axis} of the operand '
        f'shape {list(aval_in.shape)}.'
    )
  for size, bt in zip(sizes, out_block_transforms, strict=True):
    if bt is None:
      continue
    bd = bt.block_shape[axis]
    if isinstance(bd, (pallas_core.BoundedSlice, pallas_core.Indirect)) or (
        isinstance(bd, pallas_core.Element) and bd.padding != (0, 0)
    ):
      raise NotImplementedError(
          f'split with {bd} on split axis not supported yet.'
      )
    if pallas_core.get_block_size(bd) != size:
      raise NotImplementedError(
          f'split over partial blocks not supported yet: {aval_in.shape=},'
          f' {bt.block_shape=}, {sizes=}, {axis=}'
      )

  def _pull_one(bt: BlockIndexTransform) -> BlockIndexTransform:
    new_block_shape = list(bt.block_shape)
    new_block_shape[axis] = _full_block_dim(n, bt.block_shape)

    def new_block_index_transform(*idxs):
      idx = list(bt.block_index_transform(*idxs))
      idx[axis] = 0
      return tuple(idx)

    return bt.replace(
        block_shape=tuple(new_block_shape),
        block_index_transform=new_block_index_transform,
    )

  return _merge_multi_output_transforms(ctx, out_block_transforms, _pull_one)


@register_usage_rule(lax.broadcast_in_dim_p)
def _broadcast_in_dim_usage_rule(ctx, used_out: set[Usage], **params):
  del params
  if Usage.SCALAR_PREFETCH in used_out:
    raise NotImplementedError('scalar prefetch not supported yet')
  elif Usage.REGULAR in used_out:
    (in_aval,) = ctx.avals_in
    (is_prefetchable,) = ctx.prefetchable_in
    return [
        {Usage.SCALAR_PREFETCH}
        if not in_aval.shape and is_prefetchable
        else {Usage.REGULAR}
    ]
  else:
    return [set()]


@register_eval_rule(lax.broadcast_in_dim_p)
def _broadcast_in_dim_eval_rule(
    eval_ctx: KernelEvalContext, x, broadcast_dimensions, shape, **params
):
  del params  # Unused.
  in_shape = eval_ctx.avals_in[0].shape
  if in_shape == shape:
    # Dummy broadcast
    return x
  block_shape = eval_ctx.out_block_specs[0].block_shape
  dims = tuple(
      _ref_block_axis(block_shape, d)
      for d in broadcast_dimensions
      if not _is_squeezed(block_shape[d])
  )
  shape = _ref_block_shape(block_shape)
  return lax.broadcast_in_dim(x, broadcast_dimensions=dims, shape=shape)


@register_pull_block_spec_rule(lax.broadcast_in_dim_p)
def _broadcast_in_dim_pull_rule(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform,
    *,
    shape: tuple[int, ...],
    broadcast_dimensions: tuple[int, ...],
    sharding: jax_sharding.Sharding,
):
  del sharding

  in_shape = ctx.avals_in[0].shape
  if not in_shape:
    return [None]

  # Only genuine broadcasts (1 -> N>1) clamp index/block dim; 1 -> 1 passes
  # through so unbroadcast size-1 dims keep their block shape and index.
  def new_block_index_transform(*idxs):
    idx = block_transform.block_index_transform(*idxs)
    return tuple(
        0 if (d == 1 and shape[i] != 1) else idx[i]
        for i, d in zip(broadcast_dimensions, in_shape, strict=True)
    )

  new_block_shape = tuple(
      1 if (d == 1 and shape[i] != 1 and not _is_squeezed(b)) else b
      for i, d in zip(broadcast_dimensions, in_shape, strict=True)
      for b in (block_transform.block_shape[i],)
  )
  return [block_transform.replace(
      block_shape=new_block_shape,
      block_index_transform=new_block_index_transform)]


@register_eval_rule(lax.transpose_p)
def _transpose_eval_rule(
    eval_ctx: KernelEvalContext, x, permutation: tuple[int, ...]
):
  block_spec = eval_ctx.in_block_specs[0]
  block_shape = block_spec.block_shape
  block_shape_no_nones = tuple(
      bs
      for bs in block_shape
      if not (bs is None or isinstance(bs, pallas_core.Squeezed))
  )
  block_dims_iter = iter(range(len(block_shape_no_nones)))
  expanded_block_dims = [
      None
      if (bs is None or isinstance(bs, pallas_core.Squeezed))
      else next(block_dims_iter)
      for bs in block_shape
  ]
  assert next(block_dims_iter, None) is None
  permuted_block_dims = [expanded_block_dims[p] for p in permutation]
  new_permutation = [p for p in permuted_block_dims if p is not None]
  return lax.transpose(x, permutation=new_permutation)


@register_pull_block_spec_rule(lax.transpose_p)
def _transpose_pull_rule(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform,
    *,
    permutation: tuple[int, ...],
):

  block_shape = block_transform.block_shape
  inv_perm = tuple(np.argsort(permutation))
  new_shape = tuple(block_shape[i] for i in inv_perm)
  aval_in = ctx.avals_in[0]
  assert len(block_shape) == len(aval_in.shape)
  if set(permutation[-2:]) != set(range(len(permutation))[-2:]):
    raise NotImplementedError(
        'Cannot permute last two dimensions with leading dimensions.'
    )

  def new_block_index_transform(*idxs):
    original_idxs = block_transform.block_index_transform(*idxs)
    return tuple(original_idxs[i] for i in inv_perm)

  return [block_transform.replace(
      block_shape=new_shape,
      block_index_transform=new_block_index_transform)]


@register_eval_rule(lax.split_p)
def _split_eval_rule(
    eval_ctx: KernelEvalContext, x, sizes: Sequence[int], axis: int
):
  ref_axis = _ref_block_axis(eval_ctx.in_block_specs[0].block_shape, axis)
  outs = lax.split(x, sizes=sizes, axis=ref_axis)
  return [
      lax.squeeze(out, (ref_axis,))
      if bs is not pallas_core.no_block_spec
      and _is_squeezed(bs.block_shape[axis])
      else out
      for out, bs in zip(outs, eval_ctx.out_block_specs, strict=True)
  ]


@register_eval_rule(lax.tile_p)
def _tile_eval_rule(
    eval_ctx: KernelEvalContext, x, reps: tuple[int, ...]
):
  block_spec = eval_ctx.out_block_specs[0]
  if not all(
      _is_squeezed(dim) or isinstance(dim, (int, pallas_core.Blocked))
      for dim in block_spec.block_shape
  ):
    raise NotImplementedError(
        'tile with non-int block dimensions not supported yet'
    )
  block_shape = _ref_block_shape(block_spec.block_shape)
  if not all(
      out_dim % in_dim == 0 for out_dim, in_dim in zip(block_shape, x.shape)
  ):
    raise NotImplementedError(
        'Block size must be a multiple of the input size. '
        f'Got block {block_shape=} but input {x.shape}.'
    )
  reps_in_block = [
      out_dim // in_dim if out_dim >= in_dim else 1
      for out_dim, in_dim in zip(block_shape, x.shape)
  ]
  return lax.tile(x, reps_in_block)


@register_pull_block_spec_rule(lax.tile_p)
def _tile_pull_rule(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform,
    *,
    reps: tuple[int, ...],
):
  del reps
  block_shape = block_transform.block_shape
  aval_in = ctx.avals_in[0]
  assert len(block_shape) == len(aval_in.shape)
  if not all(
      _is_squeezed(dim) or isinstance(dim, (int, pallas_core.Blocked))
      for dim in block_shape
  ):
    raise NotImplementedError(
        'tile with non-int block dimensions not supported yet'
    )

  if not all(
      (pallas_core.get_block_size(block_dim) % in_dim == 0) or
      (in_dim % pallas_core.get_block_size(block_dim) == 0)
      for block_dim, in_dim in zip(block_shape, aval_in.shape)
  ):
    raise NotImplementedError(
        'Every block dimension must be either a multiple or factor of input. '
        f'Got block {block_shape} for input {aval_in.shape}'
    )

  new_shape = tuple(
      block_dim if _is_squeezed(block_dim)
      else min(pallas_core.get_block_size(block_dim), in_dim)
      for block_dim, in_dim in zip(block_shape, aval_in.shape)
  )

  def new_block_index_transform(*idxs):
    original_idxs = block_transform.block_index_transform(*idxs)
    return tuple(
        0 if pallas_core.get_block_size(block_dim) >= in_dim
        else orig_idx % (in_dim // pallas_core.get_block_size(block_dim))
        for orig_idx, block_dim, in_dim in zip(
            original_idxs, block_shape, aval_in.shape
        )
    )

  return [block_transform.replace(
      block_shape=new_shape,
      block_index_transform=new_block_index_transform)]


@register_eval_rule(lax.convert_element_type_p)
def _convert_element_type_eval_rule(
    eval_ctx: KernelEvalContext, x, new_dtype, **params
):
  del eval_ctx, params
  return lax.convert_element_type(x, new_dtype)


@register_pull_block_spec_rule(lax.convert_element_type_p)
def _convert_element_type_pull_rule(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform,
    *,
    new_dtype: jnp.dtype,
    weak_type: bool,
    sharding: jax_sharding.Sharding,
):
  del ctx, new_dtype, weak_type, sharding
  return [block_transform]


@register_eval_rule(core.pvary_p)
def _pvary_eval_rule(eval_ctx: KernelEvalContext, x, *, axes, **params):
  del eval_ctx, params
  if not config._check_vma.value:
    return x
  if isinstance(a := core.typeof(x), core.ShapedArray):
    axes = tuple(ax for ax in axes if ax not in a.mat.varying)
  return core.pvary(x, axes) if axes else x


@register_pull_block_spec_rule(core.pvary_p)
def _pvary_pull_rule(
    ctx: PullRuleContext, block_transform: BlockIndexTransform, **params
):
  del ctx, params
  return [block_transform]


@register_eval_rule(lax.bitcast_convert_type_p)
def _bitcast_convert_type_eval_rule(eval_ctx: KernelEvalContext, x, new_dtype):
  del eval_ctx
  return lax.bitcast_convert_type(x, new_dtype)


@register_pull_block_spec_rule(lax.bitcast_convert_type_p)
def _bitcast_convert_type_pull_rule(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform,
    *,
    new_dtype: jnp.dtype,
):
  (aval_in,), (aval_out,) = ctx.avals_in, ctx.avals_out
  # Different bitwidths change shape (even for sub-byte dtypes with itemsize 1).
  if aval_in.shape != aval_out.shape:
    raise NotImplementedError(
        'bitcast_convert_type with different bitwidths not supported yet:'
        f' old_dtype={aval_in.dtype}, {new_dtype=}'
    )
  return [block_transform]


@register_eval_rule(prng.random_bits_p)
def _random_bits_eval_rule(
    eval_ctx: KernelEvalContext, key, bit_width, shape, num_streams,
    out_sharding, order=None
):
  del shape, out_sharding
  if order is not None:
    raise NotImplementedError(
        "random_bits with order= is not supported in Pallas fuser.")
  block_spec = eval_ctx.out_block_specs[0]
  indices = eval_ctx.get_out_block_indices()[0]
  block_shape = _ref_block_shape(block_spec.block_shape)
  # This is the important part here: we fold in block indices into the key so
  # each block gets different random numbers.
  for idx in indices:
    key = random.fold_in(key, idx)
  return prng.random_bits(
      key, bit_width=bit_width, shape=block_shape, num_streams=num_streams
  )


@register_pull_block_spec_rule(prng.random_bits_p)
def _random_bits_pull_rule(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform,
    *,
    order=None,
    **_,
):
  del ctx, block_transform
  if order is not None:
    raise NotImplementedError(
        "random_bits with order= is not supported in Pallas fuser.")
  key_block_transform = BlockIndexTransform(
      block_shape=None,
      memory_space=pallas_core.MemorySpace.KEY)
  return [key_block_transform]


@register_eval_rule(prng.random_wrap_p)
def _random_wrap_eval_rule(eval_ctx: KernelEvalContext, arr, *, impl):
  del eval_ctx
  return random.wrap_key_data(arr, impl=impl)


@register_pull_block_spec_rule(prng.random_wrap_p)
def _random_wrap_pull_rule(
    ctx: PullRuleContext, block_transform: BlockIndexTransform, *, impl
):
  del ctx, block_transform, impl
  return [BlockIndexTransform(block_shape=None)]


@register_eval_rule(prng.random_fold_in_p)
def _random_fold_in_eval_rule(eval_ctx: KernelEvalContext, key, msg):
  del eval_ctx
  return prng.random_fold_in(key, msg)


@register_pull_block_spec_rule(prng.random_fold_in_p)
def _random_fold_in_pull_rule(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform,
    **_,
):
  del ctx, block_transform
  key_block_transform = BlockIndexTransform(
      block_shape=None, memory_space=pallas_core.MemorySpace.KEY
  )
  return [key_block_transform, None]


@register_eval_rule(lax.iota_p)
def _iota_eval_rule(
    eval_ctx: KernelEvalContext, *, dimension, shape, dtype, sharding
):
  del sharding
  block_spec = eval_ctx.out_block_specs[0]
  block_idx = eval_ctx.get_out_block_indices()[0]
  assert len(block_idx) == len(shape)
  iota_shape = _ref_block_shape(block_spec.block_shape)
  dim_ = _ref_block_axis(block_spec.block_shape, dimension)
  local_iota = lax.broadcasted_iota(dtype, iota_shape, dim_)
  match pallas_core._canonicalize_block_dim(block_spec.block_shape[dimension]):
    case pallas_core.Blocked(bs):
      offset = block_idx[dimension] * bs
    case pallas_core.Element(_, padding=(0, 0)):
      offset = block_idx[dimension]
    case bd:
      raise NotImplementedError(f'iota not supported yet for block shape {bd}')
  return local_iota + lax.convert_element_type(offset, dtype)


@register_pull_block_spec_rule(lax.iota_p)
def _iota_pull_rule(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform,
    *,
    dtype: jnp.dtype,
    dimension: int,
    shape: tuple[int, ...],
    sharding: jax_sharding.Sharding,
):
  del ctx, sharding, dtype, shape
  match pallas_core._canonicalize_block_dim(
      block_transform.block_shape[dimension]):
    case pallas_core.Squeezed():
      raise ValueError(f'Cannot pull iota along dimension {dimension} with'
                       ' squeezed block size.')
    case pallas_core.Blocked() | pallas_core.Element(_, padding=(0, 0)):
      return []
    case bd:
      raise NotImplementedError(f'iota not supported yet for block type {bd}')


def _pattern_match_lanes_to_sublanes_reshape(
    aval_in: core.ShapedArray,
    aval_out: core.ShapedArray,
) -> bool:
  # Pattern matches a reshape of the form (..., n * l) -> (..., n, l)
  # where l is a multiple of 128.
  if len(aval_in.shape) < 1 or len(aval_out.shape) < 2:
    return False
  *leading_out, last_dim_in = aval_in.shape
  *leading_in, second_to_last_dim_out, last_dim = aval_out.shape
  if leading_in != leading_out:
    return False
  if second_to_last_dim_out * last_dim != last_dim_in:
    return False
  if last_dim % 128 != 0:
    return False
  return True


@register_pull_block_spec_rule(lax.reshape_p)
def _reshape_pull_rule(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform,
    *,
    dimensions: tuple[int, ...] | None,
    new_sizes: tuple[int, ...],
    sharding: jax_sharding.Sharding,
):
  del sharding, new_sizes
  if dimensions is not None:
    raise NotImplementedError('reshape with None dimensions not supported yet')
  aval_in = ctx.avals_in[0]
  aval_out = ctx.avals_out[0]

  block_shape = block_transform.block_shape
  shape_in = aval_in.shape
  shape_out = aval_out.shape
  assert np.prod(shape_in) == np.prod(shape_out)
  if 0 in shape_in or 0 in shape_out:
    raise NotImplementedError(
        f'Zero-sized reshape {shape_in} -> {shape_out} is not supported.'
    )

  # Handle merged dims; i.e. (..., m, n, ...) -> (..., m * n, ...).
  i = 0
  j = 0
  merged_dims = []

  while i < len(shape_in) and j < len(shape_out):
    merged = []
    while not merged or np.prod(merged) < shape_out[j]:
      merged.append(shape_in[i])
      i += 1

    if np.prod(merged) > shape_out[j]:
      break  # Dimension has been split (or something more complex).

    merged_dims.append(merged)
    j += 1
  # Handle trailing size-1 input dims without turning unmerged axes into merges.
  trailing_in_ones = 0
  if (
      j == len(shape_out)
      and i < len(shape_in)
      and np.prod(shape_in[i:]) == 1
  ):
    trailing_in_ones = len(shape_in) - i
    i = len(shape_in)

  if (i == len(shape_in)) and np.prod(shape_out[j:]) == 1:
    # Trailing size-1 output dims are dropped; block dim must be unpadded size 1
    # (e.g. lane-padded TPU blocks like (8, 128, 128) would mismatch at eval).
    for bd in block_shape[j:]:
      if pallas_core._canonicalize_block_dim(bd) not in (
          pallas_core.Squeezed(), pallas_core.Blocked(1), pallas_core.Element(1)
      ):
        raise NotImplementedError(
            f'Cannot pull {block_shape=} across reshape {shape_in} ->'
            f' {shape_out}: trailing size-1 dim requires block size 1, got'
            f' {bd}.'
        )
    new_block_shape = []
    new_grids = []

    for d, bd, merged in zip(shape_out, block_shape, merged_dims):  # pyrefly#2385
      bs = pallas_core.get_block_size(bd)
      if bs == 0:
        raise NotImplementedError(
            'Zero-sized block dimensions are not supported.'
        )

      if len(merged) == 1:
        new_grids.append((pallas_utils.cdiv(merged[0], bs),))
        new_block_shape.append(bd)
        continue

      if not isinstance(bd, (int, pallas_core.Blocked)):
        raise NotImplementedError('reshape merge must use `Blocked` block size')

      num_blocks = pallas_utils.cdiv(d, bs)
      new_block_dims = []
      for md in reversed(merged):
        if bs % md == 0:
          new_block_dims.append(md)
          bs //= md
        elif md % bs == 0:
          new_block_dims.append(bs)
          bs = 1
        else:
          orig_bs = pallas_core.get_block_size(bd)
          raise NotImplementedError(
              f'Cannot pull BlockSpec with block_shape={block_shape} across'
              f' reshape merge {shape_in} -> {shape_out}: Merging input'
              f' dimensions {tuple(merged)} into output dimension {d} with'
              f' block size {orig_bs} produces a non-rectangular tile in the'
              ' input buffer. In Pallas, blocks must be rectangular tiles, but'
              f' a 1D block of size {orig_bs} cuts across inner dimension {md}'
              f' (remaining size {bs} is not divisible by {md}).'
              f' Hint: Make the block size divisible by {md}.'
          )
      if bs != 1:
        raise NotImplementedError(
            f'Cannot pull block size {pallas_core.get_block_size(bd)} across'
            f' reshape merge {shape_in} -> {shape_out}: block size exceeds'
            f' merged dimension {d}.'
        )

      new_block_dims.reverse()
      new_block_shape.extend(new_block_dims)
      new_grid = [
          np.int32(md // pallas_core.get_block_size(b))
          for md, b in zip(merged, new_block_dims)
      ]
      new_grids.append(tuple(new_grid))

      if np.prod(new_grid) != num_blocks:
        raise NotImplementedError('reshape merge must maintain grid size')
    if trailing_in_ones:
      pad_dim = (
          pallas_core.Element(1)
          if any(isinstance(b, pallas_core.Element) for b in block_shape)
          else 1
      )
      new_block_shape.extend((pad_dim,) * trailing_in_ones)

    def _unravel_symbolic_index(idx, grid):
      out = []
      for g in reversed(grid[1:]):
        idx, r = divmod(idx, int(g))
        out.append(r)
      return (idx, *reversed(out))

    def new_block_index_transform(*idxs):
      # NOTE: The `zip` will drop indices for any trailing `1` dims.
      unraveled = (
          (idx,)
          if len(new_grid) == 1
          else (0,) * len(new_grid)
          if all(g == 1 for g in new_grid)
          else _unravel_symbolic_index(idx, new_grid)
          if core.is_symbolic_dim(idx)
          else jnp.unravel_index(idx, new_grid)
          for idx, new_grid in zip(
              block_transform.block_index_transform(*idxs), new_grids
          )
      )
      return sum(unraveled, ()) + (0,) * trailing_in_ones

    return [block_transform.replace(
            block_shape=tuple(new_block_shape),
                block_index_transform=new_block_index_transform,)]

  # Handle the case where we reshape from (..., n * l) -> (..., n, l)
  if _pattern_match_lanes_to_sublanes_reshape(aval_in, aval_out):
    if not isinstance(block_shape[-1], (int, pallas_core.Blocked)):
      raise NotImplementedError(
          f'reshape must use Blocked block size on lanes: {block_shape}'
      )
    if not isinstance(block_shape[-2], (int, pallas_core.Blocked)):
      raise NotImplementedError(
          f'reshape must use Blocked block size on sublanes: {block_shape}'
      )
    last_dim = aval_out.shape[-1]
    block_sublane_dim, block_lane_dim = (
        pallas_core.get_block_size(block_shape[-2]),
        pallas_core.get_block_size(block_shape[-1]),
    )
    total_block_size = block_sublane_dim * block_lane_dim
    if total_block_size == 0:
      raise NotImplementedError(
          'Zero-sized block dimensions are not supported.'
      )
    if total_block_size % 128 != 0:
      raise NotImplementedError(
          'reshape with non-128 aligned block size on lanes not supported yet'
      )
    if block_lane_dim != last_dim:
      raise NotImplementedError(
          'reshape with non-matching block size on lanes not supported yet:'
          f' {block_shape}'
      )
    new_block_shape = (*block_shape[:-2], total_block_size)

    def new_block_index_transform(*idxs):
      *idx, second_to_last, last = block_transform.block_index_transform(*idxs)
      # last should always be 0
      if isinstance(last, int) and last != 0:
        raise NotImplementedError(
            'Must select entire block on last dimension for reshape'
        )
      return *idx, second_to_last

    return [block_transform.replace(
                block_shape=new_block_shape,
                block_index_transform=new_block_index_transform,)]

  raise NotImplementedError(f'reshape not supported yet: {aval_in}, {aval_out}')


@register_eval_rule(lax.reshape_p)
def _reshape_eval_rule(
    eval_ctx: KernelEvalContext, x, *, dimensions, new_sizes, sharding
):
  del sharding, dimensions, new_sizes
  out_shape = _ref_block_shape(eval_ctx.out_block_specs[0].block_shape)
  # Because we have restricted the pull block spec rule, we can just apply a
  # basic reshape here.
  x = x.reshape(out_shape)
  return x


@register_pull_block_spec_rule(lax.reduce_sum_p)
def _reduce_sum_pull_rule(
    ctx: PullRuleContext,
    block_transform: BlockIndexTransform,
    *,
    axes: tuple[int, ...],
    out_sharding,
):
  del out_sharding
  aval_in = ctx.avals_in[0]
  new_block_shape = []
  block_shape = iter(block_transform.block_shape)
  for i, d in enumerate(aval_in.shape):
    if i in axes:
      new_block_shape.append(pallas_core.Blocked(d))
    else:
      new_block_shape.append(next(block_shape))
  assert next(block_shape, None) is None

  def new_block_index_transform(*idxs):
    idx = block_transform.block_index_transform(*idxs)
    new_idx = []
    idx_iter = iter(idx)
    for i in range(len(aval_in.shape)):
      if i in axes:
        new_idx.append(0)
      else:
        new_idx.append(next(idx_iter))
    assert next(idx_iter, None) is None
    return tuple(new_idx)

  new_block_transform = block_transform.replace(
      block_shape=tuple(new_block_shape),
      block_index_transform=new_block_index_transform
  )
  return [new_block_transform]


@register_eval_rule(lax.reduce_sum_p)
def _reduce_sum_eval_rule(
    ctx: KernelEvalContext,
    x,
    *,
    axes: tuple[int, ...],
    out_sharding,
):
  del out_sharding
  aval_in = ctx.avals_in[0]
  block_shape = tuple(ctx.in_block_specs[0].block_shape)
  for i in axes:
    if pallas_core.get_block_size(block_shape[i]) != aval_in.shape[i]:
      raise NotImplementedError(
          f'reduce_sum on partial blocks not supported: {aval_in=},'
          f' {block_shape=}'
      )
  ref_block_axes = tuple(_ref_block_axis(block_shape, i) for i in axes)
  return lax.reduce_sum(x, axes=ref_block_axes)


# Higher order primitives


@register_usage_rule(pjit.jit_p)
def _call_jaxpr_usage_rule(
    ctx: UsageRuleContext,
    used_out: Sequence[set[Usage]],
    *,
    jaxpr: core.Jaxpr,
    prefetchable_in: Sequence[bool] | None = None,
    **_,
):
  pref_in = ctx.prefetchable_in if prefetchable_in is None else prefetchable_in
  pref = {v for v, p in zip(jaxpr.invars, pref_in, strict=True) if p}
  read_env = compute_usage(jaxpr, used_out, prefetchable_invars=pref)
  return util.safe_map(read_env, jaxpr.invars)


@register_usage_rule(custom_derivatives.custom_jvp_call_p)
@register_usage_rule(custom_derivatives.custom_vjp_call_p)
def _custom_derivative_usage_rule(
    ctx: UsageRuleContext,
    used_out: list[set[Usage]],
    *,
    call_jaxpr: core.Jaxpr,
    **_,
):
  return _call_jaxpr_usage_rule(ctx, used_out, jaxpr=call_jaxpr)


# CustomVJPTraced invars are (*consts, *fwd_consts, *args); CustomJVPTraced
# invars are (*consts, *args). in_avals[k] may be nested pytrees.
def _hi_custom_ad_const_counts(prim) -> tuple[int, int]:
  num_consts = len(tree.leaves(prim.in_avals[0]))
  num_fwd_consts = (
      len(tree.leaves(prim.in_avals[1]))
      if isinstance(prim, hijax.CustomVJPTraced) else 0
  )
  return num_consts, num_fwd_consts


@register_usage_rule(hijax.call_hi_primitive_p)
def _custom_call_hi_primitive_usage_rule(
    ctx: UsageRuleContext,
    used_out: list[set[Usage]],
    *,
    _prim,
):
  if isinstance(_prim, (hijax.CustomVJPTraced, hijax.CustomJVPTraced)):
    num_consts, num_fwd_consts = _hi_custom_ad_const_counts(_prim)
    # CustomVJPTraced invars are (*consts, *fwd_consts, *args), while
    # _prim.traced.jaxpr.invars omits fwd_consts.
    prefetchable_in = (
        *ctx.prefetchable_in[:num_consts],
        *ctx.prefetchable_in[num_consts + num_fwd_consts :],
    )
    in_usages = _call_jaxpr_usage_rule(
        ctx, used_out, jaxpr=_prim.traced.jaxpr, prefetchable_in=prefetchable_in
    )
    fwd_pad = [set() for _ in range(num_fwd_consts)]
    return [*in_usages[:num_consts], *fwd_pad, *in_usages[num_consts:]]
  return [set().union(*used_out)] * len(ctx.avals_in)


def _block_specs_match(
    bs1: pallas_core.BlockSpec | pallas_core.NoBlockSpec,
    bs2: pallas_core.BlockSpec | pallas_core.NoBlockSpec,
    *,
    grid_len: int,
    scalar_prefetch: Any = (),
    strict_mode: bool = True,
    extra_index_maps: ExtraIndexMaps | None = None,
) -> bool:
  """Like `_block_specs_equal`, comparing `index_map` jaxprs in strict mode."""
  if not _block_specs_equal(bs1, bs2, strict_mode=False):
    return False
  if (
      not strict_mode
      or bs1 is pallas_core.no_block_spec
      or bs1.block_shape is None
      or bs1.index_map == bs2.index_map
  ):
    return True
  grid_avals = (core.ShapedArray((), jnp.int32),) * grid_len
  sp_avals = tree.map(core.typeof, scalar_prefetch or ())
  return _compare_index_transforms(
      lambda idxs: _eval_block_spec_index_map(bs1, idxs),
      lambda idxs: _eval_block_spec_index_map(bs2, idxs),
      (grid_avals,),
      sp_avals,
      grid_len=grid_len,
      extra_index_maps=extra_index_maps,
  )


@register_eval_rule(pjit.jit_p)
def _call_jaxpr_eval_rule(
    ctx: KernelEvalContext,
    *args,
    jaxpr: core.Jaxpr,
    num_consts: int = 0,
    expected_in_specs: tuple[Any, ...] | None = None,
    **kwargs,
):
  del kwargs
  if jaxpr.consts or num_consts:
    raise NotImplementedError(f'{ctx.prim.name} with consts not supported yet')
  read_usage_env = _nested_call_usage_env(jaxpr, ctx.out_usages)
  # Primal calls are already validated by outer pull_block_spec; skip strict
  # re-comparison unless validating a newly traced jaxpr (e.g. JVP).
  pulled_in_specs, env = _pull_block_spec(
      jaxpr,
      ctx.out_block_specs,
      read_usage_env=read_usage_env,
      grid_len=len(ctx.program_ids),
      strict_mode=False if expected_in_specs is None else ctx.strict_mode,
      extra_index_maps=ctx.extra_index_maps,
      out_usages=ctx.out_usages,
  )
  if expected_in_specs is not None:
    for invar, expected_bs, pulled_bs in zip(
        jaxpr.invars, expected_in_specs, pulled_in_specs, strict=True
    ):
      if Usage.REGULAR in read_usage_env(invar) and not _block_specs_match(
          expected_bs,
          pulled_bs,
          grid_len=len(ctx.program_ids),
          scalar_prefetch=ctx.scalar_prefetch,
          strict_mode=ctx.strict_mode,
          extra_index_maps=ctx.extra_index_maps,
      ):
        raise ValueError(
            f'Inconsistent input block specs in {ctx.prim.name}: pulled'
            f' {pulled_bs} does not match expected {expected_bs}.'
        )
  out_tree = tree_util.tree_structure(tuple(jaxpr.outvars))
  in_tree = tree_util.tree_structure((tuple(jaxpr.invars), {}))
  kernel_fn = make_kernel_function(
      jaxpr,
      (),
      in_tree,
      out_tree,
      read_usage_env,
      env,
      _identity_scalar_prefetch_handler,
      extra_index_maps=ctx.extra_index_maps,
      strict_mode=ctx.strict_mode,
  )
  return kernel_fn(ctx.get_program_ids(), ctx.scalar_prefetch, *args)


@register_eval_rule(custom_derivatives.custom_jvp_call_p)
def _custom_jvp_eval_rule(
    ctx: KernelEvalContext,
    *args,
    call_jaxpr: core.Jaxpr,
    jvp_jaxpr_fun: Any,
    num_consts: int = 0,
    symbolic_zeros: bool = False,
):
  if call_jaxpr.consts or num_consts:
    raise NotImplementedError(f'{ctx.prim.name} with consts not supported yet')

  def fn_jvp(primals, tangents):
    mesh = next(
        (
            v.aval.sharding.mesh
            for v in call_jaxpr.invars
            if isinstance(v.aval, core.ShapedArray)
            and not v.aval.sharding.mesh.empty
        ),
        None,
    )
    ctx_mgr = (
        mesh_lib.use_abstract_mesh(mesh)
        if mesh is not None
        else contextlib.nullcontext()
    )
    call_vma = bool(mesh and mesh.manual_axes and config._check_vma.value)
    # Unused inputs arrive as None; only treat them as zero under symbolic_zeros
    # (when symbolic_zeros=False, None passes through to unused invars).
    zeros = tuple(
        (symbolic_zeros and t is None)
        or type(t) is custom_derivatives.SymbolicZero
        for t in tangents
    )
    with ctx_mgr, config._check_vma(call_vma):
      jvp_jaxpr, jvp_consts, out_zeros = jvp_jaxpr_fun.call_wrapped(*zeros)
    if jvp_jaxpr.consts or jvp_consts:
      raise NotImplementedError(
          f'{ctx.prim.name} jvp with consts not supported yet'
      )
    nz_tangents = tuple(
        t for t, z in zip(tangents, zeros, strict=True) if not z
    )
    jvp_in_specs = (
        *ctx.in_block_specs,
        *(bs for bs, z in zip(ctx.in_block_specs, zeros, strict=True) if not z),
    )
    # Deduplicate equivalent output specs (with matching single-block axes) so
    # _init_block_transforms shares output-index slots after re-wrapping.
    seen: list[tuple[Any, Any]] = []
    canon_out_specs = []
    for bs, v in zip(ctx.out_block_specs, call_jaxpr.outvars, strict=True):
      idx_avals = _block_idxs_avals(bs, v.aval.shape)
      match = next(
          (
              prev_bs
              for prev_bs, prev_avals in seen
              if prev_avals == idx_avals
              and _block_specs_match(
                  bs,
                  prev_bs,
                  grid_len=len(ctx.program_ids),
                  scalar_prefetch=ctx.scalar_prefetch,
                  strict_mode=True,
                  extra_index_maps=ctx.extra_index_maps,
              )
          ),
          None,
      )
      if match is None:
        seen.append((bs, idx_avals))
        canon_out_specs.append(bs)
      else:
        canon_out_specs.append(match)
    jvp_ctx = dataclasses.replace(
        ctx,
        out_block_specs=(
            *canon_out_specs,
            *(bs for bs, z in zip(canon_out_specs, out_zeros, strict=True)
              if not z),
        ),
        out_usages=(
            *ctx.out_usages,
            *(u for u, z in zip(ctx.out_usages, out_zeros, strict=True)
              if not z),
        ),
    )
    n_out = len(call_jaxpr.outvars)
    outs = _call_jaxpr_eval_rule(
        jvp_ctx, *primals, *nz_tangents, jaxpr=jvp_jaxpr,
        expected_in_specs=jvp_in_specs,
    )
    out_primals, nz_out_tangents = outs[:n_out], iter(outs[n_out:])
    zero_tangent = (
        custom_derivatives.SymbolicZero
        if symbolic_zeros else ad_util.zeros_like_aval
    )
    out_tangents = []
    for p, z in zip(out_primals, out_zeros, strict=True):
      t = None if z else next(nz_out_tangents)
      out_tangents.append(
          None if p is None
          else (zero_tangent(core.typeof(p).to_tangent_aval()) if z else t)
      )
    assert next(nz_out_tangents, None) is None
    return out_primals, tuple(out_tangents)

  # Force classic custom_jvp_call_p so checkify effects from pl.ds work in
  # primal bodies and backend lowering sees custom_jvp_call_p directly.
  with config.custom_jvp3(False):
    @custom_derivatives.custom_jvp
    def fn(*primals):
      return _call_jaxpr_eval_rule(ctx, *primals, jaxpr=call_jaxpr)

    fn.defjvp(fn_jvp, symbolic_zeros=symbolic_zeros)
    return fn(*args)


@register_eval_rule(custom_derivatives.custom_vjp_call_p)
def _custom_derivative_eval_rule(
    ctx: KernelEvalContext,
    *args,
    call_jaxpr: core.Jaxpr,
    num_consts: int = 0,
    **kwargs,
):
  del kwargs
  if call_jaxpr.consts or num_consts:
    raise NotImplementedError(f'{ctx.prim.name} with consts not supported yet')

  def _no_ad(*_):
    raise NotImplementedError(
        f'Differentiating a fused kernel_fn through {ctx.prim.name} is not'
        ' supported; apply autodiff before pull_block_spec.'
    )

  # Force classic custom_vjp_call_p so checkify effects from pl.ds work under
  # custom_vjp3=True and backend lowering sees custom_vjp_call_p directly.
  with config.custom_vjp3(False):
    @custom_derivatives.custom_vjp
    def fn(*primals):
      return _call_jaxpr_eval_rule(ctx, *primals, jaxpr=call_jaxpr)

    fn.defvjp(_no_ad, _no_ad)
    return fn(*args)


@register_pull_block_spec_rule(pjit.jit_p)
def _call_jaxpr_pull_block_spec_rule(
    ctx: PullRuleContext,
    out_block_transforms,
    *,
    jaxpr: core.Jaxpr,
    num_consts: int = 0,
    **kwargs,
):
  del kwargs
  if jaxpr.consts or num_consts:
    raise NotImplementedError(f'{ctx.prim.name} with consts not supported yet')
  read_usage_env = _nested_call_usage_env(jaxpr, ctx.out_usages)
  out_block_transforms = tuple(
      bt if Usage.REGULAR in u else _unused
      for bt, u in zip(out_block_transforms, ctx.out_usages, strict=True)
  )
  outer_constvars = frozenset(
      iv
      for ov, iv in zip(ctx.invars, jaxpr.invars, strict=True)
      if isinstance(ov, core.Var) and ov in ctx.constvars
  )
  in_block_transforms, _ = _pull_block_transform(
      jaxpr,
      out_block_transforms,
      read_usage_env=read_usage_env,
      grid_len=ctx.grid_len,
      strict_mode=ctx.strict_mode,
      block_idxs_avals=ctx.block_idxs_avals,
      scalar_prefetch_avals=ctx.scalar_prefetch_avals,
      extra_index_maps=ctx.extra_index_maps,
      outer_constvars=outer_constvars,
  )
  return in_block_transforms


@register_pull_block_spec_rule(custom_derivatives.custom_jvp_call_p)
@register_pull_block_spec_rule(custom_derivatives.custom_vjp_call_p)
def _custom_derivative_pull_block_spec_rule(
    ctx: PullRuleContext,
    out_block_transforms,
    *,
    call_jaxpr: core.Jaxpr,
    **kwargs,
):
  return _call_jaxpr_pull_block_spec_rule(
      ctx, out_block_transforms, jaxpr=call_jaxpr, **kwargs
  )


@register_pull_block_spec_rule(hijax.call_hi_primitive_p)
def _custom_call_hi_primitive_pull_block_spec_rule(
    ctx: PullRuleContext, out_block_transforms, *, _prim
):
  if isinstance(_prim, (hijax.CustomVJPTraced, hijax.CustomJVPTraced)):
    return _call_jaxpr_pull_block_spec_rule(
        ctx,
        out_block_transforms,
        jaxpr=_prim.traced.jaxpr,
        num_consts=sum(_hi_custom_ad_const_counts(_prim)),
    )
  return _prim.pull_block_spec_rule(ctx, out_block_transforms)


def _trace_hi_jvp_jaxpr(prim: hijax.CustomJVPTraced, *zeros: bool):
  """Traces `prim.jvp_rule` into the `(jaxpr, consts, out_zeros)` tuple."""
  primal_avals = prim.traced.jaxpr.in_avals
  in_avals = (
      *primal_avals,
      *(
          a.to_tangent_aval()
          for a, z in zip(primal_avals, zeros, strict=True)
          if not z
      ),
  )
  out_zeros: tuple[bool, ...] = ()

  def _jvp(*primals_and_nz_tangents):
    nonlocal out_zeros
    n = len(zeros)
    ps, nz_ts = primals_and_nz_tangents[:n], iter(primals_and_nz_tangents[n:])
    ts = tuple(
        ad_util.Zero(a.to_tangent_aval()) if z else next(nz_ts)
        for a, z in zip(primal_avals, zeros, strict=True)
    )
    p_out, t_out = prim.jvp_rule(
        tree_util.tree_unflatten(prim.in_tree, ps),
        tree_util.tree_unflatten(prim.in_tree, ts),
    )
    out_zeros = tuple(isinstance(t, ad_util.Zero) for t in t_out)
    return [*p_out, *(t for t in t_out if not isinstance(t, ad_util.Zero))]

  debug_info = prim.traced.jaxpr.debug_info.with_unknown_names()
  jvp_jaxpr, _ = pe.trace_to_jaxpr_nocache(
      _jvp, ft.flatten_args(*in_avals), debug_info
  )
  jvp_jaxpr, jvp_consts = pe.separate_consts(jvp_jaxpr)
  return jvp_jaxpr, jvp_consts, out_zeros


@register_eval_rule(hijax.call_hi_primitive_p)
def _custom_call_hi_primitive_eval_rule(
    ctx: KernelEvalContext, *args, _prim
):
  if isinstance(_prim, hijax.CustomJVPTraced):
    return _custom_jvp_eval_rule(
        ctx,
        *args,
        call_jaxpr=_prim.traced.jaxpr,
        jvp_jaxpr_fun=lu.wrap_init(
            functools.partial(_trace_hi_jvp_jaxpr, _prim),
            debug_info=_prim.traced.jaxpr.debug_info.with_unknown_names(),
        ),
        num_consts=sum(_hi_custom_ad_const_counts(_prim)),
        symbolic_zeros=bool(_prim.symbolic_zeros),
    )
  if isinstance(_prim, hijax.CustomVJPTraced):
    return _custom_derivative_eval_rule(
        ctx,
        *args,
        call_jaxpr=_prim.traced.jaxpr,
        num_consts=sum(_hi_custom_ad_const_counts(_prim)),
    )
  return tree.leaves(_prim.block_eval_rule(ctx, *args))


@functools.partial(api_boundary, repro_api_name="fuser.push_block_spec")
def push_block_spec(
    f: Callable,
    *in_spec_args,
    scalar_prefetch_handler: Any | None = None,
    grid_len: int | None = None,
    strict_mode: bool = True,
    return_out_type: bool = False,
    **in_spec_kwargs,
):
  """Derives the output block specs of ``f`` from the block specs of its inputs.

  "Pushing" is the reverse of :func:`pull_block_spec`: given which block of
  each input a kernel produces at each grid step, it finds the matching block
  of ``f``'s output. This is used for output fusions, where the kernel's own
  output block spec is known and the block spec of the final, fused output is
  not. For example, if ``f`` is ``lambda y: y.T`` and the input spec is
  ``BlockSpec((8, 128), lambda i, j: (i, j))``, the pushed output spec is
  ``BlockSpec((128, 8), lambda i, j: (j, i))``.

  Args:
    f: The function to push block specs through, usually an output fusion.
    *in_spec_args: Block specs matching the positional arguments of ``f``.
    scalar_prefetch_handler: See :func:`pull_block_spec`.
    grid_len: See :func:`pull_block_spec`.
    strict_mode: See :func:`pull_block_spec`.
    return_out_type: If ``True``, also return the output types of ``f``, e.g.
      to use as the ``out_shape`` of the kernel.
    **in_spec_kwargs: Block specs matching the keyword arguments of ``f``.

  Returns:
    A function that takes the arguments of ``f`` and returns the output block
    specs, or ``(out_block_specs, out_type)`` if ``return_out_type`` is
    ``True``.
  """
  if scalar_prefetch_handler is None:
    scalar_prefetch_handler = _identity_scalar_prefetch_handler

  def wrapper(*args, **kwargs):
    flat_block_specs, in_tree_ = tree_util.tree_flatten(
        (in_spec_args, in_spec_kwargs)
    )
    # Only unwrap/wrap when scalar prefetch is active to preserve spec identity.
    if grid_len is not None:
      flat_block_specs = tree.map(
          _unwrap_block_spec_scalar_prefetch, flat_block_specs
      )
    args = jax.tree.map(_types_without_refs, args)
    kwargs = jax.tree.map(_types_without_refs, kwargs)
    jaxpr, _, in_tree, out_tree = fuser_utils.make_jaxpr(f, *args, **kwargs)
    if in_tree != in_tree_:
      raise ValueError(f'Expected {in_tree} PyTree, got {in_tree_}')
    read_usage_env = compute_usage(
        jaxpr, [{Usage.REGULAR}] * len(jaxpr.outvars)
    )
    out_bs = _push_block_spec_jaxpr(
        jaxpr,
        *flat_block_specs,
        read_usage_env=read_usage_env,
        scalar_prefetch_handler=scalar_prefetch_handler,
        grid_len=grid_len,
        strict_mode=strict_mode,
    )
    if grid_len is not None:
      out_bs = tree.map(
          functools.partial(
              _wrap_block_spec_scalar_prefetch,
              num_grid_args=grid_len,
          ),
          out_bs,
      )
    out = tree_util.tree_unflatten(out_tree, out_bs)
    if return_out_type:
      out_type = tree_util.tree_unflatten(
          out_tree,
          [
              api.ShapeDtypeStruct(
                  v.aval.shape,
                  v.aval.dtype,
                  manual_axis_type=(
                      v.aval.mat if config._check_vma.value else None
                  ),
              )
              for v in jaxpr.outvars
          ],
      )
      return out, out_type
    return out

  return wrapper


@functools.partial(api_boundary, repro_api_name='fuser.push_pull_block_spec')
def push_pull_block_spec(
    f: Callable,
    *block_specs: Any,
    scalar_prefetch_handler: Any | None = None,
    grid_len: int | None = None,
    extra_index_maps: ExtraIndexMaps | None = None,
    **block_spec_kwargs: Any,
):
  """Pushes, then pulls, block specs through an output fusion.

  An output fusion ``f(values, *args, **kwargs)``, as returned by
  :func:`get_fusion_values`, takes the arrays it closes over as ``values`` and
  the kernel's outputs as ``*args`` and ``**kwargs``. The block specs of the
  kernel's outputs are known, but those of ``values`` are not. This pushes the
  known block specs forward to get the block specs of ``f``'s outputs, and
  then pulls those back to get the block specs of ``values``.

  Args:
    f: The output fusion.
    *block_specs: Block specs of the kernel outputs passed as ``*args``.
    scalar_prefetch_handler: See :func:`pull_block_spec`.
    grid_len: See :func:`pull_block_spec`.
    extra_index_maps: See :func:`pull_block_spec`.
    **block_spec_kwargs: Block specs of the kernel outputs passed as
      ``**kwargs``.

  Returns:
    A function that takes ``(values, *args, **kwargs)`` and returns
    ``(kernel_fn, values_specs, kwarg_specs, out_type, out_specs)``. The first
    three come from :func:`pull_block_spec` (the specs for ``*args`` are
    omitted since they are given); the last two come from
    :func:`push_block_spec`.

  Raises:
    ValueError: If a used kernel output pulls back a ``BlockSpec`` whose block
      shape, memory space, or pipeline mode differs from its pushed spec.
  """
  def wrapper(values, *args, **kwargs):
    values_block_specs = tree.map(
        lambda _: pallas_core.no_block_spec, values
    )
    out_block_specs, out_type = push_block_spec(
        f,
        values_block_specs,
        *block_specs,
        scalar_prefetch_handler=scalar_prefetch_handler,
        grid_len=grid_len,
        return_out_type=True,
        **block_spec_kwargs,
    )(values, *args, **kwargs)
    (
        kernel_fn,
        (values_block_specs, *pulled_arg_block_specs),
        kwarg_block_specs,
    ) = pull_block_spec(
        f,
        out_block_specs,
        scalar_prefetch_handler=scalar_prefetch_handler,
        grid_len=grid_len,
        strict_mode=False,
        extra_index_maps=extra_index_maps,
    )(values, *args, **kwargs)
    # A push-pull mismatch indicates an unsound output fusion.
    # For example, if a kernel outputs x and y of shape (64, 128) with
    # incompatible block shapes (64, 64) and (64, 128), fusing
    # `jnp.concatenate([x, y], axis=0)` pushes to (128, 64) (from x) and
    # pulls back (64, 64) for both, mismatching y's (64, 128).
    # `push_block_spec` proposes `out_block_specs`, and `pull_block_spec`
    # derives the input specs (and `kernel_fn`) needed for each output block.
    # Unlike `values` (sliced via `values_block_specs`), kernel outputs have
    # fixed `*block_specs, **block_spec_kwargs`, so each used output must pull
    # back with the same `block_shape`, `memory_space`, and `pipeline_mode` as
    # its pushed spec (`strict_mode=False` skips `index_map`, as pull wraps a
    # new function).
    jaxpr, *_ = fuser_utils.make_jaxpr(f, values, *args, **kwargs)
    _, _, used_invars = pe.dce_jaxpr_consts(jaxpr, [True] * len(jaxpr.outvars))
    for (path, bs), pulled_bs, used in zip(
        tree_util.tree_flatten_with_path(block_specs)[0]
        + tree_util.tree_flatten_with_path(block_spec_kwargs)[0],
        tree_util.tree_leaves((pulled_arg_block_specs, kwarg_block_specs)),
        used_invars[len(tree_util.tree_leaves(values)):],
        strict=True,
    ):
      if used and not _block_specs_equal(bs, pulled_bs, strict_mode=False):
        raise ValueError(
            'Inconsistent block specs in push_pull_block_spec: the fusion uses'
            f' kernel output at path {tree_util.keystr(path)} with {pulled_bs},'
            f' but the kernel writes it with {bs}.'
        )
    return (
        kernel_fn,
        values_block_specs,
        kwarg_block_specs,
        out_type,
        out_block_specs,
    )

  return wrapper


def _push_block_spec_jaxpr(
    jaxpr: core.Jaxpr,
    *flat_block_specs,
    read_usage_env: Callable[[core.Var], set[Usage]],
    scalar_prefetch_handler: Callable = _identity_scalar_prefetch_handler,
    grid_len: int | None = None,
    strict_mode: bool = True,
) -> tuple[pallas_core.BlockSpec, ...]:
  num_inputs = len(jaxpr.invars)
  if len(flat_block_specs) != num_inputs:
    raise ValueError(
        f'Expected {num_inputs} block specs, got {len(flat_block_specs)}'
    )

  env: dict[core.Var, pallas_core.BlockSpec | pallas_core.NoBlockSpec] = {}

  for invar, bs in zip(jaxpr.invars, flat_block_specs, strict=True):
    env[invar] = bs
  for constvar in jaxpr.constvars:
    env[constvar] = pallas_core.no_block_spec

  def _read_block_spec(
      atom: core.Atom,
  ) -> pallas_core.BlockSpec | pallas_core.NoBlockSpec:
    if isinstance(atom, core.Literal):
      return pallas_core.no_block_spec
    return env[atom]

  def _write_block_spec(
      atom: core.Atom,
      block_spec: pallas_core.BlockSpec | pallas_core.NoBlockSpec,
  ):
    if isinstance(atom, core.Literal):
      return
    env[atom] = block_spec

  for i, eqn in enumerate(jaxpr.eqns):
    in_block_specs = tuple(util.safe_map(_read_block_spec, eqn.invars))
    if all(bs is pallas_core.no_block_spec for bs in in_block_specs):
      for outvar in eqn.outvars:
        _write_block_spec(outvar, pallas_core.no_block_spec)
      continue
    rule = push_block_spec_rules.get(eqn.primitive, None)
    if not rule:
      raise NotImplementedError(eqn.primitive)
    ctx = PushRuleContext(
        prim=eqn.primitive,
        avals_in=tuple(v.aval for v in eqn.invars),
        avals_out=tuple(v.aval for v in eqn.outvars),
        invars=tuple(eqn.invars),
        strict_mode=strict_mode,
    )
    eqn_invar_usages = [
        read_usage_env(v) if not isinstance(v, core.Literal) else set()
        for v in eqn.invars
    ]
    if any(Usage.SCALAR_PREFETCH in usage for usage in eqn_invar_usages):
      ctx.scalar_prefetch_fn = _make_scalar_prefetch_fn(
          jaxpr,
          i,
          eqn_invar_usages,
          read_usage_env,
          scalar_prefetch_handler,
          grid_len,
          'push_block_spec',
      )
    if eqn.primitive.multiple_results:
      out_block_specs = rule(ctx, *in_block_specs, **eqn.params)
    else:
      out_block_specs = [rule(ctx, *in_block_specs, **eqn.params)]

    util.foreach(_write_block_spec, eqn.outvars, out_block_specs)
  out_block_specs = tuple(util.safe_map(_read_block_spec, jaxpr.outvars))
  if any(bs is pallas_core.no_block_spec for bs in out_block_specs):
    raise ValueError('No block spec found for output')
  return out_block_specs


push_block_spec_rules: dict[core.Primitive, PushBlockSpecRuleFn] = {}


class PushBlockSpecRuleFn(Protocol):

  def __call__(
      self,
      ctx: PushRuleContext,
      block_spec: pallas_core.BlockSpec | tuple[pallas_core.BlockSpec, ...],
      **params: Any,
  ) -> pallas_core.BlockSpec | tuple[pallas_core.BlockSpec, ...]:
    ...


def register_push_block_spec_rule(
    prim: core.Primitive,
) -> Callable[[Any], PushBlockSpecRuleFn]:
  def wrapper(
      f: PushBlockSpecRuleFn,
  ) -> PushBlockSpecRuleFn:
    push_block_spec_rules[prim] = f
    return f

  return wrapper


def _binop_push_rule(
    ctx: PushRuleContext,
    left_block_spec: pallas_core.BlockSpec,
    right_block_spec: pallas_core.BlockSpec,
    **params: Any,
) -> pallas_core.BlockSpec | tuple[pallas_core.BlockSpec, ...]:
  del params
  left_aval, right_aval = ctx.avals_in
  if not right_aval.shape and left_aval.shape:
    return left_block_spec
  if not left_aval.shape and right_aval.shape:
    return right_block_spec
  lhs_has_block_spec = left_block_spec is not pallas_core.no_block_spec
  rhs_has_block_spec = right_block_spec is not pallas_core.no_block_spec
  if not (lhs_has_block_spec ^ rhs_has_block_spec):
    # We can only do a push if one of the block specs is unspecified
    # or they are identical.
    if _block_specs_equal(
        left_block_spec, right_block_spec, strict_mode=ctx.strict_mode
    ):
      return left_block_spec
    raise ValueError('Illegal binary push. One of the block specs must be no_block_spec.')
  for l, r in zip(left_aval.shape, right_aval.shape, strict=True):
    if l == 1 and r != 1 and lhs_has_block_spec:
      raise ValueError('Cannot propagate block spec through LHS broadcast.')
    if r == 1 and l != 1 and rhs_has_block_spec:
      raise ValueError('Cannot propagate block spec through RHS broadcast.')
  if left_block_spec is pallas_core.no_block_spec:
    return right_block_spec
  assert right_block_spec is pallas_core.no_block_spec
  return left_block_spec


def register_binop_rule(prim: core.Primitive):
  register_pull_block_spec_rule(prim)(_binop_pull_rule)
  register_usage_rule(prim)(_binop_usage_rule)
  register_eval_rule(prim)(_binop_eval_rule)
  register_push_block_spec_rule(prim)(_binop_push_rule)


register_binop_rule(lax.mul_p)
register_binop_rule(lax.add_p)
register_binop_rule(lax.sub_p)
register_binop_rule(lax.div_p)
register_binop_rule(lax.max_p)
register_binop_rule(lax.min_p)
register_binop_rule(lax.lt_p)
register_binop_rule(lax.le_p)
register_binop_rule(lax.eq_p)
register_binop_rule(lax.gt_p)
register_binop_rule(lax.ge_p)
register_binop_rule(lax.or_p)
register_binop_rule(lax.xor_p)
register_binop_rule(lax.and_p)
register_binop_rule(lax.ne_p)
register_binop_rule(lax.shift_right_logical_p)
register_binop_rule(ad_util.add_any_p)
register_binop_rule(lax.pow_p)


def _eltwise_push_rule(
    ctx: PushRuleContext,
    block_spec: pallas_core.BlockSpec,
    **params,
) -> pallas_core.BlockSpec:
  del ctx, params
  return block_spec


@register_push_block_spec_rule(lax.transpose_p)
def _transpose_push_rule(
    ctx: PushRuleContext,
    block_spec: pallas_core.BlockSpec,
    *,
    permutation: tuple[int, ...],
) -> pallas_core.BlockSpec:
  del ctx
  block_shape = block_spec.block_shape
  new_shape = tuple(block_shape[i] for i in permutation)
  if set(permutation[-2:]) != set(range(len(permutation))[-2:]):
    raise NotImplementedError(
        'Cannot permute last two dimensions with leading dimensions.'
    )

  def new_index_map(*args):
    assert block_spec.index_map is not None
    original_idxs = block_spec.index_map(*args)
    return tuple(original_idxs[i] for i in permutation)

  return block_spec.replace(
      block_shape=new_shape,
      index_map=None if block_spec.index_map is None else new_index_map,
  )


@register_push_block_spec_rule(lax.convert_element_type_p)
def _convert_element_type_push_rule(
    ctx: PushRuleContext,
    block_spec: pallas_core.BlockSpec,
    *,
    new_dtype: jnp.dtype,
    weak_type: bool,
    sharding: jax_sharding.Sharding,
):
  del ctx, new_dtype, weak_type, sharding
  return block_spec


@register_push_block_spec_rule(core.pvary_p)
def _pvary_push_rule(
    ctx: PushRuleContext, block_spec: pallas_core.BlockSpec, **params
):
  del ctx, params
  return block_spec


@register_push_block_spec_rule(lax.select_n_p)
def _select_n_push_rule(
    ctx: PushRuleContext,
    *args: pallas_core.BlockSpec,
):
  block_specs = [b for b in args if b is not pallas_core.no_block_spec]
  assert len(block_specs) > 0
  block_spec = block_specs[0]
  if len(block_specs) > 1:
    if any(
        not _block_specs_equal(b, block_spec, strict_mode=ctx.strict_mode)
        for b in block_specs[1:]
    ):
      raise NotImplementedError(
          'select_n with multiple differing inputs not supported yet'
      )
  return block_spec


@register_push_block_spec_rule(lax.clamp_p)
def _clamp_push_rule(
    ctx: PushRuleContext,
    min_block_spec: pallas_core.BlockSpec | pallas_core.NoBlockSpec,
    x_block_spec: pallas_core.BlockSpec | pallas_core.NoBlockSpec,
    max_block_spec: pallas_core.BlockSpec | pallas_core.NoBlockSpec,
):
  if (
      min_block_spec is not pallas_core.no_block_spec
      and not _block_specs_equal(
          min_block_spec, x_block_spec, strict_mode=ctx.strict_mode
      )
  ) or (
      max_block_spec is not pallas_core.no_block_spec
      and not _block_specs_equal(
          max_block_spec, x_block_spec, strict_mode=ctx.strict_mode
      )
  ):
    raise NotImplementedError(
        'clamp with multiple differing inputs not supported yet.'
    )
  return x_block_spec


@register_push_block_spec_rule(lax.dot_general_p)
def _dot_general_push_rule(
    ctx: PushRuleContext,
    lhs_block_spec: pallas_core.BlockSpec | pallas_core.NoBlockSpec,
    rhs_block_spec: pallas_core.BlockSpec | pallas_core.NoBlockSpec,
    *,
    dimension_numbers,
    **_,
) -> pallas_core.BlockSpec:
  raise NotImplementedError('dot_general not supported yet')


@register_push_block_spec_rule(pjit.jit_p)
def _call_jaxpr_push_block_spec_rule(
    ctx: PushRuleContext,
    *block_specs,
    jaxpr: core.Jaxpr,
    num_consts: int = 0,
    **_,
):
  if jaxpr.consts or num_consts:
    raise NotImplementedError(f'{ctx.prim.name} with consts not supported yet')
  read_usage_env = _nested_call_usage_env(
      jaxpr, [{Usage.REGULAR}] * len(jaxpr.outvars)
  )
  return _push_block_spec_jaxpr(
      jaxpr,
      *block_specs,
      read_usage_env=read_usage_env,
      strict_mode=ctx.strict_mode,
  )


@register_push_block_spec_rule(custom_derivatives.custom_jvp_call_p)
@register_push_block_spec_rule(custom_derivatives.custom_vjp_call_p)
def _custom_derivative_push_block_spec_rule(
    ctx: PushRuleContext,
    *block_specs,
    call_jaxpr: core.Jaxpr,
    **kwargs,
):
  return _call_jaxpr_push_block_spec_rule(
      ctx, *block_specs, jaxpr=call_jaxpr, **kwargs
  )


@register_push_block_spec_rule(hijax.call_hi_primitive_p)
def _custom_call_hi_primitive_push_block_spec_rule(
    ctx: PushRuleContext, *block_specs, _prim
):
  if isinstance(_prim, (hijax.CustomVJPTraced, hijax.CustomJVPTraced)):
    return _call_jaxpr_push_block_spec_rule(
        ctx,
        *block_specs,
        jaxpr=_prim.traced.jaxpr,
        num_consts=sum(_hi_custom_ad_const_counts(_prim)),
    )
  return _prim.push_block_spec_rule(ctx, block_specs)


def register_eltwise_rule(prim: core.Primitive):
  register_pull_block_spec_rule(prim)(_eltwise_pull_rule)
  register_usage_rule(prim)(_eltwise_usage_rule)
  register_eval_rule(prim)(_eltwise_eval_rule)
  register_push_block_spec_rule(prim)(_eltwise_push_rule)


register_eltwise_rule(lax.exp_p)
register_eltwise_rule(lax.tanh_p)
register_eltwise_rule(lax.sin_p)
register_eltwise_rule(lax.cos_p)
register_eltwise_rule(lax.sqrt_p)
register_eltwise_rule(lax.rsqrt_p)
register_eltwise_rule(lax.square_p)
register_eltwise_rule(lax.one_minus_square_p)
register_eltwise_rule(lax.log_p)
register_eltwise_rule(lax.integer_pow_p)
register_eltwise_rule(lax.abs_p)
register_eltwise_rule(lax.logistic_p)
register_eltwise_rule(lax.round_p)
register_eltwise_rule(pallas_primitives.multiple_of_p)


@register_push_block_spec_rule(lax.reshape_p)
def _reshape_push_rule(
    ctx: PushRuleContext,
    block_spec: pallas_core.BlockSpec,
    *,
    dimensions: tuple[int, ...] | None,
    new_sizes: tuple[int, ...],
    sharding: jax_sharding.Sharding,
):
  del sharding, new_sizes
  if dimensions is not None:
    raise NotImplementedError('reshape with None dimensions not supported yet')
  aval_in = ctx.avals_in[0]
  aval_out = ctx.avals_out[0]
  if _pattern_match_lanes_to_sublanes_reshape(aval_in, aval_out):
    block_shape = tuple(block_spec.block_shape)
    if not isinstance(block_shape[-1], (int, pallas_core.Blocked)):
      raise NotImplementedError(
          f'reshape must use Blocked block size on lanes: {block_shape}'
      )
    last_dim = aval_out.shape[-1]
    last_block_dim = pallas_core.get_block_size(block_shape[-1])
    if last_block_dim % 128 != 0:
      raise NotImplementedError(
          'reshape with non-128 aligned block size on lanes not supported yet'
      )
    if last_block_dim % last_dim != 0:
      raise NotImplementedError(
          'reshape with non-divisible block size on lanes not supported yet'
          f' {block_shape=}, {last_dim=}, {last_block_dim=}, {aval_out.shape=}'
      )
    num_last_dim_blocks = last_block_dim // last_dim
    new_block_shape = block_shape[:-1] + (num_last_dim_blocks, last_dim)

    def new_index_map(*args):
      assert block_spec.index_map is not None
      *idx, last = block_spec.index_map(*args)
      return *idx, last, 0

    return block_spec.replace(
        block_shape=new_block_shape,
        index_map=None if block_spec.index_map is None else new_index_map,
    )
  raise NotImplementedError(f'reshape not supported yet: {aval_in}, {aval_out}')


@register_push_block_spec_rule(lax.reduce_sum_p)
def _reduce_sum_push_rule(
    ctx: PushRuleContext,
    block_spec: pallas_core.BlockSpec,
    *,
    axes: tuple[int, ...],
    out_sharding,
):
  del out_sharding
  aval_in = ctx.avals_in[0]
  if not all(
      aval_in.shape[i] == pallas_core.get_block_size(block_spec.block_shape[i])
      for i in axes
  ):
    raise NotImplementedError(
        f'reduce_sum over partial blocks not supported yet: {aval_in.shape=},'
        f' {block_spec.block_shape=}, {axes=}'
    )
  new_block_shape = tuple(
      bd for i, bd in enumerate(block_spec.block_shape) if i not in axes
  )

  def new_index_map(*args):
    assert block_spec.index_map is not None
    idx = block_spec.index_map(*args)
    return tuple(idx[i] for i in range(len(idx)) if i not in axes)

  return block_spec.replace(
      block_shape=tuple(new_block_shape),
      index_map=None if block_spec.index_map is None else new_index_map,
  )


@register_push_block_spec_rule(lax.broadcast_in_dim_p)
def _broadcast_in_dim_push_rule(
    ctx: PushRuleContext,
    block_spec: pallas_core.BlockSpec,
    *,
    shape: tuple[int, ...],
    broadcast_dimensions: tuple[int, ...],
    sharding: jax_sharding.Sharding,
):
  del sharding
  in_aval = ctx.avals_in[0]
  in_shape = in_aval.shape

  dim_map = {
      out_dim: in_dim
      for in_dim, out_dim in enumerate(broadcast_dimensions)
  }

  new_block_shape = []
  for i, s in enumerate(shape):
    if i in dim_map:
      in_dim = dim_map[i]
      bd = block_spec.block_shape[in_dim]
      if in_shape[in_dim] != s:
        assert pallas_core.get_block_size(bd) == 1
        bd = pallas_core.Element(s) if isinstance(bd, pallas_core.Element) else s
      new_block_shape.append(bd)
    else:
      new_block_shape.append(s)

  def new_index_map(*args):
    assert block_spec.index_map is not None
    idx = block_spec.index_map(*args)
    return tuple(
        idx[dim_map[i]] if i in dim_map else 0 for i in range(len(shape))
    )

  return block_spec.replace(
      block_shape=tuple(new_block_shape),
      index_map=None if block_spec.index_map is None else new_index_map,
  )


def _push_identical_indices(
    block_specs: Sequence[pallas_core.BlockSpec],
    avals_in: Sequence[ShapedAbstractValue],
    args: Sequence[Any],
    op_name: str,
):
  """Proves all input index_maps are equivalent and returns shared indices."""
  def _zero_map(*_):
    return (0,) * len(avals_in[0].shape)

  def _norm_i32(x):
    if (
        isinstance(x, (int, np.integer, typing.Array))
        and not isinstance(x, (bool, np.bool_))
    ):
      return jnp.int32(x)
    return x

  index_maps = [
      _zero_map if bs.index_map is None else bs.index_map for bs in block_specs
  ]
  first_map = index_maps[0]
  if any(m != first_map for m in index_maps[1:]):
    sp = _get_scalar_prefetch() or ()
    arg_avals, sp_avals = (tree.map(core.typeof, x) for x in (args, sp))
    pid_avals = tree.map(core.typeof, _sp_env.program_ids)
    extra_avals = tree.map(core.typeof, _sp_env.extra_indices)

    def _to_jaxpr(imap):
      return _trace_index_map(
          lambda *a: tree.map(_norm_i32, imap(*a)), arg_avals, sp_avals,
          pid_avals, extra_avals, preselected=_sp_env.preselected,
      )

    first_jaxpr = _to_jaxpr(first_map)
    if not all(
        m == first_map or fuser_utils.compare_jaxprs(first_jaxpr, _to_jaxpr(m))
        for m in index_maps[1:]
    ):
      raise ValueError(
          f'Cannot statically prove that all input blocks to {op_name} are'
          ' the same.'
      )
  return list(first_map(*args))


@register_push_block_spec_rule(lax.concatenate_p)
def _concatenate_push_rule(
    ctx: PushRuleContext,
    *block_specs: pallas_core.BlockSpec,
    dimension: int,
):
  avals_in = ctx.avals_in
  if any(
      bs is pallas_core.no_block_spec or bs.block_shape is None
      for bs in block_specs
  ):
    return pallas_core.no_block_spec
  block_shapes = [
      pallas_core._canonicalize_block_shape(block_spec.block_shape)
      for block_spec in block_specs
  ]
  # We only support concatenation if the entirety of the concat dimension is
  # blocked and all non-concat axes have matching block shapes.
  if not all(
      block_shape[dimension] == pallas_core.Blocked(aval_in.shape[dimension])
      for block_shape, aval_in in zip(block_shapes, avals_in, strict=True)
  ):
    raise NotImplementedError(
        f'concatenate not supported yet: {block_shapes=}, {avals_in=}'
    )
  first_shape = block_shapes[0]
  if not all(
      _block_shapes_equal(
          util.tuple_update(bs, dimension, first_shape[dimension]), first_shape
      )
      for bs in block_shapes[1:]
  ):
    raise ValueError(
        'Cannot push block specs with different block shapes on non-concat'
        f' axes through concatenate: {[bs.block_shape for bs in block_specs]}'
    )

  def _new_index_map(*args):
    base_indices = _push_identical_indices(
        block_specs, avals_in, args, 'concatenate'
    )
    # Full concat axis is materialized in the block, so its index is 0.
    base_indices[dimension] = 0
    return tuple(base_indices)

  new_block_shape = list(block_specs[0].block_shape)
  # Since the entirety of the concat dimension is materialized in the blocks,
  # the new block size is the sum of the block sizes of the inputs along that
  # dimension.
  new_block_shape[dimension] = sum(
      pallas_core.get_block_size(block_shape[dimension])
      for block_shape in block_shapes
  )
  return block_specs[0].replace(
      block_shape=tuple(new_block_shape),
      index_map=(
          None
          if all(bs.index_map is None for bs in block_specs)
          else _new_index_map
      ),
  )


@register_push_block_spec_rule(slicing.dynamic_update_slice_p)
def _dynamic_update_slice_push_rule(
    ctx: PushRuleContext,
    operand_block_spec: pallas_core.BlockSpec,
    update_block_spec: pallas_core.BlockSpec,
    *start_indices: pallas_core.BlockSpec,
    **params,
):
  if any(params.values()):
    raise NotImplementedError(
        f'dynamic_update_slice with params={params} not supported yet.'
    )
  if any(x is not pallas_core.no_block_spec for x in start_indices):
    raise ValueError(
        'start_indices to dynamic_update_slice cannot have block specs'
    )
  if operand_block_spec is not pallas_core.no_block_spec:
    if update_block_spec is not pallas_core.no_block_spec:
      raise ValueError(
          'Cannot push block spec from both operand and update simultaneously.'
      )
    return operand_block_spec
  if update_block_spec is pallas_core.no_block_spec:
    return pallas_core.no_block_spec
  if update_block_spec.block_shape is None:
    raise NotImplementedError(
        'Unblocked dynamic_update_slice push is not supported.'
    )
  if update_block_spec.index_map is None:
    raise NotImplementedError(
        'dynamic_update_slice push requires an index_map.'
    )
  if any(
      isinstance(b, pallas_core.Element) and b.padding != (0, 0)
      for b in update_block_spec.block_shape
  ):
    raise NotImplementedError(
        'dynamic_update_slice with padded Element block dimensions is not'
        ' supported.'
    )

  operand_shape = ctx.avals_in[0].shape
  update_shape = ctx.avals_in[1].shape

  for bs, up_size, op_size in zip(
      update_block_spec.block_shape,
      update_shape,
      operand_shape,
      strict=True,
  ):
    _check_slice_alignment(
        bs,
        None,
        up_size,
        skip_divisibility_check=up_size == op_size,
    )

  def new_index_map(*args):
    clamped_starts = _get_clamped_slice_starts(
        ctx, operand_shape, update_shape, start_idx_offset=2
    )
    if len(clamped_starts) != len(update_block_spec.block_shape):
      raise ValueError(
          f'Expected {len(update_block_spec.block_shape)} start indices, got'
          f' {len(clamped_starts)}'
      )
    idx = update_block_spec.index_map(*args)
    assert len(idx) == len(update_block_spec.block_shape)
    out_idx = list(idx)
    bs = update_block_spec.block_shape
    for i in range(len(out_idx)):
      out_idx[i] = _offset_indexer(
          bs[i], out_idx[i], clamped_starts[i], update_shape[i],
          skip_divisibility_check=update_shape[i] == operand_shape[i],
      )
    return tuple(out_idx)

  return update_block_spec.replace(index_map=new_index_map)


@register_push_block_spec_rule(lax.stack_p)
def _stack_push_rule(
    ctx: PushRuleContext,
    *block_specs: pallas_core.BlockSpec,
    axis: int,
):
  avals_in = ctx.avals_in
  assert all(hasattr(aval_in, 'shape') for aval_in in avals_in)
  if any(
      bs is pallas_core.no_block_spec or bs.block_shape is None
      for bs in block_specs
  ):
    return pallas_core.no_block_spec
  block_spec = block_specs[0]
  if not all(
      _block_shapes_equal(block_spec.block_shape, bs.block_shape)
      for bs in block_specs[1:]
  ):
    raise ValueError(
        'Cannot push block specs with different block shapes through stack:'
        f' {[bs.block_shape for bs in block_specs]}'
    )

  def _new_index_map(*args):
    base_indices = _push_identical_indices(block_specs, avals_in, args, 'stack')
    base_indices.insert(axis, 0)
    return tuple(base_indices)

  new_block_shape = list(block_spec.block_shape)
  new_block_shape.insert(
      axis,
      pallas_core.Element(len(block_specs))
      if any(isinstance(b, pallas_core.Element) for b in block_spec.block_shape)
      else len(block_specs),
  )

  return block_spec.replace(
      block_shape=tuple(new_block_shape),
      index_map=(
          None
          if all(bs.index_map is None for bs in block_specs)
          else _new_index_map
      ),
  )


@register_push_block_spec_rule(lax.unstack_p)
def _unstack_push_rule(
    ctx: PushRuleContext,
    block_spec: pallas_core.BlockSpec,
    *,
    axis: int,
):
  aval_in = ctx.avals_in[0]
  block_shape = pallas_core._canonicalize_block_shape(block_spec.block_shape)

  n = aval_in.shape[axis]
  if block_shape[axis] != pallas_core.Blocked(n):
    raise NotImplementedError(
        f'unstack not supported yet: {block_shape=}, {aval_in=}, {axis=}'
    )

  new_block_shape = list(block_spec.block_shape)
  new_block_shape.pop(axis)

  def _new_index_map(*args):
    assert block_spec.index_map is not None
    idx = list(block_spec.index_map(*args))
    idx.pop(axis)
    return tuple(idx)

  out_block_spec = block_spec.replace(
      block_shape=tuple(new_block_shape),
      index_map=None if block_spec.index_map is None else _new_index_map,
  )
  return [out_block_spec] * n


@register_push_block_spec_rule(lax.split_p)
def _split_push_rule(
    ctx: PushRuleContext,
    block_spec: pallas_core.BlockSpec,
    *,
    sizes: Sequence[int],
    axis: int,
):
  aval_in = ctx.avals_in[0]
  block_shape = pallas_core._canonicalize_block_shape(block_spec.block_shape)

  if aval_in.shape[axis] != sum(sizes):
    raise ValueError(
        f'Sum of sizes {sum(sizes)} must be equal to dimension {axis} of the '
        f'operand shape {list(aval_in.shape)}.'
    )
  if aval_in.shape[axis] != pallas_core.get_block_size(block_shape[axis]):
    raise NotImplementedError(
        f'split over partial blocks not supported yet: {aval_in.shape=},'
        f' {block_shape=}, {sizes=} {axis=}'
    )

  return [
      block_spec.replace(
          block_shape=(*block_shape[:axis], size, *block_shape[axis + 1:])
      )
      for size in sizes
  ]
