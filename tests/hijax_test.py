# Copyright 2024 The JAX Authors.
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

from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
import gc
import itertools as it
import textwrap
import traceback
from typing import Any
import unittest
import weakref
import numpy as np

from absl.testing import absltest, parameterized

import jax
import jax.numpy as jnp
from jax import typeof

from jax._src import api
from jax._src import config
from jax._src import core
from jax._src import state
from jax._src.ad_checkpoint import saved_residuals
from jax.ad_checkpoint import checkpoint_name_fwd
from jax._src.state import indexing
from jax._src.state import primitives as state_primitives
from jax._src.custom_derivatives import custom_jvp_call_p
from jax._src.custom_derivatives import custom_vjp_call_p
from jax._src.interpreters import ad
from jax._src.interpreters import batching
from jax._src.interpreters import partial_eval as pe
from jax._src import test_util as jtu
from jax._src.util import safe_zip, safe_map
from jax._src.state.discharge import run_state

from jax._src.hijax import (
    HiType, register_hitype, ShapedArray, Ty, MappingSpec,
    HiPspec)
from jax.experimental.hijax import (
    HiPrim, Zero, instantiate_zeros, bdims_at_front,
    jvp_from_lin, linearize_from_jvp, vjp_from_jvp, vjp_from_lin,
    vmap_rule)

jtu.request_cpu_devices(8)

config.parse_flags_with_absl()

map, unsafe_map = safe_map, map
zip, unsafe_zip = safe_zip, zip


@dataclass(frozen=True)
class QArray:
  arr: jax.Array  # int8[m, k]
  scale: jax.Array  # f32[m]

# Define a type
@dataclass(frozen=True)
class QArrayTy(HiType):
  shape: tuple[int, int]

  # how to lower to (lo)jax types
  def lo_ty(self) -> list[ShapedArray]:
    m, k = self.shape
    return [ShapedArray((m, k), jnp.dtype('int8')),
            ShapedArray((m,  ), jnp.dtype('float32'))]
  # these next two are essentially the pytree interface
  def lower_val(self, hi_val: QArray) -> list[jax.Array]:
    return [hi_val.arr, hi_val.scale]
  def raise_val(self, arr, scale) -> QArray:
    return QArray(arr, scale)  # alternative: LowerTrace

  def ref_get_abstract_eval(self, ref_aval, *args, tree):
    arr_aval = core.ShapedArray(self.shape, jnp.dtype('float32'))
    updated_ref = ref_aval.update(inner_aval=arr_aval)
    out, effects = state_primitives.get_p.abstract_eval(
        updated_ref, *args, tree=tree
    )
    assert isinstance(out, core.ShapedArray)
    return QArrayTy(out.shape), effects

  def ref_swap_abstract_eval(self, ref_aval, val_aval, *args, tree):
    arr_aval = core.ShapedArray(self.shape, jnp.dtype('float32'))
    val_arr_aval = core.ShapedArray(val_aval.shape, jnp.dtype('float32'))
    updated_ref = ref_aval.update(inner_aval=arr_aval)
    out_aval, effects = state_primitives.swap_p.abstract_eval(
        updated_ref, val_arr_aval,*args, tree=tree
    )
    assert isinstance(out_aval, core.ShapedArray)
    return QArrayTy(out_aval.shape), effects

  def ref_get_to_lojax(self, ref: state.TransformedRef | jax.Ref,
                       idx: indexing.NDIndexer):
    if isinstance(ref, state.TransformedRef):
      if ref.transforms: raise NotImplementedError(ref)
      ref = ref.ref
    # Unpack Ref type
    ref = ref._refs
    if not all(i.start == 0 and i.size == s
               for i, s in zip(idx.indices, ref.arr.shape)):
      raise NotImplementedError
    outs = [out.get() for out in self.lower_val(ref)]
    return self.raise_val(*outs)

  def ref_swap_to_lojax(self, ref: state.TransformedRef | jax.Ref,
                        val: jax.Array, idx: indexing.NDIndexer):
    if isinstance(ref, state.TransformedRef):
      if ref.transforms: raise NotImplementedError(ref)
      ref = ref.ref
    # Unpack Ref type
    ref = ref._refs
    if not all(i.start == 0 and i.size == s
               for i, s in zip(idx.indices, ref.arr.shape)):
      raise NotImplementedError
    outs = [out.swap(val) for out, val
            in zip(self.lower_val(ref), self.lower_val(val))]
    return self.raise_val(*outs)

  # autodiff
  def to_tangent_aval(self):
    return self  # different from what a pytree would do!
  def vspace_zero(self):
    m, k = self.shape
    return QArray(jnp.zeros((m, k), jnp.dtype('int8')),
                  jnp.ones ((m,  ), jnp.dtype('float32')))

register_hitype(QArray, lambda q: QArrayTy(q.arr.shape))

class ToQ(HiPrim):
  def __init__(self, lo_aval):
    self.in_avals = (lo_aval,)
    self.out_aval = QArrayTy(lo_aval.shape)
    self.params = {}
    super().__init__()

  def expand(self, lo_val):
    m, _ = lo_val.shape
    scale = lo_val.max(1) / 32.
    return QArray((lo_val / scale[:, None]).astype('int8'), scale)

  def jvp(self, primals, tangents):
    (x,), (xdot,) = primals, tangents
    xdot = ad.instantiate_zeros(xdot)
    return to_qarray(x), to_qarray(xdot)

  vjp_fwd, vjp_bwd_retval = vjp_from_jvp

  def transpose(self, out_bar, accum):
    if isinstance(accum, ad.GradAccum):
      accum.accum(from_qarray(out_bar))


class FromQ(HiPrim):
  def __init__(self, hi_aval):
    self.in_avals = (hi_aval,)
    self.out_aval = ShapedArray(hi_aval.shape, jnp.dtype('float32'))
    self.params = {}
    super().__init__()

  def expand(self, hi_val):
    return hi_val.arr.astype('float32') * hi_val.scale[:, None]

  def jvp(self, primals, tangents):
    (x,), (xdot,) = primals, tangents
    return from_qarray(x), from_qarray(xdot)

  vjp_fwd, vjp_bwd_retval = vjp_from_jvp

  def transpose(self, out_bar, accum):
    if isinstance(accum, ad.GradAccum):
      accum.accum(to_qarray(out_bar))


def to_qarray(x):
  return ToQ(core.typeof(x))(x)

def from_qarray(x):
  return FromQ(core.typeof(x))(x)


@dataclass
class HiTup:
  elts: tuple
  def __repr__(self):
    return 'Tup{' + ','.join(map(repr, self.elts)) + '}'

@dataclass(frozen=True)
class TupTy(HiType):
  tys: tuple[Ty, ...]

  def __repr__(self):
    return 'Tup{' + ','.join(a.str_short() for a in self.tys) + '}'

  def __hash__(self):
    return hash(self.tys)

  def __eq__(self, other):
    return isinstance(other, TupTy) and self.tys == other.tys

  def lo_ty(self):
    return list(self.tys)

  def lower_val(self, hi_val: HiTup):
    return [lo for ty, elt in zip(self.tys, hi_val.elts)
            for lo in ty.lower_val(elt)]

  def raise_val(self, *elts_flat):
    elts_iter = iter(elts_flat)
    return HiTup(tuple(ty.raise_val(*it.islice(elts_iter, len(ty.lo_ty())))
                       for ty in self.tys))

  def to_tangent_aval(self):
    return TupTy(tuple(ty.to_tangent_aval() for ty in self.tys))

  def normalize(self):
    return TupTy(tuple(ty.normalize() for ty in self.tys))

  def dec_rank(self, size, spec):
    return TupTy(tuple(ty.dec_rank(size, s) for ty, s in zip(self.tys, spec.val)))

  def inc_rank(self, size, spec):
    return TupTy(tuple(ty.inc_rank(size, 0) for ty in self.tys))

  def leading_axis_spec(self):
    return TupSpec(tuple(ty.leading_axis_spec() for ty in self.tys))

  def shard(self, mesh, manual_axes, check_vma, spec):
    return TupTy(tuple(ty.shard(mesh, manual_axes, check_vma, s)
                       for ty, s in zip(self.tys, spec.val)))

  def unshard(self, mesh, check_vma, spec):
    return TupTy(tuple(ty.unshard(mesh, check_vma, s)
                       for ty, s in zip(self.tys, spec.val)))

  @property
  def sharding(self):
    return TupP(tuple(ty.sharding.spec for ty in self.tys))

  def reshard(self, sharding):
    return TupTy(tuple(ty.reshard(s) for ty, s in zip(self.tys, sharding.val)))

  def vspace_zero(self):
    return make_tup(*map(ad.zeros_like_aval, self.tys))

  def vspace_add(self, x_tup, y_tup):
    n = len(self.tys)
    x_elts = [get_tuple_element(x_tup, i) for i in range(n)]
    y_elts = [get_tuple_element(y_tup, i) for i in range(n)]
    return make_tup(*(ty.vspace_add(x, y) for ty, x, y
                      in zip(self.tys, x_elts, y_elts)))

register_hitype(HiTup, lambda t: TupTy(tuple(map(typeof, t.elts))))

@dataclass(frozen=True)
class TupSpec(MappingSpec):
  val: tuple

@dataclass(frozen=True)
class TupP(HiPspec):
  val: tuple

  def to_lo(self) -> tuple[jax.PartitionSpec, ...]:
    return self.val

  def from_lo(self, lo_specs) -> TupP:
    return TupP(tuple(lo_specs))

class MakeTup(HiPrim):
  def __init__(self, in_avals):
    in_avals = tuple(in_avals)
    self.in_avals = in_avals
    self.out_aval = TupTy(in_avals)
    self.params = {}
    super().__init__()

  def expand(self, *elts):
    return HiTup(elts)

  def jvp(self, primals, tangents):
    tangents = map(ad.instantiate_zeros, tangents)
    return make_tup(*primals), make_tup(*tangents)

  vjp_fwd, vjp_bwd_retval = vjp_from_jvp

  def transpose(self, ct, *maybe_accums):
    cts = [get_tuple_element(ct, i) for i in range(len(self.out_aval.tys))]
    for ct_, accum in zip(cts, maybe_accums):
      if isinstance(accum, ad.GradAccum):
        accum.accum(ct_)

  def batch(self, _axis_data, args, in_dims):
    return make_tup(*args), TupSpec(in_dims)

class GetTupElt(HiPrim):
  def __init__(self, in_aval, idx):
    self.in_avals = in_aval,
    self.out_aval = in_aval.tys[idx]
    self.params = dict(idx=idx)
    super().__init__()

  def expand(self, tup):
    return tup.elts[self.idx]

  def jvp(self, primals, tangents):
    (tup,), (tup_dot,) = primals, tangents
    return get_tuple_element(tup, self.idx), get_tuple_element(tup_dot, self.idx)

  def transpose(self, g, tup_accum):
    tup_ty, = self.in_avals
    elts = map(ad.zeros_like_aval, tup_ty.tys)
    elts[self.idx] = g
    tup_accum.accum(make_tup(*elts))

  def vjp_fwd(self, nzs_in, tup):
    return get_tuple_element(tup, self.idx), None

  def vjp_bwd_retval(self, _res, g):
    tup_ty, = self.in_avals
    elts = map(ad.zeros_like_aval, tup_ty.tys)
    elts[self.idx] = g
    return make_tup(*elts),

  def batch(self, _axis_data, args, in_dims):
    (x,), (d,) = args, in_dims
    return get_tuple_element(x, self.idx), d.val[self.idx]

def make_tup(*elts):
  return MakeTup(map(typeof, elts))(*elts)

def get_tuple_element(tup, idx):
  return GetTupElt(typeof(tup), idx)(tup)

@dataclass(frozen=True)
class ImmutBox:
  _val: Any

  @property
  def shape(self):
    if hasattr(self._val, 'shape'):
      return self._val.shape
    leaves = jax.tree.leaves(self._val)
    if leaves and hasattr(leaves[0], 'shape'):
      return leaves[0].shape
    raise AttributeError(f"ImmutBox with value {self._val} has no shape")

  @property
  def ndim(self):
    return len(self.shape)

def _is_zero(x):
  return isinstance(x, ad.Zero)

def _get_aval(x):
  return x.aval if _is_zero(x) else core.typeof(x)

def immutbox_to_aval(box: ImmutBox) -> ImmutBoxTy:
  leaves, treedef = jax.tree.flatten(box._val, is_leaf=_is_zero)
  leaf_avals = tuple(map(_get_aval, leaves))
  return ImmutBoxTy(leaf_avals, treedef)

@dataclass(frozen=True)
class ImmutBoxTy(HiType):
  leaf_avals: tuple[core.AbstractValue, ...]
  treedef: Any

  @property
  def shape(self):
    reconstructed = jax.tree.unflatten(self.treedef, self.leaf_avals)
    if hasattr(reconstructed, 'shape'):
      return reconstructed.shape
    if self.leaf_avals and hasattr(self.leaf_avals[0], 'shape'):
      return self.leaf_avals[0].shape
    raise AttributeError(f"ImmutBoxTy with treedef {self.treedef} has no shape")

  @property
  def ndim(self):
    return len(self.shape)

  @property
  def sharding(self):
    reconstructed = jax.tree.unflatten(self.treedef, self.leaf_avals)
    if hasattr(reconstructed, 'sharding'):
      return reconstructed.sharding
    if self.leaf_avals and hasattr(self.leaf_avals[0], 'sharding'):
      return self.leaf_avals[0].sharding
    return None

  def lo_ty(self):
    return list(self.leaf_avals)

  def lower_val(self, hi_val: ImmutBox):
    leaves, treedef = jax.tree.flatten(hi_val._val, is_leaf=_is_zero)
    assert treedef == self.treedef
    return leaves

  def raise_val(self, *lo_vals):
    return ImmutBox(jax.tree.unflatten(self.treedef, lo_vals))

  def to_tangent_aval(self):
    tangent_leaf_avals = tuple(aval.to_tangent_aval() for aval in self.leaf_avals)
    return ImmutBoxTy(tangent_leaf_avals, self.treedef)

  def vspace_zero(self):
    zero_leaves = [ad.zeros_like_aval(a) for a in self.leaf_avals]
    return immutbox_new(jax.tree.unflatten(self.treedef, zero_leaves))

  def vspace_add(self, x, y):
    x_leaves = jax.tree.leaves(immutbox_get(x))
    y_leaves = jax.tree.leaves(immutbox_get(y))
    add_leaves = [a.vspace_add(i, j) for a, i, j in zip(self.leaf_avals, x_leaves, y_leaves)]
    return immutbox_new(jax.tree.unflatten(self.treedef, add_leaves))

  def reshard(self, sharding):
    return ImmutBoxTy(tuple(a.reshard(sharding) for a in self.leaf_avals), self.treedef)

def _map_immutbox_ty(size: int, axis: int | None, aval: ImmutBoxTy) -> ImmutBoxTy:
  if axis is None:
    return aval
  mapped_leaf_avals = tuple(core.mapped_aval(size, axis, leaf_aval)
                            for leaf_aval in aval.leaf_avals)
  return ImmutBoxTy(mapped_leaf_avals, aval.treedef)

def _unmap_immutbox_ty(size: int, axis: int | None, explicit_mesh_axis,
                       aval: ImmutBoxTy) -> ImmutBoxTy:
  if axis is None:
    return aval
  elif isinstance(axis, int):
    unmapped_leaf_avals = tuple(core.unmapped_aval(size, axis, explicit_mesh_axis, leaf_aval)
                                for leaf_aval in aval.leaf_avals)
    return ImmutBoxTy(unmapped_leaf_avals, aval.treedef)
  else:
    raise TypeError(axis)

core.aval_mapping_handlers[ImmutBoxTy] = (_map_immutbox_ty, _unmap_immutbox_ty)

class ImmutBoxNew(HiPrim):
  def __init__(self, leaf_avals, treedef):
    self.in_avals = tuple(leaf_avals)
    self.out_aval = ImmutBoxTy(tuple(leaf_avals), treedef)
    self.params = dict(leaf_avals=tuple(leaf_avals), treedef=treedef)
    super().__init__()

  def expand(self, *leaves):
    val = jax.tree.unflatten(self.treedef, leaves)
    return ImmutBox(val)

  def jvp(self, primals, tangents):
    tangents = [ad.instantiate_zeros(t) for t in tangents]
    prim = ImmutBoxNew(self.leaf_avals, self.treedef)
    return prim(*primals), prim(*tangents)

  def vjp_fwd(self, nzs_in, *leaves):
    return self(*leaves), None

  def vjp_bwd_retval(self, _res, g):
    leaves, _ = jax.tree.flatten(immutbox_get(g), is_leaf=_is_zero)
    return tuple(leaves)

  def transpose(self, out_bar, *accums):
    val = out_bar._val
    leaves, _ = jax.tree.flatten(val, is_leaf=_is_zero)
    for leaf, accum in zip(leaves, accums):
      if isinstance(accum, ad.GradAccum):
        accum.accum(leaf)


def immutbox_new(val):
  leaves, treedef = jax.tree.flatten(val, is_leaf=_is_zero)
  leaf_avals = tuple(map(_get_aval, leaves))
  leaves = [ad.instantiate_zeros(leaf) for leaf in leaves]
  return ImmutBoxNew(leaf_avals, treedef)(*leaves)


class ImmutBoxGet(HiPrim):
  def __init__(self, box_aval):
    self.in_avals = (box_aval,)
    self.out_aval = jax.tree.unflatten(box_aval.treedef, box_aval.leaf_avals)
    self.params = dict(box_aval=box_aval)
    super().__init__()

  def expand(self, box):
    return box._val

  def jvp(self, primals, tangents):
    (box,), (box_dot,) = primals, tangents
    box_dot = ad.instantiate_zeros(box_dot)
    return immutbox_get(box), immutbox_get(box_dot)

  def vjp_fwd(self, nzs_in, box):
    return self(box), None

  def vjp_bwd_retval(self, _res, g):
    return (immutbox_new(g),)

  def transpose(self, out_bar_tree, box_accum):
    if isinstance(box_accum, ad.GradAccum):
      box_accum.accum(immutbox_new(out_bar_tree))


def immutbox_get(box):
  return ImmutBoxGet(core.typeof(box))(box)

register_hitype(ImmutBox, immutbox_to_aval)


class Square(HiPrim):
  """Simple parameterless hijax primitive for use in tests."""
  _jvp_execution_count = 0

  def __init__(self, in_aval):
    self.in_avals = (in_aval,)
    self.out_aval = in_aval
    self.params = {}
    super().__init__()

  @classmethod
  @contextmanager
  def assert_jvp_rule_called_once(cls):
    initial_count = cls._jvp_execution_count
    yield
    assert cls._jvp_execution_count == initial_count + 1

  def expand(self, x):
    return x ** 2

  def jvp(self, primals, tangents):
    self.__class__._jvp_execution_count += 1
    (x,), (t,) = primals, tangents
    return self(x), t * 2.0 * x

  def vjp_fwd(self, nzs_in, x):
    return (self(x), x)

  def vjp_bwd_retval(self, res, t):
    return (t * 2.0 * res,)

def square(x):
  """Bind a hijax primtive that returns the square of x."""
  return Square(jax.typeof(x))(x)


class NonDiffPrim(HiPrim):
  def __init__(self, in_aval):
    self.in_avals = (in_aval,)
    self.out_aval = in_aval
    self.params = {}
    super().__init__()

  def expand(self, x):
    return x

  def jvp(self, primals, tangents):
    (x,), _ = primals, tangents
    import numpy as np
    return x, np.empty(x.shape, dtype=jax.dtypes.float0)

  lin, linearized = linearize_from_jvp


class VJPOf(HiPrim):
  """A HiPrim whose reverse-mode rules are just `jax.vjp` of `f`."""
  def __init__(self, f, in_avals):
    self.in_avals = in_avals
    self.out_aval = jax.jit(f).trace(*in_avals).out_avals
    self.params = dict(f=f)
    super().__init__()

  def expand(self, *args):
    return self.f(*args)

  def vjp_fwd(self, nzs_in, *args):
    out, f_vjp = jax.vjp(self.f, *args, in_nzs=nzs_in)
    return out, f_vjp, f_vjp.out_nzs

  def vjp_bwd(self, f_vjp, outgrad, *arg_accums):
    _, logs = f_vjp.with_logs.with_refs(*arg_accums)(outgrad)
    return logs

  def batch(self, axis_data, args, dims):
    out_dims = jax.tree.map(lambda _: 0, self.out_aval)
    f = vmap_rule(axis_data, self.f, dims, out_dims)
    return vjp_of(f, cls=type(self))(*args), out_dims

class VJPOfWithSres(VJPOf):
  # also passes the VJP's structured residuals through as structured residuals
  def vjp_fwd(self, nzs_in, *args):
    out, f_vjp, nzs_out = super().vjp_fwd(nzs_in, *args)
    sres = f_vjp.structured_residuals
    return out, f_vjp.replace(structured_residuals=[]), nzs_out, sres

  def vjp_bwd(self, f_vjp, sres, outgrad, *arg_accums):
    f_vjp = f_vjp.replace(structured_residuals=sres)
    return super().vjp_bwd(f_vjp, outgrad, *arg_accums)

def vjp_of(f, cls=VJPOf):
  return lambda *args: cls(f, jax.tree.map(typeof, args))(*args)


class HijaxTest(jtu.JaxTestCase):

  def test_closed_call(self):
    from jax._src import api_util
    from jax._src import flattree as ft

    qx = QArray(
        arr=jnp.ones((2, 3), dtype=jnp.int8),
        scale=jnp.array([1.5, 2.5], dtype=jnp.float32),
    )

    def f(q):
      return q

    @jax.jit
    def test_fn(x):
      args_ft = ft.flatten_args(x)
      dbg = api_util.debug_info('test_closed_call', f, (x,), {})
      from jax._src.interpreters import partial_eval as pe
      jaxpr, out_avals = pe.trace_to_jaxpr_nocache(
          f, args_ft.map(core.typeof), dbg)
      jaxpr, consts = pe.separate_consts(jaxpr)
      out = core.closed_call_p.bind(*consts, *args_ft, call_jaxpr=jaxpr)
      return out_avals.update(out).unflatten()

    res = test_fn(qx)
    self.assertIsInstance(res, QArray)
    self.assertArraysEqual(res.arr, qx.arr)
    self.assertArraysEqual(res.scale, qx.scale)

    traced = test_fn.trace(qx)
    self.assertTrue(
        traced.jaxpr.is_high, 'Initial jaxpr should contain hi-primitives'
    )
    lojaxpr = traced.lojax.jaxpr
    self.assertFalse(
        lojaxpr.is_high, 'Lowered jaxpr should not contain hi-primitives'
    )

  def test_closed_call_low_io(self):
    from jax._src import api_util
    from jax._src import flattree as ft

    x = jnp.ones((2, 3), dtype=jnp.float32)

    def f(arr):
      q = to_qarray(arr)
      arr2 = from_qarray(q)
      return (arr2,)

    @jax.jit
    def test_fn(arr):
      dbg = api_util.debug_info('test_closed_call_low_io', f, [arr], {})
      from jax._src.interpreters import partial_eval as pe
      jaxpr, _ = pe.trace_to_jaxpr_nocache(
          f, ft.flatten_args(core.typeof(arr)), dbg)
      jaxpr, consts = pe.separate_consts(jaxpr)
      (out,) = core.closed_call_p.bind(*consts, arr, call_jaxpr=jaxpr)
      return out

    res = test_fn(x)
    self.assertArraysEqual(res, x)

    traced = test_fn.trace(x)
    self.assertTrue(
        traced.jaxpr.is_high, 'Initial jaxpr should contain hi-primitives'
    )
    lojaxpr = traced.lojax.jaxpr
    self.assertFalse(
        lojaxpr.is_high, 'Lowered jaxpr should not contain hi-primitives'
    )

  def test_empty_ref_and_freeze(self):
    qx = QArray(arr=jnp.ones((2, 3), dtype=jnp.int8),
                scale=jnp.array([1.5, 2.5], dtype=jnp.float32))

    def f():
      q_ref = jax.empty_ref(jax.typeof(qx))
      return jax.freeze(q_ref)

    q_out = jax.jit(f)()
    self.assertIsInstance(q_out, QArray)
    self.assertEqual(q_out.arr.shape, (2, 3))
    self.assertEqual(q_out.scale.shape, (2,))
    self.assertEqual(q_out.arr.dtype, jnp.int8)
    self.assertEqual(q_out.scale.dtype, jnp.float32)

  def test_basic_register(self):
    # older test that defines a slightly different QArray internally
    @dataclass(frozen=True)
    class QArray:
      arr: jax.Array
      scale: jax.Array
      axis: int

    @dataclass(frozen=True)
    class QArrayTy(HiType):
      shape: tuple[int, int]
      axis: int

      ndim = property(lambda self: len(self.shape))

      # how to lower to (lo)jax types
      def lo_ty(self) -> list[ShapedArray]:
        m, k = self.shape
        return [ShapedArray((m, k), jnp.dtype('int8')),
                ShapedArray((m,  ), jnp.dtype('float32'))]

      # these next two are essentially the pytree interface
      def lower_val(self, hi_val: QArray) -> list[jax.Array]:
        return [hi_val.arr, hi_val.scale]
      def raise_val(self, arr, scale) -> QArray:
        return QArray(arr, scale, self.axis)

    register_hitype(QArray, lambda q: QArrayTy(q.arr.shape, q.axis))

    q = QArray(jnp.zeros((4, 4), 'int8'), jnp.ones(4, 'float32'), axis=1)
    jax.jit(lambda x: x)(q)  # don't crash

  def test_custom_types_and_primitive(self):
    if config.enable_x64.value: raise unittest.SkipTest("no x64")

    @dataclass(frozen=True)
    class MyArray:
      arr: jax.Array  # always f32

    @dataclass(frozen=True)
    class MyTy(HiType):
      def to_tangent_aval(self):
        return MyTy()
      def str_short(self, short_dtypes=False):
        return 'MyTy'
      def lo_ty(self):
        return [core.ShapedArray((), jnp.dtype('float32'))]
      def lower_val(self, hi_val: MyArray) -> list[jax.Array]:
        return [hi_val.arr]
      def raise_val(self, val) -> MyArray:
        return MyArray(val)

      def __eq__(self, other): return isinstance(other, MyTy)

      def vspace_zero(self):
        return MyArray(jnp.zeros((), 'float32'))
      def vspace_add(self, x, y):
        return add(x, y)
    register_hitype(MyArray, lambda _: MyTy())

    class ToMy(HiPrim):
      def __init__(self, lo_aval):
        self.in_avals = (lo_aval,)
        self.out_aval = MyTy()
        self.params = {}
        super().__init__()

      def expand(self, lo):
        return MyArray(lo)

      def jvp(self, primals, tangents):
        (x,), (x_dot,) = primals, tangents
        return to(x), to(x_dot)

      vjp_fwd, vjp_bwd_retval = vjp_from_jvp

      def transpose(self, out_bar, accum):
        if isinstance(accum, ad.GradAccum):
          accum.accum(from_(out_bar))

    class FromMy(HiPrim):
      def __init__(self, hi_aval):
        self.in_avals = (hi_aval,)
        self.out_aval = hi_aval.lo_ty()[0]
        self.params = {}
        super().__init__()

      def expand(self, hi):
        return hi.arr

      def jvp(self, primals, tangents):
        (x,), (x_dot,) = primals, tangents
        return from_(x), from_(x_dot)

      vjp_fwd, vjp_bwd_retval = vjp_from_jvp

      def transpose(self, out_bar, accum):
        if isinstance(accum, ad.GradAccum):
          accum.accum(to(out_bar))

    def to(x): return ToMy(core.typeof(x))(x)

    def from_(x): return FromMy(core.typeof(x))(x)

    def mul(x, y): return MyMul(core.typeof(x), core.typeof(y))(x, y)
    def add(x, y): return MyAdd(core.typeof(x), core.typeof(y))(x, y)

    class MyMul(HiPrim):
      def __init__(self, hi_x, hi_y):
        if hi_x != hi_y: raise Exception
        self.in_avals = (hi_x, hi_y)
        self.out_aval = hi_x
        self.params = {}
        super().__init__()

      def expand(self, hi_x, hi_y):
        return MyArray(hi_x.arr * hi_y.arr)

      def jvp(self, primals, tangents):
        (x, y), (x_dot, y_dot) = primals, tangents
        x_dot, y_dot = ad.instantiate_zeros(x_dot), ad.instantiate_zeros(y_dot)
        return mul(x, y), add(mul(x, y_dot), mul(x_dot, y))

      vjp_fwd, vjp_bwd_retval = vjp_from_jvp

      def transpose(self, out_bar, x, y):
        x_is_accum = isinstance(x, ad.GradAccum)
        y_is_accum = isinstance(y, ad.GradAccum)
        assert x_is_accum ^ y_is_accum
        if x_is_accum:
          x.accum(mul(out_bar, y))
        else:
          y.accum(mul(x, out_bar))

    class MyAdd(HiPrim):
      def __init__(self, hi_x, hi_y):
        if hi_x != hi_y: raise Exception
        self.in_avals = (hi_x, hi_y)
        self.out_aval = hi_x
        self.params = {}
        super().__init__()

      def expand(self, hi_x, hi_y):
        return MyArray(hi_x.arr + hi_y.arr)

      def jvp(self, primals, tangents):
        assert False  # TODO

      vjp_fwd, vjp_bwd_retval = vjp_from_jvp

      def transpose(self, out_bar, x_accum, y_accum):
        if isinstance(x_accum, ad.GradAccum): x_accum.accum(out_bar)
        if isinstance(y_accum, ad.GradAccum): y_accum.accum(out_bar)

    @jax.jit
    def f(x):
      return to(from_(x))

    # test basic to/from jit
    a = MyArray(jnp.ones(()))
    b = f(a)  # don't crash
    self.assertIsInstance(b, MyArray)
    self.assertAllClose(b.arr, jnp.ones(()))

    # test basic to/from autodiff
    b, b_dot = jax.jvp(f, (a,), (a,))
    self.assertIsInstance(b, MyArray)
    self.assertIsInstance(b_dot, MyArray)

    # test mul jit and backward pass

    @jax.jit
    def f(x):
      return mul(x, x)

    b, f_vjp = jax.vjp(f, a)
    self.assertIn('MyTy', str(f_vjp))
    a_grad, = f_vjp(b)
    self.assertIsInstance(a_grad, MyArray)
    self.assertAllClose(a_grad.arr, 2.0, check_dtypes=False)

  def test_hijax_infer_params_cache_hit(self):
    x = np.arange(4)

    @jax.jit
    def f(x):
      return square(x)

    with jtu.count_infer_params_cache_miss() as count:
      f(x)
      f(x)
    self.assertEqual(count(), 1)

  @config.numpy_dtype_promotion('standard')
  def test_jit_cpp_dispatch_with_hijax_intermediates(self):
    x = jnp.arange(6.).reshape(2, 3)

    @jax.jit
    def f(x):
      return from_qarray(to_qarray(x))

    with jtu.count_pjit_cpp_cache_miss() as count:
      f(x)
      f(x)
    self.assertEqual(count(), 1)

  def test_scan_mat(self):
    @dataclass(frozen=True)
    class Box:
      a: jax.Array

    @dataclass(frozen=True)
    class BoxTy(HiType):
      shape: tuple
      def lo_ty(self): return [ShapedArray(self.shape, jnp.dtype('float32'))]
      def lower_val(self, b): return [b.a]
      def raise_val(self, a): return Box(a)
      def to_tangent_aval(self): return ShapedArray(self.shape, jnp.dtype('float32'))
      def str_short(self, short_dtypes=False, **_): return f"box{list(self.shape)}"

    register_hitype(Box, lambda b: BoxTy(b.a.shape))

    class Wrap(HiPrim):
      def __init__(self, av):
        self.in_avals, self.out_aval, self.params = (av,), BoxTy(av.shape), {}
        super().__init__()
      def expand(self, a): return Box(a)

    class Scale(HiPrim):
      def __init__(self, av):
        self.in_avals, self.out_aval, self.params = (av,), av, {}
        super().__init__()
      def expand(self, b): return Box(b.a * 2.0)

    wrap  = lambda a: Wrap(jax.typeof(a))(a)
    scale = lambda b: Scale(jax.typeof(b))(b)

    b = wrap(jnp.arange(3, dtype='float32'))
    f = lambda b: jax.lax.scan(lambda c, _: (scale(c), None), b, None, length=2)[0]

    jax.typeof(f(b))  # doesn't crash
    jax.typeof(jax.jit(f)(b))  # doesn't crash

  def test_stages(self):
    @dataclass(frozen=True)
    class ArrayTuple:
      x0: jax.Array
      x1: jax.Array

    @dataclass(frozen=True)
    class ShapedArrayTuple(HiType):
      x0: ShapedArray
      x1: ShapedArray
      # sharding=None

      # how to lower to (lo)jax types
      def lo_ty(self) -> list[ShapedArray]:
        return [self.x0, self.x1]

      # these next two are essentially the pytree interface
      def lower_val(self, hi_val: ArrayTuple) -> list[jax.Array]:
        return [hi_val.x0, hi_val.x1]
      def raise_val(self, x0, x1) -> ArrayTuple:
        return ArrayTuple(x0, x1)

    register_hitype(ArrayTuple, lambda q: ShapedArrayTuple(
      jax.typeof(q.x0), jax.typeof(q.x1)))

    q = ArrayTuple(jnp.zeros((4, 4), 'int8'), jnp.ones(4, 'float32'))
    jax.jit(lambda x: x).lower(q).as_text()  # don't crash

    compiled = jax.jit(lambda x: x).lower(q).compile()
    compiled(q)  # don't crash

  @parameterized.parameters([False, True])
  def test_while_loop(self, jit):
    q = to_qarray(jnp.ones((2, 2), 'float32'))

    def f(q1, q2):
      def cond_fun(i_carry):
        i, _, __ = i_carry
        return i < 1
      def body_fun(i_carry):
        i, q_carry, _ = i_carry
        q_carry = to_qarray(from_qarray(q_carry))
        return i + 1, q_carry, q
      n, q_out, _ = jax.lax.while_loop(cond_fun, body_fun, (0, q1, q2))
      return n, q_out

    if jit:
      f = jax.jit(f)

    jax.make_jaxpr(f)(q, q)  # doesn't crash
    n, q_out = f(q, q)
    self.assertEqual(n, 1)
    expected = from_qarray(to_qarray(from_qarray(q)))
    self.assertAllClose(from_qarray(q_out), expected, check_dtypes=False)

  @parameterized.parameters([False, True])
  def test_tuple_basic(self, jit):
    def f():
      tup = make_tup(1, 2)
      return get_tuple_element(tup, 1)

    if jit:
      f = jax.jit(f)

    self.assertEqual(f(), 2)

  def test_tuple_vmap(self):
    tup = make_tup(jnp.arange(3.), jnp.arange(3.))
    out = jax.vmap(lambda x: x, in_axes=TupSpec((0, 0)),
                   out_axes=TupSpec((0, 0)), axis_size=3)(tup)
    self.assertAllClose(out.elts, tup.elts)

  def test_tuple_vmap_of_jit(self):
    # https://github.com/jax-ml/jax/issues/38125
    tup = make_tup(jnp.arange(3.), jnp.arange(3.))
    out = jax.vmap(jax.jit(lambda x: x), in_axes=TupSpec((0, 0)),
                   out_axes=TupSpec((0, 0)), axis_size=3)(tup)
    self.assertAllClose(out.elts, tup.elts)

  def test_tuple_vmap_int_in_axes_error(self):
    tup = make_tup(jnp.arange(3.), jnp.arange(3.))
    with self.assertRaisesRegex(ValueError, "non-array type"):
      jax.vmap(lambda x: x, axis_size=3)(tup)

  def test_tuple_device_put_error(self):
    tup = make_tup(jnp.arange(3.), jnp.arange(3.))
    with self.assertRaisesRegex(NotImplementedError,
                                "device_put does not yet support"):
      jax.device_put(tup, jax.devices()[0])

  def test_missing_hitype_method_error(self):
    @dataclass(frozen=True)
    class Opaque:
      val: Any

    @dataclass(frozen=True)
    class OpaqueTy(HiType):
      pass

    @dataclass(frozen=True)
    class OpaqueSpec(MappingSpec):
      pass

    register_hitype(Opaque, lambda _: OpaqueTy())

    with self.assertRaisesRegex(
        NotImplementedError, r"vmap requires .*OpaqueTy.* to implement the "
        r"`dec_rank` method"):
      jax.vmap(lambda x: x, in_axes=OpaqueSpec(), out_axes=OpaqueSpec(),
               axis_size=3)(Opaque(jnp.arange(3.)))

  def test_tuple_vmap_internal(self):
    @jax.vmap
    def f(x):
      tup = make_tup(x, 2 * x)
      return get_tuple_element(tup, 0)
    x = jnp.arange(3.)
    self.assertAllClose(f(x), x)

  def test_tuple_vmap_custom_vjp(self):
    tup = make_tup(jnp.arange(3.), jnp.arange(3.) + 1)

    @jax.custom_vjp
    def inner(tup):
      return get_tuple_element(tup, 1)
    def fwd(tup):
      assert False  # unused under vmap-of-primal
    def bwd(*_):
      assert False
    inner.defvjp(fwd, bwd)

    f = jax.jit(jax.vmap(inner, in_axes=TupSpec((0, 0)), axis_size=3))
    self.assertAllClose(f(tup), jnp.arange(3.) + 1)

  def test_tuple_vmap_infer(self):
    tup = make_tup(jnp.arange(3.), jnp.arange(3.))
    jax.vmap(lambda _: make_tup(jnp.ones(3), jnp.ones(3)),
             in_axes=TupSpec((0, 0)), out_axes=batching.infer, axis_size=3)(tup)

  def test_tuple_nested_vmap(self):
    tup = make_tup(jnp.arange(12.).reshape((3, 4)), jnp.arange(12.).reshape((3, 4)))
    map1 = jax.vmap(lambda x: x, in_axes=TupSpec((0, 0)), out_axes=TupSpec((0, 0)),
                    axis_size=3)
    map2 = jax.vmap(map1, in_axes=TupSpec((1, 1)), out_axes=TupSpec((1, 1)),
                    axis_size=4)
    out = map2(tup)
    self.assertAllClose(out.elts, tup.elts)

  # def test_tuple_vmap_match(self):
  #   tup = make_tup(jnp.arange(3.), jnp.arange(3.))
  #   jax.vmap(lambda _: make_tup(jnp.ones(3), jnp.ones(3)),
  #            in_axes=TupSpec((0, 0)), out_axes=TupSpec((0, 0)), axis_size=3)(tup)

  def test_tuple_vmap_primitive(self):
    tup = make_tup(jnp.arange(3.), 5.)
    def f(tup):
      a, b = get_tuple_element(tup, 0), get_tuple_element(tup, 1)
      return make_tup(b, a)
    jax.vmap(f, in_axes=TupSpec((0, None)), out_axes=TupSpec((None, 0)), axis_size=3)(tup)

  def test_tuple_scan_mixed_length_inference(self):
    # length is inferred from array xs even when hi-type xs are present
    tup = make_tup(jnp.arange(3.), jnp.arange(3.))
    def body(c, arr_and_tup):
      arr, tup = arr_and_tup
      return c + arr + get_tuple_element(tup, 0), ()
    c, () = jax.lax.scan(body, 0., (jnp.arange(3.), tup))
    self.assertAllClose(c, 6.)

  def test_tuple_scan_length_required_error(self):
    tup = make_tup(jnp.arange(3.), jnp.arange(3.))
    with self.assertRaisesRegex(ValueError, "must provide `length`"):
      jax.lax.scan(lambda c, x: (c, ()), 0., tup)

  @parameterized.parameters([False, True])
  def test_tuple_scan(self, jit):
    tup = make_tup(jnp.arange(3.), jnp.arange(3. * 4).reshape(3, 4))
    def body(_, x):
      self.assertEqual(typeof(x), TupTy((typeof(jnp.zeros(())), typeof(jnp.arange(4.)))))
      a = get_tuple_element(x, 0)
      b = get_tuple_element(x, 1)
      return (), make_tup(a + 1, b * 2)
    def f(): return jax.lax.scan(body, (), tup, length=3)
    if jit:
      f = jax.jit(f)
    (), tup2 = f()
    a = get_tuple_element(tup2, 0)
    b = get_tuple_element(tup2, 1)
    self.assertAllClose(a, jnp.arange(3.) + 1)
    self.assertAllClose(b, jnp.arange(3. * 4).reshape(3, 4) * 2)

  def test_tuple_jit_shardings_error(self):
    # jit in_shardings/out_shardings must be unspecified for hi-type
    # args/outputs; anything else raises rather than crashing or silently
    # broadcasting one sharding across the lojax components
    mesh = jtu.create_mesh((2,), ('i',))
    tup = make_tup(jnp.arange(8., dtype='float32').reshape(4, 2),
                   jnp.arange(4., dtype='float32'))
    s = jax.NamedSharding(mesh, jax.P('i'))
    with jax.set_mesh(mesh):
      with self.assertRaisesRegex(NotImplementedError, "open an issue"):
        jax.jit(lambda t: t, in_shardings=s)(tup)
      with self.assertRaisesRegex(NotImplementedError, "open an issue"):
        jax.jit(lambda t: t, out_shardings=s)(tup)

  @jtu.with_explicit_mesh((2, 2), ('i', 'j'))
  def test_tuple_shit(self, mesh):
    x = jax.device_put(jnp.arange(4.), jax.P('i'))
    y = jax.device_put(jnp.arange(3.), jax.P(None))
    tup = make_tup(x, y)
    x_ = get_tuple_element(tup, 0)
    y_ = get_tuple_element(tup, 1)
    self.assertEqual(jax.typeof(x_).sharding.spec, jax.P('i'))
    self.assertEqual(jax.typeof(y_).sharding.spec, jax.P(None))

  @jtu.with_explicit_mesh((2, 2), ('i', 'j'))
  def test_tuple_shmap(self, mesh):
    x = jax.device_put(jnp.arange(4.), jax.P('i'))
    y = jax.device_put(jnp.arange(3.), jax.P(None))
    tup = make_tup(x, y)

    @jax.jit
    @jax.shard_map(in_specs=TupP((jax.P('i'), jax.P(None))),
                   out_specs=TupP((jax.P(None), jax.P('i'))))
    def fun(tup):
      a, b = get_tuple_element(tup, 0), get_tuple_element(tup, 1)
      return make_tup(b, a)
    out = fun(tup)
    x_ = get_tuple_element(out, 1)
    y_ = get_tuple_element(out, 0)
    self.assertAllClose(x, x_)
    self.assertAllClose(y, y_)
    self.assertEqual(x.sharding, x_.sharding)
    self.assertEqual(y.sharding, y_.sharding)

  # @jtu.with_explicit_mesh((2, 2), ('i', 'j'))
  # def test_tuple_shmap_out_specs_error(self, mesh):
  #   x = jax.device_put(jnp.arange(4.), jax.P('i'))
  #   y = jax.device_put(jnp.arange(3.), jax.P(None))
  #   tup = make_tup(x, y)

  #   # TODO(mattjj,yashkatariya): this errors too late, make shmap checks work
  #   @jax.jit
  #   @jax.shard_map(in_specs=TupP((jax.P('i'), jax.P(None))),
  #                  out_specs=TupP((jax.P('i'), jax.P('i'))))  # NOTE!!!!
  #   def fun(tup):
  #     a, b = get_tuple_element(tup, 0), get_tuple_element(tup, 1)
  #     return make_tup(b, a)
  #   out = fun(tup)
  #   x_ = get_tuple_element(out, 1)
  #   y_ = get_tuple_element(out, 0)
  #   self.assertAllClose(x, x_)
  #   self.assertAllClose(y, y_)
  #   self.assertEqual(x.sharding, x_.sharding)
  #   self.assertEqual(y.sharding, y_.sharding)

  @parameterized.parameters([False, True])
  def test_ref_to_tuple(self, jit):
    def f():
      tup = make_tup(1, 2)
      ref = jax.new_ref(tup)
      tup_ = ref[...]
      return get_tuple_element(tup_, 1)

    if jit:
      f = jax.jit(f)

    self.assertEqual(f(), 2)

  @parameterized.parameters([False, True])
  def test_run_state(self, jit):
    def f():
      @run_state
      def g(ref_args):
        tup_ref, x_ref = ref_args
        tup = tup_ref[...]
        x_ref[...] = get_tuple_element(tup, 1)

      tup = make_tup(1, 2)
      _, ans =  g((tup, 3))
      return ans

    if jit:
      f = jax.jit(f)

    ans = f()
    self.assertEqual(ans, 2)

  @parameterized.parameters([False, True])
  def test_newstyle_hiprimitive(self, jit):

    class RaiseToStaticPower(HiPrim):
      def __init__(self, in_aval, *, power):
        self.in_avals = (in_aval,)
        self.out_aval = in_aval
        self.params = dict(power=power)
        super().__init__()

      def expand(self, x):
        return x ** self.power

      def vjp_fwd(self, nzs_in, x):
        ans = self(x)
        return (ans, x)

      def vjp_bwd(self, res, t, xbar_accum):
        xbar = t * self.power * raise_to_static_power(res, self.power-1)
        xbar_accum.accum(xbar)

      def batch(self, _axis_data, args, in_dims):
        in_dim, = in_dims
        x, = args
        return raise_to_static_power(x, self.power), in_dim

      def jvp(self, primals, tangents):
        (x,), (t,) = primals, tangents
        return self(x), t * self.power * raise_to_static_power(x, self.power-1)

    def raise_to_static_power(x, power):
      x_aval = jax.typeof(x)
      return RaiseToStaticPower(x_aval, power=power)(x)

    def f(x):
      return raise_to_static_power(x, power=3)

    if jit:
      f = jax.jit(f)
      self.assertEqual(f.lower(2.0).compile()(2.0), 8.0)

    self.assertEqual(f(2.0), 8.0)
    xs = jnp.arange(3.0)
    self.assertAllClose(jax.vmap(f)(xs), xs**3)
    self.assertEqual(jax.grad(f)(2.0), 12.0)
    self.assertEqual(jax.jvp(f, (2.0,), (1.0,)),
                     (8.0, 12.0))

  def test_hiprimitive_pretty_print(self):

    class RaiseToStaticPower(HiPrim):
      def __init__(self, in_aval, *, power):
        self.in_avals = (in_aval,)
        self.out_aval = in_aval
        self.params = dict(power=power)
        super().__init__()

      def expand(self, x):
        return x ** self.power

      def batch(self, axis_data, args, dims):
        (x,), (d,) = args, dims
        return RaiseToStaticPower(jax.typeof(x), power=self.power)(x), d

    class CallJaxpr(HiPrim):
      def __init__(self, jaxpr):
        self.in_avals = tuple(jaxpr.in_avals)
        self.out_aval = jaxpr.out_avals
        self.params = dict(jaxpr=jaxpr)
        super().__init__()

      def expand(self, *args):
        return core.jaxpr_as_fun(self.jaxpr)(*args)

    def cube(x):
      return RaiseToStaticPower(jax.typeof(x), power=3)(x)

    self.assertEqual(repr(RaiseToStaticPower(jax.typeof(2.), power=3)),
                     'RaiseToStaticPower[power=3]')

    jaxpr = jax.make_jaxpr(jax.vmap(cube))(jnp.arange(3, dtype='float32'))
    self.assertEqual(jaxpr.pretty_print(use_color=False),
                     '{ lambda ; a:f32[3]. let '
                     'b:f32[3] = RaiseToStaticPower[power=3] a in (b,) }')

    x = jnp.float32(2.)
    inner = jax.make_jaxpr(lambda x: jnp.sin(cube(x)))(x)
    jaxpr = jax.make_jaxpr(lambda x: CallJaxpr(inner)(x))(x)
    self.assertEqual(jaxpr.pretty_print(use_color=False), textwrap.dedent("""
        { lambda ; a:f32[]. let
            b:f32[] = CallJaxpr[
              jaxpr={ lambda ; c:f32[]. let
                  d:f32[] = RaiseToStaticPower[power=3] c
                  e:f32[] = sin d
                in (e,) }
            ] a
          in (b,) }
        """).strip())

    # a jaxpr printed by more than one eqn is hoisted and printed once
    jaxpr = jax.make_jaxpr(
        lambda x: CallJaxpr(inner)(*CallJaxpr(inner)(x)))(x)
    self.assertEqual(jaxpr.pretty_print(use_color=False), textwrap.dedent("""
        let jaxpr = { lambda ; a:f32[]. let
            b:f32[] = RaiseToStaticPower[power=3] a
            c:f32[] = sin b
          in (c,) } in
        { lambda ; d:f32[]. let
            e:f32[] = CallJaxpr[jaxpr=jaxpr] d
            f:f32[] = CallJaxpr[jaxpr=jaxpr] e
          in (f,) }
        """).strip())

  def test_hiprim_hash_and_eq(self):
    class CustomOp(HiPrim):
      def __init__(self, in_aval, out_aval, *, k=1):
        self.in_avals = (in_aval,)
        self.out_aval = out_aval
        self.params = dict(k=k)
        super().__init__()

      def expand(self, x):
        return x

    f32_4_8 = core.ShapedArray((4, 8), jnp.dtype('float32'))
    f32_4_0 = core.ShapedArray((4, 0), jnp.dtype('float32'))
    q_2_4 = QArrayTy((2, 4))
    q_2_8 = QArrayTy((2, 8))

    p1 = CustomOp(f32_4_8, [f32_4_8], k=1)
    p1_dup = CustomOp(f32_4_8, [f32_4_8], k=1)
    p_diff_in = CustomOp(f32_4_0, [f32_4_8], k=1)
    p_diff_out = CustomOp(f32_4_8, [f32_4_0], k=1)
    p_diff_tree = CustomOp(f32_4_8, (f32_4_8,), k=1)
    p_diff_param = CustomOp(f32_4_8, [f32_4_8], k=2)

    self.assertEqual(p1, p1_dup)
    self.assertEqual(hash(p1), hash(p1_dup))
    self.assertNotEqual(p1, p_diff_in)
    self.assertNotEqual(p1, p_diff_out)
    self.assertNotEqual(p1, p_diff_tree)
    self.assertNotEqual(p1, p_diff_param)

    q1 = CustomOp(q_2_4, {'q': q_2_4}, k=1)
    q1_dup = CustomOp(q_2_4, {'q': q_2_4}, k=1)
    q_diff = CustomOp(q_2_8, {'q': q_2_8}, k=1)
    self.assertEqual(q1, q1_dup)
    self.assertEqual(hash(q1), hash(q1_dup))
    self.assertNotEqual(q1, q_diff)

  @parameterized.parameters([False, True])
  def test_newstyle_hiprimitive_retval(self, jit):

    class RaiseToStaticPower(HiPrim):
      def __init__(self, in_aval, *, power):
        self.in_avals = (in_aval,)
        self.out_aval = in_aval
        self.params = dict(power=power)
        super().__init__()

      def expand(self, x):
        return x ** self.power

      def vjp_fwd(self, nzs_in, x):
        ans = self(x)
        return (ans, x)

      def vjp_bwd_retval(self, res, t):
        return (t * self.power * raise_to_static_power(res, self.power-1),)

      def batch(self, _axis_data, args, in_dims):
        in_dim, = in_dims
        x, = args
        return raise_to_static_power(x, self.power), in_dim

    def raise_to_static_power(x, power):
      x_aval = jax.typeof(x)
      return RaiseToStaticPower(x_aval, power=power)(x)

    def f(x):
      return raise_to_static_power(x, power=3)

    if jit:
      f = jax.jit(f)

    self.assertEqual(f(2.0), 8.0)
    xs = jnp.arange(3.0)
    self.assertAllClose(jax.vmap(f)(xs), xs**3)
    self.assertEqual(jax.grad(f)(2.0), 12.0)

  def test_newstyle_hiprimitive_defines_both_types_of_vjp(self):
    class RaiseToStaticPower(HiPrim):
      def __init__(self, in_aval, *, power):
        self.in_avals = (in_aval,)
        self.out_aval = in_aval
        self.params = dict(power=power)
        super().__init__()

      def expand(self, x):
        return x ** self.power

      def vjp_fwd(self, nzs_in, x):
        ans = self(x)
        return (ans, x)

      def vjp_bwd(self, res, t, xbar_accum):
        xbar = t * self.power * raise_to_static_power(res, self.power-1)
        xbar_accum.accum(xbar)

      def vjp_bwd_retval(self, res, t):
        return (t * self.power * raise_to_static_power(res, self.power-1),)

      def batch(self, _axis_data, args, in_dims):
        in_dim, = in_dims
        x, = args
        return raise_to_static_power(x, self.power), in_dim

    def raise_to_static_power(x, power):
      x_aval = jax.typeof(x)
      return RaiseToStaticPower(x_aval, power=power)(x)

    def f(x):
      return raise_to_static_power(x, power=3)

    self.assertEqual(jax.grad(f)(2.0), 12.0)

  def test_newstyle_hiprimitive_vmap(self):

    class Mul(HiPrim):

      def __init__(self, aval):
        self.in_avals = (aval, aval)
        self.out_aval = aval
        self.params = {}
        super().__init__()

      def expand(self, x, y):
        return x * y

      def batch(self, axis_data, args, dims):
        x, y = bdims_at_front(axis_data, args, dims)
        return mul(x, y), 0

    def mul(x, y):
      return Mul(typeof(x))(x, y)

    self.assertAllClose(mul(2.0, 3.0), 6.0)
    x = jnp.arange(3.0)
    y = jnp.arange(3.0) + 1.0
    self.assertAllClose(jax.vmap(mul)(x, y), x * y)
    x = jnp.arange(6.0).reshape(2, 3)
    self.assertAllClose(jax.vmap(mul, in_axes=(0, None))(x, y), x * y[None, :])
    self.assertAllClose(jax.vmap(mul, in_axes=(None, 0))(y, x), x * y[None, :])
    x = jnp.arange(24.0).reshape(2, 3, 4)
    f = jax.vmap(mul, in_axes=(0, None))
    f = jax.vmap(f, in_axes=(2, None), out_axes=2)
    self.assertAllClose(f(x, y), x * y[None, :, None])

  def test_newstyle_hiprimitive_nested_vmap_unmapped_axis(self):
    class Id(HiPrim):
      def __init__(self, aval):
        self.in_avals = aval,
        self.out_aval = aval
        self.params = {}
        super().__init__()

      def expand(self, x):
        return x

      def batch(self, axis_data, args, dims):
        (x,), (d,) = args, dims
        return ident(x), d

    def ident(x): return Id(typeof(x))(x)

    x = jnp.arange(3.0, dtype='float32')
    f = jax.vmap(jax.vmap(ident), in_axes=None, axis_size=2)
    self.assertAllClose(f(x), jnp.tile(x, (2, 1)))

    g = jax.vmap(jax.vmap(ident, in_axes=None, axis_size=2))
    self.assertAllClose(g(x), jnp.tile(x[:, None], (1, 2)))

    # multiple args and a tuple output, so that None dims appear inside the
    # dims pytrees (mixed with ints) at each level of nesting
    class AddSnd(HiPrim):
      def __init__(self, x_aval, y_aval):
        self.in_avals = (x_aval, y_aval)
        self.out_aval = (x_aval, y_aval)
        self.params = {}
        super().__init__()

      def expand(self, x, y):
        return x + y, y

      def batch(self, axis_data, args, dims):
        x, y = bdims_at_front(axis_data, args, dims)
        return addsnd(x, y), (0, 0)

    def addsnd(x, y):
      return AddSnd(typeof(x), typeof(y))(x, y)

    y = jnp.arange(2.0, dtype='float32')

    # outer maps x only, inner maps y only
    f = jax.vmap(jax.vmap(addsnd, in_axes=(None, 0)), in_axes=(0, None))
    s, t = f(x, y)
    self.assertAllClose(s, x[:, None] + y[None, :])
    self.assertAllClose(t, jnp.tile(y, (3, 1)))

    # outer maps y only, inner maps x only
    g = jax.vmap(jax.vmap(addsnd, in_axes=(0, None)), in_axes=(None, 0))
    s, t = g(x, y)
    self.assertAllClose(s, y[:, None] + x[None, :])
    self.assertAllClose(t, jnp.tile(y[:, None], (1, 3)))

    # inner maps nothing (axis_size only), outer maps x only
    h = jax.vmap(jax.vmap(addsnd, in_axes=(None, None), axis_size=2),
                 in_axes=(0, None))
    s, t = h(x, jnp.float32(5.0))
    self.assertAllClose(s, jnp.tile((x + 5.0)[:, None], (1, 2)))
    self.assertAllClose(t, jnp.full((3, 2), jnp.float32(5.0)))

  def test_newstyle_hiprimitive_vmap_jvp_symbolic_zero_tangent(self):

    class Mul(HiPrim):

      def __init__(self, aval):
        self.in_avals = (aval, aval)
        self.out_aval = aval
        self.params = {}
        super().__init__()

      def expand(self, x, y):
        return x * y

      def jvp(self, primals, tangents):
        (x, y), (x_dot, y_dot) = primals, tangents
        x_dot, y_dot = map(instantiate_zeros, (x_dot, y_dot))
        return mul(x, y), mul(x_dot, y) + mul(x, y_dot)

      def batch(self, axis_data, args, dims):
        x, y = bdims_at_front(axis_data, args, dims)
        return mul(x, y), 0

    def mul(x, y):
      return Mul(typeof(x))(x, y)

    # ys is closed over, so its tangent is a symbolic zero whose aval must be
    # mapped before reaching the jvp rule under vmap
    xs, ys = jnp.arange(3.0), jnp.full(3, 2.0)
    primals_out, tangents_out = jax.jvp(
        lambda x: jax.vmap(mul)(x, ys), (xs,), (jnp.ones(3),))
    self.assertAllClose(primals_out, xs * ys)
    self.assertAllClose(tangents_out, ys)

    primals_out, tangents_out = jax.jvp(
        lambda x: jax.vmap(mul, in_axes=(0, None))(x, 2.0), (xs,), (jnp.ones(3),))
    self.assertAllClose(primals_out, 2.0 * xs)
    self.assertAllClose(tangents_out, jnp.full(3, 2.0))
    x = jnp.arange(12.0).reshape(3, 4)
    y = jnp.arange(6.0).reshape(2, 3)
    f = jax.vmap(mul, in_axes=(None, 0))
    f = jax.vmap(f, in_axes=(1, None), out_axes=2)
    self.assertAllClose(f(x, y), x[None, :, :] * y[:, :, None])

  @config.numpy_dtype_promotion('standard')
  def test_newstyle_hiprimitive_qarray(self):

    @dataclass(frozen=True)  # not NamedTuple, which is a pytree
    class QArray:
      qvalue: jax.Array
      scale: jax.Array

    @dataclass(frozen=True)
    class QArrayTy(HiType):
      shape: tuple[int, int]

      def to_tangent_aval(self):
        return ShapedArray(self.shape, jnp.dtype('float32'))

    register_hitype(QArray, lambda q: QArrayTy(q.qvalue.shape))

    def q(x):
      return Q(jax.typeof(x))(x)

    def dq(qx):
      return DQ(jax.typeof(qx))(qx)

    class Q(HiPrim):
      def __init__(self, unquantized_aval):
        if unquantized_aval.dtype != jnp.dtype('float32'): raise TypeError
        quantized_aval = QArrayTy(unquantized_aval.shape)
        self.in_avals = (unquantized_aval,)
        self.out_aval = quantized_aval
        self.params = {}
        super().__init__()

      def expand(self, x):
        scale = jnp.max(jnp.abs(x)) / 127
        qvalue = jnp.round(x / scale).astype(jnp.int8)
        return QArray(qvalue, scale)

      def vjp_fwd(self, nzs_in, x):
        return self(x), None

      def vjp_bwd_retval(self, _, g):
        return g,

    class DQ(HiPrim):
      def __init__(self, quantized_aval):
        unquantized_aval = ShapedArray(quantized_aval.shape, jnp.dtype('float32'))
        self.in_avals = (quantized_aval,)
        self.out_aval = unquantized_aval
        self.params = {}
        super().__init__()

      def expand(self, qx):
        return qx.qvalue * qx.scale

      def vjp_fwd(self, nzs_in, qx):
        return self(qx), None

      def vjp_bwd_retval(self, _, g):
        return g,

    def f(x):
      return jnp.sum(dq(q(x)))

    x = jax.random.normal(jax.random.key(0), (3, 3), dtype='float32')
    jax.grad(f)(x)

  def test_symbolic_zeros(self):

    class Mul(HiPrim):
      def __init__(self, aval):
        self.in_avals = (aval, aval)
        self.out_aval = aval
        self.params = {}
        super().__init__()

      def expand(self, x, y):
        return x * y

      def vjp_fwd(self, nzs_in, x, y):
        assert list(nzs_in) == list(nzs_in_)  # defined below
        ans = self(x, y)
        return ans, (x, y)

      def vjp_bwd(self, res, g, x_acc, y_acc):
        assert list(nzs_in_) == [not isinstance(x_acc, ad.NullAccum),
                                 not isinstance(y_acc, ad.NullAccum)]
        x, y = res
        x_acc.accum(g * y)
        y_acc.accum(x * g)

    def mul(x, y):
      return Mul(typeof(x))(x, y)

    nzs_in_ = (True, False)
    self.assertAllClose(jax.grad(mul)(2., 3.), 3., check_dtypes=False)

    nzs_in_ = (False, True)
    self.assertAllClose(jax.grad(mul, 1)(2., 3.), 2., check_dtypes=False)

  def test_symbolic_zeros_retval(self):

    class Mul(HiPrim):
      def __init__(self, aval):
        self.in_avals = (aval, aval)
        self.out_aval = aval
        self.params = {}
        super().__init__()

      def expand(self, x, y):
        return x * y

      def vjp_fwd(self, nzs_in, x, y):
        assert list(nzs_in) == list(nzs_in_)  # defined below
        ans = self(x, y)
        return ans, (x, y)

      def vjp_bwd_retval(self, res, g):
        x, y = res
        return (g * y, x * g)

    def mul(x, y):
      return Mul(typeof(x))(x, y)

    nzs_in_ = (True, False)
    self.assertAllClose(jax.grad(mul)(2., 3.), 3., check_dtypes=False)

    nzs_in_ = (False, True)
    self.assertAllClose(jax.grad(mul, 1)(2., 3.), 2., check_dtypes=False)

  @jtu.with_explicit_mesh((2,), ('data',))
  def test_hijax_primitive_under_shard_map(self, mesh):
    x = jax.device_put(jnp.arange(10), jax.P('data'))
    g = jax.shard_map(square, in_specs=(jax.P('data'),), out_specs=jax.P('data'))
    g(x)
    jax.jit(g)(x)

  @jtu.with_explicit_mesh((2,), ('data',))
  def test_hijax_primitive_with_consts_under_shard_map(self, mesh):
    class AddConst(HiPrim):
      def __init__(self, in_aval):
        self.in_avals = (in_aval,)
        self.out_aval = in_aval
        self.params = {}
        super().__init__()

      def expand(self, x):
        return x + np.ones((1,), dtype=x.dtype)

    x = jax.device_put(jnp.arange(10), jax.P('data'))
    g = jax.shard_map(
        lambda x: AddConst(typeof(x))(x),
        in_specs=(jax.P('data'),),
        out_specs=jax.P('data'),
    )
    self.assertArraysEqual(g(x), x + 1)
    self.assertArraysEqual(jax.jit(g)(x), x + 1)

  def test_hijax_cond_platform_dependent(self):
    x = jnp.arange(10)
    result = jax.jit(partial(jax.lax.platform_dependent, cpu=square, default=square))(x)
    self.assertArraysAllClose(result, x ** 2)

  def test_hijax_primitive_in_reduction_bodies(self):
    x = jnp.arange(4.)
    hypot = lambda a, b: jnp.sqrt(square(a) + square(b))
    reduce = lambda x: jax.lax.reduce(x, 0., hypot, (0,))
    self.assertAllClose(jax.jit(reduce)(x), jnp.sqrt(14.))
    reduce_window = lambda x: jax.lax.reduce_window(
        x, 0., hypot, (2,), (1,), 'VALID')
    self.assertAllClose(jax.jit(reduce_window)(x),
                        jnp.sqrt(jnp.array([1., 5., 13.])))
    scatter = lambda x: x.at[1:3].apply(square)
    self.assertAllClose(jax.jit(scatter)(x), jnp.array([0., 1., 4., 3.]))

  def test_hijax_primitive_under_remat(self):
    x = jnp.arange(10)
    expected = x ** 2
    with self.subTest("no jit"):
      self.assertArraysAllClose(jax.remat(square)(x), expected)
    with self.subTest("jit"):
      self.assertArraysAllClose(jax.jit(jax.remat(square))(x), expected)

    x = jnp.float32(2.0)
    expected_grad = jnp.float32(4.0)
    with self.subTest("jit-of-grad"):
      if config.remat3.value:
        # remat3 differentiates via the vjp rules; the jvp rule is unused
        count = Square._jvp_execution_count
        actual_grad = jax.jit(jax.grad(jax.remat(square)))(x)
        self.assertEqual(Square._jvp_execution_count, count)
      else:
        with Square.assert_jvp_rule_called_once():
          actual_grad = jax.jit(jax.grad(jax.remat(square)))(x)
      self.assertArraysAllClose(actual_grad, expected_grad)

  @parameterized.product(remat3=[False, True], jit=[False, True])
  def test_vmap_of_checkpoint_with_hijax_output(self, remat3, jit):
    @dataclass(frozen=True)
    class Box:
      x: jax.Array

    @dataclass(frozen=True)
    class BoxSpec(MappingSpec):
      axis: int

    @dataclass(frozen=True)
    class BoxTy(HiType):
      val_ty: ShapedArray

      def lo_ty(self): return [self.val_ty]
      def lower_val(self, v): return [v.x]
      def raise_val(self, x): return Box(x)
      def to_tangent_aval(self): return self
      def dec_rank(self, size, spec):
        return BoxTy(self.val_ty.dec_rank(size, spec.axis))
      def inc_rank(self, size, spec):
        return BoxTy(self.val_ty.inc_rank(size, spec.axis))

    register_hitype(
        Box, lambda b: BoxTy(ShapedArray(b.x.shape, b.x.dtype)))

    class Double(HiPrim):
      def __init__(self, aval):
        self.in_avals, self.out_aval, self.params = (aval,), aval, {}
        super().__init__()

      def expand(self, b):
        return Box(2 * b.x)

      def batch(self, axis_data, args, dims):
        (b,), (d,) = args, dims
        return double(b), d

    def double(b):
      return Double(jax.typeof(b))(b)

    def f(b, c):
      return double(b), c

    b = Box(jnp.arange(6.0).reshape(2, 3))
    c = Box(jnp.ones(2))
    s = BoxSpec(axis=1)
    with config.remat3(remat3):
      g = jax.vmap(jax.checkpoint(f), in_axes=(s, None), out_axes=(s, None),
                   axis_size=3)
      if jit:
        g = jax.jit(g)
      actual, unmapped = g(b, c)
    self.assertArraysAllClose(actual.x, 2 * b.x)
    self.assertArraysAllClose(unmapped.x, jnp.ones(2))

  @parameterized.parameters([False, True])
  def test_linearize_rule(self, jit):
    class RaiseToStaticPower(HiPrim):
      def __init__(self, in_aval, *, power):
        self.in_avals = (in_aval,)
        self.out_aval = in_aval
        self.params = dict(power=power)
        super().__init__()

      def expand(self, x):
        return x ** self.power

      def lin(self, nzs_in, x):
        nz, = nzs_in
        assert nz
        return self(x), x

      def linearized(self, x, t):
        return t * self.power * raise_to_static_power(x, self.power-1)

    def raise_to_static_power(x, power):
      x_aval = jax.typeof(x)
      return RaiseToStaticPower(x_aval, power=power)(x)

    def f(x):
      return raise_to_static_power(x, 3)

    if jit:
      f = jax.jit(f)

    self.assertEqual(f(2.0), 8.0)
    self.assertEqual(jax.linearize(f, 2.0)[1](1.0), 12.0)

  @parameterized.parameters([False, True])
  def test_rules_derived_from_jvp(self, jit):
    class Sin(HiPrim):
      def __init__(self, x_aval):
        self.in_avals = (x_aval,)
        self.out_aval = x_aval
        self.params = {}
        super().__init__()

      def expand(self, x):
        return jnp.sin(x)

      def jvp(self, primals, tangents):
        (x,), (x_dot,) = primals, tangents
        return self(x), jnp.cos(x) * x_dot

      lin, linearized = linearize_from_jvp
      vjp_fwd, vjp_bwd_retval = vjp_from_jvp

      def batch(self, _axis_data, args, dims):
        (x,), (d,) = args, dims
        return sin(x), d

    def sin(x):
      return Sin(jax.typeof(x))(x)

    f = jax.jit(sin) if jit else sin

    self.assertAllClose(f(2.0), jnp.sin(2.0))
    _, y_dot = jax.jvp(f, (2.0,), (1.0,))
    self.assertAllClose(y_dot, jnp.cos(2.0))
    y, f_lin = jax.linearize(f, 2.0)
    self.assertAllClose(y, jnp.sin(2.0))
    self.assertAllClose(f_lin(1.0), jnp.cos(2.0))
    self.assertAllClose(jax.grad(f)(2.0), jnp.cos(2.0))
    self.assertAllClose(jax.grad(jax.grad(f))(2.0), -jnp.sin(2.0))
    xs = jnp.arange(3.0)
    self.assertAllClose(jax.vmap(jax.grad(f))(xs), jnp.cos(xs))
    # forward-over-reverse and one-pass jacobians, via the batch rule
    self.assertAllClose(jax.hessian(f)(2.0), -jnp.sin(2.0))
    self.assertAllClose(jax.jacfwd(f)(2.0), jnp.cos(2.0))
    self.assertAllClose(jax.jacrev(f)(2.0), jnp.cos(2.0))

  def test_rules_derived_from_jvp_multiple_args(self):
    zero_tangents_seen = []

    class Mul(HiPrim):
      def __init__(self, x_aval, y_aval):
        self.in_avals = (x_aval, y_aval)
        self.out_aval = x_aval
        self.params = {}
        super().__init__()

      def expand(self, x, y):
        return x * y

      def jvp(self, primals, tangents):
        (x, y), (x_dot, y_dot) = primals, tangents
        zero_tangents_seen.append((isinstance(x_dot, Zero),
                                   isinstance(y_dot, Zero)))
        x_dot, y_dot = instantiate_zeros(x_dot), instantiate_zeros(y_dot)
        return self(x, y), x_dot * y + x * y_dot

      lin, linearized = linearize_from_jvp
      vjp_fwd, vjp_bwd_retval = vjp_from_jvp

    def mul(x, y):
      return Mul(jax.typeof(x), jax.typeof(y))(x, y)

    gx, gy = jax.grad(mul, (0, 1))(2.0, 3.0)
    self.assertAllClose(gx, 3.0, check_dtypes=False)
    self.assertAllClose(gy, 2.0, check_dtypes=False)
    # symbolically-zero tangent for one argument
    self.assertAllClose(jax.grad(mul, 1)(2.0, 3.0), 2.0, check_dtypes=False)
    _, f_lin = jax.linearize(mul, 2.0, 3.0)
    self.assertAllClose(f_lin(1.0, 0.0), 3.0, check_dtypes=False)
    self.assertAllClose(f_lin(0.0, 1.0), 2.0, check_dtypes=False)
    # the jvp rule sees a symbolic Zero tangent for the constant argument
    zero_tangents_seen.clear()
    _, f_lin = jax.linearize(lambda x: mul(x, 3.0), 2.0)
    self.assertAllClose(f_lin(1.0), 3.0, check_dtypes=False)
    self.assertIn((False, True), zero_tangents_seen)

  @parameterized.parameters([False, True])
  def test_vjp_derived_from_user_lin(self, jit):
    class RaiseToStaticPower(HiPrim):
      def __init__(self, in_aval, *, power):
        self.in_avals = (in_aval,)
        self.out_aval = in_aval
        self.params = dict(power=power)
        super().__init__()

      def expand(self, x):
        return x ** self.power

      def lin(self, nzs_in, x):
        return self(x), x

      def linearized(self, x, t):
        return t * self.power * raise_to_static_power(x, self.power-1)

      vjp_fwd, vjp_bwd_retval = vjp_from_lin

    def raise_to_static_power(x, power):
      return RaiseToStaticPower(jax.typeof(x), power=power)(x)

    def f(x):
      return raise_to_static_power(x, 3)

    if jit:
      f = jax.jit(f)

    self.assertEqual(f(2.0), 8.0)
    self.assertEqual(jax.linearize(f, 2.0)[1](1.0), 12.0)
    self.assertEqual(jax.grad(f)(2.0), 12.0)
    self.assertEqual(jax.grad(jax.grad(f))(2.0), 12.0)

  def test_vjp_derived_from_derived_lin(self):
    # the whole chain: jvp -> derived lin -> derived vjp
    class Sin(HiPrim):
      def __init__(self, x_aval):
        self.in_avals = (x_aval,)
        self.out_aval = x_aval
        self.params = {}
        super().__init__()

      def expand(self, x):
        return jnp.sin(x)

      def jvp(self, primals, tangents):
        (x,), (x_dot,) = primals, tangents
        return self(x), jnp.cos(x) * x_dot

      lin, linearized = linearize_from_jvp
      vjp_fwd, vjp_bwd_retval = vjp_from_lin

    def sin(x):
      return Sin(jax.typeof(x))(x)

    self.assertAllClose(jax.grad(sin)(2.0), jnp.cos(2.0))
    self.assertAllClose(jax.jit(jax.grad(sin))(2.0), jnp.cos(2.0))
    self.assertAllClose(jax.grad(jax.grad(sin))(2.0), -jnp.sin(2.0))

  @parameterized.parameters(False, True)
  def test_vjp_from_lin_symbolic_zeros_and_integer_aux(self, jit):
    class WithAux(HiPrim):
      def __init__(self, x, scale, n):
        self.in_avals = (x, scale, n)
        self.out_aval = {'value': x, 'aux': n}
        self.params = {}
        super().__init__()

      def expand(self, x, scale, n):
        return {'value': x * scale, 'aux': n}

      def jvp(self, primals, tangents):
        x, scale, _ = primals
        x_dot, scale_dot, _ = map(instantiate_zeros, tangents)
        out = self(*primals)
        return out, {'value': x_dot * scale + x * scale_dot,
                     'aux': Zero(jax.typeof(out['aux']).to_tangent_aval())}

      lin, linearized = linearize_from_jvp
      vjp_fwd, vjp_bwd_retval = vjp_from_lin

      def batch(self, axis_data, args, dims):
        (x, scale, n), (dx, dscale, dn) = args, dims
        if dx is not None or dscale is not None:
          x, scale = (batching.bdim_at_front(a, d, axis_data.size)
                      for a, d in [(x, dx), (scale, dscale)])
        out = WithAux(*map(jax.typeof, (x, scale, n)))(x, scale, n)
        return out, {'value': None if dx is None and dscale is None else 0,
                     'aux': dn}

    def f(x, scale, n):
      return WithAux(*map(jax.typeof, (x, scale, n)))(x, scale, n)

    if jit:
      f = jax.jit(f)
    n = jnp.int32(7)
    value = lambda x, scale: f(x, scale, n)['value']
    self.assertAllClose(jax.grad(value)(2., 3.), 3.)
    self.assertAllClose(jax.grad(value, argnums=1)(2., 3.), 2.)
    self.assertAllClose(jax.grad(jax.grad(value), argnums=1)(2., 3.), 1.)
    n_ct = jax.grad(lambda n: f(2., 3., n)['value'], allow_int=True)(n)
    self.assertEqual(n_ct.dtype, jax.dtypes.float0)
    xs = jnp.arange(3.)
    self.assertAllClose(jax.grad(lambda scale: jax.vmap(
        lambda x: value(x, scale))(xs).sum())(3.), xs.sum())

  def test_structured_residuals(self):
    # `lin` and `vjp_fwd` may return a fourth element, structured residuals,
    # in which case `linearized` and `vjp_bwd` receive them as an extra
    # argument after the (unstructured) residuals.
    class Square(HiPrim):
      def __init__(self, in_aval):
        self.in_avals = (in_aval,)
        self.out_aval = in_aval
        self.params = {}
        super().__init__()

      def expand(self, x):
        return x ** 2

      def lin(self, nzs_in, x):
        return self(x), (), True, {'x1': x, 'x2': x}

      def linearized(self, res, sres, t):
        return t * 2.0 * sres['x2']

      def vjp_fwd(self, nzs_in, x):
        return self(x), (), True, {'x1': x, 'x2': x}

      def vjp_bwd(self, res, sres, t, x_accum):
        if isinstance(x_accum, ad.GradAccum):
          x_accum.accum(t * 2.0 * sres['x1'])

    def square(x):
      return Square(jax.typeof(x))(x)

    self.assertAllClose(jax.grad(square)(3.0), 6.0)
    y, f_lin = jax.linearize(square, 3.0)
    self.assertAllClose(y, 9.0)
    self.assertAllClose(f_lin(1.0), 6.0)

    # the sres tree is user-visible, with duplicate positions re-duplicated
    _, f_vjp = jax.vjp(square, 3.0)
    leaves = jax.tree.leaves(f_vjp.structured_residuals)
    self.assertLen(leaves, 2)
    self.assertIs(leaves[0], leaves[1])

    # under jit, both sres leaves are the input, so input forwarding plus
    # de-duplication leave the fwd call returning only the primal
    fj = jax.jit(square)
    self.assertAllClose(jax.grad(fj)(3.0), 6.0)
    jaxpr = jax.make_jaxpr(lambda x: jax.vjp(fj, x)[1](1.0))(3.0)
    fwd_eqn = next(e for e in jaxpr.eqns if e.primitive.name == 'jit')
    self.assertLen(fwd_eqn.outvars, 1)

  def test_structured_residuals_require_vjp_bwd_override(self):
    class Bad(HiPrim):
      def __init__(self, in_aval):
        self.in_avals = (in_aval,)
        self.out_aval = in_aval
        self.params = {}
        super().__init__()

      def expand(self, x):
        return x ** 2

      def vjp_fwd(self, nzs_in, x):
        return self(x), (), True, {'x': x}

      def vjp_bwd_retval(self, res, t):
        return (t,)

    with self.assertRaisesRegex(TypeError, "structured residuals"):
      jax.grad(lambda x: Bad(jax.typeof(x))(x))(3.0)

  def test_backward_pass_logging(self):
    # A vjp_bwd rule can return a dict of pytrees to log out of the backward
    # pass; f_vjp.with_logs(out_ct) returns (arg_cts, logs), where logs merges
    # the rules' dicts with unique keys. Plain f_vjp(out_ct) drops them.
    class Square(HiPrim):
      def __init__(self, in_aval, tag):
        self.in_avals = (in_aval,)
        self.out_aval = in_aval
        self.params = dict(tag=tag)
        super().__init__()

      def expand(self, x):
        return x ** 2

      def vjp_fwd(self, nzs_in, x):
        return self(x), x

      def vjp_bwd(self, res, t, x_accum):
        if isinstance(x_accum, ad.GradAccum):
          x_accum.accum(t * 2.0 * res)
        return {self.tag: {'x': res, 'ct_in': t}}

    def square(x, tag='sq'):
      return Square(jax.typeof(x), tag)(x)

    _, f_vjp = jax.vjp(square, 3.0)
    cts, logs = f_vjp.with_logs(1.0)
    self.assertAllClose(cts[0], 6.0)
    self.assertAllClose(logs, {'sq': {'x': 3.0, 'ct_in': 1.0}},
                        check_dtypes=False)
    self.assertAllClose(f_vjp(1.0)[0], 6.0)  # plain call drops the logs
    self.assertAllClose(jax.grad(square)(3.0), 6.0)
    self.assertAllClose(jax.grad(square, with_logs=True)(3.0), (6.0, logs),
                        check_dtypes=False)
    self.assertAllClose(jax.value_and_grad(square, with_logs=True)(3.0),
                        (9.0, (6.0, logs)), check_dtypes=False)
    self.assertAllClose(
        jax.grad(lambda x: (square(x), x + 1.0), has_aux=True,
                 with_logs=True)(3.0),
        (6.0, 4.0, logs), check_dtypes=False)

    # distinct keys are both present; a repeated key is an error
    f2 = lambda x: square(square(x, 'inner'), 'outer')
    _, f2_vjp = jax.vjp(f2, 2.0)
    _, logs2 = f2_vjp.with_logs(1.0)
    self.assertEqual(set(logs2), {'inner', 'outer'})
    self.assertAllClose(logs2['inner']['x'], 2.0)
    self.assertAllClose(logs2['outer']['x'], 4.0)
    _, f3_vjp = jax.vjp(lambda x: square(square(x)), 2.0)
    with self.assertRaisesRegex(ValueError, "Duplicate backward-pass log key 'sq'"):
      f3_vjp.with_logs(1.0)

    # logs flow out of a transposed jit, and with_logs itself can be traced
    fj = jax.jit(lambda x: square(x))
    _, fj_vjp = jax.vjp(fj, 3.0)
    ctsj, logsj = fj_vjp.with_logs(1.0)
    self.assertAllClose(ctsj[0], 6.0)
    self.assertAllClose(logsj['sq']['x'], 3.0)
    ctsT, logsT = jax.jit(
        lambda x, ct: jax.vjp(fj, x)[1].with_logs(ct))(3.0, 1.0)
    self.assertAllClose(logsT['sq']['x'], 3.0)

    # logs from a scan body are stacked leaf-wise, index-aligned with the
    # forward iterations
    def f_scan(xs):
      c_out, ys = jax.lax.scan(
          lambda c, x: (c + square(x, 'carry'), square(x, 'ys')), 0., xs)
      return c_out + ys.sum()
    xs = jnp.array([1., 2., 3.])
    _, fs_vjp = jax.vjp(f_scan, xs)
    ctss, logss = fs_vjp.with_logs(1.0)
    self.assertAllClose(ctss[0], 4.0 * xs)
    self.assertEqual(set(logss), {'carry', 'ys'})
    for log in logss.values():
      self.assertArraysEqual(log['x'], xs)
      self.assertEqual(log['ct_in'].shape, xs.shape)
    gs, glogss = jax.jit(jax.grad(f_scan, with_logs=True))(xs)
    self.assertAllClose(gs, 4.0 * xs)
    self.assertEqual(set(glogss), {'carry', 'ys'})
    for log in glogss.values():
      self.assertArraysEqual(log['x'], xs)

  def test_hiprim_vjp_zero_input_tangents(self):
    class Probe(HiPrim):
      def __init__(self, aval):
        self.in_avals, self.out_aval, self.params = (aval,), aval, {}
        super().__init__()
      def expand(self, x): return x
      def vjp_fwd(self, nzs_in, x): return x, (), True
      def vjp_bwd_retval_logs(self, res, ct): return (ct,), {'ct': ct}

    c = jnp.array(2.0)
    f = lambda x: x + Probe(jax.typeof(c))(c)
    self.assertAllClose(jax.grad(f)(1.0), 1.0)
    self.assertAllClose(jax.jit(jax.grad(f, with_logs=True))(1.0),
                        (1.0, {'ct': 1.0}), check_dtypes=False)

    r = jax.new_ref(2.0)
    @jax.custom_vjp
    def h(y): return y + r[...]
    h.defvjp(lambda y: (y + r[...], ()), lambda _, ct: (ct,))
    with config.custom_vjp3(True):
      self.assertAllClose(jax.grad(lambda x: x + h(jnp.array(3.0)))(1.0), 1.0)

  @parameterized.product(
      transform=['eager', 'jit', 'jit_pullback', 'checkpoint', 'scan',
                 'jit_boundary', 'scan_boundary', 'cond_boundary'],
      with_logs=[False, True])
  def test_backward_pass_logging_duplicate_key(self, transform, with_logs):
    @jax.custom_vjp
    def log_id(x):
      return x

    def fwd(x):
      return x, None

    def bwd(_, ct):
      return (ct,), {'duplicate': ct}

    log_id.defvjp_with_logs(fwd, bwd)

    def first_log(x):
      return log_id(x)

    def repeated(x):
      return log_id(first_log(x))

    f = repeated
    if transform == 'jit':
      f = jax.jit(f)
    elif transform == 'checkpoint':
      f = jax.checkpoint(f)
    elif transform == 'scan':
      f = lambda x: jax.lax.scan(lambda c, _: (repeated(c), None),
                                 x, None, length=2)[0]
    elif transform == 'jit_boundary':
      f = lambda x: log_id(jax.jit(log_id)(x))
    elif transform == 'scan_boundary':
      f = lambda x: log_id(jax.lax.scan(lambda c, _: (log_id(c), None),
                                       x, None, length=2)[0])
    elif transform == 'cond_boundary':
      f = lambda x: log_id(jax.lax.cond(x > 0, log_id, log_id, x))

    def apply(x):
      _, pullback = jax.vjp(f, x)
      return pullback.with_logs(1.) if with_logs else pullback(1.)

    if transform == 'jit_pullback':
      apply = jax.jit(apply)
    with self.assertRaisesRegex(
        ValueError, "Duplicate backward-pass log key 'duplicate'.*"
                    "fancy transpose rule for '") as err:
      apply(2.)

    if transform == 'eager':
      # The merge runs in the equation's source context, so the exception
      # points to the forward call whose backward rule repeated the key.
      cause = err.exception.__cause__
      self.assertIsNotNone(cause)
      frames = traceback.extract_tb(cause.__traceback__)
      self.assertIn('first_log', [frame.name for frame in frames])

    with self.assertRaisesRegex(ValueError, "Duplicate backward-pass log key"):
      jax.grad(f)(2.)

  def test_backward_pass_logging_cond(self):
    # A transposed cond logs a sum represented as a tagged product: each key
    # logged by any branch maps to a CondSum holding the taken-branch index
    # and one slot per branch (live value / zeros if untaken / None if the
    # branch doesn't log the key). Branches needn't agree on keys or types.
    from jax._src.lax.control_flow.conditionals import CondSum

    class Square(HiPrim):
      def __init__(self, in_aval, tag):
        self.in_avals = (in_aval,)
        self.out_aval = in_aval
        self.params = dict(tag=tag)
        super().__init__()

      def expand(self, x):
        return x ** 2

      def vjp_fwd(self, nzs_in, x):
        return self(x), x

      def vjp_bwd(self, res, t, x_accum):
        if isinstance(x_accum, ad.GradAccum):
          x_accum.accum(t * 2.0 * res)
        return {self.tag: res}

    def square(x, tag):
      return Square(jax.typeof(x), tag)(x)

    def f(x):
      return jax.lax.cond(x > 0,
                          lambda x: square(x, 'pos') * 1.0,
                          lambda x: square(x, 'neg') * 2.0, x)

    _, f_vjp = jax.vjp(f, 3.0)
    cts, logs = f_vjp.with_logs(1.0)
    self.assertAllClose(cts[0], 6.0)
    self.assertEqual(set(logs), {'pos', 'neg'})
    self.assertIsInstance(logs['pos'], CondSum)
    i = int(logs['pos'].index)
    self.assertAllClose(logs['pos'].branches[i], 3.0)      # taken, live
    self.assertIsNone(logs['pos'].branches[1 - i])         # doesn't log 'pos'
    self.assertAllClose(logs['neg'].branches[1 - i], 0.0)  # untaken, zeros
    self.assertIsNone(logs['neg'].branches[i])

    _, f_vjp2 = jax.vjp(f, -3.0)
    cts2, logs2 = f_vjp2.with_logs(1.0)
    self.assertAllClose(cts2[0], -12.0)
    i2 = int(logs2['neg'].index)
    self.assertAllClose(logs2['neg'].branches[i2], -3.0)
    self.assertAllClose(logs2['pos'].branches[1 - i2], 0.0)

    def g(x):
      return jax.lax.cond(
          x > 0,
          lambda x: square(x, 'both') * 1.0,
          lambda x: square(jnp.stack([x, x]), 'both').sum() * 2.0, x)

    _, g_vjp = jax.vjp(g, 3.0)
    _, glogs = g_vjp.with_logs(1.0)
    self.assertEqual(set(glogs), {'both'})
    j = int(glogs['both'].index)
    self.assertAllClose(glogs['both'].branches[j], 3.0)     # taken, live
    self.assertAllClose(glogs['both'].branches[1 - j],
                        jnp.zeros(2))                       # untaken, zeros

    _, g_vjp2 = jax.vjp(g, -3.0)
    _, glogs2 = g_vjp2.with_logs(1.0)
    j2 = int(glogs2['both'].index)
    self.assertAllClose(glogs2['both'].branches[j2], jnp.array([-3., -3.]))
    self.assertAllClose(glogs2['both'].branches[1 - j2], 0.0)

    # nested conds nest their CondSums
    def nested(x):
      inner = lambda x: jax.lax.cond(x > 1, lambda x: square(x, 'deep'),
                                     lambda x: x * 5.0, x)
      return jax.lax.cond(x > 0, inner, lambda x: x * 7.0, x)
    _, n_vjp = jax.vjp(nested, 2.0)
    _, nlogs = n_vjp.with_logs(1.0)
    outer = nlogs['deep']
    self.assertIsInstance(outer, CondSum)
    inner_log = outer.branches[int(outer.index)]
    self.assertIsInstance(inner_log, CondSum)
    self.assertAllClose(inner_log.branches[int(inner_log.index)], 2.0)

    # under jit, and plain grad unaffected
    _, fj_vjp = jax.vjp(jax.jit(f), 3.0)
    _, logsj = fj_vjp.with_logs(1.0)
    self.assertAllClose(logsj['pos'].branches[int(logsj['pos'].index)], 3.0)
    self.assertAllClose(jax.grad(f)(3.0), 6.0)

  def test_backward_pass_logging_cond_matching_shapes(self):
    from jax._src.lax.control_flow.conditionals import CondSum

    class LogVal(HiPrim):
      def __init__(self, in_aval, key, log_fn):
        self.in_avals = (in_aval,)
        self.out_aval = in_aval
        self.params = dict(key=key, log_fn=log_fn)
        super().__init__()

      def expand(self, x):
        return x ** 2

      def vjp_fwd(self, nzs_in, x):
        return self(x), x

      def vjp_bwd(self, res, t, x_accum):
        if isinstance(x_accum, ad.GradAccum):
          x_accum.accum(t * 2.0 * res)
        return {self.key: self.log_fn(res, t)}

    def log_val(x, key, log_fn=lambda res, t: res):
      return LogVal(jax.typeof(x), key, log_fn)(x)

    # Matching scalar/array logs across both branches avoid CondSum.
    def f(x):
      return jax.lax.cond(
          x > 0,
          lambda x: log_val(x, 'shared') * 1.0,
          lambda x: log_val(x, 'shared') * 2.0,
          x)

    _, f_vjp_pos = jax.vjp(f, 3.0)
    cts_pos, logs_pos = f_vjp_pos.with_logs(1.0)
    self.assertAllClose(cts_pos[0], 6.0)
    self.assertNotIsInstance(logs_pos['shared'], CondSum)
    self.assertAllClose(logs_pos['shared'], 3.0)

    _, f_vjp_neg = jax.vjp(f, -3.0)
    cts_neg, logs_neg = f_vjp_neg.with_logs(1.0)
    self.assertAllClose(cts_neg[0], -12.0)
    self.assertNotIsInstance(logs_neg['shared'], CondSum)
    self.assertAllClose(logs_neg['shared'], -3.0)

    # Works under jit as well.
    _, fj_vjp = jax.vjp(jax.jit(f), 3.0)
    _, logsj = fj_vjp.with_logs(1.0)
    self.assertNotIsInstance(logsj['shared'], CondSum)
    self.assertAllClose(logsj['shared'], 3.0)

    # Matching pytree logs avoid CondSum, while non-matching keys in the same
    # cond still use CondSum.
    def g(x):
      return jax.lax.cond(
          x > 0,
          lambda x: log_val(x, 'same', lambda r, t: (r, r * t)) + log_val(x, 'only_pos'),
          lambda x: log_val(x, 'same', lambda r, t: (r * 2., r + t)) * 3.0,
          x)

    _, g_vjp = jax.vjp(g, -4.0)
    _, glogs = g_vjp.with_logs(1.0)
    self.assertNotIsInstance(glogs['same'], CondSum)
    self.assertAllClose(glogs['same'], (-8.0, -1.0))
    self.assertIsInstance(glogs['only_pos'], CondSum)

    # Nested conds where all branches match avoid CondSum at every level.
    def nested(x):
      inner = lambda x: jax.lax.cond(
          x > 1,
          lambda x: log_val(x, 'deep'),
          lambda x: log_val(x, 'deep') * 5.0,
          x)
      return jax.lax.cond(x > 0, inner, lambda x: log_val(x, 'deep') * 7.0, x)

    _, n_vjp = jax.vjp(nested, 2.0)
    _, nlogs = n_vjp.with_logs(1.0)
    self.assertNotIsInstance(nlogs['deep'], CondSum)
    self.assertAllClose(nlogs['deep'], 2.0)

    # 3-branch lax.switch: matching across all branches avoids CondSum;
    # mismatch in one branch still wraps in CondSum.
    def sw(idx, x):
      return jax.lax.switch(
          idx,
          [
              lambda x: log_val(x, 'all') + log_val(x, 'mismatch'),
              lambda x: log_val(x, 'all') + log_val(x, 'mismatch') * 2.0,
              lambda x: log_val(x, 'all') + log_val(jnp.stack([x, x]), 'mismatch').sum(),
          ],
          x)

    _, sw_vjp = jax.vjp(lambda x: sw(1, x), 5.0)
    _, sw_logs = sw_vjp.with_logs(1.0)
    self.assertNotIsInstance(sw_logs['all'], CondSum)
    self.assertAllClose(sw_logs['all'], 5.0)
    self.assertIsInstance(sw_logs['mismatch'], CondSum)

  def test_backward_pass_logging_shard_map(self):
    # Logs from inside a transposed shard_map come out mesh-stacked along
    # their leading axis (per-shard scalars come out with shape (num_shards,)).
    class Square(HiPrim):
      def __init__(self, in_aval):
        self.in_avals = (in_aval,)
        self.out_aval = in_aval
        self.params = {}
        super().__init__()

      def expand(self, x):
        return x ** 2

      def vjp_fwd(self, nzs_in, x):
        return self(x), x

      def vjp_bwd(self, res, t, x_accum):
        if isinstance(x_accum, ad.GradAccum):
          x_accum.accum(t * 2.0 * res)
        return {'x': res, 'norm2': (res ** 2).sum()}

    def square(x):
      return Square(jax.typeof(x))(x)

    mesh = jax.make_mesh((1,), ('i',), axis_types=(jax.sharding.AxisType.Auto,))
    spec = jax.sharding.PartitionSpec('i')
    sm = jax.shard_map(lambda x: square(x) * 2.0, mesh=mesh, in_specs=spec,
                       out_specs=spec)
    xs = jnp.arange(1., 5.)
    f = lambda x: sm(x).sum()
    _, f_vjp = jax.vjp(f, xs)
    cts, logs = f_vjp.with_logs(1.0)
    self.assertAllClose(cts[0], 4.0 * xs)
    self.assertArraysEqual(logs['x'], xs)
    self.assertEqual(logs['norm2'].shape, (1,))  # one shard
    self.assertAllClose(logs['norm2'][0], (xs ** 2).sum())
    self.assertAllClose(jax.grad(f)(xs), 4.0 * xs)

  def test_backward_pass_logging_bad_return(self):
    class Bad(HiPrim):
      def __init__(self, in_aval):
        self.in_avals = (in_aval,)
        self.out_aval = in_aval
        self.params = {}
        super().__init__()

      def expand(self, x):
        return x ** 2

      def vjp_fwd(self, nzs_in, x):
        return self(x), x

      def vjp_bwd(self, res, t, x_accum):
        if isinstance(x_accum, ad.GradAccum):
          x_accum.accum(t * 2.0 * res)
        return [t]  # not a dict

    with self.assertRaisesRegex(TypeError, "backward-pass log"):
      jax.vjp(lambda x: Bad(jax.typeof(x))(x), 3.0)[1](1.0)

    bad_id_p = core.Primitive('bad_id')
    bad_id_p.def_impl(lambda x: x)
    bad_id_p.def_abstract_eval(lambda a: a)
    ad.defjvp(bad_id_p, lambda g, x: bad_id_p.bind(g))
    def bad_transpose(ct, x):
      if isinstance(x, ad.ValAccum):
        x.accum(ct)
      return [ct]  # not a dict
    ad.fancy_transposes[bad_id_p] = bad_transpose

    with self.assertRaisesRegex(TypeError, "backward-pass log"):
      jax.vjp(lambda x: bad_id_p.bind(x) * 2., 3.0)[1](1.0)

  def test_backward_pass_logging_with_refs(self):
    class Square(HiPrim):
      def __init__(self, in_aval):
        self.in_avals = (in_aval,)
        self.out_aval = in_aval
        self.params = {}
        super().__init__()

      def expand(self, x):
        return x ** 2

      def vjp_fwd(self, nzs_in, x):
        return self(x), x

      def vjp_bwd(self, res, t, x_accum):
        if isinstance(x_accum, ad.GradAccum):
          x_accum.accum(t * 2.0 * res)
        return {'sq': {'x': res, 'ct_in': t}}

    def f(x, y):
      return Square(jax.typeof(x))(x) * y

    _, f_vjp = jax.vjp(f, 3.0, 2.0)
    arg_cts, logs = f_vjp.with_logs.with_refs(
        jax.ad.GradValue(), jax.ad.DontWant())(1.0)
    x_ct, y_ct = arg_cts
    self.assertAllClose(x_ct, 12.0)  # d(x**2 * y)/dx = 2xy
    self.assertIsInstance(y_ct, jax.ad.DidntWant)
    self.assertAllClose(logs, {'sq': {'x': 3.0, 'ct_in': 2.0}},
                        check_dtypes=False)

    x_ct, y_ct = f_vjp.with_refs(jax.ad.GradValue(), jax.ad.DontWant())(1.0)
    self.assertAllClose(x_ct, 12.0)
    (x_ct, y_ct), logs = f_vjp.with_logs(1.0)
    self.assertAllClose(x_ct, 12.0)
    self.assertAllClose(y_ct, 9.0)  # d(x**2 * y)/dy = x**2
    self.assertAllClose(logs, {'sq': {'x': 3.0, 'ct_in': 2.0}},
                        check_dtypes=False)

  def test_vjp_bwd_refs_under_vmap(self):
    # vmap applies the batched primitive that `batch` builds, whose vjp_bwd gets
    # the caller's gradient refs
    seen = []

    class Take(HiPrim):  # x[..., i]
      def __init__(self, x_aval, i):
        self.in_avals = (x_aval,)
        self.out_aval = ShapedArray(x_aval.shape[:-1], x_aval.dtype)
        self.params = dict(i=i)
        super().__init__()

      def expand(self, x):
        return x[..., self.i]

      def vjp_fwd(self, nzs_in, x):
        return self(x), None

      def vjp_bwd(self, res, g, x_acc):
        seen.append(type(x_acc).__name__)
        if isinstance(x_acc, ad.RefAccum):
          x_acc.ref[..., self.i] += g
        else:
          x_acc.accum(jnp.zeros(x_acc.aval.shape, x_acc.aval.dtype)
                      .at[..., self.i].add(g))

      def batch(self, axis_data, args, dims):
        (x,), (d,) = args, dims
        if d is None:
          return Take(jax.typeof(x), self.i)(x), None
        x = jnp.moveaxis(x, d, 0)
        return Take(jax.typeof(x), self.i)(x), 0

    take3 = lambda x: Take(jax.typeof(x), 3)(x)
    xs = jnp.arange(60.).reshape(2, 3, 10)
    x0 = xs[0]
    for f, x in [(jax.vmap(take3), x0), (jax.jit(jax.vmap(take3)), x0),
                 (jax.vmap(jax.vmap(take3)), xs)]:
      ref = jax.new_ref(jnp.zeros_like(x))
      jax.vjp(f, x)[1].with_refs(ref)(jnp.ones(x.shape[:-1]))
      self.assertAllClose(ref[...], jnp.zeros_like(x).at[..., 3].set(1.))
    self.assertEqual(set(seen), {'RefAccum'})

    def bwd(ref):
      jax.vjp(jax.vmap(take3), x0)[1].with_refs(ref)(jnp.ones(3))
    jaxpr = jax.jit(bwd).trace(jax.new_ref(jnp.zeros((3, 10)))).jaxpr
    self.assertNotIn('3,10] =', str(jaxpr))  # updated in place

    # with the batch axis elsewhere, moveaxis makes a new value, which gets a
    # ValAccum of its own, so the rule takes the dense path
    seen.clear()
    x = x0.T
    ref = jax.new_ref(jnp.zeros_like(x))
    jax.vjp(jax.vmap(take3, in_axes=1), x)[1].with_refs(ref)(jnp.ones(3))
    self.assertAllClose(ref[...], jnp.zeros_like(x).at[3].set(1.))
    self.assertEqual(seen, ['ValAccum'])

    # a batched primitive's input that's shared across the batch gets the
    # caller's ref too, and the rule sums the batch's contributions into it
    class ScaleTake(HiPrim):  # x[i] * s, for shared x and batched s
      def __init__(self, x_aval, s_aval, i):
        self.in_avals = (x_aval, s_aval)
        self.out_aval = s_aval
        self.params = dict(i=i)
        super().__init__()

      def expand(self, x, s):
        return x[self.i] * s

      def vjp_fwd(self, nzs_in, x, s):
        return self(x, s), (x, s)

      def vjp_bwd(self, res, g, x_acc, s_acc):
        x, s = res
        seen.append(type(x_acc).__name__)
        x_acc.ref[self.i] += (g * s).sum()
        s_acc.accum(g * x[self.i])

      def batch(self, axis_data, args, dims):
        (x, s), (x_dim, s_dim) = args, dims
        assert x_dim is None and s_dim == 0
        return ScaleTake(jax.typeof(x), jax.typeof(s), self.i)(x, s), 0

    seen.clear()
    f = jax.vmap(lambda x, s: ScaleTake(jax.typeof(x), jax.typeof(s), 3)(x, s),
                 in_axes=(None, 0))
    ref = jax.new_ref(jnp.zeros_like(x0[0]))
    s = jnp.arange(3.) + 1.
    _, s_ct = jax.vjp(f, x0[0], s)[1].with_refs(ref, jax.ad.GradValue())(
        jnp.ones(3))
    self.assertAllClose(ref[...], jnp.zeros_like(x0[0]).at[3].set(s.sum()))
    self.assertAllClose(s_ct, jnp.full(3, x0[0, 3]))
    self.assertEqual(seen, ['RefAccum'])

  def test_backward_pass_logging_vjp_pytree_roundtrip(self):
    _, f_vjp = jax.vjp(jnp.sin, 1.0)

    leaves, treedef = jax.tree.flatten(f_vjp)
    (ct,) = jax.tree.unflatten(treedef, leaves)(1.0)
    self.assertAllClose(ct, jnp.cos(1.0))

    leaves, treedef = jax.tree.flatten(f_vjp.with_logs)
    (ct,), logs = jax.tree.unflatten(treedef, leaves)(1.0)
    self.assertAllClose(ct, jnp.cos(1.0))
    self.assertEqual(logs, {})

  @jtu.run_on_devices("cpu")  # TODO(mattjj): debug xla failures
  def test_hijax_inside_call_primitives(self):
    from jax._src.compute_on import compute_on
    from jax.experimental.fused import fused
    from jax.experimental.scheduling_groups import scheduling_group

    class Square(HiPrim):
      def __init__(self, in_aval):
        self.in_avals = (in_aval,)
        self.out_aval = in_aval
        self.params = {}
        super().__init__()

      def expand(self, x):
        return x ** 2

      def lin(self, nzs_in, x):
        c = x * 2.0
        return self(x), (), True, {'x1': x, 'x2': x, 'c1': c, 'c2': c}

      def linearized(self, res, sres, t):
        return t * sres['c2']

      def vjp_fwd(self, nzs_in, x):
        c = x * 2.0
        return self(x), (), True, {'x1': x, 'x2': x, 'c1': c, 'c2': c}

      def vjp_bwd(self, res, sres, t, x_accum):
        if isinstance(x_accum, ad.GradAccum):
          x_accum.accum(t * sres['c1'])
        return {'sq': sres['x1']}

    def square(x):
      return Square(jax.typeof(x))(x)

    co = lambda f: compute_on(f, compute_type='device_host',
                               out_memory_spaces=jax.memory.Space.Device)
    for wrap, prim_name in [(scheduling_group('g'), 'xla_metadata_call'),
                            (co, 'compute_on')]:
      f = wrap(square)
      self.assertAllClose(f(3.0), 9.0)
      self.assertAllClose(jax.grad(f)(3.0), 6.0)
      self.assertAllClose(jax.grad(jax.jit(f))(3.0), 6.0)
      _, f_vjp = jax.vjp(f, 3.0)
      cts, logs = f_vjp.with_logs(1.0)
      self.assertAllClose(cts[0], 6.0)
      self.assertAllClose(logs['sq'], 3.0)
      leaves = jax.tree.leaves(f_vjp.structured_residuals)
      self.assertLen(leaves, 4)
      self.assertIs(leaves[0], leaves[1])  # c pair, deduped
      self.assertIs(leaves[2], leaves[3])  # x pair, input-forwarded
      jaxpr = jax.make_jaxpr(lambda x: jax.vjp(f, x)[1](1.0))(3.0)
      fwd_eqn = next(e for e in jaxpr.eqns if e.primitive.name == prim_name)
      self.assertLen(fwd_eqn.outvars, 2)

    ff = fused(out_spaces=(jax.memory.Space.Device,))(square)
    lo = jax.jit(ff).trace(3.0).lojax.jaxpr
    eqn = next(e for e in lo.jaxpr.eqns if e.primitive.name == 'fused_call')
    self.assertFalse(eqn.params['jaxpr'].is_high)
    self.assertEqual(eqn.params['out_spaces'], (jax.memory.Space.Device,))

  def test_backward_pass_logging_call_primitives(self):
    from jax._src import api_util
    from jax._src import flattree as ft
    from jax._src.compute_on import compute_on
    from jax._src.interpreters import mlir, partial_eval as pe
    from jax._src.lax.eval_jaxpr import eval_jaxpr_p
    from jax.experimental.scheduling_groups import scheduling_group

    log_id_p = core.Primitive('log_id')
    log_id_p.def_impl(lambda x: x)
    log_id_p.def_abstract_eval(lambda a: a)
    ad.defjvp(log_id_p, lambda g, x: log_id_p.bind(g))
    mlir.register_lowering(log_id_p, lambda ctx, x: [x])
    def _log_id_transpose(ct, x):
      if isinstance(x, ad.ValAccum):
        x.accum(ct)
      return {'canary': ct}
    ad.fancy_transposes[log_id_p] = _log_id_transpose

    def f(x):
      return log_id_p.bind(jnp.sin(x)) * 2.

    dbg = api_util.debug_info('test', f, (1.0,), {})
    args_ft = ft.flatten(((1.0,), {}))
    jaxpr, _ = pe.trace_to_jaxpr(f, args_ft.map(core.shaped_abstractify), dbg)

    fns = [scheduling_group('g')(f),
           compute_on(f, compute_type='device_host',
                       out_memory_spaces=jax.memory.Space.Device),
           lambda x: eval_jaxpr_p.bind(x, call_jaxpr=jaxpr)[0]]
    for fn in fns:
      _, f_vjp = jax.vjp(fn, 1.0)
      cts, logs = f_vjp.with_logs(1.0)
      self.assertAllClose(cts[0], 2 * jnp.cos(1.0))
      self.assertAllClose(logs, {'canary': jnp.float32(2.0)},
                          check_dtypes=False)
      (ct,) = f_vjp(1.0)  # plain call drops the logs without error
      self.assertAllClose(ct, 2 * jnp.cos(1.0))

  def test_backward_pass_logging_remat3(self):
    # Under remat3, a vjp_bwd rule's logs flow out of a rematted computation's
    # backward pass.
    class Square(HiPrim):
      def __init__(self, in_aval, tag):
        self.in_avals = (in_aval,)
        self.out_aval = in_aval
        self.params = dict(tag=tag)
        super().__init__()

      def expand(self, x):
        return x ** 2

      def vjp_fwd(self, nzs_in, x):
        return self(x), x

      def vjp_bwd(self, res, t, x_accum):
        if isinstance(x_accum, ad.GradAccum):
          x_accum.accum(t * 2.0 * res)
        return {self.tag: {'x': res, 'ct_in': t}}

    def square(x, tag='sq'):
      return Square(jax.typeof(x), tag)(x)

    with config.remat3(True):
      f = jax.checkpoint(lambda x: square(jnp.sin(x)))
      _, f_vjp = jax.vjp(f, 3.0)
      cts, logs = f_vjp.with_logs(1.0)
      self.assertAllClose(cts[0], 2 * jnp.sin(3.0) * jnp.cos(3.0))
      self.assertAllClose(logs, {'sq': {'x': jnp.sin(3.0), 'ct_in': 1.0}},
                          check_dtypes=False)
      (ct,) = f_vjp(1.0)  # plain call drops the logs without error
      self.assertAllClose(ct, 2 * jnp.sin(3.0) * jnp.cos(3.0))

      # under jit, and with with_logs itself traced
      _, logsj = jax.vjp(jax.jit(f), 3.0)[1].with_logs(1.0)
      self.assertAllClose(logsj['sq']['x'], jnp.sin(3.0))
      _, logst = jax.jit(lambda x, ct: jax.vjp(f, x)[1].with_logs(ct))(3.0, 1.0)
      self.assertAllClose(logst['sq']['x'], jnp.sin(3.0))

      # nested remat
      g = jax.checkpoint(lambda x: square(jax.checkpoint(
          lambda y: square(y, 'inner'))(x), 'outer'))
      cts, logs = jax.vjp(g, 2.0)[1].with_logs(1.0)
      self.assertAllClose(cts[0], 32.0, check_dtypes=False)
      self.assertEqual(set(logs), {'inner', 'outer'})
      self.assertAllClose(logs['inner']['x'], 2.0, check_dtypes=False)
      self.assertAllClose(logs['outer']['x'], 4.0, check_dtypes=False)

      # remat-of-scan stacks the body's logs across iterations
      def f_scan(xs):
        c, _ = jax.lax.scan(lambda c, x: (c + square(x), None), 0., xs)
        return c
      xs = jnp.arange(1., 4.)
      _, logss = jax.vjp(jax.checkpoint(f_scan), xs)[1].with_logs(1.0)
      self.assertArraysEqual(logss['sq']['x'], xs)

      # a checkpoint policy doesn't disturb the logs
      fp = jax.checkpoint(lambda x: square(jnp.sin(x)),
                          policy=jax.checkpoint_policies.nothing_saveable)
      _, logsp = jax.vjp(fp, 3.0)[1].with_logs(1.0)
      self.assertAllClose(logsp['sq']['x'], jnp.sin(3.0))

  @parameterized.parameters([False, True])
  def test_backward_pass_logging_remat_custom_vjp(self, remat3):
    @jax.custom_vjp
    def log_id(x):
      return x

    def log_id_fwd(x):
      return log_id(x), None

    def log_id_bwd(_, ct):
      return (ct,), {'canary': ct}

    log_id.defvjp_with_logs(log_id_fwd, log_id_bwd)

    with config.remat3(remat3):
      f = jax.checkpoint(lambda x: log_id(jnp.sin(x)) * 2.)
      _, f_vjp = jax.vjp(f, 1.0)
      cts, logs = f_vjp.with_logs(1.0)
      self.assertAllClose(cts[0], 2 * jnp.cos(1.0))
      self.assertAllClose(logs, {'canary': 2.0}, check_dtypes=False)
      (ct,) = f_vjp(1.0)  # plain call drops the logs without error
      self.assertAllClose(ct, 2 * jnp.cos(1.0))

      # under jit, and with with_logs itself traced
      _, logsj = jax.vjp(jax.jit(f), 1.0)[1].with_logs(1.0)
      self.assertAllClose(logsj, {'canary': 2.0}, check_dtypes=False)
      _, logst = jax.jit(lambda x, ct: jax.vjp(f, x)[1].with_logs(ct))(1.0, 1.0)
      self.assertAllClose(logst, {'canary': 2.0}, check_dtypes=False)

      # nested remat
      g = jax.checkpoint(lambda x: jax.checkpoint(
          lambda y: log_id(jnp.sin(y)))(x) * 2.)
      _, logsn = jax.vjp(g, 1.0)[1].with_logs(1.0)
      self.assertAllClose(logsn, {'canary': 2.0}, check_dtypes=False)

  @parameterized.product(
      transform=['eager', 'jit', 'jit_outer', 'scan', 'cond', 'vmap',
                 'checkpoint', 'nested'],
      forward_sres=[False, True])
  def test_vjp_hiprim_roundtrip(self, transform, forward_sres):
    # A HiPrim whose rules are just jax.vjp and the VJP object it returns (see
    # VJPOf) behaves under jax.vjp exactly like the function it wraps,
    # including symbolic zeros, gradient refs, logs, and structured residuals.
    class Square(HiPrim):
      # an accumulator-style rule that saves structured residuals and logs
      def __init__(self, x_aval):
        self.in_avals = (x_aval,)
        self.out_aval = x_aval
        self.params = {}
        super().__init__()

      def expand(self, x):
        return x ** 2

      def vjp_fwd(self, nzs_in, x):
        return self(x), (), True, {'x': x}

      def vjp_bwd(self, res, sres, g, x_acc):
        x_acc.accum(2. * sres['x'] * g)
        return {'sq': {'x': sres['x'], 'ct': g}}

      def batch(self, axis_data, args, dims):
        (x,), (d,) = args, dims
        return Square(typeof(x))(x), d

    def f(x, yz):
      y, z = yz
      s = Square(typeof(x))(jnp.sin(x) * y)
      return {'a': s * z, 'b': (jnp.cos(z), y * 2.)}

    wrap = partial(vjp_of, cls=VJPOfWithSres if forward_sres else VJPOf)
    if transform in ('eager', 'jit_outer'):
      T = lambda f: f
    elif transform == 'jit':
      T = jax.jit
    elif transform == 'scan':
      T = lambda f: lambda *args: jax.lax.scan(
          lambda c, _: (c, f(*args)), 0., None, length=2)[1]
    elif transform == 'cond':
      T = lambda f: lambda x, yz: jax.lax.cond(
          x > 0, f, lambda x, yz: f(-x, yz), x, yz)
    elif transform == 'vmap':
      T = jax.vmap
    elif transform == 'checkpoint':
      T = jax.checkpoint
    elif transform == 'nested':
      T = wrap
    else:
      assert False
    shape = (3,) if transform == 'vmap' else ()
    x, y, z = (jnp.full(shape, v, 'float32') for v in (0.5, 2., 3.))

    def run(f):
      out, f_vjp = jax.vjp(f, x, (y, z), in_nzs=(True, (False, True)))
      ct = jax.tree.map(jnp.ones_like, out)
      cts, logs = f_vjp.with_logs(ct)
      x_ref = jax.new_ref(jnp.zeros_like(x))
      (_, (_, z_ct)), ref_logs = f_vjp.with_logs.with_refs(
          x_ref, (jax.ad.DontWant(), jax.ad.GradValue()))(ct)
      sres = jax.tree.leaves(f_vjp.structured_residuals)
      return (out, f_vjp.out_nzs, cts, logs, jax.freeze(x_ref), z_ct, ref_logs,
              sres)

    if transform == 'jit_outer':
      run = jax.jit(run, static_argnums=0)
    with config.remat3(True):
      *expected, expected_sres = run(T(f))
      *ans, sres = run(T(wrap(f)))
    self.assertEqual(ans[1], {'a': True, 'b': (True, False)})  # out_nzs
    self.assertIn('sq', ans[3])  # logs
    self.assertAllClose(ans, expected)
    if forward_sres:
      self.assertAllClose(sres, expected_sres)
    else:
      self.assertEmpty(sres)  # the VJP object was saved as plain residuals

  def test_vjp_hiprim_roundtrip_custom_pytree_out(self):
    # out_nzs has tuples in place of custom pytree nodes, so no bools get
    # stuffed into them
    @jax.tree_util.register_pytree_node_class
    class Arrays:
      def __init__(self, x, y):
        if any(isinstance(v, (bool, int)) for v in (x, y)):
          raise TypeError("Arrays only holds arrays")
        self.x, self.y = x, y
      def tree_flatten(self):
        return (self.x, self.y), None
      @classmethod
      def tree_unflatten(cls, _, xs):
        return cls(*xs)

    f = lambda x, y: Arrays(jnp.sin(x), y * 2.)
    x, y, one = jnp.float32(1.), jnp.float32(2.), jnp.float32(1.)
    for fn in [f, vjp_of(f), jax.jit(vjp_of(f))]:
      out, f_vjp = jax.vjp(fn, x, y, in_nzs=(True, False))
      self.assertEqual(f_vjp.out_nzs, (True, False))
      x_ct, y_ct = f_vjp(Arrays(one, one))
      self.assertAllClose((x_ct, y_ct), (jnp.cos(x), jnp.float32(0.)))

  def test_vjp_hiprim_roundtrip_ref_arg(self):
    # differentiating with respect to a Ref argument of VJPOf, with the
    # gradient accumulated into a ref
    def f(x_ref, y):
      return jnp.sin(x_ref[...]) * y

    def run(f):
      x_ref = jax.new_ref(jnp.float32(1.))
      _, f_vjp = jax.vjp(f, x_ref, jnp.float32(2.))
      g_ref = jax.new_ref(jnp.float32(0.))
      _, y_ct = f_vjp.with_refs(g_ref, jax.ad.GradValue())(jnp.float32(1.))
      return jax.freeze(g_ref), y_ct

    expected = run(f)
    one = jnp.float32(1.)
    self.assertAllClose(expected, (2. * jnp.cos(one), jnp.sin(one)))
    self.assertAllClose(run(vjp_of(f)), expected)
    self.assertAllClose(jax.jit(run, static_argnums=0)(vjp_of(f)), expected)
    with config.remat3(True):  # checkpoint is implemented the same way
      self.assertAllClose(run(jax.checkpoint(f)), expected)

  def test_vjp_hiprim_roundtrip_saveable_args(self):
    # saveable_args sees through VJPOf to arguments saved verbatim inside it
    f = lambda W, x: W @ x
    W, x = jnp.ones((3, 3)), jnp.arange(3.)
    for fn in [f, vjp_of(f), jax.jit(vjp_of(f))]:
      _, f_vjp = jax.vjp(fn, W, x, saveable_args=(False, True),
                         in_nzs=(False, True))
      self.assertIsInstance(f_vjp.args_res[0], api.NotSaveable)
      with self.assertRaisesRegex(ValueError, "before restoring"):
        f_vjp(jnp.ones(3))
      f_vjp = f_vjp.replace(args_res=[W, f_vjp.args_res[1]])
      self.assertAllClose(f_vjp(jnp.ones(3))[1], 3. * jnp.ones(3))

  def test_jvp_derived_from_lin(self):
    class RaiseToStaticPower(HiPrim):
      def __init__(self, in_aval, *, power):
        self.in_avals = (in_aval,)
        self.out_aval = in_aval
        self.params = dict(power=power)
        super().__init__()

      def expand(self, x):
        return x ** self.power

      def lin(self, nzs_in, x):
        return self(x), x

      def linearized(self, x, t):
        return t * self.power * raise_to_static_power(x, self.power-1)

      jvp = jvp_from_lin
      vjp_fwd, vjp_bwd_retval = vjp_from_lin

      def batch(self, _axis_data, args, dims):
        (x,), (d,) = args, dims
        return raise_to_static_power(x, self.power), d

    def raise_to_static_power(x, power):
      return RaiseToStaticPower(jax.typeof(x), power=power)(x)

    def f(x):
      return raise_to_static_power(x, 3)

    self.assertEqual(jax.jvp(f, (2.0,), (1.0,)), (8.0, 12.0))
    self.assertEqual(jax.grad(f)(2.0), 12.0)
    self.assertEqual(jax.hessian(f)(2.0), 12.0)

  def test_jvp_from_lin_circular_error(self):
    class Sin(HiPrim):
      def __init__(self, x_aval):
        self.in_avals = (x_aval,)
        self.out_aval = x_aval
        self.params = {}
        super().__init__()

      def expand(self, x):
        return jnp.sin(x)

      jvp = jvp_from_lin
      lin, linearized = linearize_from_jvp

    def sin(x):
      return Sin(jax.typeof(x))(x)

    with self.assertRaisesRegex(TypeError, 'jvp_from_lin'):
      jax.jvp(sin, (2.0,), (1.0,))

  def test_derived_rules_with_static_params(self):
    class ApplyAndScale(HiPrim):
      def __init__(self, x_aval, *, f, scale):
        self.in_avals = (x_aval,)
        self.out_aval = x_aval
        self.params = dict(f=f, scale=scale)
        super().__init__()

      def expand(self, x):
        return self.scale * self.f(x)

      def jvp(self, primals, tangents):
        (x,), (t,) = primals, tangents
        return self(x), self.scale * jax.jvp(self.f, (x,), (t,))[1]

      lin, linearized = linearize_from_jvp
      vjp_fwd, vjp_bwd_retval = vjp_from_jvp

    def apply_and_scale(f, scale, x):
      return ApplyAndScale(jax.typeof(x), f=f, scale=scale)(x)

    f = lambda x: apply_and_scale(jnp.sin, 2.0, x)
    self.assertAllClose(f(2.0), 2 * jnp.sin(2.0))
    self.assertAllClose(jax.grad(f)(2.0), 2 * jnp.cos(2.0))
    self.assertAllClose(jax.jit(jax.grad(f))(2.0), 2 * jnp.cos(2.0))
    self.assertAllClose(jax.grad(jax.grad(f))(2.0), -2 * jnp.sin(2.0))
    self.assertAllClose(jax.linearize(f, 2.0)[1](1.0), 2 * jnp.cos(2.0))

  def test_rules_derived_from_jvp_error_messages(self):
    class Sin(HiPrim):
      def __init__(self, x_aval):
        self.in_avals = (x_aval,)
        self.out_aval = x_aval
        self.params = {}
        super().__init__()

      def expand(self, x):
        return jnp.sin(x)

      def jvp(self, primals, tangents):
        (x,), (x_dot,) = primals, tangents
        return self(x), jnp.cos(x) * x_dot

    def sin(x):
      return Sin(jax.typeof(x))(x)

    with self.assertRaisesRegex(NotImplementedError, 'vjp_from_jvp'):
      jax.grad(sin)(2.0)
    with self.assertRaisesRegex(NotImplementedError, 'linearize_from_jvp'):
      jax.linearize(sin, 2.0)

  @jtu.with_explicit_mesh((2, 2), ('i', 'j'))
  def test_grad_remat_hitype(self, mesh):
    x = jnp.ones(4)
    y = jnp.ones(2)

    @jax.remat
    def f(x, y):
      tup = make_tup(x, y)
      x_ = get_tuple_element(tup, 0)
      y_ = get_tuple_element(tup, 1)
      return jnp.sum(x_ + jnp.concatenate((y_, y_)))

    f(x, y)
    jax.jit(jax.grad(f))(x, y)

  def test_remat_hitype_in_and_out(self):
    x = jnp.array([1.0, 2.0, 3.0, 4.0])
    y = jnp.array([5.0, 6.0])
    c = make_tup(jnp.full(4, 2.0), jnp.full(2, 3.0))

    @jax.remat
    def passthrough(tup):
      return tup

    pt = jax.jit(passthrough)(make_tup(x, y))
    self.assertAllClose(get_tuple_element(pt, 0), x)
    self.assertAllClose(get_tuple_element(pt, 1), y)

    @partial(jax.remat, prevent_cse=(True, False))
    def step(tup, scale):
      x_ = get_tuple_element(tup, 0) * get_tuple_element(c, 0) * scale
      y_ = get_tuple_element(tup, 1) + get_tuple_element(c, 1)
      return make_tup(x_, y_)

    def loss(x, y, scale):
      out = step(make_tup(x, y), scale)
      x_ = get_tuple_element(out, 0)
      y_ = get_tuple_element(out, 1)
      return jnp.sum(x_ + jnp.concatenate((y_, y_)))

    out_tup = jax.jit(step)(make_tup(x, y), 2.0)
    self.assertAllClose(get_tuple_element(out_tup, 0), x * 4.0)
    self.assertAllClose(get_tuple_element(out_tup, 1), y + 3.0)

    dx, dy, dscale = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(x, y, 2.0)
    self.assertAllClose(dx, jnp.full(4, 4.0))
    self.assertAllClose(dy, jnp.full(2, 2.0))
    self.assertAllClose(dscale, jnp.sum(x * 2.0))

  def test_stop_gradient_checkpoint_name_copy_hitype(self):
    # https://github.com/jax-ml/jax/issues/43745
    q = QArray(jnp.ones((2, 3), jnp.int8), jnp.array([1.0, 2.0], jnp.float32))
    ops = (jax.lax.stop_gradient,
           lambda z: jax.ad_checkpoint.checkpoint_name(z, 'a'),
           jax.lax.copy_p.bind)
    for op in ops:
      for fn in (op, jax.jit(op)):
        out = fn(q)
        self.assertArraysEqual(out.arr, q.arr)
        self.assertArraysEqual(out.scale, q.scale)
      self.assertEqual(jax.jit(op)(HiTup(())).elts, ())

    x = jnp.array([0.5, 1.0, 1.5])
    def loss(x):
      s = jax.lax.stop_gradient(make_tup(x, 2.0 * x))
      return jnp.sum(get_tuple_element(s, 0) * x + get_tuple_element(s, 1))
    self.assertAllClose(jax.grad(jax.jit(loss))(x), x)

    policy = jax.checkpoint_policies.save_only_these_names('a')
    @partial(jax.checkpoint, policy=policy)
    def f(x):
      t = jax.ad_checkpoint.checkpoint_name(
          make_tup(jnp.sin(x), jnp.cos(x)), 'a')
      return jnp.sum(get_tuple_element(t, 0) * get_tuple_element(t, 1))
    expected = jax.grad(lambda x: jnp.sum(jnp.sin(x) * jnp.cos(x)))(x)
    self.assertAllClose(jax.jit(jax.grad(f))(x), expected)
    self.assertTrue(any("named 'a'" in d for _, d in saved_residuals(f, x)))

  @jtu.with_explicit_mesh((2,), 'x')
  def test_shmap_grad_hitype(self, mesh):
    class Mul(HiPrim):
      def __init__(self, aval):
        self.in_avals = (aval, aval)
        self.out_aval = aval
        self.params = {}
        super().__init__()

      def expand(self, x, y):
        return MulH(x.val * y.val)

      def vjp_fwd(self, nzs_in, x, y):
        return my_mul(x, y), (x, y)

      def vjp_bwd_retval(self, res, g):
        x, y = res
        return (my_mul(g, y), my_mul(g, x))

    @dataclass
    class MulH:
      val: Any

    @dataclass(frozen=True)
    class MulTy(HiType):
      ty: Ty

      def __repr__(self):
        return f"MulTy({self.ty})"

      def __hash__(self):
        return hash((self.ty,))

      def __eq__(self, other):
        if not isinstance(other, MulTy):
          return False
        return self.ty == other.ty

      def lo_ty(self):
        return [self.ty]

      def lower_val(self, hi_val: MulH):
        return [hi_val.val]

      def raise_val(self, lo_val):
        return MulH(lo_val)

      def to_tangent_aval(self) -> HiType:
        return MulTy(self.ty.to_tangent_aval())

      def vspace_zero(self):
        return MulHZero(self)()

      def to_ct_aval(self) -> HiType:
        return MulTy(self.ty.to_ct_aval())

      def shard(self, mesh, manual_axes, check_vma, spec):
        return MulTy(self.ty.shard(mesh, manual_axes, check_vma, spec.val))

      def unshard(self, mesh, check_vma, spec):
        return MulTy(self.ty.unshard(mesh, check_vma, spec.val))

    register_hitype(MulH, lambda m: MulTy(jax.typeof(m.val)))

    class MulHZero(HiPrim):
      def __init__(self, mul_ty):
        self.in_avals = ()
        self.out_aval = mul_ty
        self.params = {}
        super().__init__()

      def expand(self):
        return MulH(ad.zeros_like_aval(self.out_aval.ty))

    @dataclass(frozen=True)
    class MulSpec(HiPspec):
      val: Any

      def to_lo(self):
        return [self.val]

      def to_tangent_spec(self):
        return MulSpec(self.val)

      def to_ct_spec(self):
        return MulSpec(self.val)

      def __repr__(self):
        return f"MulSpec({self.val})"

    def my_mul(x, y):
      return Mul(jax.typeof(x))(x, y)

    arr1 = jax.device_put(jnp.arange(8, dtype=jnp.float32), jax.P('x'))
    arr2 = jax.device_put(jnp.arange(8, dtype=jnp.float32), jax.P('x'))

    @jax.jit
    @jax.shard_map(in_specs=(MulSpec(jax.P('x')), MulSpec(jax.P('x'))),
                   out_specs=MulSpec(jax.P('x')))
    def f(x, y):
      return my_mul(x, y)

    _, f_vjp = jax.vjp(f, MulH(arr1), MulH(arr2))
    x = jax.device_put(jnp.ones((8,), dtype=jnp.float32), jax.P('x'))
    f_vjp(MulH(x))  # doesn't crash

  def test_instantiate_zeros_hipspec_sharding(self):
    tup = HiTup((jnp.ones(2),))
    _, f_vjp = jax.vjp(lambda x, t: x, 1.0, tup)
    f_vjp(1.0)  # doesn't crash

  @parameterized.parameters([False, True])
  def test_ref_prim(self, jit):
    class Square(HiPrim):
      def __init__(self, ref_aval):
        self.in_avals = (ref_aval,)
        self.out_aval = None
        self.params = {}
        self.effects = {state.WriteEffect(0)}
        super().__init__()

      def expand(self, ref):
        ref[...] = ref[...] ** 2

    x_ref = jax.new_ref(2.)

    def f(_, x_ref):
      Square(typeof(x_ref))(x_ref)

    if jit:
      f = jax.jit(f)

    f(0, x_ref)
    self.assertAllClose(x_ref[...], 4., check_dtypes=False)
    traced_jaxpr = jax.jit(f).trace(0, x_ref).jaxpr
    self.assertEqual(traced_jaxpr.effects,
                     {state.WriteEffect(traced_jaxpr.invars[1])})

  def test_custom_vjp_ref_effects(self):
    @jax.custom_vjp
    def f(x_ref):
      x_ref[...] = x_ref[...] * 2.0

    def f_fwd(x_ref):
      f(x_ref)
      return (), ()

    def f_bwd(res, g):
      return (None,)

    f.defvjp(f_fwd, f_bwd)

    x_ref = jax.new_ref(3.0)
    f(x_ref)
    self.assertAllClose(x_ref[...], 6.0, check_dtypes=False)

    traced_jaxpr = jax.jit(f).trace(x_ref).jaxpr
    self.assertEqual(traced_jaxpr.effects,
                     {state.ReadEffect(traced_jaxpr.invars[0]),
                      state.WriteEffect(traced_jaxpr.invars[0])})

  def test_lower_preserves_arg_names_for_shaped_arrays(self):
    x = jnp.array(1.0)
    lowered = jax.jit(square).lower(x)
    debug_info = lowered._lowering.compile_args['all_args_info'].debug_info
    self.assertEqual(debug_info.arg_names, ('x',))

  def test_lower_replicates_arg_names_for_hitypes(self):
    def f(x):
      return from_qarray(x)

    q = to_qarray(jnp.ones((2, 2), 'float32'))
    lowered = jax.jit(f).lower(q)
    debug_info = lowered._lowering.compile_args['all_args_info'].debug_info
    # QArrayTy.lo_ty() returns [int8[m,k], f32[m]], so 'x' is replicated twice
    self.assertEqual(debug_info.arg_names, ('x', 'x'))

  def test_nondiff_linearize(self):
    def f(x):
      return NonDiffPrim(jax.typeof(x))(x)
    _, f_lin = jax.linearize(f, jnp.ones((5,)))
    out_tangent = f_lin(jnp.ones((5,)))
    self.assertArraysEqual(out_tangent, jnp.zeros((5,)))

  def test_lower_jaxpr_dce(self):
    @jax.jit
    def f(x):
      _ = square(x)
      return x + 1.0

    traced = f.trace(jnp.float32(2.0))
    self.assertLen(traced.jaxpr.eqns, 2)
    self.assertEqual([e.primitive.name for e in traced.lojax.jaxpr.eqns], ['add'])

    def g(x, y):
      _ = square(y)
      return jnp.sin(x)

    traced_grad = jax.jit(jax.grad(g)).trace(jnp.float32(2.0), jnp.float32(3.0))
    self.assertIn('Square', str(traced_grad.jaxpr))
    self.assertEqual([e.primitive.name for e in traced_grad.lojax.jaxpr.eqns],
                     ['cos', 'mul'])

    with config.remat3(True):
      @jax.remat
      def r(x, y):
        return jnp.sin(x), jnp.cos(y)

      @jax.jit
      def h(x, y):
        a, _ = r(x, y)
        return a

      traced_h = h.trace(jnp.float32(2.0), jnp.float32(3.0))
      self.assertIn('cos', str(traced_h.jaxpr))
      self.assertNotIn('cos', str(traced_h.lojax.jaxpr))

      @jax.remat
      def r_internal_dead(x):
        _ = jnp.cos(x)
        return jnp.sin(x)

      jaxpr_r = jax.make_jaxpr(r_internal_dead)(jnp.float32(2.0)).jaxpr
      dced_r, _ = pe.dce_jaxpr(jaxpr_r, True, instantiate=True)
      self.assertNotIn('cos', str(dced_r))
      dced_r2, _ = pe.dce_jaxpr(dced_r, True, instantiate=True)
      self.assertIs(dced_r2, dced_r)

    @jax.jit
    def clean_fn(x):
      return jnp.sin(x) + 1.0

    clean_jaxpr = clean_fn.trace(jnp.float32(2.0)).jaxpr
    dced_jaxpr, _ = pe.dce_jaxpr(clean_jaxpr, True, instantiate=True)
    self.assertIs(dced_jaxpr, clean_jaxpr)

  def test_lower_jaxpr_dce_keeps_effectful_remat(self):
    with config.remat3(True):
      @jax.jit
      def f():
        x_ref = jax.new_ref(jnp.zeros(3, dtype=jnp.float32))
        def body(r):
          r[...] = jnp.ones_like(r)  # no outputs, only an effect
        jax.remat(body)(x_ref)
        return x_ref[...]

      self.assertAllClose(f(), jnp.ones(3, dtype=jnp.float32))

  def test_lower_jaxpr_dce_keeps_effectful_custom_vjp_optimize_remat(self):
    with config.custom_vjp3(True):
      @jax.custom_vjp
      def f(x, x_ref):
        x_ref[...] = x
        return jnp.sin(x)
      def f_fwd(x, x_ref):
        x_ref[...] = x
        return jnp.sin(x), jnp.cos(x)
      def f_bwd(cos_x, g):
        return (cos_x * g, None)
      f.defvjp(f_fwd, f_bwd, optimize_remat=True)

      @jax.jit
      def g(x):
        x_ref = jax.new_ref(jnp.zeros((), jnp.float32))
        # outputs unused, only an effect
        jax.jvp(lambda x: f(x, x_ref), (x,), (jnp.float32(1.0),))
        return x_ref[...]

      self.assertAllClose(g(jnp.float32(2.0)), jnp.float32(2.0))

  def test_asarray_hitype_jax_array(self):
    @dataclass(frozen=True)
    class Box:
      val: jax.Array

      def __jax_array__(self):
        return self.val

    class BoxGet(HiPrim):

      def __init__(self, box_aval):
        self.in_avals = (box_aval,)
        self.out_aval = box_aval.val_aval
        self.params = {}
        super().__init__()

      def expand(self, box):
        return box.val

    @dataclass(frozen=True)
    class BoxTy(HiType):
      val_aval: core.ShapedArray

      def lo_ty(self):
        return [self.val_aval]

      def lower_val(self, hi_val: Box) -> list[jax.Array]:
        return [hi_val.val]

      def raise_val(self, val) -> Box:
        return Box(val)

      @core.aval_method
      def __jax_array__(self):
        return BoxGet(core.typeof(self))(self)

    register_hitype(Box, lambda b: BoxTy(core.typeof(b.val)))

    x = jnp.arange(4, dtype=jnp.float32)
    box = Box(x)
    for fn in [jnp.asarray, jnp.array]:
      out_eager = fn(box)
      self.assertIsInstance(out_eager, jax.Array)
      self.assertArraysEqual(out_eager, x)
      out_jit = jax.jit(fn)(box)
      self.assertIsInstance(out_jit, jax.Array)
      self.assertArraysEqual(out_jit, x)

  @parameterized.parameters([False, True])
  @jtu.thread_unsafe_test()
  def test_debug_print_and_callback(self, jit):
    q = QArray(
        arr=jnp.arange(6, dtype=jnp.int8).reshape(2, 3),
        scale=jnp.array([1.5, 2.5], dtype=jnp.float32),
    )
    cpu = jax.local_devices(backend='cpu')[0]
    q_cpu = QArray(jax.device_put(q.arr, cpu), jax.device_put(q.scale, cpu))
    seen = []

    def f(q_in):
      jax.debug.print('{}', q_in)
      jax.debug.callback(seen.append, q_in)
      return q_in

    fn = jax.jit(f) if jit else f
    with jtu.capture_stdout() as output:
      out = fn(q)
      jax.effects_barrier()
    self.assertIsInstance(out, QArray)
    self.assertEqual(output(), f'{q_cpu}\n')
    self.assertLen(seen, 1)
    self.assertIsInstance(seen[0], QArray)
    self.assertArraysEqual(seen[0].arr, q.arr)
    self.assertArraysEqual(seen[0].scale, q.scale)

  def test_custom_linear_solve_hitype(self):
    @dataclass(frozen=True)
    class Box:
      val: jax.Array

    @dataclass(frozen=True)
    class BoxTy(HiType):
      val_aval: core.ShapedArray

      def lo_ty(self):
        return [self.val_aval]

      def lower_val(self, hi_val: Box) -> list[jax.Array]:
        return [hi_val.val]

      def raise_val(self, val) -> Box:
        return Box(val)

      def to_tangent_aval(self):
        return self

      def vspace_zero(self):
        return Box(jnp.zeros(self.val_aval.shape, self.val_aval.dtype))

      def vspace_add(self, x: Box, y: Box) -> Box:
        return Box(x.val + y.val)

    register_hitype(Box, lambda b: BoxTy(core.typeof(b.val)))

    class BoxScale(HiPrim):
      def __init__(self, a_aval, b_aval):
        self.in_avals = (a_aval, b_aval)
        self.out_aval = b_aval
        self.params = {}
        super().__init__()

      def expand(self, a, b):
        return Box(a * b.val)

      def jvp(self, primals, tangents):
        (a, b), (adot, bdot) = primals, tangents
        out = box_scale(a, b)
        bdot = instantiate_zeros(bdot)
        if type(adot) is Zero:
          return out, box_scale(a, bdot)
        return out, Box(a * bdot.val + adot * b.val)

      def transpose(self, out_ct, a, b):
        b.accum(box_scale(a, out_ct))

    def box_scale(a, b):
      return BoxScale(core.typeof(a), core.typeof(b))(a, b)

    x = jnp.arange(4, dtype=jnp.float32)
    box = Box(x)

    # Eager and jit identity solve on single-array HiType (without .shape).
    out_eager = jax.lax.custom_linear_solve(lambda t: t, box, lambda mv, r: r)
    self.assertIsInstance(out_eager, Box)
    self.assertArraysEqual(out_eager.val, x)

    out_jit = jax.jit(
        lambda b: jax.lax.custom_linear_solve(lambda t: t, b, lambda mv, r: r)
    )(box)
    self.assertIsInstance(out_jit, Box)
    self.assertArraysEqual(out_jit.val, x)

    # Multi-array HiType (QArray) under jit.
    q = QArray(jnp.arange(6, dtype=jnp.int8).reshape(2, 3),
               jnp.array([1.0, 2.0], dtype=jnp.float32))
    q_jit = jax.jit(
        lambda b: jax.lax.custom_linear_solve(lambda t: t, b, lambda mv, r: r)
    )(q)
    self.assertIsInstance(q_jit, QArray)
    self.assertArraysEqual(q_jit.arr, q.arr)
    self.assertArraysEqual(q_jit.scale, q.scale)

    # has_aux=True and mixed (HiType, Array) pytree under jit.
    out_b, aux = jax.jit(
        lambda b: jax.lax.custom_linear_solve(
            lambda t: t, b, lambda mv, r: (r, jnp.array(3.0)), has_aux=True)
    )(box)
    self.assertIsInstance(out_b, Box)
    self.assertArraysEqual(out_b.val, x)
    self.assertAllClose(aux, jnp.array(3.0))

    mixed = (box, jnp.array([1.0, 2.0], dtype=jnp.float32))
    out_m = jax.jit(
        lambda b: jax.lax.custom_linear_solve(lambda t: t, b, lambda mv, r: r)
    )(mixed)
    self.assertIsInstance(out_m[0], Box)
    self.assertArraysEqual(out_m[0].val, x)
    self.assertArraysEqual(out_m[1], mixed[1])

    # JVP and VJP under jit (symmetric=True and symmetric=False).
    f_sym = lambda b: jax.lax.custom_linear_solve(
        lambda t: box_scale(jnp.array(2.0), t), b,
        lambda mv, r: box_scale(jnp.array(0.5), r),
        symmetric=True)
    primal, tangent = jax.jit(
        lambda b, db: jax.jvp(f_sym, (b,), (db,))
    )(box, Box(jnp.ones(4, dtype=jnp.float32)))
    self.assertAllClose(primal.val, 0.5 * x)
    self.assertAllClose(tangent.val, 0.5 * jnp.ones(4, dtype=jnp.float32))

    primal2, vjp_fn = jax.vjp(jax.jit(f_sym), box)
    (ct,) = vjp_fn(Box(jnp.ones(4, dtype=jnp.float32)))
    self.assertAllClose(primal2.val, 0.5 * x)
    self.assertAllClose(ct.val, 0.5 * jnp.ones(4, dtype=jnp.float32))

    f_nonsym = lambda b: jax.lax.custom_linear_solve(
        lambda t: box_scale(jnp.array(2.0), t), b,
        lambda mv, r: box_scale(jnp.array(0.5), r),
        transpose_solve=lambda vm, r: box_scale(jnp.array(0.5), r),
        symmetric=False)
    def vjp_in_jit(b, ct_in):
      y, fn = jax.vjp(f_nonsym, b)
      (ct_out,) = fn(ct_in)
      return y, ct_out
    primal3, ct3 = jax.jit(vjp_in_jit)(box, Box(jnp.ones(4, dtype=jnp.float32)))
    self.assertAllClose(primal3.val, 0.5 * x)
    self.assertAllClose(ct3.val, 0.5 * jnp.ones(4, dtype=jnp.float32))


class RefTest(jtu.JaxTestCase):

  def test_get_ref_hitype(self):

    @jax.jit
    def f(q):
      ref = jax.new_ref(q)
      return ref[:, 0:2]

    qarray = QArray(jnp.ones((2, 2), dtype='int8'), jnp.ones(2, 'float32'))
    o = f(qarray)
    self.assertArraysEqual(o.arr, qarray.arr)
    self.assertArraysEqual(o.scale, qarray.scale)

  def test_swap_ref_hitype(self):

    @jax.jit
    def f(q1, q2):
      ref = jax.new_ref(q1)
      ref[:, :] = q2
      return ref.get()

    q1 = QArray(jnp.zeros((2, 2), dtype='int8'), jnp.zeros(2, 'float32'))
    q2 = QArray(jnp.ones((2, 2), dtype='int8'), jnp.ones(2, 'float32'))
    o = f(q1, q2)
    self.assertArraysEqual(o.arr, q2.arr)
    self.assertArraysEqual(o.scale, q2.scale)

class HijaxTransformCoverageTest(jtu.JaxTestCase):
  # ------------
  # grad
  # ------------
  # with differentiable hijax arguments
  def test_hitypes_as_grad_args(self):
    box = immutbox_new((jnp.array(2.0), jnp.array(3.0)))

    def loss_fn(tup):
      x = immutbox_get(tup)[0]
      return x ** 2

    grads = jax.grad(loss_fn)(box)
    self.assertAllClose(immutbox_get(grads)[0], 4.0)

  # with non-differentiable hijax arguments
  def test_hitypes_as_nondiff_grad_args(self):
    box = immutbox_new((jnp.array(2.0), jnp.array(3.0)))
    x = jnp.array(3.0)

    def loss_fn(x, box):
      y = immutbox_get(box)[1]
      return x ** 2 + y

    grad = jax.grad(loss_fn)(x, box)
    self.assertAllClose(grad, 6.0, check_dtypes=False)

  # with hijax captured arguments
  def test_hitypes_as_captured_args(self):
    box = immutbox_new((jnp.array(2.0), jnp.array(3.0)))

    def loss_fn(x):
      y = immutbox_get(box)[1]
      return x ** 2 + y

    grad = jax.grad(loss_fn)(jnp.array(4.0))
    self.assertAllClose(grad, 8.0, check_dtypes=False)

  #------------
  # scan
  #------------
  # with hijax carry arguments
  def test_hitypes_as_scan_carry(self):
    box = immutbox_new((jnp.array(1.0), jnp.array(2.0)))

    def body(box, _):
      x, y = immutbox_get(box)
      return immutbox_new((x + 1.0, y + 2.0)), None

    box, _ = jax.lax.scan(body, box, None, length=5)
    x, y = immutbox_get(box)
    self.assertAllClose(x, 6.0, check_dtypes=False)
    self.assertAllClose(y, 12.0, check_dtypes=False)

  # with hijax captured arguments
  def test_hitypes_as_scan_captured(self):
    box = immutbox_new((jnp.array(3.0), jnp.array(4.0)))
    carry0 = jnp.array(1.0)
    xs = jnp.arange(5, dtype=jnp.float32)

    def body(carry, x):
      a, b = immutbox_get(box)
      carry = a * carry + b
      y = a * x + b
      return carry, immutbox_new(y)

    carry, ys_box = jax.lax.scan(body, carry0, xs)
    ys = immutbox_get(ys_box)
    self.assertAllClose(carry, 727.0, check_dtypes=False)
    self.assertAllClose(ys, 3.0 * xs + 4.0, check_dtypes=False)

  def test_grad_custom_vjp_optimize_remat_with_hijax(self):

    @jax.custom_vjp
    def f(x):
      return square(x)

    def f_fwd(x):
      y = square(x)
      return y, x  # (primal_out, residuals)

    def f_bwd(res, g):
      x = res
      return (g * 2.0 * x,)

    f.defvjp(f_fwd, f_bwd, optimize_remat=True)

    x = jnp.float32(3.0)
    result = jax.jit(jax.grad(f))(x)
    self.assertAllClose(result, jnp.float32(6.0))

  def test_custom_vjp_inlined_when_lower(self):

    @jax.custom_vjp
    def foo(x):
      return square(x)
    def foo_fwd(x):
      return foo(x), x
    def foo_bwd(res, g):
      return (g * 2.0 * res,)
    foo.defvjp(foo_fwd, foo_bwd)

    jaxpr = jax.jit(foo).trace(jnp.float32(0.0)).lojax.jaxpr

    has_custom_vjp = any(
        eqn.primitive is custom_vjp_call_p for eqn in jaxpr.eqns)
    self.assertFalse(has_custom_vjp,
        "custom_vjp_call_p should be inlined when lower=True")

  def test_custom_jvp_inlined_when_lower(self):

    @jax.custom_jvp
    def foo(x):
      return square(x)
    @foo.defjvp
    def foo_jvp(primals, tangents):
      x, = primals
      t, = tangents
      return square(x), t * 2.0 * x

    jaxpr = jax.jit(foo).trace(jnp.float32(0.0)).lojax.jaxpr

    has_custom_jvp = any(
        eqn.primitive is custom_jvp_call_p for eqn in jaxpr.eqns)
    self.assertFalse(has_custom_jvp,
        "custom_jvp_call_p should be inlined when lower=True")

  def test_custom_vjp_with_hiprimitive_is_high(self):
    @jax.custom_vjp
    def foo(x):
      return square(x)
    def foo_fwd(x):
      y = foo(x)
      return y, x
    def foo_bwd(res, g):
      return (g * 2.0 * res,)
    foo.defvjp(foo_fwd, foo_bwd)

    jaxpr = jax.make_jaxpr(foo)(jnp.float32(2.0))
    # The call_jaxpr should contain hi-primitives (square)
    self.assertTrue(jaxpr.is_high)

  def test_custom_vjp_with_hiprimitive_lowered(self):

    @jax.custom_vjp
    def foo(x):
      return square(x)
    def foo_fwd(x):
      y = foo(x)
      return y, x
    def foo_bwd(res, g):
      return (g * 2.0 * res,)
    foo.defvjp(foo_fwd, foo_bwd)

    jaxpr = jax.jit(foo).trace(jnp.float32(0.0)).lojax.jaxpr

    # custom_vjp_call_p should be inlined (no custom_vjp_call eqns remain)
    has_custom_vjp = any(
        eqn.primitive is custom_vjp_call_p for eqn in jaxpr.eqns)
    self.assertFalse(has_custom_vjp,
        "custom_vjp_call_p with hi-primitives should be inlined when "
        "lower=True")
    # The hi-primitive (square) should also be lowered
    self.assertFalse(jaxpr.is_high,
        "Lowered jaxpr should not contain hi-primitives")

  def test_custom_jvp_with_hiprimitive_lowered(self):

    @jax.custom_jvp
    def foo(x):
      return square(x)
    @foo.defjvp
    def foo_jvp(primals, tangents):
      x, = primals
      t, = tangents
      return square(x), t * 2.0 * x

    jaxpr = jax.jit(foo).trace(jnp.float32(0.0)).lojax.jaxpr

    has_custom_jvp = any(
        eqn.primitive is custom_jvp_call_p for eqn in jaxpr.eqns)
    self.assertFalse(has_custom_jvp,
        "custom_jvp_call_p with hi-primitives should be inlined when "
        "lower=True")
    self.assertFalse(jaxpr.is_high,
        "Lowered jaxpr should not contain hi-primitives")

  def test_dce_sink_basic(self):
    x = jnp.array(1.0)
    def f(x):
      y = x + 1.0
      jax.lax.dce_sink(y)
      return x
    self.assertEqual(f(x), 1.0)
    self.assertEqual(jax.jit(f)(x), 1.0)

  def test_dce_sink_autodiff(self):
    def f(x):
      y = x * 2.0
      jax.lax.dce_sink(y)
      return y * 3.0
    self.assertEqual(jax.jvp(f, (2.0,), (1.0,)), (12.0, 6.0))
    self.assertEqual(jax.grad(f)(2.0), 6.0)
    _, f_lin = jax.linearize(f, 2.0)
    self.assertEqual(f_lin(1.0), 6.0)

  def test_dce_sink_vmap(self):
    def f(x):
      jax.lax.dce_sink(x, prevent_mlir_dce=True)
      return x * 2.0
    out = jax.vmap(f)(jnp.arange(4.0))
    self.assertArraysAllClose(out, jnp.arange(4.0) * 2.0)

  @jtu.with_explicit_mesh((2,), ('x',))
  def test_dce_sink_under_explicit_mesh(self, mesh):
    x = jax.device_put(jnp.arange(10, dtype=jnp.float32), jax.P('x'))
    def f(x):
      y = x + 1.0
      jax.lax.dce_sink(y, prevent_mlir_dce=True)
      return x
    hlo = jax.jit(f).lower(x).compile().as_text()
    self.assertIn("dce_sink", hlo)
    self.assertIn("custom_call", hlo)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_reshard_hitype(self, mesh):
    a = jax.device_put(jnp.arange(8, dtype=jnp.float32).reshape(4, 2), jax.P('x', None))
    box = immutbox_new(a)

    # Eager reshard
    out_eager = jax.sharding.reshard(box, jax.P(None, 'y'))
    self.assertEqual(jax.typeof(out_eager).sharding.spec, jax.P(None, 'y'))
    self.assertAllClose(immutbox_get(out_eager), a)

    # Jit + AD through reshard
    @jax.jit
    def f(b):
      b2 = jax.sharding.reshard(b, jax.P(None, 'y'))
      return immutbox_new(immutbox_get(b2) * 2.0)

    lowered_text = f.lower(box).as_text()
    self.assertIn('sdy.sharding_constraint', lowered_text)

    out, f_vjp = jax.vjp(f, box)
    self.assertEqual(jax.typeof(out).sharding.spec, jax.P(None, 'y'))
    self.assertAllClose(immutbox_get(out), a * 2.0)

    ct_in, = f_vjp(out)
    self.assertEqual(jax.typeof(ct_in).sharding.spec, jax.P('x', None))
    self.assertAllClose(immutbox_get(ct_in), a * 4.0)

  def test_explicit_and_auto_axes_hitype(self):
    mesh = jtu.create_mesh((2, 2), ('x', 'y'),
                           axis_types=(jax.sharding.AxisType.Auto,
                                       jax.sharding.AxisType.Auto))
    with jax.set_mesh(mesh):
      a = jax.device_put(jnp.arange(8, dtype=jnp.float32).reshape(4, 2), jax.P('x', None))
      box = immutbox_new(a)

      @jax.sharding.explicit_axes(in_sharding=jax.P('x', None))
      def g(b):
        self.assertEqual(jax.typeof(b).sharding.spec, jax.P('x', None))
        b_out = immutbox_new(immutbox_get(b) + 1.0)
        b_resharded = jax.sharding.reshard(b_out, jax.P(None, 'y'))
        self.assertEqual(jax.typeof(b_resharded).sharding.spec, jax.P(None, 'y'))
        return b_resharded

      lowered_g = jax.jit(g).lower(box).as_text()
      self.assertIn('sdy.sharding_constraint', lowered_g)

      out = jax.jit(g)(box)
      self.assertEqual(jax.typeof(out).sharding.spec, jax.P(None, None))
      self.assertAllClose(immutbox_get(out), a + 1.0)

      _, g_vjp = jax.vjp(jax.jit(g), box)
      ct_in, = g_vjp(out)
      self.assertAllClose(immutbox_get(ct_in), a + 1.0)

    explicit_mesh = jtu.create_mesh((2, 2), ('x', 'y'),
                                    axis_types=(jax.sharding.AxisType.Explicit,
                                                jax.sharding.AxisType.Explicit))
    with jax.set_mesh(explicit_mesh):
      a = jax.device_put(jnp.arange(8, dtype=jnp.float32).reshape(4, 2), jax.P('x', None))
      box = immutbox_new(a)

      @jax.sharding.auto_axes(out_sharding=jax.P(None, 'y'))
      def h(b):
        self.assertEqual(jax.typeof(b).sharding.spec, jax.P(None, None))
        return immutbox_new(immutbox_get(b) * 2.0)

      lowered_h = jax.jit(h).lower(box).as_text()
      self.assertIn('sdy.sharding_constraint', lowered_h)

      out = jax.jit(h)(box)
      self.assertEqual(jax.typeof(out).sharding.spec, jax.P(None, 'y'))
      self.assertAllClose(immutbox_get(out), a * 2.0)

  def test_reshard_qarray_hitype(self):
    @dataclass(frozen=True)
    class ScaledArray:
      arr: jax.Array    # f32[m, k]
      scale: jax.Array  # f32[m]

    @dataclass(frozen=True)
    class ScaledArrayTy(HiType):
      arr_aval: ShapedArray
      scale_aval: ShapedArray

      @property
      def sharding(self):
        return self.arr_aval.sharding

      def lo_ty(self):
        return [self.arr_aval, self.scale_aval]

      def lower_val(self, hi_val: ScaledArray):
        return [hi_val.arr, hi_val.scale]

      def raise_val(self, arr, scale):
        return ScaledArray(arr, scale)

      def reshard(self, sharding):
        scale_sharding = sharding.update(spec=jax.P(sharding.spec[0]))
        return ScaledArrayTy(
            self.arr_aval.reshard(sharding),
            self.scale_aval.reshard(scale_sharding),
        )

    register_hitype(
        ScaledArray,
        lambda q: ScaledArrayTy(jax.typeof(q.arr), jax.typeof(q.scale)),
    )

    mesh = jtu.create_mesh(
        (2, 2),
        ('x', 'y'),
        axis_types=(jax.sharding.AxisType.Auto, jax.sharding.AxisType.Auto),
    )
    with jax.set_mesh(mesh):
      arr = jax.device_put(
          jnp.arange(8, dtype=jnp.float32).reshape(4, 2), jax.P('x', None)
      )
      scale = jax.device_put(jnp.ones((4,), dtype=jnp.float32), jax.P('x'))
      q = ScaledArray(arr, scale)

      @jax.sharding.explicit_axes(in_sharding=jax.P('x', None))
      def f(q_in):
        self.assertEqual(jax.typeof(q_in).arr_aval.sharding.spec, jax.P('x', None))
        self.assertEqual(jax.typeof(q_in).scale_aval.sharding.spec, jax.P('x'))
        q_resharded = jax.sharding.reshard(q_in, jax.P('y', 'x'))
        self.assertEqual(
            jax.typeof(q_resharded).arr_aval.sharding.spec, jax.P('y', 'x')
        )
        self.assertEqual(
            jax.typeof(q_resharded).scale_aval.sharding.spec, jax.P('y')
        )
        return q_resharded

      lowered = jax.jit(f).lower(q).as_text()
      self.assertIn('sdy.sharding_constraint', lowered)

      out = jax.jit(f)(q)
      self.assertEqual(jax.typeof(out).arr_aval.sharding.spec, jax.P(None, None))
      self.assertEqual(jax.typeof(out).scale_aval.sharding.spec, jax.P(None))
      self.assertAllClose(out.arr, arr)
      self.assertAllClose(out.scale, scale)

  @jtu.with_explicit_mesh((2, 2), ('x', 'y'))
  def test_reshard_tuple_hitype(self, mesh):
    x = jax.device_put(
        jnp.arange(8, dtype=jnp.float32).reshape(4, 2), jax.P('x', None)
    )
    y = jax.device_put(jnp.ones((4,), dtype=jnp.float32), jax.P(None))
    tup = make_tup(x, y)

    # Eager reshard
    out_eager = jax.sharding.reshard(tup, TupP((jax.P(None, 'y'), jax.P('x'))))
    self.assertEqual(jax.typeof(out_eager).sharding,
                     TupP((jax.P(None, 'y'), jax.P('x'))))
    self.assertAllClose(get_tuple_element(out_eager, 0), x)
    self.assertAllClose(get_tuple_element(out_eager, 1), y)

    # Jit + AD through reshard
    @jax.jit
    def f(t):
      t2 = jax.sharding.reshard(t, TupP((jax.P(None, 'y'), jax.P('x'))))
      a = get_tuple_element(t2, 0) * 2.0
      b = get_tuple_element(t2, 1) * 3.0
      return make_tup(a, b)

    lowered_text = f.lower(tup).as_text()
    self.assertIn('sdy.sharding_constraint', lowered_text)

    out, f_vjp = jax.vjp(f, tup)
    self.assertEqual(jax.typeof(out).sharding,
                     TupP((jax.P(None, 'y'), jax.P('x'))))
    self.assertAllClose(get_tuple_element(out, 0), x * 2.0)
    self.assertAllClose(get_tuple_element(out, 1), y * 3.0)

    ct_in, = f_vjp(out)
    self.assertEqual(jax.typeof(ct_in).sharding,
                     TupP((jax.P('x', None), jax.P(None))))
    self.assertAllClose(get_tuple_element(ct_in, 0), x * 4.0)
    self.assertAllClose(get_tuple_element(ct_in, 1), y * 9.0)

    # explicit_axes and auto_axes with TupTy
    auto_mesh = jtu.create_mesh(
        (2, 2), ('x', 'y'),
        axis_types=(jax.sharding.AxisType.Auto, jax.sharding.AxisType.Auto))
    with jax.set_mesh(auto_mesh):
      x_auto = jax.device_put(
          jnp.arange(8, dtype=jnp.float32).reshape(4, 2), jax.P('x', None))
      y_auto = jax.device_put(jnp.ones((4,), dtype=jnp.float32), jax.P('x'))
      tup_auto = make_tup(x_auto, y_auto)

      @jax.sharding.explicit_axes(in_sharding=TupP((jax.P('x', None), jax.P('x'))))
      def g(t):
        self.assertEqual(jax.typeof(t).sharding,
                         TupP((jax.P('x', None), jax.P('x'))))
        return jax.sharding.reshard(t, TupP((jax.P(None, 'y'), jax.P('y'))))

      out_g = jax.jit(g)(tup_auto)
      self.assertEqual(jax.typeof(out_g).sharding,
                       TupP((jax.P(None, None), jax.P(None))))
      self.assertAllClose(get_tuple_element(out_g, 0), x_auto)
      self.assertAllClose(get_tuple_element(out_g, 1), y_auto)

    @jax.sharding.auto_axes(out_sharding=TupP((jax.P(None, 'y'), jax.P('x'))))
    def h(t):
      self.assertEqual(jax.typeof(t).sharding,
                       TupP((jax.P(None, None), jax.P(None))))
      return t

    out_h = jax.jit(h)(tup)
    self.assertEqual(jax.typeof(out_h).sharding,
                     TupP((jax.P(None, 'y'), jax.P('x'))))
    self.assertAllClose(get_tuple_element(out_h, 0), x)
    self.assertAllClose(get_tuple_element(out_h, 1), y)


@jtu.with_config(jax_remat3=True, jax_custom_vjp3=True)
class CustomVJPRemat3Test(jtu.JaxTestCase):

  def _saved_sin(self):
    @jax.custom_vjp
    def f(y):
      return jnp.sin(y)
    def f_fwd(y):
      return checkpoint_name_fwd(jnp.sin(y), 'saved'), (jnp.cos(y),)
    def f_bwd(res, g):
      c, = res
      return (g * c,)
    f.defvjp(f_fwd, f_bwd)
    return f, jax.checkpoint_policies.save_only_these_names('saved')

  def test_remat_of_jit_of_custom_vjp(self):
    f, policy = self._saved_sin()
    loss = lambda x: jax.remat(jax.jit(f), policy=policy)(x).sum()
    x = jnp.arange(3.)
    jax.jit(jax.grad(loss)).lower(x)
    self.assertArraysAllClose(jax.grad(loss)(x), jnp.cos(x))

  def test_remat_of_shard_map_of_custom_vjp(self):
    f, policy = self._saved_sin()
    mesh = jax.make_mesh((1,), ('i',))
    P = jax.sharding.PartitionSpec
    block = jax.jit(jax.shard_map(f, mesh=mesh, in_specs=P(), out_specs=P()))
    loss = lambda x: jax.remat(block, policy=policy)(x).sum()
    x = jnp.arange(3.)
    jax.jit(jax.grad(loss)).lower(x)
    self.assertArraysAllClose(jax.grad(loss)(x), jnp.cos(x))

  def test_nested_remat_of_custom_vjp(self):
    f, policy = self._saved_sin()
    block = jax.jit(f)
    loss = lambda x: jax.remat(jax.remat(block, policy=policy),
                               policy=policy)(x).sum()
    x = jnp.arange(3.)
    self.assertArraysAllClose(jax.grad(loss)(x), jnp.cos(x))

  def test_vmap_of_grad_of_remat_of_custom_vjp(self):
    f, policy = self._saved_sin()
    block = jax.jit(f)
    loss = lambda x: jax.remat(block, policy=policy)(x[None]).sum()
    x = jnp.arange(4.)
    self.assertArraysAllClose(jax.vmap(jax.grad(loss))(x), jnp.cos(x))

  def test_saved_residuals_names_value_in_custom_vjp_fwd(self):
    @jax.custom_vjp
    def f(x):
      return jnp.sin(x) * 2.0
    def f_fwd(x):
      return checkpoint_name_fwd(jnp.sin(x) * 2.0, 'saved'), (x,)
    def f_bwd(res, g):
      x, = res
      return (g * 2.0 * jnp.cos(x),)
    f.defvjp(f_fwd, f_bwd)

    def layer(x):
      y = f(x)
      return jnp.sum(y * y)

    policy = jax.checkpoint_policies.save_only_these_names('saved')
    res = saved_residuals(jax.remat(layer, policy=policy), jnp.arange(4.))
    self.assertTrue(any("named 'saved'" in s for _, s in res),
                    msg=f'saved residuals: {[s for _, s in res]}')

  def test_defremat_and_defvjp(self):
    calls = []
    @jax.custom_vjp
    def sin(x):
      return jnp.sin(x)
    def sin_fwd(x):
      calls.append('fwd')
      return jnp.sin(x), jnp.cos(x)
    def sin_remat_fwd(x):
      calls.append('remat_fwd')
      return jnp.sin(x), jnp.cos(x)
    def sin_rem(cos_x, x):
      calls.append('rem')
      return jnp.sin(x), cos_x
    def sin_bwd(cos_x, g):
      return (cos_x * g,)
    sin.defvjp(sin_fwd, sin_bwd)
    sin.defremat(sin_remat_fwd, sin_rem, sin_bwd)
    x = jnp.arange(3.)

    # outside remat, the defvjp rules apply
    self.assertArraysAllClose(jax.grad(lambda x: sin(x).sum())(x), jnp.cos(x))
    self.assertEqual(calls, ['fwd'])

    # under remat, the defremat rules apply
    calls.clear()
    loss = lambda x: jax.remat(sin)(x).sum()
    self.assertArraysAllClose(jax.grad(loss)(x), jnp.cos(x))
    self.assertEqual(calls, ['remat_fwd', 'rem'])

    # the only residual is the one the remat fwd rule saves
    _, f_vjp = jax.vjp(jax.remat(sin), x)
    leaves = jax.tree.leaves(f_vjp)
    self.assertLen(leaves, 1)
    self.assertArraysAllClose(leaves[0], jnp.cos(x))

  def test_defremat_without_defvjp(self):
    # outside remat, rem runs right after fwd, so bwd's residuals are saved
    sin = jax.custom_vjp(jnp.sin)
    sin.defremat(lambda x: (jnp.sin(x), None),
                 lambda _, x: (jnp.sin(x), jnp.cos(x)),
                 lambda cos_x, g: (cos_x * g,))
    x = jnp.arange(3.)
    self.assertArraysAllClose(sin(x), jnp.sin(x))
    self.assertArraysAllClose(jax.jit(sin)(x), jnp.sin(x))
    for f in [sin, jax.remat(sin)]:
      self.assertArraysAllClose(jax.grad(lambda x: f(x).sum())(x), jnp.cos(x))
    _, f_vjp = jax.vjp(sin, x)
    leaves = jax.tree.leaves(f_vjp)
    self.assertLen(leaves, 1)
    self.assertArraysAllClose(leaves[0], jnp.cos(x))

  def test_defremat_nondiff_argnums_vmap(self):
    @partial(jax.custom_vjp, nondiff_argnums=(0,))
    def scale_sin(c, x):
      return c * jnp.sin(x)
    scale_sin.defremat(lambda c, x: (c * jnp.sin(x), jnp.cos(x)),
                       lambda cos_x, c, x: (c * jnp.sin(x), cos_x),
                       lambda c, cos_x, g: (c * cos_x * g,))
    f = jax.remat(lambda x: scale_sin(3., x))
    x = jnp.arange(3.)
    self.assertArraysAllClose(jax.vmap(jax.grad(f))(x), 3. * jnp.cos(x))

  def test_defremat_remat_of_vmap(self):
    @partial(jax.custom_vjp, nondiff_argnums=(0,))
    def scale_sin(c, x):
      return c * jnp.sin(x)
    scale_sin.defremat(lambda c, x: (c * jnp.sin(x), jnp.cos(x)),
                       lambda cos_x, c, x: (c * jnp.sin(x), cos_x),
                       lambda c, cos_x, g: (c * cos_x * g,))
    f = jax.remat(jax.vmap(partial(scale_sin, 3.)))
    x = jnp.arange(3.)
    self.assertArraysAllClose(jax.grad(lambda x: f(x).sum())(x), 3. * jnp.cos(x))
    leaves = jax.tree.leaves(jax.vjp(f, x)[1])
    self.assertLen(leaves, 1)
    self.assertArraysAllClose(leaves[0], jnp.cos(x))

  def test_custom_gradient_remat(self):
    @jax.custom_gradient(remat=True)
    def sin_saving_cos(x):
      cos_x = jnp.cos(x)
      def rem(x):
        return jnp.sin(x), lambda g: (g * cos_x,)
      return jnp.sin(x), rem

    @jax.custom_gradient(remat=True)
    def sin_saving_nothing(x):
      def rem(x):
        cos_x = jnp.cos(x)
        return jnp.sin(x), lambda g: (g * cos_x,)
      return jnp.sin(x), rem

    x = jnp.arange(3.)
    for sin in [sin_saving_cos, sin_saving_nothing]:
      self.assertArraysAllClose(sin(x), jnp.sin(x))
      for f in [sin, jax.remat(sin), jax.remat(lambda x: sin(sin(x)))]:
        jtu.check_grads(f, (x,), order=2, modes=['rev'])

    def saved(f):
      _, f_vjp = jax.vjp(f, x)
      leaves = jax.tree.leaves(f_vjp)
      self.assertLen(leaves, 1)
      return leaves[0]
    # outside of remat, rem runs right after the primal, so cos is saved
    self.assertArraysAllClose(saved(sin_saving_cos), jnp.cos(x))
    self.assertArraysAllClose(saved(sin_saving_nothing), jnp.cos(x))
    # under remat, what's saved is what rem closes over (or else the input)
    self.assertArraysAllClose(saved(jax.remat(sin_saving_cos)), jnp.cos(x))
    self.assertArraysAllClose(saved(jax.remat(sin_saving_nothing)), x)

  def test_custom_gradient_remat_two_args(self):
    @jax.custom_gradient(remat=True)
    def mul(x, y):
      def rem(x, y):
        return x * y, lambda g: (g * y, g * x)
      return x * y, rem
    f = lambda x, y: jnp.sin(mul(x, y))
    for f_ in [f, jax.remat(f)]:
      self.assertAllClose(jax.grad(f_, (0, 1))(2., 3.),
                          jax.grad(lambda x, y: jnp.sin(x * y), (0, 1))(2., 3.))

  def test_custom_gradient_remat_with_logs(self):
    # two args, so the (cts, logs) pair mustn't be mistaken for the cts
    @jax.custom_gradient(remat=True, with_logs=True)
    def mul(x, y):
      def rem(x, y):
        return x * y, lambda g: ((g * y, g * x), {'g': g})
      return x * y, rem
    x, y = jnp.arange(3.), jnp.ones(3)
    for f in [mul, jax.remat(mul)]:
      _, f_vjp = jax.vjp(f, x, y)
      (x_ct, y_ct), logs = f_vjp.with_logs(2 * y)
      self.assertArraysAllClose(x_ct, 2 * y)
      self.assertArraysAllClose(y_ct, 2 * x)
      self.assertArraysAllClose(logs['g'], 2 * y)

  def test_defremat_with_logs(self):
    # the plain and remat bwd rules each decide whether they log
    f = jax.custom_vjp(jnp.sin)
    f.defvjp(lambda x: (jnp.sin(x), jnp.cos(x)), lambda c, g: (c * g,))
    f.defremat_with_logs(lambda x: (jnp.sin(x), jnp.cos(x)),
                         lambda c, x: (jnp.sin(x), c),
                         lambda c, g: ((c * g,), {'g': g}))
    x = jnp.arange(3.)
    _, f_vjp = jax.vjp(f, x)
    self.assertEqual(f_vjp.with_logs(jnp.ones(3))[1], {})
    _, f_vjp = jax.vjp(jax.remat(f), x)
    self.assertEqual(list(f_vjp.with_logs(jnp.ones(3))[1]), ['g'])

  def test_defremat_requires_custom_vjp3(self):
    sin = jax.custom_vjp(jnp.sin)
    sin.defremat(lambda x: (jnp.sin(x), None),
                 lambda _, x: (jnp.sin(x), jnp.cos(x)),
                 lambda cos_x, g: (cos_x * g,))
    with config.custom_vjp3(False):
      with self.assertRaisesRegex(NotImplementedError, "jax_custom_vjp3"):
        sin(1.)
    self.assertAllClose(sin(1.), jnp.sin(1.))

  def test_eager_call_not_traced(self):
    calls = 0
    @jax.custom_vjp
    def f(x):
      nonlocal calls
      calls += 1
      if x > 0:
        return x * 2
      else:
        return -x

    def f_fwd(x):
      return f(x), ()
    def f_bwd(_, g):
      return (g,)
    f.defvjp(f_fwd, f_bwd)

    self.assertEqual(f(3), 6)
    self.assertEqual(calls, 1)
    self.assertEqual(f(-3), 3)
    self.assertEqual(calls, 2)

  def test_custom_pytree_constructor_in_custom_vjp_dce_vmap_and_grad(self):
    @jax.tree_util.register_pytree_node_class
    class CheckingNode:
      def __init__(self, x=None):
        self.x = jnp.asarray(0.01) if x is None else x
        _ = getattr(self.x, 'value', self.x).shape

      def tree_flatten(self):
        return (self.x,), None

      @classmethod
      def tree_unflatten(cls, _, children):
        return cls(*children)

    @jax.custom_vjp
    def f(node, y):
      return CheckingNode(node.x * y)

    def f_fwd(node, y):
      x = node.x.value if hasattr(node.x, 'value') else node.x
      yv = y.value if hasattr(y, 'value') else y
      return CheckingNode(x * yv), (CheckingNode(x), yv)

    def f_bwd(res, g):
      node, y = res
      gx = g.aval if isinstance(g, jax.custom_derivatives.SymbolicZero) else g.x
      return (CheckingNode(gx * y), gx * node.x)

    f.defvjp(f_fwd, f_bwd, symbolic_zeros=True)

    node = CheckingNode(jnp.ones((4,)))
    ys = jnp.arange(12.).reshape(3, 4)

    # DCE + vmap with unbatched CheckingNode (dims leaf is None) + grad + remat
    def loss(node, ys):
      out = jax.vmap(jax.remat(f), in_axes=(None, 0))(node, ys)
      return jnp.sum(out.x)

    g_node, g_ys = jax.jit(jax.grad(loss, argnums=(0, 1)))(node, ys)
    self.assertAllClose(g_node.x, jnp.sum(ys, axis=0))
    self.assertAllClose(g_ys, jnp.broadcast_to(node.x, ys.shape))

  @parameterized.named_parameters(
      ('write_only', lambda r, x: (jax.ref.set(r, ..., jnp.sin(x)), 2. * x)[1]),
      ('write_no_out', lambda r, x: jax.ref.set(r, ..., jnp.sin(x))),
      ('addupdate_no_out', lambda r, x: jax.ref.addupdate(r, ..., jnp.sin(x))),
      ('read_only', lambda r, x: jnp.sin(r[...] * x)),
      ('rmw_no_out', lambda r, x: jax.ref.set(r, ..., jnp.sin(r[...] * x))),
      ('rmw', lambda r, x: (jax.ref.set(r, ..., jnp.sin(r[...] * x)),
                            jnp.sin(r[...]))[1]),
      ('swap', lambda r, x: jnp.sin(jax.ref.swap(r, ..., jnp.float32(9.)) * x)),
      ('stash_same_ref', 'stash_same_ref'),
  )
  def test_remat_ref_matches_no_remat(self, block):
    if block == 'stash_same_ref':
      @jax.custom_vjp
      def stash(ref, x): return x
      stash.defvjp(lambda ref, x: (x, ref),
                   lambda ref, g: (jax.ref.addupdate(ref, ..., g), g))
      def block(r, x):
        r[...] = r[...] * x + 1.
        y = stash(r, jnp.sin(r[...] * x))
        r[...] += 10.
        return y * 2.

    one = jnp.float32(1.)
    def run(fn, x):
      r = jax.new_ref(jnp.float32(1.2))
      y, bwd = jax.vjp(fn, r, x)
      r_fwd = r[...]
      r[...] += 100.
      rg = jax.new_ref(jnp.float32(0.5))
      _, gx = bwd.with_refs(rg, jax.ad.GradValue())(None if y is None else one)
      return y, r_fwd, gx, r[...], rg[...]

    x0 = jnp.float32(0.7)
    want = run(block, x0)
    for fn in [jax.remat(block), jax.remat(jax.remat(block)),
               jax.remat(block, prevent_cse=(True, False))]:
      self.assertAllClose(run(fn, x0), want)
      self.assertAllClose(jax.jit(lambda x: run(fn, x))(x0), want)
    xs = jnp.array([0.3, 0.7], jnp.float32)
    self.assertAllClose(jax.vmap(lambda x: run(jax.remat(block), x))(xs),
                        jax.vmap(lambda x: run(block, x))(xs))

  def test_remat_ref_zero_outgrad_and_higher_order(self):
    # Unused primal return (zero outgrad) still propagates Ref cotangent.
    def f_aux(x):
      ref = jax.new_ref(jnp.zeros_like(x))
      z = jax.remat(lambda y: (jax.ref.set(ref, ..., jnp.sin(y)), y + 2)[1])(x)
      return jax.freeze(ref), z
    self.assertAllClose(jax.jit(jax.value_and_grad(f_aux, has_aux=True))(5.),
                        ((jnp.sin(5.), 7.), jnp.cos(5.)), check_dtypes=False)
    _, vjp_fn = jax.vjp(jax.jit(f_aux), jnp.ones(4, jnp.float32))
    (x_bar,) = jax.jit(vjp_fn)((jnp.ones(4, jnp.float32), jnp.zeros(4, jnp.float32)))
    self.assertAllClose(x_bar, jnp.cos(jnp.ones(4, jnp.float32)))

    # Higher-order AD through nested remat with post-block overwrite.
    @jax.remat
    def inner(ref, x):
      ref[...] = jnp.sin(ref[...] * x)
      return jnp.sin(ref[...])
    outer = jax.remat(lambda ref, x: jnp.sin(inner(ref, x)))
    def f(x):
      ref = jax.new_ref(x)
      y = outer(ref, x)
      ref[...] = jnp.float32(0.)
      return y
    x0, one = jnp.float32(0.7), jnp.float32(1.)
    want = jax.grad(jax.grad(lambda x: jnp.sin(jnp.sin(jnp.sin(x * x)))))(x0)
    self.assertAllClose(jax.grad(jax.grad(f))(x0), want)
    self.assertAllClose(jax.jvp(jax.grad(f), (x0,), (one,))[1], want)

  def test_remat_custom_vjp_fwd_with_ref_arg(self):
    closed_ref = jax.new_ref(jnp.float32(2.))

    @jax.custom_vjp
    def f(x, ref):
      ref[...] = jnp.sin(x)
      return jnp.cos(closed_ref[...] * x)

    def f_fwd(x, ref):
      c = closed_ref[...]
      ref[...] = jnp.sin(x)
      return jnp.cos(c * x), (c, jnp.sin(c * x))

    f.defvjp(f_fwd, lambda res, g: (-res[0] * res[1] * g, None))
    block = jax.remat(lambda x, ref: f(jnp.sin(x), ref))

    x0 = jnp.float32(0.7)
    r = jax.new_ref(jnp.float32(0.))
    _, vjp_fn = jax.vjp(block, x0, r)
    r[...] = jnp.float32(3.)
    closed_ref[...] = jnp.float32(0.)
    x_grad, _ = vjp_fn.with_refs(jax.ad.GradValue(), jax.ad.DontWant())(
        jnp.float32(1.))
    expected = jax.grad(lambda x: jnp.cos(2. * jnp.sin(x)))(x0)
    self.assertAllClose((r[...], x_grad), (jnp.float32(3.), expected))

    # fwd mutating an arg Ref that the primal leaves untouched.
    @jax.custom_vjp
    def fwd_rmw(ref, x): return jnp.sin(x)
    fwd_rmw.defvjp(
        lambda ref, x: (jnp.sin(x), (c := ref[...], jax.ref.set(ref, ..., c + 1.), x)),
        lambda res, g: (None, res[0] * jnp.cos(res[2]) * g))
    r2 = jax.new_ref(jnp.float32(2.))
    gx = jax.grad(lambda x: jax.remat(fwd_rmw)(r2, x * 1.5))(x0)
    self.assertAllClose((gx, r2[...]), (3. * jnp.cos(1.5 * x0), jnp.float32(3.)))

  def test_remat_ref_entry_snapshot_residuals(self):
    one = jnp.float32(1.)
    # Dead primal write and block-local scratch Ref save no extra residuals.
    r_dead = jax.new_ref(jnp.ones(4, jnp.float32), grad=False)
    _, bwd_dead = jax.vjp(
        jax.remat(lambda r, x: (jax.ref.set(r, ..., r[...] + jnp.sin(x[:4])),
                                2. * x)[1]),
        r_dead, jnp.ones(8, jnp.float32))
    self.assertEqual(jax.tree.leaves(bwd_dead), [])

    def local_scratch(x):
      buf = jax.new_ref(jnp.zeros_like(x))
      for _ in range(4):
        buf[...] = jnp.tanh(buf[...] + x)
      return buf[...].sum()
    _, bwd = jax.vjp(jax.remat(local_scratch), jnp.ones(8, jnp.float32))
    self.assertEqual([l.shape for l in jax.tree.leaves(bwd)], [(8,)])
    self.assertAllClose(bwd(one)[0],
                        jax.grad(local_scratch)(jnp.ones(8, jnp.float32)))

    # Multi-step in-place RMW saves a single entry snapshot, not one per step.
    def multi_rmw(ref, x):
      def step(c, _):
        ref[...] = jnp.tanh(ref[...] * c)
        return ref[...] + c, None
      return jax.lax.scan(step, x, length=5)[0].sum()
    r = jax.new_ref(jnp.full(6, 0.8, jnp.float32))
    x = jnp.full(6, 0.5, jnp.float32)
    y, bwd = jax.vjp(jax.remat(multi_rmw), r, x)
    self.assertEqual([l.shape for l in jax.tree.leaves(bwd)], [(6,), (6,)])
    r[...] = jnp.zeros_like(x)
    rg = jax.new_ref(jnp.full(6, 0.3, jnp.float32))
    _, gx = bwd.with_refs(rg, jax.ad.GradValue())(one)
    r2 = jax.new_ref(jnp.full(6, 0.8, jnp.float32))
    _, bwd2 = jax.vjp(multi_rmw, r2, x)
    rg2 = jax.new_ref(jnp.full(6, 0.3, jnp.float32))
    _, gx2 = bwd2.with_refs(rg2, jax.ad.GradValue())(one)
    self.assertAllClose((gx, rg[...]), (gx2, rg2[...]))

    # Ref inside scan(remat) stacks entry snapshots (default and legacy kind).
    for kw in ({}, dict(kind='no_grad_no_remat')):
      w = jax.new_ref(jnp.full(6, 1.2, jnp.float32), **kw)
      _, bwd = jax.vjp(lambda x: jax.lax.scan(
          jax.remat(lambda c, _: (jnp.tanh(w[...] * c), None)),
          x, length=4)[0].sum(), x)
      self.assertEqual([l.shape for l in jax.tree.leaves(bwd)], [(4, 6), (4, 6)])
      w[...] = jnp.zeros_like(x)
      self.assertAllClose(bwd(one)[0], jax.grad(lambda x: jax.lax.scan(
          lambda c, _: (jnp.tanh(jnp.full(6, 1.2, jnp.float32) * c), None),
          x, length=4)[0].sum())(x))

    # Policy saving a slice drops the full-Ref snapshot.
    policy = jax.checkpoint_policies.save_only_these_names('row')
    table = jax.new_ref(jnp.full((10, 2), 0.5, jnp.float32))
    def sparse(r, x):
      def step(c, i):
        row = jax.ad_checkpoint.checkpoint_name(r[i], 'row')
        r[i] = row * c + 1.
        return jnp.tanh(row * c), None
      return jax.lax.scan(jax.remat(step, policy=policy), x, jnp.arange(3))[0].sum()
    _, bwd = jax.jit(lambda r, x: jax.vjp(sparse, r, x))(
        table, jnp.array([0.7, -0.4], jnp.float32))
    self.assertEqual(sorted(l.shape for l in jax.tree.leaves(bwd)),
                     [(3,), (3, 2), (3, 2)])

    # Host-memory Ref keeps its saved snapshot in Host memory.
    host = core.MemorySpace.Host
    def host_loss(x):
      r = jax.new_ref(x * 2., memory_space=host)
      return jax.remat(lambda r, y: jnp.sin(r[...] * y).sum())(r, x)
    xh = jnp.array([0.4, 0.9], jnp.float32)
    jp = jax.make_jaxpr(jax.grad(host_loss))(xh)
    bar_ms = [v.aval.memory_space for e in jp.jaxpr.eqns
              if e.primitive.name == 'optimization_barrier' for v in e.invars]
    self.assertIn(host, bar_ms)
    want_h = jax.grad(lambda y: jnp.sin(2. * y * y).sum())(xh)
    self.assertAllClose(jax.jit(jax.grad(host_loss))(xh), want_h)
    self.assertAllClose(
        jax.jit(jax.grad(lambda y: jax.grad(host_loss)(y).sum()))(xh),
        jax.grad(lambda y: jax.grad(lambda z: jnp.sin(2. * z * z).sum())(y).sum())(xh))

  def test_remat_ref_subcalls_linearize_and_custom_rules(self):
    one, three = jnp.float32(1.), jnp.float32(3.)

    # while_loop, custom_jvp, and linearize isolate replay from later mutations.
    def with_while(use_remat):
      r = jax.new_ref(jnp.float32(1.5))
      def f(x):
        _, s = jax.lax.while_loop(
            lambda s: s[0] < 3, lambda s: (s[0] + 1, s[1] + r[...]), (0, 0.))
        r[...] = 99.
        return jnp.sin(s * x)
      return jax.grad(jax.remat(f) if use_remat else f)(0.4), r[...]
    self.assertAllClose(with_while(True), with_while(False))

    # mutable_array_checks stay active when tracing deferred custom rules.
    alias_jit = jax.jit(lambda a, b: (jax.ref.set(a, ..., 10.), b[...])[1])
    for call_alias in (
        lambda r: alias_jit(r, r),
        lambda r: jax.lax.cond(True, lambda: alias_jit(r, r), lambda: r[...]),
    ):
      bad_jvp = jax.custom_jvp(lambda r, x: x * 3.)
      bad_jvp.defjvp(lambda p, t, ca=call_alias: (p[1] * 3., t[1] * ca(p[0])))
      with self.assertRaisesRegex(ValueError, "only one reference to a mutable array"):
        jax.grad(jax.remat(bad_jvp), argnums=1)(
            jax.new_ref(jnp.float32(2.), grad=False), three)

    closed_ret = jax.new_ref(jnp.float32(2.), grad=False)
    bad_ret = jax.custom_vjp(lambda x: x * 3.)
    bad_ret.defvjp(lambda x: (x * 3., closed_ret), lambda _, g: (g * 3.,),
                   optimize_remat=True)
    with self.assertRaisesRegex(ValueError, "not an argument"):
      jax.grad(jax.remat(bad_ret))(three)

    ok_opt = jax.custom_vjp(lambda r, x: x)
    ok_opt.defvjp(lambda r, x: (x, r), lambda r, g: (None, g * r[...]),
                  optimize_remat=True)
    r_opt = jax.new_ref(jnp.float32(5.))
    self.assertAllClose(
        jax.grad(jax.remat(lambda y: ok_opt(r_opt, y)))(one), jnp.float32(5.))
    with self.assertRaisesRegex(ValueError, "cannot be saved"):
      jax.grad(jax.remat(lambda y: ok_opt(jax.new_ref(jnp.float32(1.)), y)))(one)

    @jax.custom_jvp
    def cjvp(r, x):
      return jnp.sin(r[...] * x)
    @cjvp.defjvp
    def _(primals, tangents):
      (r, x), (dr, dx) = primals, tangents
      return jnp.sin(r[...] * x), jnp.cos(r[...] * x) * (dr[...] * x + r[...] * dx)
    def with_cjvp(use_remat):
      r = jax.new_ref(jnp.float32(2.))
      f = lambda r, x: (cjvp(r, x), jax.ref.set(r, ..., 99.))[0]
      y, bwd = jax.vjp(jax.remat(f) if use_remat else f, r, jnp.float32(0.7))
      rg = jax.new_ref(jnp.float32(0.))
      _, gx = bwd.with_refs(rg, jax.ad.GradValue())(one)
      return y, gx, r[...], rg[...]
    self.assertAllClose(with_cjvp(True), with_cjvp(False))

    def with_lin(use_remat):
      r = jax.new_ref(jnp.float32(2.))
      def f(r, x):
        v = r[...]
        r[...] = v * x + x ** 2
        return jnp.sin(v * x)
      y, f_lin = jax.linearize(
          jax.remat(f) if use_remat else f, r, jnp.float32(0.8))
      r[...] = 99.
      r_dot = jax.new_ref(jnp.float32(0.3))
      y_dot = f_lin(r_dot, jnp.float32(0.5))
      return y, y_dot, r[...], r_dot[...]
    self.assertAllClose(with_lin(True), with_lin(False))

    # Ref-only linearize barriers replay residuals unless policy saves everything.
    for reread in (False, True):
      def ref_only_lin(x, dx, policy=None, rr=reread):
        r = jax.new_ref(x, reread=rr)
        r_dot = jax.new_ref(dx)
        _, f_lin = jax.linearize(
            jax.remat(lambda r: jnp.sin(r[...]).sum(), policy=policy), r)
        return f_lin(r_dot)
      jp_lin = jax.make_jaxpr(ref_only_lin)(jnp.float32(0.8), jnp.float32(0.5))
      self.assertTrue(any(e.primitive.name == 'optimization_barrier'
                          for e in jp_lin.jaxpr.eqns))
      self.assertAllClose(jax.jit(ref_only_lin)(jnp.float32(0.8), jnp.float32(0.5)),
                          jnp.cos(jnp.float32(0.8)) * jnp.float32(0.5))
    jp_save_all = jax.make_jaxpr(
        lambda x, dx: ref_only_lin(
            x, dx, policy=jax.checkpoint_policies.everything_saveable))(
                jnp.float32(0.8), jnp.float32(0.5))
    self.assertFalse(any(e.primitive.name == 'optimization_barrier'
                         for e in jp_save_all.jaxpr.eqns))

    # RematTrace forwards Ref residuals (input and local) without leaking grads
    # through non-Ref input residuals.
    @jax.custom_vjp
    def op(ref, x): return ref[...] * x
    op.defremat(
        lambda ref, x: (ref[...] * x, ref),
        lambda r_res, ref, x: (r_res[...] * x, (r_res, r_res[...])),
        lambda res, g: (jax.ref.addupdate(res[0], ..., 100. * g), res[1] * g))
    def run_dr(use_remat):
      r = jax.new_ref(jnp.float32(2.))
      blk = lambda ref, x: (jax.ref.addupdate(ref, ..., jnp.float32(10.)),
                            op(ref, x),
                            jax.ref.addupdate(ref, ..., jnp.float32(50.)))[1]
      y, bwd = jax.vjp(jax.remat(blk) if use_remat else blk, r, three)
      r[...] += 100.
      rg = jax.new_ref(jnp.float32(0.5))
      _, gx = bwd.with_refs(rg, jax.ad.GradValue())(one)
      return y, gx, r[...], rg[...]
    self.assertAllClose(run_dr(True), run_dr(False))

    @jax.custom_vjp
    def op_local(r, x): return r[...] * x
    op_local.defremat(lambda r, x: (r[...] * x, r),
                      lambda r_res, r2, x2: (r2[...] * x2, r_res[...]),
                      lambda s, g: (None, g * s))
    f_local = jax.remat(lambda x: (
        r := jax.new_ref(x * 5.), op_local(r, x), jax.ref.set(r, ..., 999.))[1])
    self.assertAllClose(jax.jit(jax.grad(f_local))(three), jnp.float32(15.))

    class StopSave(HiPrim):
      def __init__(self, aval):
        self.in_avals, self.out_aval, self.params = (aval,), aval, {}
        super().__init__()
      def expand(self, x): return x
      def remat(self, trace, x): return x, x, lambda x_res, _: x_res
      def jvp(self, primals, tangents): return primals[0], tangents[0]
      def transpose(self, out_ct, _): return (out_ct,)
    self.assertAllClose(jax.jit(jax.grad(
        jax.remat(lambda y: StopSave(jax.typeof(y))(y) * y)))(three), three)

    # Closed-over Ref read in a custom rule sees prior in-block writes (and
    # errors on writes to non-input Refs).
    def check_closed_read(make_g):
      def fn(x):
        r = jax.new_ref(jnp.float32(2.), grad=False)
        g = make_g(r)
        y = jax.remat(lambda y: (jax.ref.addupdate(r, ..., jnp.float32(10.)),
                                 g(y))[1])(x)
        r[...] = jnp.float32(999.)
        return y
      self.assertAllClose(jax.grad(fn)(three), jnp.float32(12.))
      self.assertAllClose(jax.jit(jax.grad(fn))(three), jnp.float32(12.))

    def make_cjvp(r):
      g = jax.custom_jvp(lambda y: y * 3.)
      g.defjvp(lambda p, t: (p[0] * 3., t[0] * r[...]))
      return g
    check_closed_read(make_cjvp)
    for vjp3 in (False, True):
      with config.custom_vjp3(vjp3):
        def make_cvjp(r, opt=vjp3):
          g = jax.custom_vjp(lambda y: y * 3.)
          g.defvjp(lambda y: (y * 3., r[...]), lambda s, ct: (ct * s,),
                   optimize_remat=opt)
          return g
        check_closed_read(make_cvjp)

        r_stash = jax.new_ref(jnp.float32(0.))
        bad = jax.custom_vjp(jnp.sin)
        bad.defvjp(lambda x: (jax.ref.set(r_stash, ..., jnp.cos(x)),
                              (jnp.sin(x), None))[1],
                   lambda _, g: (r_stash[...] * g,))
        with self.assertRaisesRegex(NotImplementedError, "closed-over Ref"):
          jax.grad(jax.remat(lambda x: bad(x * 1.5)))(one)

    # Non-input closed-over Refs read in replay (defremat rem, custom_jvp, or
    # raw outer-jit closure) also raise unless reread=True and unmutated.
    r_hid = jax.new_ref(jnp.float32(0.), grad=False)
    bad_dr = jax.custom_vjp(jnp.sin)
    bad_dr.defremat(
        lambda x: (jax.ref.set(r_hid, ..., jnp.cos(x)), (jnp.sin(x), ()))[1],
        lambda _, x: (jnp.sin(x), r_hid[...]),
        lambda c, g: (c * g,))
    with self.assertRaisesRegex(NotImplementedError, "closed-over Ref"):
      jax.grad(jax.remat(lambda x: bad_dr(x) + bad_dr(2. * x)))(one)

    r_scale = jax.new_ref(jnp.float32(5.), grad=False)
    hid_jvp = make_cjvp(r_scale)
    with self.assertRaisesRegex(NotImplementedError, "closed-over Ref"):
      jax.grad(jax.remat(hid_jvp))(one)
    blk_post = lambda y: (z := hid_jvp(y), jax.ref.set(r_scale, ..., 99.), z)[2]
    self.assertAllClose(
        jax.jit(lambda x: jax.grad(jax.remat(blk_post))(x))(one),
        jnp.float32(5.))
    def nested_jit_raw_closure(x):
      r = jax.new_ref(jnp.float32(5.), grad=False)
      g = make_cjvp(r)
      return jax.grad(jax.jit(jax.remat(
          lambda y: (z := g(y), jax.ref.set(r, ..., 99.), z)[2])))(x)
    with self.assertRaisesRegex(NotImplementedError, "closed-over Ref"):
      jax.jit(nested_jit_raw_closure)(one)
    r_scale_rr = jax.new_ref(jnp.float32(5.), grad=False, reread=True)
    self.assertAllClose(jax.grad(jax.remat(make_cjvp(r_scale_rr)))(one),
                        jnp.float32(5.))
    self.assertAllClose(
        jax.jit(jax.grad(jax.remat(make_cjvp(r_scale_rr))))(one),
        jnp.float32(5.))
    bad_rr = jax.custom_jvp(jnp.sin)
    bad_rr.defjvp(lambda p, t: (jax.ref.set(r_scale_rr, ..., p[0]), (p[0], t[0]))[1])
    with self.assertRaisesRegex(NotImplementedError, "closed-over Ref"):
      jax.grad(jax.remat(bad_rr))(one)

    # Zero-output custom_vjp writing a grad=True Ref raises on forward-mode AD.
    no_out = jax.custom_vjp(lambda ref, x: jax.ref.set(ref, ..., jnp.sin(x)))
    no_out.defvjp(lambda ref, x: (jax.ref.set(ref, ..., jnp.sin(x)), None),
                  lambda _, g: (None, None))
    with self.assertRaisesRegex(TypeError, "forward-mode autodiff"):
      jax.jvp(lambda x: (no_out(r := jax.new_ref(jnp.float32(0.)), x),
                         jax.freeze(r))[1],
              (one,), (one,))

    # custom_vjp3=False still supports snapshot + live forwarding on same Ref.
    with config.custom_vjp3(False):
      stash2 = jax.custom_vjp(lambda r, x: x * 2.)
      stash2.defvjp(lambda r, x: (x * 2., r),
                    lambda r, g: (jax.ref.addupdate(r, ..., g), g * 2.))
      r_v2 = jax.new_ref(jnp.float32(2.), grad=False)
      g_v2 = jax.grad(jax.remat(
          lambda y: jnp.sin(r_v2[...] * y) +
          (jax.ref.set(r_v2, ..., 10.), stash2(r_v2, y))[1]))(jnp.float32(0.5))
      self.assertAllClose((g_v2, r_v2[...]),
                          (2. * jnp.cos(one) + 2., jnp.float32(11.)))

  def test_remat_jaxpr_non_residual_consts(self):
    from jax._src.program_order import program_order

    three = jnp.float32(3.)
    xs = jnp.array([1., 2., 3.], jnp.float32)
    policy = jax.checkpoint_policies.save_only_these_names('s')

    # Concrete array closed over by fwd stays on rem_jaxpr.consts rather than
    # returning from fwd_jaxpr (not stacked as (3, 4) across scan steps).
    c = jnp.arange(1, 5, dtype=jnp.float32)
    fc = jax.custom_vjp(lambda x: x * x)
    fc.defvjp(lambda x: (x * x, jnp.sum(c) * x), lambda s, g: (2. * s * g,))
    scan_c = jax.remat(lambda ys: jax.lax.scan(
        lambda carry, y: (carry, fc(y)), jnp.float32(0.), ys)[1].sum())
    self.assertEqual([a.shape for a, _ in saved_residuals(scan_c, xs)], [(3,)])
    _, bwd_c = jax.vjp(scan_c, xs)
    self.assertEqual([l.shape for l in jax.tree.leaves(bwd_c)], [(3,)])
    self.assertAllClose(jax.jit(jax.grad(scan_c))(xs), 20. * xs)
    self.assertAllClose(
        jax.jit(jax.grad(jax.remat(jax.jit(fc))))(three), jnp.float32(60.))
    self.assertAllClose(jax.jit(jax.grad(jax.remat(
        lambda x: jax.lax.cond(x > 0, fc, lambda y: y, x))))(three),
        jnp.float32(60.))

    # Closed-over Ref or outer Tracer in fwd/defremat raises NotImplementedError
    # across higher-order primitives; passing the Ref as an explicit arg works.
    def make_vjp(r, save=False):
      f = jax.custom_vjp(lambda x: x * x)
      def fwd(x):
        s = r[...] * x
        if save:
          s = jax.ad_checkpoint.checkpoint_name(s, 's')
        return x * x, s
      f.defvjp(fwd, lambda s, g: (2. * s * g,))
      return f

    r = jax.new_ref(jnp.float32(5.), grad=False, reread=True)
    f = make_vjp(r)
    fd = jax.custom_vjp(lambda x: x * x)
    fd.defremat(lambda x: (x * x, r[...] * x), lambda s, x: (x * x, s),
                lambda s, g: (2. * s * g,))
    traced_f = jax.jit(f).trace(three)
    for fn, arg in (
        (jax.remat(jax.jit(f)), three),
        (jax.remat(jax.jit(make_vjp(r, save=True)), policy=policy), three),
        (jax.remat(jax.jit(fd)), three),
        (jax.remat(jax.jit(lambda y: f(y) + r[...])), three),
        (jax.remat(lambda y: jax.lax.cond(y > 0, f, lambda z: z, y)), three),
        (jax.remat(program_order(enforce=True)(f)), three),
        (jax.remat(lambda y: core.eval_jaxpr_p.bind(
            *traced_f._consts, y, call_jaxpr=traced_f.jaxpr)[0]), three),
        (jax.remat(lambda ys: jax.lax.scan(
            lambda carry, y: (carry, f(y)), jnp.float32(0.), ys)[1].sum()), xs),
    ):
      with self.assertRaisesRegex(NotImplementedError, "closed over a Ref"):
        jax.grad(fn)(arg)

    @jax.jit
    def outer_ref(x):
      r_in = jax.new_ref(jnp.float32(5.), grad=False, reread=True)
      return jax.grad(jax.remat(jax.jit(make_vjp(r_in))))(x)
    with self.assertRaisesRegex(NotImplementedError, "closed over a Ref"):
      outer_ref(three)

    def outer_tracer(x, scale):
      ft = jax.custom_vjp(lambda z: z * z)
      ft.defvjp(lambda z: (z * z, scale * z), lambda s, g: (2. * s * g,))
      return jax.grad(jax.remat(jax.jit(ft)))(x)
    with self.assertRaisesRegex(
        NotImplementedError, "closed over a traced value"):
      jax.jit(outer_tracer)(three, jnp.float32(2.))
    with self.assertRaisesRegex(
        NotImplementedError, "closed over a traced value"):
      jax.vmap(outer_tracer)(xs, xs)

    f_arg = jax.custom_vjp(lambda r, x: x * x)
    f_arg.defvjp(lambda r, x: (x * x, r[...] * x),
                 lambda s, g: (None, 2. * s * g))
    @jax.jit
    def explicit_ok(x):
      r_in = jax.new_ref(jnp.float32(5.), grad=False, reread=True)
      g1 = jax.grad(jax.remat(lambda y: jax.jit(f_arg)(r_in, y)))(x)
      g2 = jax.grad(jax.remat(lambda y: jax.lax.cond(
          y > 0, lambda z: f_arg(r_in, z), lambda z: z, y)))(x)
      g3 = jax.grad(jax.remat(lambda ys: jax.lax.scan(
          lambda carry, y: (carry, f_arg(r_in, y)),
          jnp.float32(0.), ys)[1].sum()))(xs)
      return g1, g2, g3
    self.assertAllClose(
        explicit_ok(three), (jnp.float32(30.), jnp.float32(30.), 10. * xs))

  def test_remat_ref_reread_and_grad_false(self):
    w0 = jnp.array([1.5, -0.7], jnp.float32)
    x0 = jnp.array([0.4, 0.9], jnp.float32)
    one = jnp.float32(1.)
    w = jax.new_ref(w0, reread=True)
    self.assertEqual(jax.typeof(w).kind, core.RefKind(reread=True))
    f = lambda w, x: jnp.sin(w[...] * x).sum()

    # Live Ref retained without snapshot copy in eager and split vjp(jit(remat)).
    for g in [jax.remat(f), jax.jit(jax.remat(f))]:
      _, bwd = jax.vjp(g, w, x0)
      leaves = jax.tree.leaves(bwd)
      self.assertTrue(any(l is w for l in leaves))
      self.assertEqual([l.shape for l in leaves if isinstance(l, jax.Array)],
                       [(2,)])
      wg = jax.new_ref(jnp.zeros_like(w0))
      _, gx = jax.jit(bwd.with_refs(wg, jax.ad.GradValue()))(one)
      self.assertAllClose((gx, wg[...]),
                          (w0 * jnp.cos(w0 * x0), x0 * jnp.cos(w0 * x0)))
      _, gx_dw = jax.jit(bwd.with_refs(jax.ad.DontWant(), jax.ad.GradValue()))(one)
      self.assertAllClose(gx_dw, w0 * jnp.cos(w0 * x0))

    # Orthogonal to AD (jvp, linearize, vmap, scan, higher-order remat) and
    # mutable outside remat (e.g. optimizer update after bwd).
    w_dot = jax.new_ref(jnp.array([0.2, 0.3], jnp.float32))
    x_dot = jnp.array([0.1, -0.2], jnp.float32)
    self.assertAllClose(jax.jvp(jax.remat(f), (w, x0), (w_dot, x_dot)),
                        jax.jvp(f, (w, x0), (w_dot, x_dot)))
    self.assertAllClose(jax.linearize(jax.remat(f), w, x0)[1](w_dot, x_dot),
                        jax.linearize(f, w, x0)[1](w_dot, x_dot))
    f1 = lambda x: jnp.sin(w[0] * x)
    self.assertAllClose(jax.grad(jax.remat(jax.grad(jax.remat(f1))))(0.8),
                        jax.grad(jax.grad(f1))(0.8))
    self.assertAllClose(jax.vmap(jax.grad(jax.remat(f1)))(x0),
                        jax.vmap(jax.grad(f1))(x0))
    _, scan_bwd = jax.vjp(lambda x: jax.lax.scan(
        jax.remat(lambda c, _: (jnp.tanh(w[...] * c), None)),
        x, length=3)[0].sum(), x0)
    self.assertTrue(any(l is w for l in jax.tree.leaves(scan_bwd)))
    self.assertEqual([l.shape for l in jax.tree.leaves(scan_bwd)
                      if isinstance(l, jax.Array)], [(3, 2)])
    self.assertAllClose(
        scan_bwd(one)[0],
        jax.grad(lambda x: jax.lax.scan(
            lambda c, _: (jnp.tanh(w0 * c), None), x, length=3)[0].sum())(x0))
    w[...] -= 0.1 * w0
    self.assertAllClose(w[...], 0.9 * w0)

    # jit trace cache distinguishes RefKind values (reread and grad).
    @jax.jit
    def read_then_zero(ref, x):
      def body(x):
        y = jax.remat(lambda x: jnp.sin(ref[...] * x).sum())(x)
        ref[...] = jnp.zeros_like(w0)
        return y
      return jax.grad(body)(x)
    self.assertAllClose(read_then_zero(jax.new_ref(w0), x0),
                        w0 * jnp.cos(w0 * x0))
    self.assertAllClose(read_then_zero(jax.new_ref(w0, reread=True), x0),
                        jnp.zeros_like(x0))
    for mut in (lambda r, x: jax.ref.set(r, ..., x),
                lambda r, x: jax.ref.addupdate(r, ..., x)):
      fn = jax.jit(lambda r, x, mut=mut: jax.grad(lambda x: (mut(r, x), x.sum())[1])(x))
      self.assertAllClose(fn(jax.new_ref(w0, grad=False), x0), jnp.ones_like(x0))
      with self.assertRaisesRegex(Exception, "non-differentiated"):
        fn(jax.new_ref(w0), x0)

    # Orthogonal grad and reread bits, plus legacy kind='no_grad_no_remat'.
    self.assertEqual(jax.typeof(jax.new_ref(1., kind='no_grad_no_remat')).kind,
                     core.RefKind(grad=False))
    self.assertEqual(
        jax.typeof(jax.new_ref(1., grad=np.False_, reread=np.True_)).kind,
        core.RefKind(grad=False, reread=True))
    self.assertEqual(
        jax.typeof(r_q := jax.new_ref(ToQ(jax.typeof(w0[None]))(w0[None]),
                                      grad=False)).kind, core.RefKind(grad=False))
    self.assertTrue(all(jax.typeof(lo).kind == core.RefKind(grad=False)
                        for lo in jax.typeof(r_q).inner_aval.lower_val(r_q._refs)))
    with self.assertRaisesRegex(ValueError, "Cannot pass `kind`"):
      jax.new_ref(1., grad=False, kind='no_grad_no_remat')
    with self.assertRaisesRegex(ValueError, "Unsupported Ref kind"):
      jax.new_ref(1., kind='bogus')

    # grad=False (without reread): snapshots under remat, stops grad on
    # get/swap/addupdate, skips tangent Ref allocation (including int Refs).
    r_ng = jax.new_ref(jnp.float32(2.), grad=False)
    def step_ng(x):
      y = jnp.sin(r_ng[...] * x)
      jax.ref.addupdate(r_ng, ..., x)
      return y
    self.assertAllClose((jax.grad(jax.remat(step_ng))(jnp.float32(0.5)), r_ng[...]),
                        (2. * jnp.cos(1.), 2.5), check_dtypes=False)
    def local_ng(x):
      cnt = jax.new_ref(jnp.int32(0), grad=False)
      acc = jax.new_ref(x, grad=False)
      jax.ref.addupdate(cnt, ..., jnp.int32(1))
      jax.ref.addupdate(acc, ..., x)
      return x * cnt[...].astype(jnp.dtype(x)) + acc[...]
    self.assertAllClose(jax.jvp(local_ng, (3.,), (1.,)), (9., 1.))
    self.assertAllClose(jax.grad(jax.remat(local_ng))(jnp.float32(3.)), one)

    # grad=False, reread=True: neither tangent Ref nor snapshot copy.
    w_frozen = jax.new_ref(w0, grad=False, reread=True)
    _, bwd = jax.vjp(jax.remat(f), w_frozen, x0)
    self.assertTrue(any(l is w_frozen for l in jax.tree.leaves(bwd)))
    wg = jax.new_ref(jnp.zeros_like(w0))
    _, gx = bwd.with_refs(wg, jax.ad.GradValue())(one)
    self.assertAllClose((gx, wg[...]),
                        (w0 * jnp.cos(w0 * x0), jnp.zeros_like(w0)))
    self.assertAllClose(jax.jvp(jax.remat(f), (w_frozen, x0), (w_dot, x_dot)),
                        (f(w_frozen, x0), (w0 * jnp.cos(w0 * x0) * x_dot).sum()))
    self.assertAllClose(jax.grad(jax.grad(jax.remat(
        lambda x: jnp.sin(w_frozen[0] * x))))(jnp.float32(0.8)),
        -w0[0] ** 2 * jnp.sin(w0[0] * 0.8))
    self.assertAllClose(
        read_then_zero(jax.new_ref(w0, grad=False, reread=True), x0),
        jnp.zeros_like(x0))

    # freeze and free_ref on grad=False Refs.
    _, fz_dot = jax.jvp(jax.freeze, (jax.new_ref(w0, grad=False),), (w_dot,))
    self.assertAllClose(fz_dot, jnp.zeros_like(w0))
    self.assertAllClose(jax.grad(lambda x: jax.freeze(
        jax.new_ref(x, grad=False)).sum())(x0), jnp.zeros_like(x0))
    _, fz_bwd = jax.vjp(jax.freeze, jax.new_ref(w0, grad=False))
    wg_fz = jax.new_ref(jnp.zeros_like(w0))
    fz_bwd.with_refs(wg_fz)(jnp.ones_like(w0))
    self.assertAllClose(wg_fz[...], jnp.zeros_like(w0))
    def with_free(x):
      tmp = jax.new_ref(x, grad=False)
      jax.lax.optimization_barrier((x, tmp))
      core.free_ref(tmp)
      return jnp.sin(x)
    self.assertAllClose(jax.jvp(with_free, (one,), (one,)),
                        (jnp.sin(one), jnp.cos(one)))
    self.assertAllClose(jax.grad(with_free)(one), jnp.cos(one))

    # Under jax_remat3=False, external grad=True Refs error (for both reads and
    # writes, including reread=True), while block-local Refs and external
    # grad=False Refs (save-reads, or live with reread=True) work.
    with config.remat3(False):
      three = jnp.float32(3.)
      for rr in (False, True):
        r_gt = jax.new_ref(jnp.float32(2.), reread=rr)
        for blk in (lambda r, y: r[...] * y,
                    lambda r, y: (jax.ref.set(r, ..., jnp.sin(y)), 2. * y)[1],
                    lambda r, y: jax.ref.set(r, ..., jnp.sin(y))):
          with self.assertRaisesRegex(NotImplementedError, "jax_remat3=True"):
            jax.vjp(jax.remat(blk), r_gt, three)
        with self.assertRaisesRegex(NotImplementedError, "jax_remat3=True"):
          jax.grad(jax.remat(lambda y: r_gt[...] * y))(three)
        with self.assertRaisesRegex(NotImplementedError, "jax_remat3=True"):
          jax.linearize(jax.remat(lambda r, y: r[...] * y), r_gt, three)
        self.assertAllClose(
            jax.jvp(jax.remat(lambda r, y: r[...] * y), (r_gt, three),
                    (jax.new_ref(one), one)), (jnp.float32(6.), jnp.float32(5.)))
      self.assertAllClose(
          jax.jit(jax.grad(jax.remat(lambda y: jax.new_ref(y)[...] * y)))(three),
          jnp.float32(6.))
      r_leg = jax.new_ref(jnp.float32(2.), grad=False)
      _, bwd_leg = jax.vjp(jax.remat(
          lambda y: (r_leg[...] * y, jax.ref.addupdate(r_leg, ..., one))[0]),
          three)
      self.assertAllClose(r_leg[...], three)
      r_leg[...] = jnp.float32(9.)
      self.assertAllClose((bwd_leg(one)[0], r_leg[...]),
                          (jnp.float32(2.), jnp.float32(9.)))
      r_rr = jax.new_ref(jnp.float32(2.), grad=False, reread=True)
      _, bwd_rr = jax.vjp(jax.remat(lambda y: r_rr[...] * y), three)
      self.assertTrue(any(l is r_rr for l in jax.tree.leaves(bwd_rr)))
      self.assertAllClose(bwd_rr(one)[0], jnp.float32(2.))

  def test_remat_ref_tuple_prevent_cse(self):
    w0 = jnp.ones((2, 3), jnp.float32)
    x0 = jnp.ones((2,), jnp.float32)
    one = jnp.float32(1.)

    def barrier_shapes(fn, *args):
      jp = jax.make_jaxpr(fn)(*args)
      return [tuple((isinstance(v.aval, jax.ref.AbstractRef), v.aval.shape)
                    for v in e.invars)
              for e in jp.jaxpr.eqns
              if e.primitive.name == 'optimization_barrier']

    # Explicit Ref args (snapshot and reread), closed-over Refs, policy-saved
    # residuals, and linearize.
    for rr in (False, True):
      def make_vjp_fn(cse, policy=None, rr=rr):
        def fn(w, x):
          w_ref = jax.new_ref(w, reread=rr)
          f = jax.remat(lambda r, y: jnp.tanh(y @ r[...]).sum(),
                        prevent_cse=cse, policy=policy)
          _, bwd = jax.vjp(f, w_ref, x)
          wg = jax.new_ref(jnp.zeros_like(w))
          return bwd.with_refs(wg, jax.ad.GradValue())(one)[1], wg[...]
        return fn

      def vjp_barriers(cse, no_ct, policy=None):
        with config.remat_barrier_no_cotangents(no_ct):
          return barrier_shapes(make_vjp_fn(cse, policy), w0, x0)

      def make_lin_fn(cse, policy=None, rr=rr):
        def fn(w, x):
          w_ref, w_dot = jax.new_ref(w, reread=rr), jax.new_ref(w)
          f = jax.remat(lambda r, y: jnp.tanh(y @ r[...]).sum(),
                        prevent_cse=cse, policy=policy)
          return jax.linearize(f, w_ref, x)[1](w_dot, x)
        return fn

      w_tag, x_tag, ct_tag = (rr, (2, 3)), (False, (2,)), (False, ())
      want_vjp = jax.jit(make_vjp_fn(True))(w0, x0)
      want_lin = jax.jit(make_lin_fn(True))(w0, x0)
      for cse, want in [
          ((False, True), [x_tag]),
          ((True, False), [w_tag]),
          ((False, False), []),
          ((True, True), [x_tag, w_tag]),
      ]:
        self.assertEqual(vjp_barriers(cse, True), [tuple(want)] if want else [])
        self.assertEqual(vjp_barriers(cse, False), [(*want, ct_tag)])
        self.assertEqual(barrier_shapes(make_lin_fn(cse), w0, x0),
                         [tuple(want)] if want else [])
      self.assertAllClose(jax.jit(make_vjp_fn((False, True)))(w0, x0), want_vjp)
      self.assertAllClose(jax.jit(make_lin_fn((False, True)))(w0, x0), want_lin)

      # Policy-saved residuals remain pinned even when Ref/val args are False.
      dots = jax.checkpoint_policies.dots_saveable
      self.assertEqual(vjp_barriers((False, False), True, dots),
                       [((False, (3,)),)])
      self.assertEqual(barrier_shapes(make_lin_fn((False, False), dots), w0, x0),
                       [((False, (3,)),)])

      # Closed-over Ref is unpinned under tuple prevent_cse, pinned under True.
      def closed(cse, rr=rr):
        def fn(w, x):
          w_ref = jax.new_ref(w, reread=rr)
          return jax.grad(jax.remat(
              lambda y: jnp.tanh(y @ w_ref[...]).sum(), prevent_cse=cse))(x)
        with config.remat_barrier_no_cotangents(True):
          return barrier_shapes(fn, w0, x0)
      self.assertEqual(closed((True,)), [(x_tag,)])
      self.assertEqual(closed((False,)), [])
      self.assertEqual(closed(True), [(x_tag, w_tag)])

    # Forwarded + snapshotted Ref, sliced Ref (pos and kwarg), rule-closed-over
    # Ref, and aliased Ref args under mutable_array_checks(False).
    stash = jax.custom_vjp(lambda r, y: y)
    stash.defvjp(lambda r, y: (y, r),
                 lambda r, g: (jax.ref.addupdate(
                     r, ..., jnp.full_like(r[...], g.sum())), g))
    with config.remat_barrier_no_cotangents(True):
      def fwd_both(cse):
        def fn(w, x):
          r = jax.new_ref(w, grad=False)
          f = jax.remat(
              lambda r, y: jnp.sin(y @ r[...]).sum() + stash(r, y).sum(),
              prevent_cse=cse)
          return jax.grad(f, argnums=1)(r, x), r[...]
        return barrier_shapes(fn, w0, x0)
      self.assertEqual(fwd_both((False, True)), [((False, (2,)),)])
      self.assertEqual(fwd_both((True, False)),
                       [((False, (2, 3)), (True, (2, 3)))])

      def sliced(cse):
        def fn(w, x, i):
          r = jax.new_ref(w)
          f = jax.remat(lambda v, y: jnp.tanh(y * v[...]).sum(), prevent_cse=cse)
          return jax.grad(f, argnums=1)(r.at[:, i], x)
        return barrier_shapes(fn, w0, x0, jnp.int32(1))
      self.assertEqual(sliced((False, True)), [((False, (2,)),)])
      self.assertEqual(sliced((True, False)),
                       [((False, ()), (False, (2, 3)))])

      def kw_sliced(w, x, i):
        r = jax.new_ref(w)
        f = jax.remat(lambda y, *, v: jnp.tanh(y * v[...]).sum(),
                      prevent_cse=((True,), {'v': False}))
        return jax.grad(f)(x, v=r.at[:, i])
      self.assertEqual(barrier_shapes(kw_sliced, w0, x0, jnp.int32(1)),
                       [((False, (2,)),)])

      def rule_closed(cse):
        def fn(w, x):
          r = jax.new_ref(w, grad=False, reread=True)
          g = jax.custom_vjp(lambda y: y.sum())
          g.defvjp(lambda y: (y.sum(), y @ r[...]),
                   lambda s, ct: (jnp.full_like(x, ct * s.sum()),))
          return jax.grad(jax.remat(g, prevent_cse=cse))(x)
        return barrier_shapes(fn, w0, x0)
      self.assertEqual(rule_closed((True,)), [((False, (2,)),)])
      self.assertEqual(rule_closed(True), [((False, (2,)), (True, (2, 3)))])

      def aliased_ref(cse):
        def fn(w):
          r = jax.new_ref(w)
          f = jax.remat(lambda a, b: jnp.tanh(a[...] + b[...]).sum(),
                        prevent_cse=cse)
          with config.mutable_array_checks(False):
            _, bwd = jax.vjp(f, r, r)
          rg = jax.new_ref(jnp.zeros_like(w))
          return bwd.with_refs(rg, rg)(one), rg[...]
        return barrier_shapes(fn, w0)
      self.assertEqual(aliased_ref((True, False)), [((False, (2, 3)),)])
      self.assertEqual(aliased_ref((False, False)), [])

  @jtu.thread_unsafe_test()
  def test_subtrace_and_remat_do_not_leak(self):
    name = jax.ad_checkpoint.checkpoint_name
    policy = jax.checkpoint_policies.save_only_these_names('y')

    def run(use_remat):
      axis = f'_subtrace_leak_{use_remat}'
      mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), (axis,))
      with jax.set_mesh(mesh):
        f = jax.shard_map(
            lambda x: jax.lax.psum(
                jax.jit(jnp.cos)(name(jnp.sin(x), 'y')), axis).sum(),
            in_specs=jax.P(axis), out_specs=jax.P())
        if use_remat:
          f = jax.remat(f, policy=policy)
        jax.jit(jax.grad(f))(jnp.ones(4, jnp.float32)).block_until_ready()
      return weakref.ref(mesh)

    refs = [run(False)]
    with config.remat3(True):
      refs.append(run(True))
    jax.clear_caches()
    gc.collect()
    self.assertEqual([r() for r in refs], [None, None])


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
