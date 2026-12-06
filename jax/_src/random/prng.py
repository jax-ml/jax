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

from collections.abc import Callable, Iterator, Sequence
from functools import partial, reduce
import math
from typing import Any, Literal, NamedTuple

import numpy as np

from jax._src import api
from jax._src import config as config
from jax._src import core
from jax._src import dispatch
from jax._src import dtypes
from jax._src import ffi
from jax._src import numpy as jnp
from jax._src import pretty_printer as pp
from jax._src import rng_order
from jax._src.sharding import Sharding
from jax._src import source_info_util
from jax._src import tree_util
from jax._src import typing

from jax._src.dtypes import float0
from jax._src.interpreters import ad
from jax._src.interpreters import batching
from jax._src.interpreters import mlir
from jax._src.interpreters import pxla
from jax._src.lax import control_flow as lax_control_flow
from jax._src.lax import lax
from jax._src.lax import parallel

from jax._src.lib import gpu_prng
from jax._src.lib import xla_client as xc
from jax._src.lib.mlir import ir
from jax._src.lib.mlir.dialects import hlo
from jax._src.numpy.array_methods import (
    _array_operators, _set_array_base_attributes, _IndexUpdateHelper)
from jax._src.sharding_impls import (
    NamedSharding, PartitionSpec as P, canonicalize_sharding,
    make_single_device_sharding, physical_sharding, logical_sharding)
from jax._src.typing import Array, ArrayLike
from jax._src.util import safe_map, safe_zip

map, unsafe_map = safe_map, map
zip, unsafe_zip = safe_zip, zip

Device = xc.Device
Shard = Any  # TODO(jakevdp): fix circular imports and import Shard
Shape = tuple[int, ...]

UINT_DTYPES: dict[int, np.dtype] = {
    8: np.dtype('uint8'),
    16: np.dtype('uint16'),
    32: np.dtype('uint32'),
    64: np.dtype('uint64'),
}

if hasattr(gpu_prng, "registrations"):
  for platform, targets in gpu_prng.registrations().items():
    for name, value, api_version in targets:
      ffi.register_ffi_target(
          name, value, platform=platform, api_version=api_version
      )

# -- PRNG implementation interface

class PRNGImpl(NamedTuple):
  """Specifies PRNG key shape and operations.

  A PRNG implementation is determined by a key type ``K`` and a
  collection of functions that operate on such keys. The key type
  ``K`` is an array type with element type uint32 and shape specified
  by ``key_shape``. The type signature of each operations is::

    seed :: int[] -> K
    fold_in :: K -> int[] -> K
    split[shape] :: K -> K[*shape]
    random_bits[shape, bit_width] :: K -> uint<bit_width>[*shape]
    raw_bits[shape] :: K -> (raw_dtype[*shape],) * num_streams

  When ``supports_out_sharding`` is ``True``, ``split``, ``random_bits``,
  and ``raw_bits`` also accept an optional ``out_sharding`` keyword argument.

  A PRNG implementation is adapted to an array-like object of keys
  ``K`` by the ``PRNGKeyArray`` class, which should be created via the
  ``random_seed`` function.
  """
  key_shape: Shape
  seed: Callable
  split: Callable
  random_bits: Callable
  fold_in: Callable
  name: str = '<unnamed>'
  tag: str = '?'
  raw_bits: Callable | None = None
  num_streams: int = 1
  raw_dtype: np.dtype = np.dtype('uint32')
  supports_out_sharding: bool = False

  def __hash__(self) -> int:
    return hash(self.tag)

  def __str__(self) -> str:
    return self.tag

  def pprint(self):
    ty = self.__class__.__name__
    return (pp.text(f"{ty} [{self.tag}] {{{self.name}}}:") +
            pp.nest(2, pp.group(pp.brk() + pp.join(pp.brk(), [
              pp.text(f"{k} = {v}") for k, v in self._asdict().items()
            ]))))


prngs: dict[str, PRNGImpl] = {}

def register_prng(impl: PRNGImpl):
  if impl.name in prngs:
    raise ValueError(f'PRNG with name {impl.name} already registered: {impl}')
  prngs[impl.name] = impl


# -- PRNG key arrays

def _check_prng_key_data(impl, key_data: typing.Array):
  ndim = len(impl.key_shape)
  if not all(hasattr(key_data, attr) for attr in ['ndim', 'shape', 'dtype']):
    raise TypeError("JAX encountered invalid PRNG key data: expected key_data "
                    f"to have ndim, shape, and dtype attributes. Got {key_data}")
  if key_data.ndim < 1:
    raise TypeError("JAX encountered invalid PRNG key data: expected "
                    f"key_data.ndim >= 1; got ndim={key_data.ndim}")
  if key_data.shape[-ndim:] != impl.key_shape:
    raise TypeError("JAX encountered invalid PRNG key data: expected key_data.shape to "
                    f"end with {impl.key_shape}; got shape={key_data.shape} for {impl=}")
  if key_data.dtype not in [np.uint32, float0]:
    raise TypeError("JAX encountered invalid PRNG key data: expected key_data.dtype = uint32; "
                    f"got dtype={key_data.dtype}")


class PRNGKeyArray(Array):
  """An array of PRNG keys backed by an RNG implementation.

  This class lifts the definition of a PRNG, provided in the form of a
  ``PRNGImpl``, into an array-like pytree class. Instances of this
  class behave like an array whose base elements are keys, hiding the
  fact that keys are typically arrays (of ``uint32`` dtype) themselves.

  PRNGKeyArrays are also restricted relative to JAX arrays in that
  they do not expose arithmetic operations. They instead expose
  wrapper methods around the PRNG implementation functions (``split``,
  ``random_bits``, ``fold_in``).
  """
  # TODO(jakevdp): potentially add tolist(), tobytes(),
  #    device_buffer, device_buffers, __cuda_interface__()

  _impl: PRNGImpl
  _base_array: Array
  _consumed: bool | np.ndarray  # Used in jax.experimental.key_reuse.
  _source_info: None | source_info_util.SourceInfo = None

  def __init__(self, impl, key_data: Any):
    assert not isinstance(key_data, core.Tracer)
    _check_prng_key_data(impl, key_data)
    self._impl = impl
    self._consumed = False  # TODO(jakevdp): default to True here?
    if isinstance(key_data, np.ndarray):
      aval = core.typeof(key_data)
      device = pxla.get_default_device()
      key_data = pxla.batched_device_put(
          aval, make_single_device_sharding(device),
          [np.asarray(key_data)], [device], committed=False)
    self._base_array = key_data

  def _replace_with(self, value: PRNGKeyArray):
    self._base_array._replace_with(value._base_array)  # pyrefly: ignore[missing-attribute]

  def block_until_ready(self):
    _ = self._base_array.block_until_ready()
    return self

  def copy_to_host_async(self):
    _ = self._base_array.copy_to_host_async()

  @property
  def aval(self):
    mt = self._base_array.aval.mat
    return keys_shaped_array(self._impl, self.shape, self.sharding, mt)

  @property
  def shape(self):
    return base_arr_shape_to_keys_shape(self._impl, self._base_array.shape)

  @property
  def size(self):
    return math.prod(self.shape)

  @property
  def ndim(self):
    return len(self.shape)

  @property
  def dtype(self):
    return KeyTy(self._impl)

  @property
  def nbytes(self):
    return self.itemsize * self.size

  @property
  def itemsize(self):
    return self.dtype.itemsize

  @property
  def _device(self) -> Device:
    assert hasattr(self._base_array, "_device")
    return self._base_array._device

  @property
  def _committed(self) -> bool:
    assert hasattr(self._base_array, "_committed")
    return self._base_array._committed

  @property
  def device(self) -> Device | Sharding:
    return self._base_array.device

  @property
  def is_fully_addressable(self) -> bool:
    return self._base_array.is_fully_addressable

  @property
  def is_fully_replicated(self) -> bool:
    return self._base_array.is_fully_replicated

  def devices(self) -> set[Device]:
    return self._base_array.devices()

  def delete(self) -> None:
    self._base_array.delete()

  def is_deleted(self) -> bool:
    return self._base_array.is_deleted()

  def on_device_size_in_bytes(self) -> int:
    return self._base_array.on_device_size_in_bytes()

  def unsafe_buffer_pointer(self) -> int:
    return self._base_array.unsafe_buffer_pointer()

  def addressable_data(self, index: int) -> PRNGKeyArray:
    return PRNGKeyArray(self._impl, self._base_array.addressable_data(index))

  @property
  def addressable_shards(self) -> list[Shard]:
    return [
        type(s)(
            device=s._device,
            sharding=s._sharding,
            global_shape=s._global_shape,
            data=PRNGKeyArray(self._impl, s._data),
        )
        for s in self._base_array.addressable_shards
    ]

  @property
  def global_shards(self) -> list[Shard]:
    return [
        type(s)(
            device=s._device,
            sharding=s._sharding,
            global_shape=s._global_shape,
            data=PRNGKeyArray(self._impl, s._data),
        )
        for s in self._base_array.global_shards
    ]

  @property
  def sharding(self):
    return logical_sharding(self.shape, self.dtype, self._base_array.sharding)

  @property
  def committed(self):
    return self._base_array.committed

  def _is_scalar(self):
    base_ndim = len(self._impl.key_shape)
    return self._base_array.ndim == base_ndim

  def __len__(self):
    if self._is_scalar():
      raise TypeError('len() of unsized object')
    return len(self._base_array)

  def __iter__(self) -> Iterator[PRNGKeyArray]:
    if self._is_scalar():
      raise TypeError('iteration over a 0-d key array')
    # TODO(frostig): we may want to avoid iteration by slicing because
    # a very common use of iteration is `k1, k2 = split(key)`, and
    # slicing/indexing may be trickier to track for linearity checking
    # purposes. Maybe we can:
    # * introduce an unpack primitive+traceable (also allow direct use)
    # * unpack upfront into shape[0] many keyarray slices
    # * return iter over these unpacked slices
    # Whatever we do, we'll want to do it by overriding
    # ShapedArray._iter when the element type is KeyTy...
    return (PRNGKeyArray(self._impl, k) for k in iter(self._base_array))

  def __bool__(self):
    raise TypeError("key array cannot be converted to boolean.")

  def __repr__(self):
    return (f'Array({self.shape}, dtype={self.dtype.name}) overlaying:\n'
            f'{self._base_array}')

  def pprint(self):
    pp_keys = pp.text('shape = ') + pp.text(str(self.shape))
    pp_impl = pp.text('impl = ') + self._impl.pprint()
    return str(pp.group(
      pp.text('PRNGKeyArray:') +
      pp.nest(2, pp.brk() + pp_keys + pp.brk() + pp_impl)))

  def copy(self):
    out = self.__class__(self._impl, self._base_array.copy())
    out._consumed = self._consumed  # TODO(jakevdp): is this correct?
    return out

  __hash__ = None
  __array_priority__ = 100

  def __array__(self, dtype: np.dtype | None = None, context: None = None,
                copy: bool | None = None) -> np.ndarray:
    del dtype, context, copy
    raise TypeError("JAX array with PRNGKey dtype cannot be converted to a NumPy array."
                    " Use jax.random.key_data(arr) if you wish to extract the underlying"
                    " integer array.")


  # Overwritten immediately below
  @property
  def at(self)                  -> _IndexUpdateHelper: assert False  # pyrefly: ignore[bad-override]
  @property
  def T(self)                   -> PRNGKeyArray: assert False
  def __getitem__(self, _, /)   -> PRNGKeyArray: assert False
  def flatten(self, *_, **__)   -> PRNGKeyArray: assert False
  def ravel(self, *_, **__)     -> PRNGKeyArray: assert False
  def reshape(self, *_, **__)   -> PRNGKeyArray: assert False
  def squeeze(self, *_, **__)   -> PRNGKeyArray: assert False
  def swapaxes(self, *_, **__)  -> PRNGKeyArray: assert False
  def take(self, *_, **__)      -> PRNGKeyArray: assert False
  def transpose(self, *_, **__) -> PRNGKeyArray: assert False

_set_array_base_attributes(PRNGKeyArray, include=[
    *(f"__{op}__" for op in _array_operators),
    'at', 'flatten', 'ravel', 'reshape',
    'squeeze', 'swapaxes', 'take', 'transpose', 'T'])


def prngkeyarray_flatten(x):
  return (x._base_array,), x._impl

def prngkeyarray_unflatten(impl, children):
  base_array, = children
  return PRNGKeyArray(impl, base_array)

tree_util.dispatch_registry.register_node(
    PRNGKeyArray, prngkeyarray_flatten, prngkeyarray_unflatten)


# TODO(frostig): remove, rerouting callers directly to random_seed
def seed_with_impl(impl: PRNGImpl, seed: int | typing.ArrayLike) -> PRNGKeyArray:
  return random_seed(seed, impl=impl)


def keys_shaped_array(impl, shape, sharding, mat):
  aval = core.ShapedArray(shape, KeyTy(impl))
  return core.update_aval_with_sharding(aval, sharding, mat=mat)

def base_arr_shape_to_keys_shape(impl, base_arr_shape):
  base_ndim = len(impl.key_shape)
  return base_arr_shape[:-base_ndim]


class KeyTyRules:
  allow_conversion: bool = False

  @staticmethod
  def full(shape, fill_value, dtype):
    physical_shape = (*shape, *dtype._impl.key_shape)
    if hasattr(fill_value, 'dtype') and dtypes.issubdtype(fill_value.dtype, dtypes.prng_key):
      key_data = jnp.broadcast_to(random_unwrap(fill_value), physical_shape)
    else:
      key_data = lax.full(physical_shape, fill_value, dtype=np.dtype('uint32'))
    # TODO(frostig,mattjj,vanderplas,lenamartens): consider this consumed from
    # the outset.
    return random_wrap(key_data, impl=dtype._impl)

  @staticmethod
  def physical_element_aval(dtype) -> core.ShapedArray:
    return core.ShapedArray(dtype._impl.key_shape, np.dtype('uint32'))

  @staticmethod
  def physical_const(val) -> Array:
    return val._base_array

  @staticmethod
  def result_handler(sticky_device, aval):
    del sticky_device
    def handler(_, buf):
      return PRNGKeyArray(aval.dtype._impl, buf)
    return handler

  @staticmethod
  def global_sharded_result_handler(aval, out_sharding, committed):
    phys_aval = core.physical_aval(aval)
    phys_handler_maker = pxla.global_result_handlers[core.ShapedArray]

    phys_sharding = physical_sharding(aval, out_sharding)
    phys_handler = phys_handler_maker(phys_aval, phys_sharding, committed)
    def handler(bufs):
      return PRNGKeyArray(aval.dtype._impl, bufs)
    return phys_handler.wrap(handler)

  @staticmethod
  def make_sharded_array(aval, sharding, arrays, committed):
    phys_aval = core.physical_aval(aval)
    phys_handler_maker = pxla.global_result_handlers[core.ShapedArray]
    phys_arrays = [random_unwrap(arr) for arr in arrays]

    phys_sharding = physical_sharding(aval, sharding)
    phys_handler = phys_handler_maker(phys_aval, phys_sharding, committed)
    phys_result = phys_handler(phys_arrays)
    return PRNGKeyArray(aval.dtype._impl, phys_result)

  @staticmethod
  def device_put_sharded(vals, aval, sharding, devices):
    physical_buffers = tree_util.tree_map(random_unwrap, vals)
    physical_result = api.device_put_sharded(physical_buffers, list(devices))
    return random_wrap(physical_result, impl=aval.dtype._impl)

  @staticmethod
  def device_put_replicated(val, aval, sharding, devices):
    physical_aval = core.physical_aval(aval)
    physical_buf = random_unwrap(val)
    phys_sharding = physical_sharding(aval, sharding)
    physical_result = pxla.batched_device_put(
        physical_aval, phys_sharding, [physical_buf] * len(devices), devices)
    return random_wrap(physical_result, impl=aval.dtype._impl)

  @staticmethod
  def tangent_dtype(_):
    return dtypes.float0

  # TODO(mattjj,frostig): even though the key dtype shouldn't appear in
  # tangents, our ad.replace_float0s in custom_jvp/vjp means passing in zeros
  # like the primal to user rules
  @staticmethod
  def zero(_):
    return np.zeros((), dtypes.float0)


class KeyTy(dtypes.ExtendedDType):
  _impl: PRNGImpl  # TODO(mattjj,frostig): protocol really
  _rules = KeyTyRules
  type = dtypes.prng_key

  def __init__(self, impl):
    self._impl = impl

  @property
  def name(self) -> str:
    return f'key<{self._impl.tag}>'

  @property
  def itemsize(self) -> int:
    return math.prod(self._impl.key_shape) * np.dtype('uint32').itemsize

  def __repr__(self) -> str:
    return self.name

  def __eq__(self, other):
    return type(other) is KeyTy and self._impl == other._impl

  def __hash__(self) -> int:
    return hash((self.__class__, self._impl))


core.pytype_aval_mappings[PRNGKeyArray] = lambda x: x.aval
dtypes.register_canonicalize_value_handler(PRNGKeyArray, None)


def key_array_shard_arg_handler(xs: Sequence[PRNGKeyArray], shardings, layouts,
                                copy_semantics):
  arrs = [x._base_array for x in xs]
  phys_shardings = [physical_sharding(x.aval, sharding)
                    for x, sharding in zip(xs, shardings)]
  # TODO(yashkatariya): `layouts` should be converted to physical layouts.
  return pxla.shard_args(phys_shardings, layouts, copy_semantics, arrs)


pxla.shard_arg_handlers[PRNGKeyArray] = key_array_shard_arg_handler


def key_array_constant_handler(val, aval):
  arr = val._base_array
  return mlir.get_constant_handler(type(arr))(arr, aval)
mlir.register_constant_handler(PRNGKeyArray, key_array_constant_handler)


# -- primitives

def iterated_vmap_unary(n, f):
  for _ in range(n):
    f = api.vmap(f)
  return f

# TODO(frostig): Revise the following two functions? These basically
# undo the singleton dimensions added by `batching.defbroadcasting`.
# It works, but introduces some possibly-redundant squeezes. Can we
# borrow from other broadcasting primitives instead?

def squeeze_vmap(f, left):
  def squeeze_vmap_f(x, y):
    if left:
      x = jnp.squeeze(x, axis=0)
      axes = (None, 0)
    else:
      y = jnp.squeeze(y, axis=0)
      axes = (0, None)
    return api.vmap(f, in_axes=axes, out_axes=0)(x, y)
  return squeeze_vmap_f

def iterated_vmap_binary_bcast(shape1, shape2, f):
  ndim1, ndim2 = len(shape1), len(shape2)
  if ndim1 == ndim2 == 0:
    return f
  if 0 in [ndim1, ndim2]:
    if ndim1 == 0:
      return lambda x, y: iterated_vmap_unary(ndim2, lambda y: f(x, y))(y)
    else:
      return lambda x, y: iterated_vmap_unary(ndim1, lambda x: f(x, y))(x)
  assert len(shape1) == len(shape2)
  for sz1, sz2 in reversed(zip(shape1, shape2)):
    if sz1 == sz2:
      f = api.vmap(f, out_axes=0)
    else:
      assert sz1 == 1 or sz2 == 1, (sz1, sz2)
      f = squeeze_vmap(f, sz1 == 1)
  return f


def random_seed(seeds: int | typing.ArrayLike, impl: PRNGImpl) -> PRNGKeyArray:
  # Avoid overflow error in X32 mode by first converting ints to int64.
  # This breaks JIT invariance for large ints, but supports the common
  # use-case of instantiating with Python hashes in X32 mode.
  if isinstance(seeds, int):
    seeds_arr = jnp.asarray(np.int64(seeds))
  else:
    seeds_arr = jnp.asarray(seeds)
  if config.random_seed_offset.value:
    seeds_arr += config.random_seed_offset.value
  return random_seed_p.bind(seeds_arr, impl=impl)

random_seed_p = core.Primitive('random_seed')
ad.defjvp_zero(random_seed_p)
batching.defvectorized(random_seed_p)

def _random_seed_sharding_rule(seeds_aval, *, impl):
  del impl
  if seeds_aval.sharding.mesh.empty:
    return core.get_cur_mesh_sharding()
  return seeds_aval.sharding

@random_seed_p.def_abstract_eval
def random_seed_abstract_eval(seeds_aval, *, impl):
  out_sharding = lax.lax_utils.call_sharding_rule(
      random_seed_p, _random_seed_sharding_rule, None, None, seeds_aval,
      impl=impl)
  return keys_shaped_array(impl, seeds_aval.shape, out_sharding, seeds_aval.mat)

@random_seed_p.def_impl
def random_seed_impl(seeds, *, impl):
  base_arr = random_seed_impl_base(seeds, impl=impl)
  return PRNGKeyArray(impl, base_arr)

def random_seed_impl_base(seeds, *, impl):
  seed = iterated_vmap_unary(np.ndim(seeds), impl.seed)
  return seed(seeds)

def random_seed_lowering(ctx, seeds, *, impl):
  aval, = ctx.avals_in
  seed = iterated_vmap_unary(aval.ndim, impl.seed)
  seed_lowering = mlir.lower_fun(seed, multiple_results=False)
  return mlir.delegate_lowering(
      ctx, seed_lowering, seeds,
      avals_out=map(core.physical_aval, ctx.avals_out))

mlir.register_lowering(
    random_seed_p, random_seed_lowering,
    shard_map_collective_rule=lambda *_, **__: None
)


def _call_impl_split(
    impl: PRNGImpl, key: Array, shape: Shape, *,
    out_sharding: NamedSharding | None = None,
) -> Array:
  if impl.supports_out_sharding:
    return impl.split(key, shape, out_sharding=out_sharding)
  if out_sharding is not None and not out_sharding.is_fully_replicated:
    raise NotImplementedError(
        f'out_sharding is not supported for PRNG {impl.name!r}.')
  return impl.split(key, shape)

def random_split(
    keys, shape: Shape, *, out_sharding: NamedSharding | P | None = None
):
  out_sharding = canonicalize_sharding(out_sharding, 'random_split')
  return random_split_p.bind(keys, shape=shape, out_sharding=out_sharding)

random_split_p = core.Primitive('random_split')
ad.defjvp_zero(random_split_p)

def _random_split_batcher(
    axis_data, batched_args, batch_dims, *, shape, out_sharding
):
  keys, = batched_args
  bd, = batch_dims
  if bd is not None and out_sharding is not None:
    out_sharding = batching.get_sharding_for_vmap(axis_data, out_sharding, bd)
  return random_split_p.bind(
      keys, shape=shape, out_sharding=out_sharding), bd

batching.fancy_primitive_batchers[random_split_p] = _random_split_batcher

def _random_split_sharding_rule(keys_aval, *, shape, out_sharding):
  if out_sharding is not None:
    if (not keys_aval.sharding.mesh.empty and
        keys_aval.sharding.mesh != out_sharding.mesh):
      raise core.ShardingTypeError(
          f'Mesh of keys {keys_aval.sharding.mesh} and out_sharding'
          f' {out_sharding.mesh} should match.')
    out_s = core.get_sharding(out_sharding, (*keys_aval.shape, *shape))
    lead_parts = out_s.spec.partitions[:keys_aval.ndim]
    key_parts = keys_aval.sharding.spec.partitions
    key_parts = key_parts + (None,) * (keys_aval.ndim - len(key_parts))
    if any(kp != lp and not core.definitely_equal(d, 1)
           for d, kp, lp in zip(keys_aval.shape, key_parts, lead_parts)):
      raise core.ShardingTypeError(
          f'Leading key partitions of out_sharding {out_s.spec} must'
          f' match keys sharding {keys_aval.sharding.spec}.')
    return out_s
  if keys_aval.sharding.mesh.empty:
    return core.get_cur_mesh_sharding()
  new_spec = (*keys_aval.sharding.spec, *[None] * len(shape))
  return keys_aval.sharding.update(spec=new_spec)

def resolve_random_sharding(prim, sh_rule, *avals, out_sharding, **kwargs):
  if out_sharding is not None and out_sharding.mesh._any_axis_explicit:
    out_s = sh_rule(*avals, out_sharding=out_sharding, **kwargs)
    lax.lax_utils.call_ur_rule(
        prim, None, out_s, None, *avals, out_sharding=out_sharding, **kwargs)
    lax.lax_utils._check_no_collectives(prim, [out_s], avals)
    return out_s
  return lax.lax_utils.call_sharding_rule(
      prim, sh_rule, None, None, *avals, out_sharding=out_sharding, **kwargs)

@random_split_p.def_abstract_eval
def random_split_abstract_eval(keys_aval, *, shape, out_sharding):
  out_sharding = resolve_random_sharding(
      random_split_p, _random_split_sharding_rule, keys_aval,
      shape=shape, out_sharding=out_sharding)
  return keys_shaped_array(keys_aval.dtype._impl, (*keys_aval.shape, *shape),
                           out_sharding, keys_aval.mat)

@random_split_p.def_impl
def random_split_impl(keys, *, shape, out_sharding):
  if out_sharding is not None:
    return dispatch.apply_primitive(
        random_split_p, keys, shape=shape, out_sharding=out_sharding)
  base_arr = random_split_impl_base(
      keys._impl, keys._base_array, keys.ndim, shape=shape)
  return PRNGKeyArray(keys._impl, base_arr)

def random_split_impl_base(impl, base_arr, keys_ndim, *, shape):
  split = iterated_vmap_unary(keys_ndim, lambda k: impl.split(k, shape))
  return split(base_arr)

def random_split_lowering(ctx, keys, *, shape, out_sharding):
  aval, = ctx.avals_in
  out_aval, = ctx.avals_out
  impl = aval.dtype._impl
  out_s = out_aval.sharding
  trail_s = NamedSharding(out_s.mesh, P(*out_s.spec.partitions[aval.ndim:]))
  split = iterated_vmap_unary(
      aval.ndim,
      lambda k: _call_impl_split(impl, k, shape, out_sharding=trail_s))
  split_lowering = mlir.lower_fun(split, multiple_results=False)
  phys_in = core.physical_aval(aval).update(manual_axis_type=core.empty_mat)
  return mlir.delegate_lowering(
      ctx, split_lowering, keys,
      avals_in=[phys_in],
      avals_out=map(core.physical_aval, ctx.avals_out))

mlir.register_lowering(
    random_split_p, random_split_lowering,
    shard_map_collective_rule=lambda *_, **__: None
)


def random_fold_in(keys, msgs):
  msgs = jnp.asarray(msgs)
  keys, msgs = core.auto_insert_reshard(keys, msgs)
  return random_fold_in_p.bind(keys, msgs)

random_fold_in_p = core.Primitive('random_fold_in')
ad.defjvp_zero(random_fold_in_p)
batching.defbroadcasting(random_fold_in_p)

@random_fold_in_p.def_abstract_eval
def random_fold_in_abstract_eval(keys_aval, msgs_aval):
  shape = lax.broadcasting_shape_rule(
      'random_fold_in', keys_aval, msgs_aval)
  sharding = lax.lax_utils.call_sharding_rule(
      random_fold_in_p, partial(lax.broadcasting_sharding_rule, 'random_fold_in'),
      None, None, keys_aval, msgs_aval)
  vma = core.standard_vma_rule('random_fold_in', keys_aval, msgs_aval)
  out_mat = core.ManualAxisType(varying=vma)
  return core.ShapedArray(shape, keys_aval.dtype, sharding=sharding,
                          manual_axis_type=out_mat)

@random_fold_in_p.def_impl
def random_fold_in_impl(keys, msgs):
  base_arr = random_fold_in_impl_base(
      keys._impl, keys._base_array, msgs, keys.shape)
  return PRNGKeyArray(keys._impl, base_arr)

def random_fold_in_impl_base(impl, base_arr, msgs, keys_shape):
  fold_in = iterated_vmap_binary_bcast(
      keys_shape, np.shape(msgs), impl.fold_in)
  return fold_in(base_arr, msgs)

def random_fold_in_lowering(ctx, keys, msgs):
  keys_aval, msgs_aval = ctx.avals_in
  impl = keys_aval.dtype._impl
  fold_in = iterated_vmap_binary_bcast(
      keys_aval.shape, msgs_aval.shape, impl.fold_in)
  fold_in_lowering = mlir.lower_fun(fold_in, multiple_results=False)
  return mlir.delegate_lowering(
      ctx, fold_in_lowering, keys, msgs,
      avals_in=[core.physical_aval(keys_aval), msgs_aval],
      avals_out=map(core.physical_aval, ctx.avals_out))

mlir.register_lowering(
    random_fold_in_p, random_fold_in_lowering,
    shard_map_collective_rule=lambda *_, **__: None
)


def _call_impl_raw_bits(
    impl: PRNGImpl, key: Array, shape: Shape, *,
    out_sharding: NamedSharding | None = None,
) -> tuple[Array, ...]:
  if (out_sharding is not None and not out_sharding.is_fully_replicated and
      not impl.supports_out_sharding):
    raise NotImplementedError(
        f'out_sharding is not supported for PRNG {impl.name!r}.')
  kw = {'out_sharding': out_sharding} if impl.supports_out_sharding else {}
  if impl.raw_bits is not None:
    out = impl.raw_bits(key, shape, **kw)
  else:
    raw_bit_width = np.dtype(impl.raw_dtype).itemsize * 8
    out = (impl.random_bits(key, raw_bit_width, shape, **kw),)
  assert isinstance(out, tuple) and len(out) == impl.num_streams
  return out


def raw_bits(keys, shape: Sequence[int]) -> tuple[Array, ...]:
  return tuple(raw_bits_p.bind(keys, shape=tuple(shape)))

raw_bits_p = core.Primitive('raw_bits')
raw_bits_p.multiple_results = True
ad.defjvp_zero(raw_bits_p)
batching.defvectorized(raw_bits_p)

@raw_bits_p.def_abstract_eval
def raw_bits_abstract_eval(keys_aval, *, shape):
  impl = keys_aval.dtype._impl
  out_shape = (*keys_aval.shape, *shape)
  out_dtype = dtypes.dtype(impl.raw_dtype)
  out_sharding = lax.lax_utils.call_sharding_rule(
      raw_bits_p, _random_split_sharding_rule, None, None, keys_aval,
      shape=shape, out_sharding=None)
  out_aval = core.ShapedArray(out_shape, out_dtype, sharding=out_sharding,
                              manual_axis_type=keys_aval.mat)
  return (out_aval,) * impl.num_streams

@raw_bits_p.def_impl
def raw_bits_impl(keys, *, shape):
  return raw_bits_impl_base(keys._impl, keys._base_array, keys.ndim,
                            shape=shape)

def raw_bits_impl_base(impl, base_arr, keys_ndim, *, shape):
  bits = iterated_vmap_unary(
      keys_ndim, lambda k: _call_impl_raw_bits(impl, k, shape))
  return bits(base_arr)

def raw_bits_lowering(ctx, keys, *, shape):
  aval, = ctx.avals_in
  impl = aval.dtype._impl
  bits = iterated_vmap_unary(
      aval.ndim, lambda k: _call_impl_raw_bits(impl, k, shape))
  bits_lowering = mlir.lower_fun(bits, multiple_results=True)
  ctx_new = ctx.replace(avals_in=[core.physical_aval(aval)])
  out = bits_lowering(ctx_new, keys)
  ctx.set_tokens_out(ctx_new.tokens_out)
  return out

mlir.register_lowering(
    raw_bits_p, raw_bits_lowering,
    shard_map_collective_rule=lambda *_, **__: None
)


def _raw_bits_to_random_bits(
    impl: PRNGImpl,
    key: Array,
    bit_width: int,
    shape: Shape,
    num_streams: int = 1,
    *,
    out_sharding: NamedSharding | None = None,
) -> tuple[Array, ...]:
  if bit_width not in (8, 16, 32, 64):
    raise TypeError("requires 8-, 16-, 32- or 64-bit field width.")
  raw_bit_width = np.dtype(impl.raw_dtype).itemsize * 8
  if raw_bit_width != 32:
    raise NotImplementedError(
        "random_bits from raw_bits only implemented for 32-bit raw_dtype, "
        f"got {impl.raw_dtype}"
    )
  words_per_stream = 2 if bit_width == 64 else 1
  total_words = num_streams * words_per_stream
  if total_words <= impl.num_streams:
    raw = _call_impl_raw_bits(impl, key, shape, out_sharding=out_sharding)
    step = impl.num_streams // total_words
    words = tuple(
        reduce(lax.bitwise_xor, raw[i * step : (i + 1) * step])
        for i in range(total_words)
    )
  else:
    assert total_words % impl.num_streams == 0
    n_keys = total_words // impl.num_streams
    subkeys = impl.split(key, (n_keys,))
    words = tuple(
        s
        for i in range(n_keys)
        for s in _call_impl_raw_bits(
            impl, subkeys[i], shape, out_sharding=out_sharding)
    )
  dtype = UINT_DTYPES[bit_width]
  if bit_width == 64:
    shift = jnp.asarray(32, dtype=dtype)
    return tuple(
        lax.shift_left(lax.convert_element_type(words[2 * i], dtype), shift)
        | lax.convert_element_type(words[2 * i + 1], dtype)
        for i in range(num_streams)
    )
  elif bit_width == 32:
    return words
  else:
    return tuple(lax.convert_element_type(w, dtype) for w in words)


def _check_random_bits_order(bit_width: int, num_streams: int) -> None:
  if num_streams != 1:
    raise ValueError(
        f'random_bits with order= requires num_streams=1, got {num_streams}.')
  if bit_width != 32:
    raise NotImplementedError(
        'random_bits with order= only supports 32-bit output,'
        f' got {bit_width}.')


def _reshape_replicated(x: Array, shape: Shape) -> Array:
  rep = P() if core.get_cur_mesh_sharding().mesh._any_axis_explicit else None
  return lax.reshape(x, shape, out_sharding=rep)


def _reassemble(
    x: Array, axis_sizes: Sequence[tuple[int, int]], target: Shape
) -> Array:
  """Groups `x`'s dims by target axis, flattens each axis, and trims tails.

  `axis_sizes` lists `(target_axis, size)` for each axis of `x` from outer to
  inner; e.g. `[(0, g0), (1, g1), (0, b0), (1, b1)]` reshapes to
  `(g0, g1, b0, b1)`, transposes to `(g0, b0, g1, b1)`, flattens to
  `(g0 * b0, g1 * b1)`, and slices to `target`.
  """
  axes = range(len(target))
  x = _reshape_replicated(x, tuple(n for _, n in axis_sizes))
  perm = [i for ax in axes for i, (a, _) in enumerate(axis_sizes) if a == ax]
  padded = tuple(
      math.prod(n for a, n in axis_sizes if a == ax) for ax in axes)
  x = _reshape_replicated(x.transpose(perm), padded)
  return x[tuple(slice(d) for d in target)]


def _eval_stream(
    spec: rng_order.StreamSpec,
    key: Array,
    shape: Shape,
    order: rng_order.Tiled | Literal['unordered'],
    *,
    out_sharding: NamedSharding | None = None,
) -> Array:
  """Evaluates a block-seeded, sequentially stepped PRNG stream for one key."""
  tile_shape = spec.tile_shape
  tiled = (
      rng_order.Tiled(tuple(max(d, 1) for d in shape))
      if order == 'unordered' else order
  )
  if not tiled.valid_for(shape, tile_shape):
    raise ValueError(
        f'Invalid rng order {order!r} for shape {shape!r} and'
        f' tile_shape {tile_shape!r}.')

  explicit_out = (
      out_sharding
      if out_sharding is not None and out_sharding.mesh._any_axis_explicit
      else None
  )
  if 0 in shape:
    return jnp.zeros(shape, np.dtype('uint32'), out_sharding=explicit_out)

  # Prepend unit axes when rank < len(tile_shape) so a tile always covers the
  # trailing axes of `padded_block`.
  block = tiled.block
  loops = tiled.resolve_loops(tile_shape)
  num_draws = math.prod(trip for _, trip in loops)
  pad = max(0, len(tile_shape) - len(block))
  padded_block = (1,) * pad + block
  tile_axes = range(len(padded_block) - len(tile_shape), len(padded_block))
  draw_axes = [
      *((ax + pad, trip) for ax, trip in loops),
      *zip(tile_axes, tile_shape),
  ]

  def draw_block(*block_idx: Array) -> Array:
    block_key = reduce(
        spec.fold_in,
        (jnp.uint32(block_idx[ax]) for ax in tiled.fold_axes),
        key,
    )
    _, draws = lax_control_flow.scan(
        lambda state, _: spec.step(state),
        spec.seed(block_key), None, length=num_draws)
    if draws.shape[1:] != tile_shape or dtypes.dtype(draws) != np.uint32:
      raise TypeError(
          f'StreamSpec.step must return uint32{list(tile_shape)}, got'
          f' {draws.dtype}{list(draws.shape[1:])}.')
    return _reshape_replicated(
        _reassemble(draws, draw_axes, padded_block), block)

  if shape:
    grid = tuple((d + b - 1) // b for d, b in zip(shape, block))
    flat_idxs = jnp.arange(math.prod(grid), dtype=np.uint32)
    blocks = api.vmap(draw_block)(*jnp.unravel_index(flat_idxs, grid))
    out = _reassemble(blocks, [*enumerate(grid), *enumerate(block)], shape)
  else:
    out = draw_block()

  if explicit_out is not None and not explicit_out.is_fully_replicated:
    from jax._src.pjit import reshard  # pytype: disable=import-error
    out = reshard(out, explicit_out)
  return out


def _call_impl_random_bits(
    impl: PRNGImpl,
    key: Array,
    bit_width: int,
    shape: Shape,
    num_streams: int,
    *,
    out_sharding: NamedSharding | None = None,
    order: rng_order.Order = None,
) -> tuple[Array, ...]:
  if order is not None:
    _check_random_bits_order(bit_width, num_streams)
    spec = rng_order.get_stream(impl.name)
    if spec is None:
      raise NotImplementedError(
          f'PRNG impl {impl.name!r} has no registered rng_order stream.')
    return (_eval_stream(spec, key, shape, order, out_sharding=out_sharding),)
  if num_streams == 1:
    if impl.supports_out_sharding:
      return (
          impl.random_bits(key, bit_width, shape, out_sharding=out_sharding),)
    if out_sharding is not None and not out_sharding.is_fully_replicated:
      raise NotImplementedError(
          f'out_sharding is not supported for PRNG {impl.name!r}.')
    return (impl.random_bits(key, bit_width, shape),)
  return _raw_bits_to_random_bits(
      impl, key, bit_width, shape, num_streams, out_sharding=out_sharding)


def random_bits(
    keys, bit_width: int, shape: Sequence[int], num_streams: int = 1,
    out_sharding: NamedSharding | P | None = None,
    *,
    order: rng_order.Order = None,
) -> tuple[Array, ...]:
  if isinstance(num_streams, bool) or num_streams not in (1, 2, 4):
    raise ValueError(f"num_streams must be 1, 2, or 4, got {num_streams}")
  order = rng_order.normalize_order(order)
  if order is not None:
    _check_random_bits_order(bit_width, num_streams)
  out_sharding = canonicalize_sharding(out_sharding, 'random_bits')
  order_kw = {} if order is None else {'order': order}
  return tuple(random_bits_p.bind(
      keys, bit_width=bit_width, shape=shape, num_streams=num_streams,
      out_sharding=out_sharding, **order_kw))

random_bits_p = core.Primitive('random_bits')
random_bits_p.multiple_results = True
ad.defjvp_zero(random_bits_p)


def _random_bits_batcher(
    axis_data, batched_args, batch_dims, *, bit_width, shape, num_streams,
    out_sharding, order=None
):
  keys, = batched_args
  bd, = batch_dims
  if bd is not None and out_sharding is not None:
    out_sharding = batching.get_sharding_for_vmap(axis_data, out_sharding, bd)
  order_kw = {} if order is None else {'order': order}
  out = random_bits_p.bind(
      keys, bit_width=bit_width, shape=shape, num_streams=num_streams,
      out_sharding=out_sharding, **order_kw)
  return out, [bd] * len(out)

batching.fancy_primitive_batchers[random_bits_p] = _random_bits_batcher


@random_bits_p.def_abstract_eval
def random_bits_abstract_eval(
    keys_aval, *, bit_width, shape, num_streams, out_sharding, order=None
):
  if order is not None:
    _check_random_bits_order(bit_width, num_streams)
    spec = rng_order.get_stream(keys_aval.dtype._impl.name)
    if (
        spec is not None
        and order != 'unordered'
        and not order.valid_for(shape, spec.tile_shape)
    ):
      raise ValueError(
          f'Invalid rng order {order!r} for shape {shape!r} and'
          f' tile_shape {spec.tile_shape!r}.')
  out_shape = (*keys_aval.shape, *shape)
  out_dtype = dtypes.dtype(f'uint{bit_width}')
  sharding = resolve_random_sharding(
      random_bits_p, _random_split_sharding_rule, keys_aval,
      shape=shape, out_sharding=out_sharding)
  out_aval = core.ShapedArray(
      out_shape, out_dtype, sharding=sharding, manual_axis_type=keys_aval.mat)
  return (out_aval,) * num_streams


@random_bits_p.def_impl
def random_bits_impl(
    keys, *, bit_width, shape, num_streams, out_sharding, order=None
):
  if out_sharding is not None:
    order_kw = {} if order is None else {'order': order}
    return dispatch.apply_primitive(
        random_bits_p, keys, bit_width=bit_width, shape=shape,
        num_streams=num_streams, out_sharding=out_sharding, **order_kw)
  return random_bits_impl_base(keys._impl, keys._base_array, keys.ndim,
                               bit_width=bit_width, shape=shape,
                               num_streams=num_streams, order=order)


def random_bits_impl_base(impl, base_arr, keys_ndim, *, bit_width, shape,
                          num_streams=1, order=None):
  bits = iterated_vmap_unary(
      keys_ndim,
      lambda k: _call_impl_random_bits(
          impl, k, bit_width, shape, num_streams, order=order))
  return bits(base_arr)


def random_bits_lowering(
    ctx, keys, *, bit_width, shape, num_streams, out_sharding, order=None
):
  aval, = ctx.avals_in
  out_aval, *_ = ctx.avals_out
  impl = aval.dtype._impl
  out_s = out_aval.sharding
  trail_s = NamedSharding(out_s.mesh, P(*out_s.spec.partitions[aval.ndim:]))
  bits = iterated_vmap_unary(
      aval.ndim,
      lambda k: _call_impl_random_bits(
          impl, k, bit_width, shape, num_streams, out_sharding=trail_s,
          order=order))
  bits_lowering = mlir.lower_fun(bits, multiple_results=True)
  phys_in = core.physical_aval(aval).update(manual_axis_type=core.empty_mat)
  return mlir.delegate_lowering(
      ctx, bits_lowering, keys, avals_in=[phys_in])

mlir.register_lowering(
    random_bits_p, random_bits_lowering,
    shard_map_collective_rule=lambda *_, **__: None
)


# The following wrap/unwrap primitives are at least a stopgap for
# backwards compatibility, namely when `config.jax_enable_custom_prng`
# is False. We need to convert key arrays to and from underlying
# uint32 base array, and we may need to do so under a jit. For
# example, we want to support:
#
#   keys = jax.jit(random.split)(key)
#
# where `key` and `keys` are both acceptably old-style uint32 arrays
# so long as enable_custom_prng is False. The way we handle this is
# that `random.split` adapts the input/output by converting to/from
# key arrays across its call to `random_split`. So we rely on these
# wrap/unwrap casting primitives to allow that conversion under jit.
#
# We may want to keep both around for testing and debugging escape
# hatches. We can rename them `unsafe` for emphasis, and/or issue a
# warning on entry to the traceable.
#
# TODO(frostig): Consider removal once we always enable_custom_prng.

def random_wrap(base_arr, *, impl):
  _check_prng_key_data(impl, base_arr)
  return random_wrap_p.bind(base_arr, impl=impl)

random_wrap_p = core.Primitive('random_wrap')
ad.defjvp_zero(random_wrap_p)

@random_wrap_p.def_abstract_eval
def random_wrap_abstract_eval(base_arr_aval, *, impl):
  shape = base_arr_shape_to_keys_shape(impl, base_arr_aval.shape)
  sharding = logical_sharding(shape, KeyTy(impl), base_arr_aval.sharding)
  return keys_shaped_array(impl, shape, sharding, base_arr_aval.mat)

@random_wrap_p.def_impl
def random_wrap_impl(base_arr, *, impl):
  return PRNGKeyArray(impl, base_arr)

def random_wrap_lowering(ctx, base_arr, *, impl):
  return [base_arr]

def random_wrap_batch_rule(batched_args, batch_dims, *, impl):
  x, = batched_args
  d, = batch_dims
  x = batching.bdim_at_front(x, d, 1)
  return random_wrap(x, impl=impl), 0

mlir.register_lowering(
    random_wrap_p, random_wrap_lowering,
    shard_map_collective_rule=lambda *_, **__: mlir.PartitioningRule()
)
batching.primitive_batchers[random_wrap_p] = random_wrap_batch_rule


def random_unwrap(keys):
  if not dtypes.issubdtype(keys.dtype, dtypes.prng_key):
    raise TypeError(f'random_unwrap takes key array operand, got {keys.dtype=}')
  return random_unwrap_p.bind(keys)

random_unwrap_p = core.Primitive('random_unwrap')
ad.defjvp_zero(random_unwrap_p)
batching.defvectorized(random_unwrap_p)

@random_unwrap_p.def_abstract_eval
def random_unwrap_abstract_eval(keys_aval):
  return core.physical_aval(keys_aval)

@random_unwrap_p.def_impl
def random_unwrap_impl(keys):
  return keys._base_array

def random_unwrap_lowering(ctx, keys):
  return [keys]

mlir.register_lowering(
    random_unwrap_p, random_unwrap_lowering,
    shard_map_collective_rule=lambda *_, **__: mlir.PartitioningRule()
)


def iota_2x32_shape(shape, *, out_sharding: NamedSharding | P | None = None):
  """Reshaped ``uint64`` iota, as two parallel ``uint32`` arrays.

  Setting aside representation, this function essentially computes the
  equivalent of::

    jax.lax.iota(dtype=np.uint64, size=math.prod(shape)).reshape(shape)

  However:

  * It returns two parallel ``uint32`` arrays instead of one
    ``uint64`` array. This renders it invariant under either setting of
    the system-wide ``jax_enable_x64`` configuration flag.

  * It lowers in a way that is partitionable under both automatic SPMD
    and explicit ``out_sharding``.

  For example::

    >>> import numpy as np
    >>> from jax import lax
    >>> from jax._src.random import prng

    >>> prng.iota_2x32_shape((3, 4))
    [Array([[0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0]], dtype=uint32),
     Array([[ 0,  1,  2,  3],
            [ 4,  5,  6,  7],
            [ 8,  9, 10, 11]], dtype=uint32)]

    >>> def reshaped_iota(shape):
    ...   return lax.iota(size=math.prod(shape), dtype=np.uint32).reshape(shape)
    ...
    >>> reshaped_iota((3, 4))
    Array([[ 0,  1,  2,  3],
           [ 4,  5,  6,  7],
           [ 8,  9, 10, 11]], dtype=uint32)

  Args:
    shape: the output shape
    out_sharding: optional output sharding

  Returns:
    A pair of ``uint32`` arrays ``(counts_hi, counts_lo)``, both of
    shape ``shape``, representing the higher-order and lower-order 32
    bits of the 64 bit unsigned iota.
  """
  out_sharding = canonicalize_sharding(out_sharding, 'iota_2x32_shape')
  if len(shape) == 0:
    return (jnp.zeros((), np.dtype('uint32'), out_sharding=out_sharding),) * 2
  return iota_2x32_shape_p.bind(shape=shape, out_sharding=out_sharding)

iota_2x32_shape_p = core.Primitive('iota_2x32_shape')
iota_2x32_shape_p.multiple_results = True
iota_2x32_shape_p.def_impl(partial(dispatch.apply_primitive, iota_2x32_shape_p))

@iota_2x32_shape_p.def_abstract_eval
def iota_2x32_shape_abstract_eval(*, shape, out_sharding):
  sharding = (
      core.get_cur_mesh_sharding() if out_sharding is None else out_sharding
  )
  lax.lax_utils.call_ur_rule(iota_2x32_shape_p, None, sharding, None)
  return (core.ShapedArray(shape, np.dtype('uint32'), sharding=sharding),) * 2

def bcast_iotas_to_reshaped_iota(
    add: Callable[[ir.Value, ir.Value], ir.Value],
    mul: Callable[[core.DimSize, ir.Value], ir.Value],
    shape: core.Shape,
    iotas: Sequence[ir.Value]) -> ir.Value:
  strides: core.Shape = (*(np.cumprod(shape[1:][::-1])[::-1]), 1)
  return reduce(add, [mul(s, i) for i, s in zip(iotas, strides)])

def iota_2x32_shape_lowering(ctx, *, shape, out_sharding):
  aval_out, _ = ctx.avals_out
  aval_u64 = aval_out.update(dtype=np.dtype('uint64'))

  def _add(x: ir.Value, y: ir.Value) -> ir.Value:
    return mlir.hlo.add(x, y)

  def _mul(x: core.DimSize, y: ir.Value) -> ir.Value:
    if core.is_constant_dim(x):
      x_const = mlir.ir_constant(np.array(x, np.dtype('uint64')))
    else:
      x_shape, = mlir.eval_dynamic_shape(ctx, (x,))
      x_const = hlo.convert(
          ir.RankedTensorType.get(
              [],
              mlir.dtype_to_ir_type(np.dtype('uint64'))), x_shape)  # pyrefly: ignore[bad-argument-type]
    x_bcast = mlir.broadcast_in_dim(ctx, x_const, aval_u64,
                                    broadcast_dimensions=[])
    x_bcast = mlir.lower_with_sharding_in_types(ctx, x_bcast, aval_u64)
    return mlir.hlo.multiply(x_bcast, y)

  assert len(shape) > 0

  iotas = [mlir.lower_with_sharding_in_types(
               ctx, mlir.iota(ctx, aval_u64, dimension=dimension), aval_u64)
           for dimension in range(len(shape))]
  counts = bcast_iotas_to_reshaped_iota(_add, _mul, shape, iotas)
  counts = mlir.lower_with_sharding_in_types(ctx, counts, aval_u64)
  shift = mlir.ir_constant(np.array(32, np.dtype('uint64')))
  shift = mlir.broadcast_in_dim(ctx, shift, aval_u64,
                                broadcast_dimensions=[])
  counts_shifted = mlir.hlo.shift_right_logical(counts, shift)
  result_type = mlir.aval_to_ir_type(ctx.module_context, aval_out)
  counts_lo = mlir.hlo.convert(result_type, counts)
  counts_hi = mlir.hlo.convert(result_type, counts_shifted)
  return (
      mlir.lower_with_sharding_in_types(ctx, counts_hi, aval_out),
      mlir.lower_with_sharding_in_types(ctx, counts_lo, aval_out),
  )


def _add_2x32(
    a_hi: ArrayLike, a_lo: ArrayLike, b_hi: ArrayLike, b_lo: ArrayLike
) -> tuple[Array, Array]:
  lo = lax.add(a_lo, b_lo)
  carry = lax.convert_element_type(lax.lt(lo, a_lo), np.uint32)
  hi = lax.add(lax.add(a_hi, b_hi), carry)
  return hi, lo


def _mulhi_u32_const(a: ArrayLike, c: int) -> Array:
  # High 32 bits of `a * c` from 16-bit limbs. Avoids `lax.mulhi`, whose
  # `chlo.mulhi` lowering older PJRT plugins cannot compile.
  c0, c1 = np.uint32(c & 0xFFFF), np.uint32(c >> 16)
  a0 = lax.bitwise_and(a, np.uint32(0xFFFF))
  a1 = lax.shift_right_logical(a, np.uint32(16))
  p00, p01 = lax.mul(a0, c0), lax.mul(a0, c1)
  p10, p11 = lax.mul(a1, c0), lax.mul(a1, c1)
  lo16 = lambda x: lax.bitwise_and(x, np.uint32(0xFFFF))
  hi16 = lambda x: lax.shift_right_logical(x, np.uint32(16))
  mid = lax.add(lax.add(hi16(p00), lo16(p01)), lo16(p10))
  return lax.add(lax.add(lax.add(p11, hi16(p01)), hi16(p10)), hi16(mid))


def _mul_2x32_const(
    a_hi: ArrayLike, a_lo: ArrayLike, c: int
) -> tuple[Array, Array]:
  c &= (1 << 64) - 1
  c_lo = np.uint32(c & 0xFFFFFFFF)
  c_hi = np.uint32(c >> 32)
  lo = lax.mul(a_lo, c_lo)
  hi = lax.add(_mulhi_u32_const(a_lo, int(c_lo)), lax.mul(a_hi, c_lo))
  if c_hi != 0:
    hi = lax.add(hi, lax.mul(a_lo, c_hi))
  return hi, lo


def _per_shard_iota_2x32(
    local_shape: Shape, global_shape: Shape,
    shard_indices: Sequence[Array | None],
) -> list[Array]:
  terms = []
  for d, (local_d, shard_idx) in enumerate(zip(local_shape, shard_indices)):
    stride_d = math.prod(global_shape[d + 1:])
    if local_d < (1 << 32):
      i_hi = lax.full((local_d,), 0, np.uint32)
      i_lo = lax.iota(np.uint32, local_d)
    else:
      i_hi, i_lo = iota_2x32_shape_p.bind(shape=(local_d,), out_sharding=None)
    if shard_idx is not None:
      idx_u32 = lax.convert_element_type(shard_idx, np.uint32)
      start_hi, start_lo = _mul_2x32_const(np.uint32(0), idx_u32, local_d)
      i_hi, i_lo = _add_2x32(i_hi, i_lo, start_hi, start_lo)
    t_hi, t_lo = _mul_2x32_const(i_hi, i_lo, stride_d)
    terms.append((lax.broadcast_in_dim(t_hi, local_shape, (d,)),
                  lax.broadcast_in_dim(t_lo, local_shape, (d,))))
  return list(reduce(lambda a, b: _add_2x32(*a, *b), terms))


def _iota_2x32_shape_collective_rule(
    in_avals, out_avals, *, shape, out_sharding
):
  del in_avals, out_sharding
  out_aval, _ = out_avals
  parts = out_aval.sharding.spec.partitions
  if all(p is None for p in parts):
    return mlir.PartitioningRule(
        per_shard_params={'shape': shape, 'out_sharding': None})
  local_shape = out_aval.sharding.shard_shape(shape)
  def out_collective(_):
    shard_indices = [
        None if p is None else parallel.axis_index(p) for p in parts]
    return _per_shard_iota_2x32(local_shape, shape, shard_indices)
  # Dummy 0-size per-shard op; `out_collective` computes the local counters.
  return mlir.PartitioningRule(
      per_shard_params={'shape': (0,), 'out_sharding': None},
      out_collective=out_collective)


mlir.register_lowering(
    iota_2x32_shape_p, iota_2x32_shape_lowering,
    shard_map_collective_rule=_iota_2x32_shape_collective_rule)
