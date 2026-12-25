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

# Primitive dispatch and jit dispatch.
from __future__ import annotations

import atexit
from collections.abc import Sequence
import dataclasses
from functools import partial
import itertools
import logging
import threading
import time
from typing import Any

from jax._src import api
from jax._src import array
from jax._src import basearray
from jax._src import config
from jax._src import core
from jax._src import dtypes
from jax._src import literals
from jax._src import pjit
from jax._src import traceback_util
from jax._src import util

from jax._src import xla_bridge as xb
from jax._src.abstract_arrays import array_types
from jax._src.interpreters import ad
from jax._src.interpreters import batching
from jax._src.interpreters import mlir
from jax._src.interpreters import partial_eval
from jax._src.interpreters import pxla
from jax._src.api_util import InternalFloatingPointError
from jax._src.layout import Layout, Format, get_layout_for_vmap
from jax._src.lib import _jax
from jax._src.lib import xla_client as xc
from jax._src.mesh import AbstractMesh, Mesh, get_abstract_mesh
from jax._src.monitoring import record_scalar, record_event_duration_secs, record_event_time_span
from jax._src.partition_spec import PartitionSpec, UnreducedKind
from jax._src.sharding import Sharding
from jax._src.sharding_impls import (
    NamedSharding, make_single_device_sharding, GSPMDSharding)
from jax._src.stages import SourceInfo
import numpy as np


JAXPR_TRACE_EVENT = "/jax/core/compile/jaxpr_trace_duration"
JAXPR_TO_MLIR_MODULE_EVENT = "/jax/core/compile/jaxpr_to_mlir_module_duration"
BACKEND_COMPILE_EVENT = "/jax/core/compile/backend_compile_duration"

traceback_util.register_exclusion(__file__)

Backend = _jax.Client
Device = xc.Device
ArrayCopySemantics = xc.ArrayCopySemantics

CompileOptions = xc.CompileOptions

map, unsafe_map = util.safe_map, map
zip, unsafe_zip = util.safe_zip, zip

logger = logging.getLogger(__name__)

# This flag is set on exit; no logging should be attempted
_on_exit = False

### op-by-op execution

def apply_primitive(prim, *args, **params):
  """Impl rule that compiles and runs a single primitive 'prim' using XLA."""
  fun = xla_primitive_callable(prim, **params)
  # TODO(yashkatariya): Investigate adding is_primitive to jit and never
  # triggering the disable jit path instead of messing around with it here.
  prev = config.disable_jit.swap_local(False)
  try:
    outs = fun(*args)
  finally:
    config.disable_jit.set_local(prev)
  return outs

# TODO(necula): this cache will contain strong references to all
# Jaxprs in `params` (for higher-order primitives).
# This is not immediately fixable by using
# util.multi_weakref_lru_cache, because the `params` (including the Jaxpr)
# are closed over in the `prim_fun` lambda. Leaving this fix for a later PR.
@util.cache()
def xla_primitive_callable(prim: core.Primitive, **params):
  util.test_event("xla_primitive_callable_cache_miss")
  def prim_fun(*args):
    with config.eager_constant_folding(False):
      return prim.bind(*args, **params)
  prim_fun.__name__ = prim.name
  prim_fun.__qualname__ = prim.name
  prim_fun._apply_primitive = True  # pyrefly: ignore[missing-attribute]
  return api.jit(prim_fun)


def simple_impl(prim):
  prim.def_impl(partial(apply_primitive, prim))

RuntimeToken = Any

class RuntimeTokenSet(threading.local):
  """See docstring for effects.py module for the calling convention for tokens."""

  # For each ordered effect, the token returned by the last dispatched
  # computation, sharded over the devices in that computation.
  current_tokens: dict[core.Effect, core.Token]

  # For each addressable DeviceList, the runtime token returned by the last
  # dispatched computation on those devices.
  output_runtime_tokens: dict[xc.DeviceList, RuntimeToken]

  def __init__(self):
    self.current_tokens = {}
    self.output_runtime_tokens = {}

  def get_token_input(
      self, eff: core.Effect, devices: xc.DeviceList
  ) -> core.Token:
    tok = self.current_tokens.get(eff, np.zeros(0, np.bool_))

    def _shard_new_token(tok):
      # We only use replicated sharding for the first time when the token for
      # the order effect hasn't been created.
      s = GSPMDSharding.get_replicated(devices)
      sharded_tok = core.Token(
          pxla.shard_args(
              [s], [None], [xc.ArrayCopySemantics.REUSE_INPUT], [tok]
          )[0]
      )
      self.current_tokens[eff] = sharded_tok
      return sharded_tok

    if isinstance(tok, core.Token):
      # The order of devices may change, so we need to reshard if necessary.
      # TODO(yueshengys): This might still be buggy in a multi-process SPMD
      # scenario. Revise the logic later. A distributed shutdown barrier inside
      # the XLA program may be needed.
      try:
        return api.device_put(
            tok,
            NamedSharding(Mesh(np.array(devices), 'x'), PartitionSpec('x')),
        )
      except _jax.JaxRuntimeError:
        # This exception here indicates that, in attempting to reshard the
        # token from the previous computation, we ran `tok.block_until_ready()`
        # (in `_token_shard_arg`), which raised an exception.  Thus, the
        # previous computation failed -- for example, by raising an exception
        # in a callback.
        #
        # Because the previous computation has completed, it is safe to create
        # a new token.
        _shard_new_token(np.zeros(0, np.bool_))
        raise

    return _shard_new_token(tok)

  def set_token_result(self, eff: core.Effect, token: core.Token):
    self.current_tokens[eff] = token

  def set_output_runtime_token(
      self, device_list: xc.DeviceList, token: RuntimeToken
  ):
    # Computations on each device are totally ordered, so a newer token for the
    # same device_list supersedes the previous one. Distinct overlapping lists
    # retain separate entries until block_until_ready().
    self.output_runtime_tokens[device_list] = token

  def clear(self):
    self.current_tokens = {}
    self.output_runtime_tokens = {}

  def block_until_ready(self):
    exceptions = []
    seen = []
    for eff, token in itertools.chain(self.current_tokens.items(),
                                      self.output_runtime_tokens.items()):
      try:
        token.block_until_ready()
      except _jax.JaxRuntimeError as e:
        key = (type(e), e.args)
        if not key in seen:
          seen.append(key)
          exceptions.append(e)

    self.clear()

    if exceptions:
      if len(exceptions) == 1:
        raise exceptions[0]
      raise ExceptionGroup(
          'One or more previous effectful computations failed.',
          tuple(exceptions)
      )

runtime_tokens: RuntimeTokenSet = RuntimeTokenSet()

@atexit.register
def wait_for_tokens():
  runtime_tokens.block_until_ready()


class LogElapsedTimeContextManager:
  __slots__ = ['fmt', 'fun_name', 'event', 'start_time']

  def __init__(self, fmt: str, fun_name: str, event: str | None = None):
    self.fmt = fmt
    self.fun_name = fun_name
    self.event = event

  def __enter__(self):
    self.start_time = time.time()
    if self.event is not None:
      record_scalar(
          self.event, self.start_time, fun_name=self.fun_name
      )

  def __exit__(self, exc_type, exc_value, traceback):
    if _on_exit:
      return

    end_time = time.time()
    elapsed_time = end_time - self.start_time
    log_priority = logging.WARNING if config.log_compiles.value else logging.DEBUG
    if logger.isEnabledFor(log_priority):
      logger.log(log_priority, self.fmt.format(
          fun_name=self.fun_name, elapsed_time=elapsed_time))
    if self.event is not None:
      record_event_duration_secs(
          self.event, elapsed_time, fun_name=self.fun_name
      )
      record_event_time_span(
          self.event, self.start_time, end_time, fun_name=self.fun_name
      )

log_elapsed_time = LogElapsedTimeContextManager


def should_tuple_args(num_args: int, platform: str) -> bool:
  # CPU and GPU do not need tuples as they use host-side data structures that
  # do not have small bounds.
  # TPU only needs a tuple for very long lists
  if platform == "tpu":
    return num_args > 2000
  else:
    return False

def jaxpr_has_primitive(jaxpr: core.Jaxpr, prim_name: str) -> bool:
  """Whether there is a primitive given by user anywhere inside a Jaxpr."""
  for eqn in jaxpr.eqns:
    if prim_name in eqn.primitive.name:
      return True
  for subjaxpr in core.subjaxprs(jaxpr):
    if jaxpr_has_primitive(subjaxpr, prim_name):
      return True
  return False


# Use this registry with caution. It will void the guarantee that lowering to
# stablehlo is oblivious of physical devices.
prim_requires_devices_during_lowering: set[core.Primitive] = set()

@util.weakref_lru_cache
def jaxpr_has_prim_requiring_devices(jaxpr: core.Jaxpr) -> bool:
  for eqn in jaxpr.eqns:
    if eqn.primitive in prim_requires_devices_during_lowering:
      return True
  for subjaxpr in core.subjaxprs(jaxpr):
    if jaxpr_has_prim_requiring_devices(subjaxpr):
      return True
  return False


@util.weakref_lru_cache
def get_intermediate_shardings(
    jaxpr: core.Jaxpr) -> Sequence[tuple[Sharding, SourceInfo]]:
  from jax._src import shard_map  # pyrefly: ignore[missing-module-attribute]

  out = []
  for eqn in jaxpr.eqns:
    if eqn.primitive is pjit.sharding_constraint_p:
      s = eqn.params['sharding']
      if isinstance(s, NamedSharding) and isinstance(s.mesh, AbstractMesh):
        continue
      source_info = SourceInfo(eqn.source_info, eqn.primitive.name)
      out.append((s, source_info))
    elif eqn.primitive is pjit.jit_p:
      source_info = SourceInfo(eqn.source_info, eqn.primitive.name)
      out.extend((i, source_info) for i in eqn.params['in_shardings'])
      out.extend((o, source_info) for o in eqn.params['out_shardings'])
    elif eqn.primitive is shard_map.shard_map_p:
      mesh = eqn.params['mesh']
      if isinstance(mesh, AbstractMesh):
        continue
      source_info = SourceInfo(eqn.source_info, eqn.primitive.name)
      out.extend((NamedSharding(mesh, spec), source_info)
                 for spec in [*eqn.params['in_specs'], *eqn.params['out_specs']])
    elif eqn.primitive is device_put_p:
      source_info = SourceInfo(eqn.source_info, eqn.primitive.name)
      out.extend((s, source_info) for s in eqn.params['devices']
                 if isinstance(s, Sharding) and s.memory_kind is not None)
  for subjaxpr in core.subjaxprs(jaxpr):
    out.extend(get_intermediate_shardings(subjaxpr))
  return out


def check_arg(arg: Any):
  if not core.valid_jaxtype(arg):
    raise TypeError(f"Argument '{arg}' of type {type(arg)} is not a valid "
                    "JAX type.")


def needs_check_special() -> bool:
  return config.debug_infs.value or config.debug_nans.value

def check_special(name: str, bufs: Sequence[basearray.Array]) -> None:
  if needs_check_special():
    for buf in bufs:
      _check_special(name, buf.dtype, buf)


def check_special_array(name: str, arr: array.ArrayImpl) -> array.ArrayImpl:
  if needs_check_special():
    if dtypes.issubdtype(arr.dtype, np.inexact):
      for buf in arr._arrays:
        _check_special(name, buf.dtype, buf)
  return arr


def _check_special(name: str, dtype: np.dtype, buf: basearray.Array) -> None:
  if dtypes.issubdtype(dtype, np.inexact):
    if config.debug_nans.value and np.any(np.isnan(np.asarray(buf))):
      raise InternalFloatingPointError(name, "nan")
    if config.debug_infs.value and np.any(np.isinf(np.asarray(buf))):
      raise InternalFloatingPointError(name, "inf")

def _device_put_reshard(x): return x


@util.cache(max_size=2048, trace_context_in_key=False)
def _cached_logical_device_ids(
    inp_device_list: xc.DeviceList,
    target_device_list: xc.DeviceList
) -> tuple[int, ...]:
  device_to_index = {d: i for i, d in enumerate(target_device_list)}
  return tuple(device_to_index[d] for d in inp_device_list)


def _different_device_order_reshard(
    x: array.ArrayImpl, target_sharding: NamedSharding, copy: ArrayCopySemantics
) -> array.ArrayImpl:
  x._check_if_deleted()
  inp_sharding = x.sharding
  assert isinstance(inp_sharding, NamedSharding)

  inp_device_list = inp_sharding._device_assignment
  target_device_list = target_sharding._device_assignment

  donate_argnums = 0 if copy == ArrayCopySemantics.DONATE_INPUT else None
  if inp_device_list == target_device_list:
    return api.jit(_device_put_reshard, out_shardings=target_sharding,
                   donate_argnums=donate_argnums)(x)

  if inp_sharding.is_fully_replicated:
    logical_device_ids = None
  else:
    logical_device_ids = _cached_logical_device_ids(
        inp_device_list, target_device_list,
    )

  new_mesh = Mesh(
      target_sharding.mesh.devices.reshape(inp_sharding.mesh.axis_sizes),
      inp_sharding.mesh.axis_names)
  new_s = NamedSharding(
      new_mesh, inp_sharding.spec, memory_kind=target_sharding.memory_kind,
      _logical_device_ids=logical_device_ids)
  new_x = xc.reorder_shards(x, new_s, ArrayCopySemantics.REUSE_INPUT)
  return api.jit(_device_put_reshard, out_shardings=target_sharding,
                donate_argnums=donate_argnums)(new_x)


@util.cache(max_size=2048, trace_context_in_key=False)
def _is_supported_cross_host_transfer(ndim, src_sharding, dst_sharding):
  """Returns True if src->dst is a supported cross-host transfer."""
  if (src_sharding._device_assignment.device_kind !=
      dst_sharding._device_assignment.device_kind):
    return False
  if (src_sharding._to_xla_hlo_sharding(ndim) !=
      dst_sharding._to_xla_hlo_sharding(ndim)):
    return False
  # This check excludes the case where the source and destination shardings
  # have the same process index sets but there are shards that require
  # cross-host transfers. This case is supportable but expensive to check for.
  different_process_inds = (
      src_sharding._device_assignment.process_indices !=
      dst_sharding._device_assignment.process_indices)
  backend = xb.get_backend()
  # If a cross-host device transfer is requested but the backend does not
  # support it, then the user must set the flags to enable DCN-based transfers.
  if (different_process_inds and
      (xb.FORCE_DCN_CROSS_HOST_TRANSFERS.value
      or not getattr(backend, "supports_cross_host_transfers", False)) and
      not xb.CROSS_HOST_TRANSFER_SOCKET_ADDRESS.value):
    if xb.FORCE_DCN_CROSS_HOST_TRANSFERS.value:
      msg = ("DCN-based cross-host transfers were requested with the "
             "jax_force_dcn_cross_host_transfers flag.")
    else:
      msg = (f"The backend ({backend.platform}, {backend.platform_version}) "
             "does not support cross-host device transfers.")
    raise ValueError(
        f"{msg} Please set jax_cross_host_transfer_socket_address and "
        "(optionally) jax_cross_host_transport_addresses flags to enable "
        "DCN-based cross host device transfers.")
  return different_process_inds

@dataclasses.dataclass(frozen=True, slots=True)
class _DeferredShardArg:
  """Deferred call to `pxla.shard_args`.

  Per-array impls return this object instead of a result array to indicate a
  deferred `shard_args` call. `_batched_device_put_impl` then batches all
  `_DeferredShardArg` objects into a single `shard_args` call.
  """

  x: Any
  s: Sharding
  aval: core.AbstractValue
  committed: bool
  copy_semantics: ArrayCopySemantics

  def result_handler(self, shard_arg_result):
    if self.aval.is_high:
      lo_aval, = self.aval.lo_ty()
      out = pxla.global_aval_to_result_handler(
          lo_aval, self.s, self.committed)(shard_arg_result)
      return self.aval.raise_val(out)
    return pxla.global_aval_to_result_handler(
        self.aval, self.s, self.committed)(shard_arg_result)


@dataclasses.dataclass(frozen=True, slots=True)
class _DeferredCrossHostTransferArg:
  """Deferred call to `xc.batched_copy_array_to_devices_with_sharding` for
  cross-host data transfers.

  Per-array impls return this object instead of a result array to indicate a
  deferred `batched_copy_array_to_devices_with_sharding` call for a cross-host
  data transfer. `_batched_device_put_impl` then batches all
  `_DeferredCrossHostTransferArg` objects into a single
  `_batched_device_put_impl` call.

  For any _DeferredCrossHostTransferArg, _is_supported_cross_host_transfer(
  x.ndim, x.sharding, dst_sharding) == True.
  """

  x: array.ArrayImpl
  dst_sharding: Sharding
  copy_semantics: ArrayCopySemantics


def _device_put_host_with_layout(
    x: Any,
    aval: core.ShapedArray,
    s: Sharding,
    dll: Layout,
    copy: ArrayCopySemantics,
) -> Any:
  if (not isinstance(x, (np.ndarray, np.generic, int, float, complex)) or
      aval.dtype == dtypes.float0 or
      (isinstance(s, NamedSharding) and s.spec.unreduced)):
    return None
  devices = s._addressable_device_assignment
  shards = ([x] * len(devices)
            if s.is_fully_replicated or not isinstance(x, np.ndarray) else
            [x[idx] for idx in
             s.addressable_devices_indices_map(aval.shape).values()])
  try:
    return xc.batched_device_put(
        update_dp_aval(aval, s), s, shards, list(devices), True,
        copy == ArrayCopySemantics.ALWAYS_COPY,
        layout=dll._to_xla_layout(aval.dtype))
  except _jax.JaxRuntimeError as e:
    if (e.args and isinstance(e.args[0], str) and
        e.args[0].startswith("UNIMPLEMENTED")):
      return None
    raise


def _device_put_sharding_impl(
    x: Any,
    aval: core.ShapedArray,
    device: Device | Sharding | None,
    copy: ArrayCopySemantics,
):
  from jax.experimental import multihost_utils  # pyrefly: ignore[missing-import]

  # Use a dynamic type, because the static type depends on the value of
  # ``x_is_jax_array``.
  x_sharding: Any
  if isinstance(x, array.ArrayImpl):
    x_is_jax_array = True
    x_is_fully_addressable, x_sharding = x.is_fully_addressable, x.sharding
  else:
    x_is_jax_array = False
    x_is_fully_addressable, x_sharding = None, None

  if isinstance(device, Sharding):
    s = device
    s_is_fully_addressable = s.is_fully_addressable
    if (getattr(x, 'sharding', None) == s and getattr(x, '_committed', False)
        and copy == ArrayCopySemantics.REUSE_INPUT):
      return x

    if (isinstance(x, array.UnreducedArray) or
        (isinstance(s, NamedSharding) and s.spec.unreduced)):
      if (isinstance(s, NamedSharding) and s.spec.unreduced and
          s.spec.unreduced_kind != UnreducedKind.sum):
        raise NotImplementedError
      norm = lambda p: p._normalized_spec_for_aval(x.ndim)
      if (xb.process_count() == 1 and isinstance(x, array.UnreducedArray) and
          isinstance(s, NamedSharding) and
          norm(x.sharding.spec) == norm(s.spec) and
          x.sharding.mesh.shape_tuple == s.mesh.shape_tuple):
        lo_aval, = aval.lo_ty()
        lo_s = s.update(spec=lo_aval.sharding.spec)  # type:ignore
        return _DeferredShardArg(x._lo_val, lo_s, aval, True, copy)
      # TODO(mattjj,yashkatariya): handle donation
      return pjit.reshard(x, s)

    if (not s_is_fully_addressable and
        x_is_jax_array and not x_is_fully_addressable and
        s.device_set == x_sharding.device_set):
      assert isinstance(s, NamedSharding), s
      return _different_device_order_reshard(x, s, copy)

    if (s_is_fully_addressable and x_is_jax_array and
        x_is_fully_addressable and s.num_devices > 1 and
        s._device_assignment != x_sharding._device_assignment and
        s.device_set == x_sharding.device_set):
      assert isinstance(s, NamedSharding), s
      return _different_device_order_reshard(x, s, copy)

    if (x_is_jax_array and x._committed and xb.process_count() > 1
        and _is_supported_cross_host_transfer(x.ndim, x_sharding, s)):
      return _DeferredCrossHostTransferArg(x, s, copy)

    if not s_is_fully_addressable:
      # If both the source and target shardings are not fully addressable and
      # one of the above conditions has not been met, then assume that the user
      # is attempting a different device order reshard.
      if (x_is_jax_array and not x_is_fully_addressable
          and s.device_set != x_sharding.device_set):
        inp_ids = [d.id for d in x_sharding._device_assignment]
        inp_plat = x_sharding._device_assignment[0].platform.upper()
        target_ids = [d.id for d in s._device_assignment]
        target_plat = s._device_assignment[0].platform.upper()
        raise ValueError(
            "For a cross-host reshard in multi-controller JAX, input and target"
            " sharding should have the same set of devices. Got input's device"
            f" set ids: {inp_ids} on platform {inp_plat} and target sharding's"
            f" device set ids: {target_ids} on platform {target_plat}.\n\n"
            "There is experimental support for cross-host transfers with "
            "different device sets, when input/output shardings have the same "
            "indices and layouts, in the TFRT TPU runtime only.")

      if ((x_is_jax_array and not x._committed) or
          type(x) in array_types or type(x) in dtypes.python_scalar_types):
        # If all hosts participate in the sharding, assert that the input is the
        # same on all hosts. If some hosts have no addressable devices in the
        # sharding, bypass the check, since we can't easily distinguish between
        # these two cases: (1) the sharding contains the same subset of global
        # devices on all hosts (and hosts with no addressable devices in the
        # sharding do not transfer data) or (2) the sharding contains a
        # different subset of devices on each host. For (1), the input should be
        # the same on all hosts, but for (2) it need not be.
        # Skip cross-host equality check for string/bytes dtypes because
        # `multihost_utils.assert_equal` compiles a `jax.jit` function, which
        # rejects non-XLA dtypes.
        if xb.process_count() == len(
            s._device_assignment.process_indices
        ) and not dtypes.is_string_or_bytes_dtype(aval.dtype):
          multihost_utils.assert_equal(
              x, fail_message=(
                  f"{type(x)} passed to device_put is not the same on each"
                  " process. Make sure you are passing the same value of"
                  f" {type(x)} on each process."))
        return _DeferredShardArg(x, s, aval, True, copy)
      # TODO(yashkatariya,mattjj): Link to a doc about McJAX and jax.Array.
      raise ValueError(
          "device_put's second argument must be a Device or a Sharding which"
          f" represents addressable devices, but got {s}. Please pass device or"
          " Sharding which represents addressable devices.")
    return _DeferredShardArg(x, s, aval, True, copy)

  # Only `Device` exists below. `Sharding` instance is handled above.
  if x_is_jax_array:
    if not x_is_fully_addressable and not x_sharding.num_devices == 1:
      raise ValueError(
          "When the second argument to `device_put` is a Device, the first "
          "argument must be a fully addressable array or a non-addressable "
          "array with a single device sharding. Got value with devices "
          f"{x.devices()}")
    if device is None:
      if copy == ArrayCopySemantics.REUSE_INPUT:
        return x
      else:
        return _DeferredShardArg(x, x_sharding, aval, x.committed, copy)
    elif x_sharding.num_devices == 1:
      device = x_sharding._device_assignment[0] if device is None else device
      sharding = make_single_device_sharding(device)
      if not x._committed and not sharding.has_addressable_devices:
        # For uncommitted arrays in McJAX, each process has a local copy of the
        # array. If the destination sharding is not addressable, no data
        # transfer is needed, since the data was transferred in the process
        # in which the sharding is addressable.
        shards, devices = [], []
      else:
        shards, devices = [x], [device]
      if copy == ArrayCopySemantics.ALWAYS_COPY:
        return xc.batched_device_put(aval, sharding, shards, devices, True,
                                     True)
      return pxla.batched_device_put(aval, sharding, shards, devices)

  sh = make_single_device_sharding(pxla.get_default_device()
                                   if device is None else device)
  return _DeferredShardArg(x, sh, aval, device is not None, copy)


def _device_put_impl(
    x, *, device: Device | Sharding | Format | None,
    src: Device | Sharding | Format | None, copy: ArrayCopySemantics, aval):
  if aval is None:
    try:
      if isinstance(x, core.Tracer):
        raise TypeError(f"Argument '{x}' of type '{type(x)}' is not a valid JAX type")
      aval = core.typeof(x)
      aval = update_dp_aval(aval, device)
    except TypeError as err:
      raise TypeError(
          f"Argument '{x}' of type {type(x)} is not a valid JAX type") from err

  if isinstance(device, core.MemorySpace):
    return apply_primitive(device_put_p, x, devices=(device,), srcs=(src,),
                           copy_semantics=(copy,))[0]

  if isinstance(device, Format):
    l = device
    dll = l.layout
    x_dll = x.format.layout if hasattr(x, 'format') else None
    if dll is None and l.sharding is None:
      return _device_put_sharding_impl(x, aval, l.sharding, copy)
    if (not isinstance(l.sharding, Sharding) or
        not isinstance(dll, (Layout, type(None)))):
      raise ValueError(
          "sharding and layout in `Layout` instance should be"
          f" concrete. Got layout: {l} for input {aval.str_short()}")
    if (getattr(x, 'format', None) == l and getattr(x, '_committed', False) and
        copy == ArrayCopySemantics.REUSE_INPUT):
      return x
    if x_dll is None and dll is None:
      return _device_put_sharding_impl(x, aval, l.sharding, copy)
    if isinstance(dll, Layout):
      out = _device_put_host_with_layout(x, aval, l.sharding, dll, copy)
      if out is not None:
        return out
    return api.jit(
        _device_put_reshard,
        out_shardings=l,
        donate_argnums=(0 if copy == ArrayCopySemantics.DONATE_INPUT else None),
    )(x)

  return _device_put_sharding_impl(x, aval, device, copy)


def _batched_device_put_impl(
    *xs,
    devices: Sequence[Device | Sharding | Format | None],
    srcs: Sequence[Device | Sharding | Format | None],
    copy_semantics: Sequence[ArrayCopySemantics],
    dst_avals: Sequence[core.ShapedArray | None]):
  ys = []
  dsa_indices, dsa_xs, dsa_shardings, dsa_copy_semantics = [], [], [], []
  dca_indices, dca_xs, dca_shardings, dca_device_lists, dca_copy_semantics = \
    [], [], [], [], []

  for i, (x, device, src, cp, aval) in enumerate(
      zip(xs, devices, srcs, copy_semantics, dst_avals)):
    y = _device_put_impl(x, device=device, src=src, copy=cp, aval=aval)
    if isinstance(y, _DeferredShardArg):
      dsa_indices.append(i)
      dsa_xs.append(y.x)
      dsa_shardings.append(y.s)
      dsa_copy_semantics.append(y.copy_semantics)
    elif isinstance(y, _DeferredCrossHostTransferArg):
      dca_indices.append(i)
      dca_xs.append(y.x)
      dca_shardings.append(y.dst_sharding)
      dca_device_lists.append(y.dst_sharding._device_assignment)
      dca_copy_semantics.append(y.copy_semantics)
    ys.append(y)

  if dsa_xs:
    shard_arg_results = pxla.shard_args(dsa_shardings, [None] * len(dsa_xs),
                                        dsa_copy_semantics, dsa_xs)
    for i, shard_arg_result in zip(dsa_indices, shard_arg_results):
      assert isinstance(ys[i], _DeferredShardArg)
      ys[i] = ys[i].result_handler(shard_arg_result)
  if dca_xs:
    copy_array_results = xc.batched_copy_array_to_devices_with_sharding(
      dca_xs, dca_device_lists, dca_shardings, dca_copy_semantics)
    for i, copy_array_result in zip(dca_indices, copy_array_results):
      assert isinstance(ys[i], _DeferredCrossHostTransferArg)
      ys[i] = copy_array_result

  return ys

def batched_device_put_impl(
    *xs,
    devices: Sequence[Device | Sharding | Format | None],
    srcs: Sequence[Device | Sharding | Format | None],
    copy_semantics: Sequence[ArrayCopySemantics]):
  return _batched_device_put_impl(
      *xs, devices=devices, srcs=srcs, copy_semantics=copy_semantics,
      dst_avals=[None] * len(devices))


device_put_p = core.Primitive('device_put')
device_put_p.multiple_results = True
device_put_p.def_impl(batched_device_put_impl)


def _device_put_folding_rule(consts, params, out_avals):
  # We elide device_puts that do nothing; these can be generated by jnp.array,
  # for example.
  if (all(x is None for x in params["devices"])
      and all(isinstance(x, literals.TypedNdArray) for x in consts)
      and all(x == ArrayCopySemantics.REUSE_INPUT for x in params["copy_semantics"])):
    return consts
  return None

partial_eval.const_fold_rules[device_put_p] = _device_put_folding_rule


def update_dp_aval(aval, d):
  if not isinstance(aval, core.ShapedArray):
    return aval
  if isinstance(d, Sharding):
    aval = (aval.update(sharding=aval.sharding.update(mesh=d.mesh.abstract_mesh,
                                                      spec=d.spec))
            if isinstance(d, NamedSharding) else aval.update(sharding=None))
    if d.memory_kind is not None:
      aval = aval.update(memory_space=core.mem_kind_to_space(d.memory_kind))
    return aval
  elif isinstance(d, core.MemorySpace):
    return aval.update(memory_space=d)
  return aval

def _device_put_abstract_eval(*xs, devices, srcs, copy_semantics):
  return [update_dp_aval(x, d) for x, d in zip(xs, devices)]
device_put_p.def_abstract_eval(_device_put_abstract_eval)

def _device_put_is_high(*avals, devices, **__):
  return (any(a.is_high for a in avals) or
          any(isinstance(d, NamedSharding) and bool(d.spec.unreduced)
              for d in devices))
device_put_p.is_high = _device_put_is_high  # type: ignore[method-assign]

def _device_put_to_lojax(*hi_xs, devices, srcs, copy_semantics):
  outs = []
  for hi_x, d, src, cp in zip(hi_xs, devices, srcs, copy_semantics):
    if (core.typeof(hi_x).is_high and
        isinstance(d, NamedSharding) and d.spec.unreduced):
      outs.append(pjit.reshard(hi_x, d))
    else:
      lo_y, = device_put_p.bind(hi_x, devices=(d,), srcs=(src,),
                                copy_semantics=(cp,))
      outs.append(lo_y)
  return outs
device_put_p.to_lojax = _device_put_to_lojax  # type: ignore[method-assign]

def _device_put_transpose(cts, *args, devices, srcs, copy_semantics):
  results: list[Any | None] = [None] * len(cts)
  dp_cts = []
  for i, (ct, arg, device, src, cp) in enumerate(zip(
      cts, args, devices, srcs, copy_semantics)):
    if ad.is_undefined_primal(arg):
      if type(ct) is ad.Zero:
        results[i] = ad.Zero(arg.aval)
      else:
        dp_cts.append((i, ct, arg, device, src, cp))

  if dp_cts:
    indices, dp_ct, args, devices, srcs, copy_semantics = list(zip(*dp_cts))
    # TODO(yashkatariya): Maybe remove the special carve out for Host?
    srcs = tuple(a.aval.memory_space
                 if s is None and a.aval.memory_space == core.MemorySpace.Host
                 else s for s, a in zip(srcs, args))
    new_copy_semantics = []
    for cp in copy_semantics:
      if cp == ArrayCopySemantics.DONATE_INPUT:
        raise ValueError(
            "donate=True is not allowed during tranposition of device_put."
            " Please file an issue if you want this to be supported.")
      elif cp == ArrayCopySemantics.REUSE_INPUT:
        new_copy_semantics.append(ArrayCopySemantics.ALWAYS_COPY)
      else:
        assert cp == ArrayCopySemantics.ALWAYS_COPY
        new_copy_semantics.append(ArrayCopySemantics.ALWAYS_COPY)
    ys = device_put_p.bind(*dp_ct, devices=srcs, srcs=devices,
                           copy_semantics=tuple(new_copy_semantics))
    for i, y in zip(indices, ys):
      results[i] = y
  return results
ad.primitive_jvps[device_put_p] = partial(ad.linear_jvp, device_put_p)
ad.primitive_transposes[device_put_p] = _device_put_transpose

def _device_put_batcher_for_sharding(s, dim, axis_data):
  if isinstance(s, Format):
    layout = (get_layout_for_vmap(dim, s.layout)
              if isinstance(s.layout, Layout) else s.layout)
    return Format(layout, _device_put_batcher_for_sharding(
        s.sharding, dim, axis_data))
  if not isinstance(s, NamedSharding):
    return s
  spmd_name, mesh_axis = axis_data.spmd_name, axis_data.explicit_mesh_axis
  used = {n for ns in s.spec.partitions
          for n in (ns if isinstance(ns, tuple) else (ns,))}
  used |= s.spec.unreduced | s.spec.reduced
  if spmd_name is not None and set(spmd_name) & used:
    raise ValueError(f"vmap spmd_axis_name {spmd_name} cannot appear in "
                     f"device_put sharding spec, but got spec {s.spec}")
  if mesh_axis is not None and set(mesh_axis) & used:
    raise ValueError(f"vmapped away explicit mesh axis {mesh_axis} cannot "
                     "appear in device_put sharding spec, but got spec "
                     f"{s.spec}")
  # The target sharding of `device_put` determines the output aval, so the
  # batch dimension must carry the vmapped mesh axis in Explicit mode too
  # (unlike shard_map, whose body runs with that axis removed). Without a mesh
  # axis, use `None` instead of `UNCONSTRAINED` as `_pjit_batcher_for_sharding`
  # does, because eager `device_put` needs a concrete sharding.
  val = spmd_name if spmd_name is not None else mesh_axis
  # Not `pxla.batch_spec`: it rebuilds the spec and drops unreduced/reduced.
  partitions = s.spec.partitions
  partitions += (None,) * (dim - len(partitions))
  return s.update(spec=s.spec.update(
      partitions=util.tuple_insert(partitions, dim, val)))

def _device_put_batcher(axis_data, vals_in, dims_in, *, devices, srcs,
                        copy_semantics):
  mapped_batch_dims = [bd for bd in dims_in if bd is not None]
  assert not mapped_batch_dims or all(
      mapped_batch_dims[0] == bd for bd in mapped_batch_dims[1:]
  ), dims_in
  devices = tuple(_device_put_batcher_for_sharding(s, d, axis_data)
                  if d is not None else s for s, d in zip(devices, dims_in))
  srcs = tuple(_device_put_batcher_for_sharding(s, d, axis_data)
               if d is not None else s for s, d in zip(srcs, dims_in))
  outs = device_put_p.bind(*vals_in, devices=devices, srcs=srcs,
                           copy_semantics=copy_semantics)
  return outs, dims_in
batching.fancy_primitive_batchers[device_put_p] = _device_put_batcher

def _tpu_gpu_device_put_lowering(ctx, *xs, devices, srcs, copy_semantics):
  # TODO(yashkatariya): Maybe we should add the custom calls anyways if it's
  # being used inside jit? Atleast for now, this preserves the old behavior.
  if ctx.module_context.all_default_mem_kind:
    return xs
  def lower(x, device, aval, out_aval):
    if ((isinstance(device, Sharding) and device.memory_kind is not None) or
        isinstance(device, core.MemorySpace)):
      if isinstance(device, Sharding):
        x = mlir.wrap_with_sharding_op(
            ctx, x, out_aval,
            device._to_sdy_sharding(aval.ndim))
      mem_kind = (core.mem_space_to_kind(device)
                  if isinstance(device, core.MemorySpace) else device.memory_kind)
      assert mem_kind is not None
      x = mlir.wrap_with_memory_kind(ctx.module_context, x, mem_kind, out_aval)
      return x
    return x
  return list(map(lower, xs, devices, ctx.avals_in, ctx.avals_out))

def _device_put_collective_rule(
    in_avals, out_avals, *, devices, srcs, copy_semantics):
  mesh = get_abstract_mesh()
  for in_aval, out_aval, d in zip(in_avals, out_avals, devices):
    if d is None or isinstance(d, core.MemorySpace):
      continue
    if (not isinstance(d, NamedSharding) or
        not isinstance(in_aval, core.ShapedArray)):
      raise NotImplementedError()
    in_s, out_s = in_aval.sharding, out_aval.sharding
    if ((not in_s.mesh.empty and in_s.mesh != mesh) or
        out_s.mesh != mesh or in_s.spec != out_s.spec):
      raise NotImplementedError(
          f'Resharding via `jax.device_put` from {in_s} to {out_s} is not'
          ' supported under `jax_partitioning`; use `jax.reshard` instead.')
  return None

mlir.register_lowering(
    device_put_p, _tpu_gpu_device_put_lowering, platform='tpu')
mlir.register_lowering(
    device_put_p, _tpu_gpu_device_put_lowering, platform='gpu')


def _common_device_put_lowering(ctx, *xs, devices, srcs, copy_semantics):
  return xs
mlir.register_lowering(device_put_p, _common_device_put_lowering)
core.collective_rules[device_put_p] = _device_put_collective_rule
