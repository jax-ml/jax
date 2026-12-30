# Copyright 2026 The JAX Authors.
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

import functools
import json

from jax._src import core
from jax._src import dispatch
from jax._src import effects
from jax._src import xla_bridge
from jax._src.debugging import _split_callback_args
from jax._src.debugging import merge_callback_args
from jax._src.interpreters import ad
from jax._src.interpreters import batching
from jax._src.interpreters import mlir
from jax._src.lib.mlir import ir
import numpy as np

partial = functools.partial
xla_debug_log_p = core.Primitive("xla_debug_log")
xla_debug_log_p.multiple_results = True
xla_debug_log_p.def_impl(partial(dispatch.apply_primitive, xla_debug_log_p))

# Module-level frontend attribute telling the XLA compiler that the module uses
# `xla.debug.Log`, so that it can enable the compilation flags debug logging
# needs. Must match `kXlaDebugLogModuleAttr` in the XLA compiler's
# `DebugLogCustomCallProcessor`.
_XLA_DEBUG_LOG_MODULE_ATTR = "_xla_debug_log"
_DEFAULT_LOG_MODE = "DEFAULT"
_LOG_MODE_PRECEDENCE = {
    "DEFAULT": 0,
    "NO_FUSION": 1,
    "GUARANTEED": 2,
    "FUSION_DEBUGGER": 3,
}
_LOG_MODE_ALIASES = {
    "default": "DEFAULT",
    "no_fusion": "NO_FUSION",
    "guaranteed": "GUARANTEED",
    "fusion_debugger": "FUSION_DEBUGGER",
    "inspect_fused": "FUSION_DEBUGGER",
}


def _normalize_log_mode(log_mode) -> str:
  if not isinstance(log_mode, str):
    raise ValueError(
        f"Invalid log_mode {log_mode!r}; expected a string in "
        f"{sorted(_LOG_MODE_ALIASES)}."
    )
  canonical = _LOG_MODE_ALIASES.get(log_mode.lower(), log_mode.upper())
  if canonical not in _LOG_MODE_PRECEDENCE:
    raise ValueError(
        f"Unsupported log_mode {log_mode!r}; expected one of "
        f"{sorted(_LOG_MODE_ALIASES)}."
    )
  return canonical


class XlaDebugLogEffect(effects.Effect):

  def __str__(self):
    return "XlaDebugLog"


xla_debug_log_effect = XlaDebugLogEffect()

effects.lowerable_effects.add_type(XlaDebugLogEffect)
effects.control_flow_allowed_effects.add_type(XlaDebugLogEffect)
effects.remat_allowed_effects.add_type(XlaDebugLogEffect)
effects.custom_derivatives_allowed_effects.add_type(XlaDebugLogEffect)
effects.partial_eval_kept_effects.add_type(XlaDebugLogEffect)
effects.non_cacheable_effects.add_type(XlaDebugLogEffect)

xla_debug_log_p.def_effectful_abstract_eval(
    lambda *avals, xla_debug_log_kvs, callback=None: (
        [],
        {xla_debug_log_effect},
    )
)


def _normalize_batched_literals(literals, vmap_levels):
  out = list(literals)
  for k, (dims, axis_size) in enumerate(reversed(vmap_levels)):
    normalized = []
    for lit, d in zip(out, dims):
      if lit is None:
        normalized.append(None)
      elif d is None:
        expanded = np.expand_dims(lit, axis=k)
        normalized.append(
            np.broadcast_to(
                expanded, (*lit.shape[:k], axis_size, *lit.shape[k:])
            )
        )
      else:
        src_axis = k + d
        normalized.append(
            lit if src_axis == k else np.moveaxis(lit, src_axis, k)
        )
    out = normalized
  return out


def _xla_debug_log_batching_rule(
    args, dims, *, xla_debug_log_kvs, callback=None
):
  axis_size = next(
      (x.shape[d] for x, d in zip(args, dims) if d is not None),
      None,
  )
  if callback is not None and axis_size is not None:
    base_callback = getattr(callback, "_base_callback", callback)
    vmap_levels = (*getattr(callback, "_vmap_levels", ()), (tuple(dims), axis_size))

    def batched_callback(replica_id, partition_id, literals):
      base_callback(
          replica_id,
          partition_id,
          _normalize_batched_literals(literals, vmap_levels),
      )

    batched_callback._base_callback = base_callback  # type: ignore[attr-defined]
    batched_callback._vmap_levels = vmap_levels  # type: ignore[attr-defined]
    callback = batched_callback

  xla_debug_log_p.bind(
      *args, xla_debug_log_kvs=xla_debug_log_kvs, callback=callback
  )
  return [], []


batching.primitive_batchers[xla_debug_log_p] = _xla_debug_log_batching_rule


def _xla_debug_log_jvp_rule(
    primals, tangents, *, xla_debug_log_kvs, callback=None
):
  xla_debug_log_p.bind(
      *primals, xla_debug_log_kvs=xla_debug_log_kvs, callback=callback
  )
  return [], []


ad.primitive_jvps[xla_debug_log_p] = _xla_debug_log_jvp_rule


def _xla_debug_log_transpose_rule(cts, *args, xla_debug_log_kvs, callback=None):
  return [None] * len(args)


ad.primitive_transposes[xla_debug_log_p] = _xla_debug_log_transpose_rule


def log(**kwargs):
  """Returns a logger that attaches `xla.debug.Log` callbacks to dynamic inputs.

  Args:
    **kwargs: Debug configuration attributes passed to the `xla.debug.Log`
      custom call (for example, `log_mode` or `partitioned`).

  Returns:
    A callable `impl(callback, *args, **kwargs)` that invokes `callback` with
    `(replica_id, partition_id, *args, **kwargs)` using reconstructed read-only
    NumPy arrays for dynamic operands.
  """

  kvs = dict(kwargs)
  if "log_mode" in kvs:
    kvs["log_mode"] = _normalize_log_mode(kvs["log_mode"])
  hashable_metadata = tuple(sorted(kvs.items()))

  def impl(callback, *args, **kwargs):
    in_tree, dyn_args, static_args = _split_callback_args(args, kwargs)
    if not dyn_args:
      raise ValueError(
          "xla_debug_log requires at least one dynamic JAX array or numeric"
          " operand."
      )

    def _flat_callback(replica_id, partition_id, literals):
      args_, kwargs_ = merge_callback_args(in_tree, literals, static_args)
      callback(replica_id, partition_id, *args_, **kwargs_)

    xla_debug_log_p.bind(
        *dyn_args, xla_debug_log_kvs=hashable_metadata, callback=_flat_callback
    )

  return impl


def _mark_module_uses_xla_debug_log(module_context, log_mode):
  """Records `log_mode` in the module-level `_xla_debug_log` attribute."""
  op = module_context.module.operation
  frontend_attrs = {}
  if "mhlo.frontend_attributes" in op.attributes:
    frontend_attrs = {
        named_attr.name: named_attr.attr
        for named_attr in op.attributes["mhlo.frontend_attributes"]
    }
  if _XLA_DEBUG_LOG_MODULE_ATTR in frontend_attrs:
    existing_attr = frontend_attrs[_XLA_DEBUG_LOG_MODULE_ATTR]
    existing_mode = getattr(existing_attr, "value", "")
    if _LOG_MODE_PRECEDENCE[log_mode] <= _LOG_MODE_PRECEDENCE.get(
        existing_mode, -1
    ):
      return
  frontend_attrs[_XLA_DEBUG_LOG_MODULE_ATTR] = ir.StringAttr.get(log_mode)
  op.attributes["mhlo.frontend_attributes"] = ir.DictAttr.get(frontend_attrs)


def _xla_debug_log_lowering(ctx, *dyn_args, xla_debug_log_kvs, callback):
  kvs = dict(xla_debug_log_kvs)
  log_mode = _normalize_log_mode(kvs.get("log_mode", _DEFAULT_LOG_MODE))
  kvs["log_mode"] = log_mode
  hlo_output_callback_id = ctx.module_context.new_hlo_output_callback_id()
  kvs["callback_id"] = hlo_output_callback_id
  _mark_module_uses_xla_debug_log(ctx.module_context, log_mode)

  try:
    client = ctx.module_context.get_backend(optional=True)
  except (ValueError, RuntimeError):
    client = None
  if client is None:
    client = xla_bridge.get_backend()

  hlo_cb = client.create_hlo_output_callback(
      callback_id=hlo_output_callback_id,
      num_operands=len(dyn_args),
      callback=callback,
  )
  ctx.module_context.add_host_callback(hlo_cb)

  mlir.custom_call(
      "xla.debug.Log",
      result_types=[],
      operands=list(dyn_args),
      has_side_effect=True,
      backend_config=json.dumps({"debug_attributes_config": kvs}),
  )
  return []


# Here we must set cacheable=False, so that each call to xla_debug_log gets a
# unique callback_id and is treated as a distinct host callback.
mlir.register_lowering(
    xla_debug_log_p, _xla_debug_log_lowering, cacheable=False
)
