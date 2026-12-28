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

"""Tests for lax.nd_loop, lax.block_slice, and lax.block_update."""

from __future__ import annotations

from typing import NamedTuple

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import export
from jax import lax
from jax._src import test_util as jtu
from jax._src.interpreters import partial_eval as pe
from jax._src.lib.mlir import ir
from jax.experimental.xla_metadata import set_xla_metadata
from jax.experimental.xla_metadata import xla_metadata_call
import jax.numpy as jnp
import numpy as np

jax.config.parse_flags_with_absl()

_DISJOINT = "xla_disjoint_read_write_regions"
_REVISIT = "xla_while_loop_async_immediate_revisiting"
_VMEM = "scoped_vmem_limit_kib"
_BODY_SKIP = ("stablehlo.return", "stablehlo.constant")


def _lower(f, *args, platform="tpu"):
  platforms = (platform,) if isinstance(platform, str) else platform
  return jax.jit(f).trace(*args).lower(lowering_platforms=platforms)


class _Op(NamedTuple):
  name: str
  attrs: dict[str, str]
  path: tuple[tuple[str, int], ...]
  op: ir.Operation


def _ops(lowered) -> list[_Op]:
  module = lowered.compiler_ir("stablehlo")
  out = []

  def visit(op, path):
    for r, region in enumerate(op.regions):
      inner = path + ((op.name, r),)
      for block in region.blocks:
        for child in block.operations:
          c = child.operation
          raw = c.attributes.get("mhlo.frontend_attributes")
          attrs = {}
          if raw is not None:
            attrs = {
                a.name: ir.StringAttr(a.attr).value for a in ir.DictAttr(raw)
            }
          out.append(_Op(c.name, attrs, inner, c))
          visit(c, inner)

  with module.context:
    visit(module.operation, ())
  return out


def _attrs(ops, name, where=lambda path: True) -> list[dict[str, str]]:
  return [o.attrs for o in ops if o.name == name and where(o.path)]


def _only(ops, name) -> dict[str, str]:
  (attrs,) = _attrs(ops, name)
  return attrs


def _in_while_body(path, depth=1):
  whiles = [r for name, r in path if name == "stablehlo.while"]
  return len(whiles) >= depth and whiles[depth - 1] == 1


def _in_while_cond(path):
  return any(name == "stablehlo.while" and r == 0 for name, r in path)


def _ones(shape=(64, 128)):
  return jnp.ones(shape, jnp.float32)


def _tile():
  return jnp.zeros((16, 128), jnp.float32)


def _tiled_copy(x, tile=16, **kw):
  def body(i, acc):
    t = lax.block_slice(x, (tile, x.shape[1]), (i * tile, 0))
    return lax.block_update(acc, t * 2.0, (i * tile, 0))

  return lax.nd_loop((x.shape[0] // tile,), body, jnp.zeros_like(x), **kw)


def _copy_with(params):
  return lambda x: _tiled_copy(x, compiler_params=params)


def _can_run_tpu_pipeline() -> bool:
  return not (
      jtu.test_device_matches(["tpu"])
      and (not jtu.is_device_tpu_at_least(5) or jtu.is_device_tpu(5, "p"))
  )


class NdLoopValueTest(jtu.JaxTestCase):

  def test_tiled_copy(self):
    x = jnp.arange(64 * 128, dtype=jnp.float32).reshape(64, 128)
    self.assertAllClose(jax.jit(_tiled_copy)(x), x * 2.0)
    self.assertAllClose(_tiled_copy(x), x * 2.0)

  def test_tiled_accumulate_matches_fori_loop(self):
    x = jnp.arange(64 * 128, dtype=jnp.float32).reshape(64, 128)

    def f(x):
      def body(i, acc):
        return acc + lax.block_slice(x, (16, 128), (i * 16, 0))

      return lax.nd_loop((4,), body, _tile())

    def ref(x):
      def body(i, acc):
        return acc + lax.dynamic_slice(x, (i * 16, 0), (16, 128))

      return lax.fori_loop(
          jnp.int32(0), jnp.int32(4), body, jnp.zeros((16, 128), jnp.float32)
      )

    self.assertAllClose(jax.jit(f)(x), ref(x))

  def test_nd_grid_coordinates_are_row_major(self):
    x = jnp.arange(4 * 6 * 8, dtype=jnp.float32).reshape(4 * 2, 6 * 4)

    def f(x):
      def body(i, j, carry):
        out, order, step = carry
        t = lax.block_slice(x, (2, 4), (i * 2, j * 4))
        out = lax.block_update(out, t + 1.0, (i * 2, j * 4))
        order = order.at[step].set(i * 10 + j)
        return out, order, step + 1

      init = (jnp.zeros_like(x), jnp.zeros((24,), jnp.int32), jnp.int32(0))
      return lax.nd_loop((4, 6), body, init)

    out, order, steps = jax.jit(f)(x)
    self.assertAllClose(out, x + 1.0)
    expected_order = (
        np.arange(4, dtype=np.int32)[:, None] * 10
        + np.arange(6, dtype=np.int32)
    ).ravel()
    self.assertArraysEqual(order, expected_order)
    self.assertEqual(int(steps), 24)

  def test_multiple_carries_as_pytree(self):
    x = jnp.arange(32 * 128, dtype=jnp.float32).reshape(32, 128)

    def f(x):
      def body(i, acc):
        t = lax.block_slice(x, (8, 128), (i * 8, 0))
        return {
            "sum": acc["sum"] + t,
            "max": jnp.maximum(acc["max"], t),
            "n": acc["n"] + 1,
        }

      init = {
          "sum": jnp.zeros((8, 128), jnp.float32),
          "max": jnp.full((8, 128), -jnp.inf, jnp.float32),
          "n": jnp.int32(0),
      }
      return lax.nd_loop(4, body, init)

    out = jax.jit(f)(x)
    tiles = x.reshape(4, 8, 128)
    self.assertAllClose(out["sum"], tiles.sum(0))
    self.assertAllClose(out["max"], tiles.max(0))
    self.assertEqual(int(out["n"]), 4)

  def test_decorator_and_ref_style(self):
    x = jnp.arange(64 * 128, dtype=jnp.float32).reshape(64, 128)

    def f(x):
      out_ref = jax.new_ref(jnp.zeros_like(x))
      rowmax_ref = jax.new_ref(jnp.full((8, 1), -jnp.inf, jnp.float32))

      @lax.nd_loop((8, 2))
      def _(i, j):
        t = lax.block_slice(x, (8, 64), (i * 8, j * 64), revisits_tile=False)
        out_ref[jax.ds(i * 8, 8), jax.ds(j * 64, 64)] = t * 2.0 + 1.0
        rowmax_ref[...] = jnp.maximum(
            rowmax_ref[...], jnp.max(t, axis=1, keepdims=True)
        )

      return jax.freeze(out_ref), jax.freeze(rowmax_ref)

    out, rowmax = jax.jit(f)(x)
    self.assertAllClose(out, x * 2.0 + 1.0)
    self.assertAllClose(rowmax, x.reshape(8, 8, 128).max(axis=(0, 2))[:, None])

  def test_zero_trip_grid_returns_init(self):
    x = jnp.ones((8, 128), jnp.float32)
    out = jax.jit(
        lambda x: lax.nd_loop(
            (0,),
            lambda i, acc: acc + lax.block_slice(x, (8, 128), (i, 0)),
            x * 5.0,
        )
    )(x)
    self.assertAllClose(out, x * 5.0)

  def test_negative_index_follows_dynamic_slice(self):
    x = jnp.arange(16, dtype=jnp.float32).reshape(16, 1)

    def f(x):
      def body(i, acc):
        del i
        return lax.block_update(
            acc, lax.block_slice(x, (4, 1), (-4, 0)), (-8, 0)
        )

      return lax.nd_loop((1,), body, jnp.zeros_like(x))

    ref = lax.dynamic_update_slice(
        jnp.zeros_like(x), lax.dynamic_slice(x, (-4, 0), (4, 1)), (-8, 0)
    )
    self.assertAllClose(jax.jit(f)(x), ref)

  def test_python_int_index_bounds_match_dynamic_slice(self):
    x1 = jnp.arange(16, dtype=jnp.float32)
    with jax.enable_x64(True):
      out_x64 = jax.jit(
          lambda a: lax.nd_loop(
              (1,),
              lambda i, acc: lax.block_slice(a, (4,), (2**31,)),
              jnp.zeros((4,), jnp.float32),
          )
      )(x1)
      self.assertAllClose(out_x64, lax.dynamic_slice(x1, (2**31,), (4,)))
      # Mixed int32 grid coord and weak Python int under x64=True.
      x_2d = jnp.arange(64 * 128, dtype=jnp.float32).reshape(64, 128)
      self.assertAllClose(jax.jit(_tiled_copy)(x_2d), x_2d * 2.0)

  def test_nested_nd_loop(self):
    x = jnp.arange(8 * 128, dtype=jnp.float32).reshape(8, 128)

    def f(x):
      def outer(i, acc):
        def inner(j, acc2):
          t = lax.block_slice(x, (1, 128), (i * 4 + j, 0))
          return lax.block_update(acc2, t, (i * 4 + j, 0))

        return lax.nd_loop((4,), inner, acc)

      return lax.nd_loop((2,), outer, jnp.zeros_like(x))

    self.assertAllClose(jax.jit(f)(x), x)

  def test_zero_dimensional_grid_runs_once(self):
    x = jnp.arange(8 * 128, dtype=jnp.float32).reshape(8, 128)

    def f(x):
      def body(acc):
        return lax.block_update(
            acc, lax.block_slice(x, (8, 128), (0, 0)) + 1.0, (0, 0)
        )

      return lax.nd_loop((), body, jnp.zeros_like(x))

    self.assertAllClose(jax.jit(f)(x), x + 1.0)

  def test_effectful_nd_loop_is_kept(self):
    def body(i, acc):
      jax.debug.print("step {}", i)
      return acc + 1.0

    jaxpr = jax.make_jaxpr(lambda x: lax.nd_loop((2,), body, x))(
        jnp.float32(0)
    ).jaxpr
    dced, _ = pe.dce_jaxpr(jaxpr, [False])
    self.assertNotEmpty(dced.eqns)

  def test_grad_and_jvp_without_tangents_into_loop(self):
    x = jnp.arange(64 * 128, dtype=jnp.float32).reshape(64, 128)
    y = jnp.full((3,), 2.0, jnp.float32)

    def f(y):
      return jnp.sum(_tiled_copy(x)) + jnp.sum(y**2)

    self.assertAllClose(jax.grad(f)(y), 2.0 * y)
    _, tangent = jax.jvp(f, (y,), (jnp.ones_like(y),))
    self.assertAllClose(tangent, jnp.sum(2.0 * y))

  @parameterized.named_parameters(
      ("too_large", (2**16, 2**16), ValueError),
      ("negative", (-1,), ValueError),
      ("float", 4.0, TypeError),
      ("string", "4", TypeError),
      ("none", None, TypeError),
  )
  def test_bad_grid(self, grid, error):
    with self.assertRaises(error):
      lax.nd_loop(grid, lambda i, acc: acc, jnp.zeros((), jnp.float32))

  def test_values_with_tpu_params(self):
    if not _can_run_tpu_pipeline():
      self.skipTest("TPU async pipelining requires HBM/VMEM.")
    x = jnp.arange(64 * 256, dtype=jnp.float32).reshape(64, 256)
    params = lax.TpuPipelineParams(buffering_level=2, scoped_vmem_limit_kib=1024)

    def f(x):
      def body(i, j, carry):
        out, rowmax = carry
        t = lax.block_slice(x, (8, 128), (i * 8, j * 128))
        out = lax.block_update(out, t * 2.0 + 1.0, (i * 8, j * 128))
        return out, jnp.maximum(rowmax, jnp.max(t, axis=1, keepdims=True))

      init = (jnp.zeros_like(x), jnp.full((8, 1), -jnp.inf, jnp.float32))
      return lax.nd_loop((8, 2), body, init, compiler_params=params)

    out, rowmax = jax.jit(f)(x)
    self.assertAllClose(out, x * 2.0 + 1.0)
    self.assertAllClose(rowmax, x.reshape(8, 8, 256).max(axis=(0, 2))[:, None])


class NdLoopLoweringTest(jtu.JaxTestCase):

  def test_cpu_lowering_has_no_loop_keys(self):
    params = lax.TpuPipelineParams(buffering_level=3, scoped_vmem_limit_kib=512)
    ops = _ops(_lower(_copy_with(params), _ones(), platform="cpu"))
    self.assertEqual(_attrs(ops, "stablehlo.while"), [{}])
    body_vmem = [
        o.attrs.get(_VMEM) for o in ops if _in_while_body(o.path) and _VMEM in o.attrs
    ]
    self.assertEmpty(body_vmem)

  def test_loop_keys_on_while(self):
    params = lax.TpuPipelineParams(buffering_level=3)
    ops = _ops(_lower(_copy_with(params), _ones()))
    self.assertEqual(
        _attrs(ops, "stablehlo.while"),
        [{
            "xla_disable_while_loop_copies": "true",
            "xla_while_loop_async_pipelining_levels": "3",
        }],
    )

  def test_all_tpu_pipeline_params_keys(self):
    params = lax.TpuPipelineParams(
        pipelined=True,
        buffering_level=2,
        async_pipeliner=False,
        pipeline_loop_carried_dus=True,
        immediate_revisiting=False,
        post_fusion_pipelined=True,
    )
    ops = _ops(_lower(_copy_with(params), _ones()))
    self.assertEqual(
        _attrs(ops, "stablehlo.while"),
        [{
            "xla_disable_while_loop_copies": "true",
            "xla_while_loop_async_pipelining_levels": "0",
            "xla_pipeline_loop_carried_dus": "true",
            "xla_while_loop_async_immediate_revisiting": "false",
            "xla_post_fusion_pipelined_loop": "true",
        }],
    )

  def test_one_while_with_divmod_coordinates_for_nd_grid(self):
    x = jnp.ones((32, 48), jnp.float32)

    def f(x):
      def body(i, j, acc):
        t = lax.block_slice(x, (8, 16), (i * 8, j * 16))
        return lax.block_update(acc, t, (i * 8, j * 16))

      return lax.nd_loop(
          (4, 3), body, jnp.zeros_like(x), compiler_params=lax.TpuPipelineParams()
      )

    ops = _ops(_lower(f, x))
    self.assertLen(_attrs(ops, "stablehlo.while"), 1)
    body_names = {o.name for o in ops if _in_while_body(o.path)}
    self.assertContainsSubset(
        {"stablehlo.remainder", "stablehlo.divide"}, body_names
    )

  @parameterized.named_parameters(
      ("disjoint_true", True, ["stablehlo.dynamic_update_slice"], "true"),
      ("disjoint_false", False, [], None),
  )
  def test_disjoint_key_on_dynamic_update_slice(
      self, disjoint, want_tagged, want_val
  ):
    def f(x):
      def body(i, acc):
        t = lax.block_slice(x, (16, 128), (i * 16, 0))
        return lax.block_update(acc, t * 2.0, (i * 16, 0), disjoint=disjoint)

      return lax.nd_loop(
          (4,),
          body,
          jnp.zeros_like(x),
          compiler_params=lax.TpuPipelineParams(),
      )

    ops = _ops(_lower(f, _ones()))
    self.assertEqual([o.name for o in ops if _DISJOINT in o.attrs], want_tagged)
    self.assertEqual(
        _only(ops, "stablehlo.dynamic_update_slice").get(_DISJOINT), want_val
    )
    for name in ("stablehlo.compare", "stablehlo.select", "stablehlo.multiply"):
      for attrs in _attrs(ops, name, _in_while_body):
        self.assertNotIn(_DISJOINT, attrs)

  def test_revisits_tile_only_on_requested_dynamic_slice(self):
    def f(x):
      def body(i, acc):
        a = lax.block_slice(x, (16, 128), (i * 16, 0), revisits_tile=False)
        b = lax.block_slice(x, (16, 128), (0, 0))
        return acc + a + b

      return lax.nd_loop(
          (4,), body, _tile(), compiler_params=lax.TpuPipelineParams()
      )

    slices = _attrs(_ops(_lower(f, _ones())), "stablehlo.dynamic_slice")
    self.assertEqual(sorted(slices, key=len), [{}, {_REVISIT: "false"}])

  def test_scoped_vmem_on_body_ops_not_on_condition(self):
    params = lax.TpuPipelineParams(scoped_vmem_limit_kib=512)
    ops = _ops(_lower(_copy_with(params), _ones()))
    for name in (
        "stablehlo.dynamic_slice",
        "stablehlo.multiply",
        "stablehlo.dynamic_update_slice",
    ):
      attrs = _attrs(ops, name, _in_while_body)
      self.assertNotEmpty(attrs, name)
      for a in attrs:
        self.assertEqual(a.get(_VMEM), "512", name)
    for o in ops:
      if _in_while_cond(o.path) or o.name == "stablehlo.while":
        self.assertNotIn(_VMEM, o.attrs)

  def test_ref_body_tpu_lowering(self):
    params = lax.TpuPipelineParams(buffering_level=2, scoped_vmem_limit_kib=512)

    def f(x):
      out_ref = jax.new_ref(jnp.zeros_like(x))

      @lax.nd_loop((4,), compiler_params=params)
      def _(i):
        t = lax.block_slice(x, (16, 128), (i * 16, 0), revisits_tile=False)
        out_ref[jax.ds(i * 16, 16), :] = t * 2.0

      return jax.freeze(out_ref)

    ops = _ops(_lower(f, _ones()))
    self.assertEqual(
        _attrs(ops, "stablehlo.while"),
        [{
            "xla_disable_while_loop_copies": "true",
            "xla_while_loop_async_pipelining_levels": "2",
        }],
    )
    self.assertIn(
        "false",
        [a.get(_REVISIT) for a in _attrs(ops, "stablehlo.dynamic_slice")],
    )
    self.assertLen(_attrs(ops, "stablehlo.dynamic_update_slice"), 1)
    for o in ops:
      if _in_while_cond(o.path) or o.name == "stablehlo.while":
        self.assertNotIn(_VMEM, o.attrs)
    if _can_run_tpu_pipeline():
      self.assertAllClose(jax.jit(f)(_ones()), _ones() * 2.0)

  def test_jitted_helper_in_and_out_of_body(self):
    x = jnp.ones((16, 128), jnp.float32)
    helper = jax.jit(lambda t: jnp.sin(t) * 3.0)
    params = lax.TpuPipelineParams(scoped_vmem_limit_kib=512)

    def f(x):
      top = helper(x)

      def body(i, acc):
        del i
        return acc + helper(lax.block_slice(x, (16, 128), (0, 0)))

      looped = lax.nd_loop(
          (4,), body, jnp.zeros_like(x), compiler_params=params
      )
      return top, looped

    ops = _ops(_lower(f, x))
    in_body = _attrs(ops, "func.call", _in_while_body)
    at_top = _attrs(ops, "func.call", lambda p: not _in_while_body(p))
    self.assertEqual([a.get(_VMEM) for a in in_body], ["512"])
    self.assertNotIn("512", [a.get(_VMEM) for a in at_top])

  def test_nested_nd_loop_inherits_outer_body_keys(self):
    outer_p = lax.TpuPipelineParams(pipelined=False, scoped_vmem_limit_kib=512)
    inner_p = lax.TpuPipelineParams(pipelined=True, scoped_vmem_limit_kib=64)

    def f(x):
      def inner(x, acc):
        return lax.nd_loop(
            (4,),
            lambda j, a: a + lax.block_slice(x, (16, 128), (j * 16, 0)),
            acc,
            compiler_params=inner_p,
        )

      return lax.nd_loop(
          (2,), lambda i, acc: inner(x, acc), _tile(), compiler_params=outer_p
      )

    ops = _ops(_lower(f, _ones()))
    outer_w, inner_w = [o for o in ops if o.name == "stablehlo.while"]
    self.assertEqual(outer_w.attrs, {})
    self.assertEqual(
        inner_w.attrs,
        {
            _VMEM: "512",
            "xla_disable_while_loop_copies": "true",
            "xla_while_loop_async_pipelining_levels": "2",
        },
    )
    self.assertTrue(_in_while_body(inner_w.path))
    while_regions = lambda o: [r for n, r in o.path if n == "stablehlo.while"]
    cond_vmem = {
        o.attrs.get(_VMEM)
        for o in ops
        if while_regions(o) == [1, 0] and o.name not in _BODY_SKIP
    }
    self.assertEqual(cond_vmem, {"512"})
    self.assertEqual(
        _attrs(ops, "stablehlo.dynamic_slice", lambda p: _in_while_body(p, 2)),
        [{_VMEM: "64"}],
    )

  def test_enclosing_xla_metadata_scoping(self):
    helper = jax.jit(jnp.cos)
    params = lax.TpuPipelineParams(scoped_vmem_limit_kib=512)

    def f(x):
      def body(i, acc):
        t = lax.block_slice(x, (16, 128), (i * 16, 0))
        scaled = xla_metadata_call(jnp.sin, scoped_vmem_limit_kib="64")(t)
        return lax.block_update(acc, helper(scaled), (i * 16, 0))

      with set_xla_metadata(scoped_vmem_limit_kib="1024", custom_tag="layer1"):
        return lax.nd_loop(
            (4,), body, jnp.zeros_like(x), compiler_params=params
        )

    ops = _ops(_lower(f, _ones()))
    self.assertCountEqual(
        _attrs(ops, "func.call"),
        [
            {_VMEM: "64", "custom_tag": "layer1"},
            {_VMEM: "512", "custom_tag": "layer1"},
        ],
    )

  def test_multiplatform_lowering_and_export(self):
    program = _copy_with(lax.TpuPipelineParams())
    x = _ones()
    ops = _ops(_lower(program, x, platform=("cpu", "tpu")))
    self.assertCountEqual(
        _attrs(ops, "stablehlo.while"),
        [
            {
                "xla_disable_while_loop_copies": "true",
                "xla_while_loop_async_pipelining_levels": "2",
            },
            {},
        ],
    )
    exp = export.export(jax.jit(program), platforms=("cpu", "tpu"))(x)
    if (
        export.default_export_platform() in exp.platforms
        and _can_run_tpu_pipeline()
    ):
      self.assertAllClose(exp.call(x), x * 2.0)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
