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

"""Tests whether the frontend attributes added by the context manager are

correctly propagated to the jaxpr and mlir.
"""

from absl.testing import absltest, parameterized
import jax
from jax._src import api_util
from jax._src import config
from jax._src import core
from jax._src import linear_util as lu
from jax._src import test_util as jtu
from jax._src.interpreters import partial_eval as pe
from jax._src.lax import lax
from jax.experimental.xla_metadata import fuse_limit
from jax.experimental.xla_metadata import must_fuse_call
from jax.experimental.xla_metadata import set_xla_metadata
from jax.experimental.xla_metadata import xla_metadata_call
from jax.experimental.xla_metadata import xla_metadata_call2
from jax._src.xla_metadata import clear_xla_metadata
import jax.numpy as jnp
import numpy as np

config.parse_flags_with_absl()


class XlaMetadataTest(jtu.JaxTestCase):

  def _assert_metadata_appears_once_per_op(
      self,
      hlo_text: str,
      expected_tagged_ops: list[str],
      metadata: dict[str, str],
  ):
    attribute_strings = [f'{k}="{v}"' for k, v in metadata.items()]
    op_with_metadata_count = {op: 0 for op in expected_tagged_ops}

    for line in hlo_text.splitlines():
      for op in expected_tagged_ops:
        if (str(op + "(") in line and all(attr in line for attr in attribute_strings)
            and "frontend_attributes=" in line):
          op_with_metadata_count[op] += 1

    for op in op_with_metadata_count:
      self.assertEqual(
          op_with_metadata_count[op],
          1,
          f"Expected op '{op}' to have the metadata exactly once,"
          f" but found it {op_with_metadata_count[op]} times\n"
          f"Metadata: {metadata}\n"
          f"HLO Graph:\n\n{hlo_text}",
      )

  def test_f_jitted(self):
    @jax.jit
    def f(a, b):
      with set_xla_metadata(a="b"):
        return a + b

    jaxpr = f.trace(1, 2).jaxpr
    self.assertNotEmpty(jaxpr.eqns)
    for eq in jaxpr.eqns:
      self.assertDictEqual(eq.ctx.xla_metadata, {"a": "b"})

    f_lowered_text = f.lower(1.0, 2.0).as_text()
    self.assertIn('mhlo.frontend_attributes = {a = "b"}', f_lowered_text)

  def test_f_jitted_bool_attributes(self):
    @jax.jit
    def f(a, b):
      with set_xla_metadata(a=True):
        return a + b

    f_lowered_text = f.lower(1.0, 2.0).as_text()
    self.assertIn('mhlo.frontend_attributes = {a = "true"}', f_lowered_text)

  def test_f_jitted_int_attributes(self):
    @jax.jit
    def f(a, b):
      with set_xla_metadata(a=10):
        return a + b

    f_lowered_text = f.lower(1.0, 2.0).as_text()
    self.assertIn('mhlo.frontend_attributes = {a = "10"}', f_lowered_text)

  def test_decorator(self):
    @set_xla_metadata(a="b")
    @jax.jit
    def f(a, b):
      return a + b

    jaxpr = f.trace(1, 2).jaxpr
    self.assertNotEmpty(jaxpr.eqns)
    for eq in jaxpr.eqns:
      self.assertDictEqual(eq.ctx.xla_metadata, {"a": "b"})

    f_lowered_text = f.lower(1.0, 2.0).as_text()
    self.assertIn('mhlo.frontend_attributes = {a = "b"}', f_lowered_text)

  def test_decorator_and_context_manager_nested(self):
    @set_xla_metadata(a="b")
    @jax.jit
    def f(a, b):
      with set_xla_metadata(c="d"):
        return a + b

    f_lowered_text = f.lower(1.0, 2.0).as_text()
    self.assertIn(
        'mhlo.frontend_attributes = {a = "b", c = "d"}',
        f_lowered_text,
    )

  def test_f_nonjitted(self):
    def f_add(a, b):
      return lax.add(a, b)

    arg1 = jnp.arange(2)
    with set_xla_metadata(a="b"):
      self.assertIn(
          'mhlo.frontend_attributes = {a = "b"}',
          jax.jit(f_add).lower(arg1, arg1).as_text(),
      )

  def test_f_attributes_overwrite(self):
    @jax.jit
    def g(a, b):
      return a * b

    with set_xla_metadata(a="b"):

      @jax.jit
      def f(a, b):
        with set_xla_metadata(a="c"):
          return a + b

      f_lowered_text = f.lower(1.0, 2.0).as_text()
      self.assertIn('mhlo.frontend_attributes = {a = "c"}', f_lowered_text)
      self.assertIn(
          'mhlo.frontend_attributes = {a = "b"}', g.lower(1.0, 2.0).as_text()
      )
    self.assertNotIn("mhlo.frontend_attributes", g.lower(1.0, 2.0).as_text())

  def test_f_attributes_merge(self):
    with set_xla_metadata(key1="val1"):

      @jax.jit
      def f(a, b):
        with set_xla_metadata(key2="val2"):
          return a + b

      f_lowered_text = f.lower(1.0, 2.0).as_text()
      self.assertIn(
          'mhlo.frontend_attributes = {key1 = "val1", key2 = "val2"}',
          f_lowered_text,
      )

  def test_attr_caching_jit(self):
    @jax.jit
    def f_add_jit(a, b):
      return a + b

    with set_xla_metadata(b="c"):
      f_add_lowered1 = f_add_jit.lower(2.0, 3.0).as_text()
    # Expect no attributes in the mlir.
    f_add_lowered2 = f_add_jit.lower(1.0, 2.0).as_text()
    with set_xla_metadata(c="d"):
      f_add_lowered3 = f_add_jit.lower(4.0, 5.0).as_text()
    self.assertIn('mhlo.frontend_attributes = {b = "c"}', f_add_lowered1)
    self.assertNotIn("mhlo.frontend_attributes = {}", f_add_lowered2)
    self.assertNotIn('mhlo.frontend_attributes = {b = "c"}', f_add_lowered2)
    self.assertNotIn('mhlo.frontend_attributes = {c = "d"}', f_add_lowered2)
    self.assertIn('mhlo.frontend_attributes = {c = "d"}', f_add_lowered3)

  def test_attr_caching_nonjit(self):
    def f_add(a, b):
      return lax.add(a, b)

    arg1 = jnp.arange(2)
    arg2 = jnp.arange(2) + 1
    arg3 = jnp.arange(2) + 2
    with set_xla_metadata(b="c"):
      self.assertIn(
          'mhlo.frontend_attributes = {b = "c"}',
          jax.jit(f_add).lower(arg1, arg1).as_text(),
      )
    # Expect no attributes in the jaxpr.
    self.assertNotIn(
        "mhlo.frontend_attributes",
        jax.jit(f_add).lower(arg2, arg2).as_text(),
    )

    with set_xla_metadata(c="d"):
      self.assertIn(
          'mhlo.frontend_attributes = {c = "d"}',
          jax.jit(f_add).lower(arg3, arg3).as_text(),
      )

  def test_axpy(self):
    @jax.jit
    def axpy(a, x, y):
      with set_xla_metadata(a="b"):
        return a * x + y

    for line in axpy.lower(1.0, 2.0, 3.0).as_text().split("\n"):
      if "stablehlo.multiply" in line:
        self.assertIn('mhlo.frontend_attributes = {a = "b"}', line)
      if "stablehlo.add" in line:
        self.assertIn('mhlo.frontend_attributes = {a = "b"}', line)

  def test_close_over_inside_jit(self):
    @jax.jit
    def f(x):
      y = x + 2
      return xla_metadata_call(lambda a: a * y, inlineable='false')(x)

    f(jnp.arange(8))  # doesn't crash

  def test_while(self):
    @jax.jit
    def f(a):
      with set_xla_metadata(a="b"):
        return jax.lax.while_loop(lambda x: x < 10, lambda x: x + 1, a)

    self.assertIn(
        'mhlo.frontend_attributes = {a = "b"}', f.lower(1.0).as_text()
    )

  def test_while_condition_body(self):
    @jax.jit
    def f_condition(x):
      with set_xla_metadata(a="b"):
        return x < 10

    @jax.jit
    def f_body(x):
      with set_xla_metadata(a="c"):
        return x + 1

    @jax.jit
    def while_fn(a):
      return jax.lax.while_loop(f_condition, f_body, a)

    for line in while_fn.lower(1.0).as_text().split("\n"):
      if "stablehlo.compare" in line:
        self.assertIn('mhlo.frontend_attributes = {a = "b"}', line)
      if "stablehlo.add" in line:
        self.assertIn('mhlo.frontend_attributes = {a = "c"}', line)

  def test_cond_annotates_branches(self):
    sin = jnp.sin
    cos = jnp.cos

    @jax.jit
    def f(x):
      with set_xla_metadata(a="b"):
        return jax.lax.cond(x < 0., sin, cos, x)

    hlo_lines = f.lower(1.).as_text().split("\n")
    sin_hlo, = (line for line in hlo_lines if "stablehlo.sine"   in line)
    cos_hlo, = (line for line in hlo_lines if "stablehlo.cosine" in line)
    self.assertIn('mhlo.frontend_attributes = {a = "b"}', sin_hlo)
    self.assertIn('mhlo.frontend_attributes = {a = "b"}', cos_hlo)

  def test_cond_annotates_branches_and_none_unsets(self):
    sin = jnp.sin

    def cos(x):
      with set_xla_metadata(a=None):
        return jnp.cos(x)

    @jax.jit
    def f(x):
      with set_xla_metadata(a="b"):
        return jax.lax.cond(x < 0., sin, cos, x)

    hlo_lines = f.lower(1.).as_text().split("\n")
    sin_hlo, = (line for line in hlo_lines if "stablehlo.sine"   in line)
    cos_hlo, = (line for line in hlo_lines if "stablehlo.cosine" in line)
    self.assertIn(   'mhlo.frontend_attributes = {a = "b"}', sin_hlo)
    self.assertNotIn('mhlo.frontend_attributes = {a = "b"}', cos_hlo)

  def test_nested_jit(self):
    @jax.jit
    def f(x, y):
      with set_xla_metadata(a="b"):
        z = x * y

        @jax.jit
        def g(z):
          with set_xla_metadata(c="d"):
            return z**2 + 1

        return g(z)

    self.assertIn(
        'mhlo.frontend_attributes = {a = "b", c = "d"}',
        f.lower(1.0, 2.0).as_text(),
    )

  def test_grad(self):
    @jax.jit
    def f(x, y):
      with set_xla_metadata(a="b"):
        return jax.grad(lambda x: x**3 + y**2 + jnp.sin(x))(x)

    jaxpr = f.trace(1.0, 2.0).jaxpr
    self.assertNotEmpty(jaxpr.eqns)
    for eq in jaxpr.eqns:
      self.assertDictEqual(eq.ctx.xla_metadata, {"a": "b"})

    self.assertIn(
        'mhlo.frontend_attributes = {a = "b"}', f.lower(1.0, 2.).as_text()
    )

  def test_grad_outside_ctx(self):
    @jax.jit
    def f(x):
      with set_xla_metadata(a="b"):
        return x**3 + x**2 + jnp.sin(x)

    grad_fn = jax.jit(jax.grad(f))
    for line in grad_fn.lower(1.0).as_text().split("\n"):
      if "stablehlo.cosine" in line:
        self.assertIn('mhlo.frontend_attributes = {a = "b"}', line)
      if "call @integer_pow" in line:
        self.assertIn('mhlo.frontend_attributes = {a = "b"}', line)

  def test_vmap(self):
    dct = {"a": 0.0, "b": jnp.arange(5.0)}

    @jax.jit
    def f(dct, x):
      with set_xla_metadata(a="b"):
        return dct["a"] + dct["b"] + x

    with set_xla_metadata(a="d"):
      f_vmap = jax.vmap(f, in_axes=({"a": None, "b": 0}, None))
      f_jaxpr = jax.make_jaxpr(f_vmap)(dct, 1.0)
      self.assertNotEmpty(f_jaxpr.eqns)
      for eq in f_jaxpr.eqns:
        self.assertDictEqual(eq.ctx.xla_metadata, {"a": "d"})
    @jax.jit
    def f2(x, y):
      with set_xla_metadata(a="b"):
        return (x + y, y * 2.0)

    f2_vmap = jax.vmap(f2, in_axes=(0, None))
    self.assertIn(
        'mhlo.frontend_attributes = {a = "b"}',
        jax.jit(f2_vmap).lower(jnp.arange(5.0), 1.0).as_text(),
    )

  def test_multiple_instructions(self):
    @jax.jit
    def f(x, a):
      y = jnp.matmul(x, x)
      with set_xla_metadata(a="b"):
        return y + a

    for line in f.lower(jnp.arange(5.0), 1.0).as_text().split("\n"):
      # matmul doesn't have attributes
      if "stablehlo.dot_general" in line:
        self.assertNotIn('mhlo.frontend_attributes = {a = "b"}', line)
      if "stablehlo.add" in line:
        self.assertIn('mhlo.frontend_attributes = {a = "b"}', line)

  def test_softmax(self):
    @jax.jit
    def f(x):
      with set_xla_metadata(a="b"):
        return jax.nn.softmax(x)
    self.assertIn(
        'mhlo.frontend_attributes = {a = "b"}', f.lower(jnp.arange(5.0)).as_text()
    )

  @parameterized.parameters(
      ("x*x", lambda x: x * x, "multiply"),
      ("sin(x)", jnp.sin, "sin"),
      ("tanh(x)", jnp.tanh, "tanh"),
      ("1/x", lambda x: 1 / x, "divide"),
      ("sinc(x)", jnp.sinc, "call"),
  )
  def test_value_tagging(self, name, fn, expected_tagged_op):
    metadata = {"test_value_tagging": name}

    def wrapped_fn(x):
      return set_xla_metadata(fn(x), **metadata)

    x_scalar = jnp.array(0.7)
    text = jax.jit(wrapped_fn).lower(x_scalar).as_text("hlo")
    self._assert_metadata_appears_once_per_op(
        text, [expected_tagged_op], metadata)

  @parameterized.parameters(
      ("x*x", lambda x: x * x, "add"),
      ("sin(x)", jnp.sin, "cosine"),
      ("tanh(x)", jnp.tanh, "multiply"),
      ("1/x", lambda x: 1 / x, "divide"),
      ("sinc(x)", jnp.sinc, "call"),
  )
  def test_value_grad_tagging(self, name, fn, expected_tagged_op):
    metadata = {"test_value_grad_tagging": name}

    @jax.custom_vjp
    def wrapped_fn(x):
      return fn(x)

    def fwd(*args):
      primal_out, vjp_fn = jax.vjp(fn, *args)
      return primal_out, vjp_fn

    def bwd(vjp_fn, cts_in):
      cts_out = vjp_fn(cts_in)
      cts_out = set_xla_metadata(cts_out, **metadata)
      return cts_out

    wrapped_fn.defvjp(fwd, bwd)

    x_scalar = jnp.array(0.7)
    text = jax.jit(jax.grad(wrapped_fn)).lower(x_scalar).as_text("hlo")
    self._assert_metadata_appears_once_per_op(
        text, [expected_tagged_op], metadata)

  def test_vmap_multi_input_output_value_tagging(self):
    metadata = {"test_vmap_multi_input_output_value_tagging": "value"}

    fn = lambda x, y, z: (x @ y + z, z - x @ y)

    @jax.vmap
    def vmapped_fn(x_item, y_item, z_item):
      return set_xla_metadata(fn(x_item, y_item, z_item), **metadata)

    batch_size, num_rows, num_cols = 4, 5, 6
    rng = np.random.default_rng(0)
    x_batch = rng.random((batch_size, num_rows, num_cols)).astype(np.float32)
    y_batch = rng.random((batch_size, num_cols, num_rows)).astype(np.float32)
    z_batch = rng.random((batch_size, num_rows, num_rows)).astype(np.float32)
    inputs = (x_batch, y_batch, z_batch)

    text = jax.jit(vmapped_fn).lower(*inputs).as_text("hlo")
    self._assert_metadata_appears_once_per_op(
        text, ["add", "subtract"], metadata)

  def test_sharding_support_value_tagging(self):
    mesh = jtu.create_mesh((1,), "data")
    np_inp = np.arange(8, dtype=np.float32)
    arr = jax.device_put(np_inp, jax.NamedSharding(mesh, jax.P("data")))

    metadata = {"test_sharding_support_value_tagging": "value"}

    @jax.jit
    def wrapped_fn(x):
      return set_xla_metadata(x * 2.0, **metadata)

    text = jax.jit(wrapped_fn).lower(arr).as_text("hlo")
    self._assert_metadata_appears_once_per_op(text, ["multiply"], metadata)

  def test_scan_support_value_tagging(self):
    metadata = {"test_scan_support_value_tagging": "value"}

    fn = lambda carry, x: (carry + x) * 2.0

    def scan_body_val_with_metadata(carry, x):
      tagged_result = set_xla_metadata(fn(carry, x), **metadata)
      return tagged_result, tagged_result

    def scan_fn(init_carry, inputs_arr):
      return jax.lax.scan(scan_body_val_with_metadata, init_carry, inputs_arr)

    inputs = (jnp.array(0.0), jnp.arange(1, 4, dtype=jnp.float32))
    text = jax.jit(scan_fn).lower(*inputs).as_text("hlo")
    self._assert_metadata_appears_once_per_op(text, ["multiply"], metadata)

  def test_shard_map_mixed_mesh_value_tagging(self):
    mesh = jtu.create_mesh((1, 1), ("stage", "fsdp"))
    metadata = {"test_loop_metadata": "yes"}

    @jax.jit
    @jax.shard_map(
        mesh=mesh,
        in_specs=jax.P("stage", None),
        out_specs=jax.P("stage", None),
        axis_names=frozenset({"stage"}),
    )
    def f(x):
      out = jax.lax.fori_loop(0, 2, lambda _, v: v + 1.0, x)
      return set_xla_metadata(out, **metadata)

    hlo_text = f.lower(np.ones((2, 2), dtype=np.float32)).as_text("hlo")
    self._assert_metadata_appears_once_per_op(hlo_text, ["while"], metadata)

  def test_xla_metadata_call_nonstring_values(self):
    f = xla_metadata_call(lambda x: x + 1, flag=True, level=3, ratio=0.5)
    text = jax.jit(f).lower(1.0).as_text()
    self.assertIn('flag = "true"', text)
    self.assertIn('level = "3"', text)
    self.assertIn('ratio = "0.5"', text)

  def test_xla_metadata_call_invalid_value(self):
    with self.assertRaisesRegex(TypeError, "metadata values must be"):
      xla_metadata_call(lambda x: x + 1, bad=object())

  def test_xla_metadata_call_key_named_jaxpr(self):
    f = xla_metadata_call(lambda x: x + 1, jaxpr="v", f="w")
    self.assertIn('jaxpr = "v"', jax.jit(f).lower(1.0).as_text())

  def test_xla_metadata_call_grad_metadata_on_backward_pass(self):
    @xla_metadata_call(a="b")
    def f(x):
      return jnp.sin(x)

    text = jax.jit(jax.grad(f)).lower(1.0).as_text()
    self.assertEqual(text.count('mhlo.frontend_attributes = {a = "b"}'), 2)

  def test_xla_metadata_call2_default_matches_sugar(self):
    text1 = jax.jit(jax.grad(xla_metadata_call(jnp.sin, tag="x"))
                    ).lower(1.0).as_text()
    text2 = jax.jit(jax.grad(xla_metadata_call2(jnp.sin, {"tag": "x"}))
                    ).lower(1.0).as_text()
    self.assertEqual(text1, text2)

  def test_xla_metadata_call2_ad_metadata_drop(self):
    f = xla_metadata_call2(jnp.sin, {"tag": "x"}, ad_metadata='drop')
    text = jax.jit(jax.value_and_grad(f)).lower(1.0).as_text()
    self.assertEqual(text.count('tag = "x"'), 1)

  def test_xla_metadata_call2_ad_metadata_retag(self):
    f = xla_metadata_call2(jnp.sin, {"tag": "x"},
                           ad_metadata={"tag": "x_bwd"})
    text = jax.jit(jax.value_and_grad(f)).lower(1.0).as_text()
    self.assertEqual(text.count('tag = "x"'), 1)
    self.assertEqual(text.count('tag = "x_bwd"'), 1)

  def test_xla_metadata_call2_jvp_keeps_primal_metadata(self):
    f = xla_metadata_call2(jnp.sin, {"tag": "x"}, ad_metadata='drop')
    text = jax.jit(lambda x, t: jax.jvp(f, (x,), (t,))
                   ).lower(1.0, 1.0).as_text()
    self.assertEqual(text.count('tag = "x"'), 1)

  def test_xla_metadata_call2_decorator_forms(self):
    @xla_metadata_call2({"tag": "deco"})
    def f(x):
      return x * 2

    @xla_metadata_call2(metadata={"tag": "kw"}, ad_metadata='drop')
    def g(x):
      return x * 2

    self.assertIn('tag = "deco"', jax.jit(f).lower(1.0).as_text())
    self.assertIn('tag = "kw"', jax.jit(g).lower(1.0).as_text())

  def test_xla_metadata_call2_invalid_args(self):
    with self.assertRaisesRegex(TypeError, "ad_metadata must be"):
      xla_metadata_call2(jnp.sin, {"a": "b"}, ad_metadata="typo")
    with self.assertRaisesRegex(TypeError, "ad_metadata must be"):
      xla_metadata_call2(jnp.sin, {"a": "b"}, ad_metadata=None)
    with self.assertRaisesRegex(TypeError, "expected a callable"):
      xla_metadata_call2(3, {"a": "b"})
    with self.assertRaisesRegex(TypeError, "metadata must be a dict"):
      xla_metadata_call2(jnp.sin, "notadict")

  def test_grad_xla_metadata_call_basic(self):
    @xla_metadata_call(inlineable="false")
    @jax.jit
    def f(x):
      for _ in range(2):
        x = jax.nn.celu(x)
      return x

    jax.jit(jax.grad(f))(3.)  # doesn't crash

  def test_grad_xla_metadata_call_advanced(self):
    @xla_metadata_call(inlineable="false")
    @jax.jit
    def body(x):
      return jax.nn.gelu(x)

    @jax.jit
    def f(x):
      return body(x).sum()

    jax.jit(jax.grad(f))(jnp.array([2.3, 4.5]))  # doesn't crash

  def test_fuse_limit_annotation_works(self):
    @jax.jit
    def f(x):
      y = jnp.sin(x)
      a = jnp.square(x)
      with fuse_limit():
        z = a.sum()
      return y, z

    mlir_str = f.lower(3.0).as_text()
    self.assertIn('FUSE_LIMIT = "true"', mlir_str)

  def test_must_fuse_call_works(self):
    @jax.jit
    def f(x):
      y = jnp.sin(x)
      z = must_fuse_call("333")(lambda x: jnp.square(x).sum())(x)
      return y, z

    mlir_str = f.lower(3.0).as_text()
    self.assertIn('MUST_FUSE = "333"', mlir_str)

  def test_must_fuse_call_with_buffering_level_works(self):
    @jax.jit
    def f(x):
      y = jnp.sin(x)
      z = must_fuse_call("333", buffering_level=3)(
          lambda x: jnp.square(x).sum()
      )(x)
      return y, z

    mlir_str = f.lower(3.0).as_text()
    self.assertIn('MUST_FUSE = "333"', mlir_str)
    self.assertIn('buffering_level = "3"', mlir_str)

  def test_must_fuse_call_with_window_bounds_works(self):
    @jax.jit
    def f(x):
      y = jnp.sin(x)
      z = must_fuse_call(
          "333", kernel_window_bounds=[1, 2, 3], output_window_bounds=[4, 5, 6]
      )(lambda x: jnp.square(x).sum())(x)
      return y, z

    mlir_str = f.lower(3.0).as_text()
    self.assertIn('MUST_FUSE = "333"', mlir_str)
    self.assertIn('kernel_window_bounds = "1,2,3"', mlir_str)
    self.assertIn('output_window_bounds = "4,5,6"', mlir_str)

  def test_must_fuse_call_with_scoped_vmem_limit_kib_works(self):
    @jax.jit
    def f(x):
      y = jnp.sin(x)
      z = must_fuse_call("333", scoped_vmem_limit_kib=8192)(
          lambda x: jnp.square(x).sum()
      )(x)
      return y, z

    mlir_str = f.lower(3.0).as_text()
    self.assertIn('MUST_FUSE = "333"', mlir_str)
    self.assertIn('scoped_vmem_limit_kib = "8192"', mlir_str)

  def test_must_fuse_call_with_integer_config_works(self):
    @jax.jit
    def f(x):
      y = jnp.sin(x)
      z = must_fuse_call("333", integer_config=64)(
          lambda x: jnp.square(x).sum()
      )(x)
      return y, z

    mlir_str = f.lower(3.0).as_text()
    self.assertIn('MUST_FUSE = "333"', mlir_str)
    self.assertIn('integer = "64"', mlir_str)

  def test_must_fuse_call_integer_config_mutually_exclusive_with_window_bounds(
      self,
  ):
    with self.assertRaises(ValueError):
      must_fuse_call("333", integer_config=64, buffering_level=3)
    with self.assertRaises(ValueError):
      must_fuse_call("333", integer_config=64, kernel_window_bounds=[1, 2, 3])
    with self.assertRaises(ValueError):
      must_fuse_call("333", integer_config=64, output_window_bounds=[4, 5, 6])

  def test_while_loop_ref_discharge_preserves_metadata_scoping(self):
    @jax.jit
    def f(x):
      ref = jax.new_ref(x)

      def cond(i):
        with clear_xla_metadata():
          return i < 4

      def body(i):
        with clear_xla_metadata():
          ref[...] = ref[...] + 1.0
          return i + 1

      with set_xla_metadata(loop_only_tag="yes"):
        jax.lax.while_loop(cond, body, jnp.int32(0))
      return jax.freeze(ref)

    mlir_str = f.lower(jnp.float32(0.0)).as_text()
    self.assertEqual(mlir_str.count('loop_only_tag = "yes"'), 1)

  def test_dce_sink_preserves_metadata(self):
    @jax.jit
    def f(x):
      y = x + 1.0
      with set_xla_metadata(tag="first"):
        jax.lax.dce_sink(y, prevent_mlir_dce=True)
      return y

    mlir_str = f.lower(jnp.float32(1.0)).as_text()
    dce_lines = [
        l for l in mlir_str.splitlines() if "custom_call @dce_sink" in l
    ]
    self.assertLen(dce_lines, 1)
    self.assertIn('mhlo.frontend_attributes = {tag = "first"}', dce_lines[0])

  @staticmethod
  def _where_sq(x, y):
    s = jnp.where(jnp.ones((2, 2), dtype=bool), x @ y.T, -1e30)
    return s * s

  @staticmethod
  def _xy():
    return (
        jnp.ones((2, 2), dtype=jnp.float32) * 0.5,
        jnp.ones((2, 2), dtype=jnp.float32) * 0.3,
    )

  def test_must_fuse_call_checkpoint_grad_and_value_and_grad(self):
    inner = must_fuse_call("333")(self._where_sq)
    x, y = self._xy()
    loss = lambda a, b: jnp.sum(jax.checkpoint(inner)(a, b))
    ref = lambda a, b: jnp.sum(self._where_sq(a, b))

    self.assertAllClose(
        jax.grad(loss, argnums=(0, 1))(x, y),
        jax.grad(ref, argnums=(0, 1))(x, y),
    )
    grad_mlir = jax.jit(jax.grad(loss, argnums=(0, 1))).lower(x, y).as_text()
    self.assertEqual(grad_mlir.count('MUST_FUSE = "333"'), 2)

    got_val, got_grad = jax.value_and_grad(loss, argnums=(0, 1))(x, y)
    exp_val, exp_grad = jax.value_and_grad(ref, argnums=(0, 1))(x, y)
    self.assertAllClose(got_val, exp_val)
    self.assertAllClose(got_grad, exp_grad)
    vag_mlir = (
        jax.jit(jax.value_and_grad(loss, argnums=(0, 1))).lower(x, y).as_text()
    )
    self.assertEqual(vag_mlir.count('MUST_FUSE = "333"'), 3)

  def test_must_fuse_call_checkpoint_vjp(self):
    inner = must_fuse_call("333")(self._where_sq)
    x, y = self._xy()
    ct = jnp.array([[1.0, -2.0], [0.5, 1.5]], dtype=jnp.float32)
    got_y, got_vjp = jax.vjp(jax.checkpoint(inner), x, y)
    exp_y, exp_vjp = jax.vjp(self._where_sq, x, y)
    self.assertAllClose(got_y, exp_y)
    self.assertAllClose(got_vjp(ct), exp_vjp(ct))

  def test_must_fuse_call_checkpoint_transforms(self):
    inner = must_fuse_call("333")(self._where_sq)
    x, y = self._xy()
    ref_loss = lambda a, b: jnp.sum(self._where_sq(a, b))
    ref_grad = jax.grad(ref_loss, argnums=(0, 1))(x, y)

    # jit(grad(checkpoint(mfc))) and grad(checkpoint(jit(mfc)))
    self.assertAllClose(
        jax.jit(
            jax.grad(
                lambda a, b: jnp.sum(jax.checkpoint(inner)(a, b)),
                argnums=(0, 1),
            )
        )(x, y),
        ref_grad,
    )
    self.assertAllClose(
        jax.grad(
            lambda a, b: jnp.sum(jax.checkpoint(jax.jit(inner))(a, b)),
            argnums=(0, 1),
        )(x, y),
        ref_grad,
    )
    # nested checkpoint and prevent_cse=False
    self.assertAllClose(
        jax.grad(
            lambda a, b: jnp.sum(jax.checkpoint(jax.checkpoint(inner))(a, b)),
            argnums=(0, 1),
        )(x, y),
        ref_grad,
    )
    self.assertAllClose(
        jax.grad(
            lambda a, b: jnp.sum(
                jax.checkpoint(inner, prevent_cse=False)(a, b)
            ),
            argnums=(0, 1),
        )(x, y),
        ref_grad,
    )
    # partial-known grad (only arg 0 differentiated)
    self.assertAllClose(
        jax.grad(lambda a, b: jnp.sum(jax.checkpoint(inner)(a, b)), argnums=0)(
            x, y
        ),
        jax.grad(ref_loss, argnums=0)(x, y),
    )

  def test_must_fuse_call_checkpoint_vmap_and_scan_grad(self):
    inner = must_fuse_call("333")(self._where_sq)
    xs = jnp.arange(12, dtype=jnp.float32).reshape(3, 2, 2) * 0.1
    ys = (jnp.arange(12, dtype=jnp.float32).reshape(3, 2, 2) + 1.0) * 0.1

    loss = lambda a, b: jnp.sum(jax.checkpoint(inner)(a, b))
    ref = lambda a, b: jnp.sum(self._where_sq(a, b))
    self.assertAllClose(
        jax.vmap(jax.grad(loss, argnums=(0, 1)))(xs, ys),
        jax.vmap(jax.grad(ref, argnums=(0, 1)))(xs, ys),
    )

    def run_scan(fn, init, seq):
      def step(carry, elem):
        out = fn(carry, elem)
        return carry + 0.1 * out, out

      carry, outs = jax.lax.scan(step, init, seq)
      return jnp.sum(carry) + jnp.sum(outs)

    init, _ = self._xy()
    self.assertAllClose(
        jax.grad(run_scan, argnums=(1, 2))(jax.checkpoint(inner), init, ys),
        jax.grad(run_scan, argnums=(1, 2))(self._where_sq, init, ys),
    )

  def test_xla_metadata_call2_checkpoint_ad_metadata(self):
    x, y = self._xy()
    ref_grad = jax.grad(
        lambda a, b: jnp.sum(self._where_sq(a, b)), argnums=(0, 1)
    )(x, y)

    dropped = xla_metadata_call2(
        self._where_sq, {"MUST_FUSE": "333"}, ad_metadata="drop"
    )
    loss_drop = lambda a, b: jnp.sum(jax.checkpoint(dropped)(a, b))
    self.assertAllClose(jax.grad(loss_drop, argnums=(0, 1))(x, y), ref_grad)
    self.assertEqual(
        jax.jit(jax.grad(loss_drop, argnums=(0, 1)))
        .lower(x, y)
        .as_text()
        .count('MUST_FUSE = "333"'),
        1,
    )
    self.assertEqual(
        jax.jit(jax.value_and_grad(loss_drop, argnums=(0, 1)))
        .lower(x, y)
        .as_text()
        .count('MUST_FUSE = "333"'),
        2,
    )

    retagged = xla_metadata_call2(
        self._where_sq,
        {"MUST_FUSE": "fwd_tag"},
        ad_metadata={"MUST_FUSE": "bwd_tag"},
    )
    loss_retag = lambda a, b: jnp.sum(jax.checkpoint(retagged)(a, b))
    self.assertAllClose(jax.grad(loss_retag, argnums=(0, 1))(x, y), ref_grad)
    retag_mlir = (
        jax.jit(jax.grad(loss_retag, argnums=(0, 1))).lower(x, y).as_text()
    )
    self.assertEqual(retag_mlir.count('MUST_FUSE = "fwd_tag"'), 1)
    self.assertEqual(retag_mlir.count('MUST_FUSE = "bwd_tag"'), 1)

  def test_must_fuse_call_checkpoint_multi_output(self):
    def f(x, y):
      s = jnp.where(jnp.ones((2, 2), dtype=bool), x @ y.T, -1e30)
      return s * s, s + x

    x, y = self._xy()
    loss = lambda fn, a, b: jnp.sum(fn(a, b)[0] + fn(a, b)[1])
    inner = must_fuse_call("333")(f)
    self.assertAllClose(
        jax.grad(loss, argnums=(1, 2))(jax.checkpoint(inner), x, y),
        jax.grad(loss, argnums=(1, 2))(f, x, y),
    )

  def test_must_fuse_call_checkpoint_second_order_grad(self):
    def f(x):
      s = jnp.where(jnp.array(True), x * x, -1.0)
      return s * s

    x = jnp.float32(0.7)
    self.assertAllClose(
        jax.grad(jax.grad(jax.checkpoint(must_fuse_call("333")(f))))(x),
        jax.grad(jax.grad(f))(x),
    )

  def test_xla_metadata_call2_non_ad_partial_eval_preserves_metadata(self):
    def f(x, y):
      return jnp.sin(x) + jnp.cos(y), jnp.cos(y) * 2.0

    f_tagged = xla_metadata_call2(
        f, {"tag": "primal_only"}, ad_metadata="drop"
    )
    x = jnp.array([0.5, 1.0], dtype=jnp.float32)
    y = jnp.array([2.0, -1.0], dtype=jnp.float32)

    dbg = api_util.debug_info("test_pe", f_tagged, (x, y), {})
    pvals_in = [pe.PartialVal.unknown(core.typeof(x)), pe.PartialVal.known(y)]
    jaxpr_unk, pvals_out, consts = pe.trace_to_jaxpr_nounits(
        lu.wrap_init(f_tagged, debug_info=dbg), pvals_in
    )
    self.assertFalse(pvals_out[0].is_known())
    self.assertTrue(pvals_out[1].is_known())
    self.assertAllClose(pvals_out[1].get_known(), jnp.cos(y) * 2.0)
    (unk_out,) = core.eval_jaxpr(jaxpr_unk, consts, x)
    self.assertAllClose(unk_out, jnp.sin(x) + jnp.cos(y))
    (eqn,) = jaxpr_unk.eqns
    self.assertEqual(eqn.params["xla_metadata"], (("tag", "primal_only"),))
    self.assertEqual(eqn.params["ad_metadata"], ())


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
