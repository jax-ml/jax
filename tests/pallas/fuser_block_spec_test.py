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

import functools
import itertools

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import lax
from jax._src import config
from jax._src import core
from jax._src import custom_derivatives
from jax._src import source_info_util
from jax._src import state
from jax._src import test_util as jtu
from jax._src.interpreters.remat import remat_transform
from jax._src.pallas import einshape as einshape_lib
from jax._src.pallas import primitives as pallas_primitives
from jax._src.pallas.fuser import block_spec as block_spec_lib
from jax._src.pallas.fuser import custom_fusion_lib
from jax.experimental import checkify
from jax.experimental import pallas as pl
import jax.numpy as jnp
import numpy as np

jax.config.parse_flags_with_absl()


class PullBlockSpecTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    if config.enable_x64.value:
      self.skipTest('x64 not supported')

  def test_identity(self):

    def f(x):
      return x

    in_type = jax.ShapeDtypeStruct((512, 512), jnp.float32)
    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        f, in_type
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((128, 128), lambda i, j, k: (i, j))
    kernel_fn, (value_block_specs, in_block_spec), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=3,
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
        )(new_values, in_type)
    )
    # We should have no new values or scalar prefetch values.
    self.assertEmpty(scalar_prefetch_values)
    self.assertEmpty(value_block_specs)
    self.assertEqual(in_block_spec.block_shape, (128, 128))
    self.assertEqual(in_block_spec.index_map(0, 1, 2), (0, 1))

    x = np.ones((128, 128), dtype=np.float32)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0), scalar_prefetch_values, new_values, x),
        x,
    )

  def test_pull_block_spec_with_none_in_pytree(self):
    def f(vals, g):
      x, none_val = vals
      assert none_val is None
      return g + x

    in_type = jax.ShapeDtypeStruct((512, 512), jnp.float32)
    out_spec = pl.BlockSpec((128, 128), lambda i, j: (i, j))
    kernel_fn, (in_specs, g_spec), _ = block_spec_lib.pull_block_spec(
        f,
        out_spec,
        grid_len=2,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )((in_type, None), in_type)

    self.assertEqual(in_specs[0].block_shape, (128, 128))
    self.assertIsNone(in_specs[1])
    self.assertEqual(g_spec.block_shape, (128, 128))

    x = np.ones((128, 128), dtype=np.float32)
    g = 2.0 * np.ones((128, 128), dtype=np.float32)
    out = kernel_fn((0, 0), (), (x, None), g)
    np.testing.assert_array_equal(out, x + g)

    with self.assertRaisesRegex(ValueError, 'Expected .* PyTree, got .*'):
      kernel_fn((0, 0), (), (x, 1.0), g)

    with self.assertRaisesRegex(ValueError, 'Expected .* PyTree, got .*'):
      kernel_fn((0, 0), (), [x, None], g)

  @parameterized.named_parameters(
      ('transpose', 'ab->ba', (32, 32), (16, 16), {}, (16, 16)),
      (
          'bcnt_to_bn_ct',
          'bcnt->(bn)(ct)',
          (2, 4, 8, 16),
          (8, 32),
          {},
          (1, 2, 8, 16),
      ),
      (
          'split_dims',
          '(ab)c->abc',
          (32, 64),
          (2, 8, 16),
          {'a': 4, 'b': 8},
          (16, 16),
      ),
      ('merge_dims', 'abc->(ab)c', (4, 8, 64), (16, 16), {}, (2, 8, 16)),
      (
          'split_transpose_merge',
          'a(bc)->c(ba)',
          (16, 32),
          (8, 16),
          {'b': 4, 'c': 8},
          (16, 8),
      ),
      (
          'multi_split_merge',
          '(ab)(cd)->(ac)(bd)',
          (8, 128),
          (2, 64),
          {'a': 2, 'b': 4, 'c': 8, 'd': 16},
          (4, 32),
      ),
  )
  def test_einshape_in_input_fusion(
      self, equation, in_shape, out_block_shape, sizes, expected_in_block_shape
  ):
    def f(x):
      return einshape_lib.einshape(equation, x, **sizes)

    in_type = jax.ShapeDtypeStruct(in_shape, jnp.float32)
    f2, new_values, _ = block_spec_lib.get_fusion_values(f, in_type)

    out_eval = jax.eval_shape(
        lambda v: einshape_lib.einshape(equation, v, **sizes), in_type
    )
    grid = tuple(s // bs for s, bs in zip(out_eval.shape, out_block_shape))

    block_spec = pl.BlockSpec(
        block_shape=out_block_shape, index_map=lambda *pids: pids
    )
    _, (_, in_block_spec), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=len(grid),
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values, in_type)

    self.assertEqual(in_block_spec.block_shape, expected_in_block_shape)

  def test_einshape_in_input_fusion_non_contiguous_raises(self):
    def f(x):
      return einshape_lib.einshape('(ab)c->abc', x, a=4, b=8)

    in_type = jax.ShapeDtypeStruct((32, 64), jnp.float32)
    f2, new_values, _ = block_spec_lib.get_fusion_values(f, in_type)

    out_block_shape = (2, 4, 16)
    block_spec = pl.BlockSpec(
        block_shape=out_block_shape, index_map=lambda *pids: pids
    )
    with self.assertRaisesRegex(
        NotImplementedError, 'SplitDims slice .* is non-contiguous'
    ):
      block_spec_lib.pull_block_spec(
          f2,
          block_spec,
          grid_len=3,
          scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
      )(new_values, in_type)

  def test_einshape_in_input_fusion_unblocked_split(self):
    def f(x):
      return einshape_lib.einshape('(ab)c->abc', x, a=4, b=8)

    in_type = jax.ShapeDtypeStruct((32, 64), jnp.float32)
    f2, new_values, _ = block_spec_lib.get_fusion_values(f, in_type)
    out_block_shape = (None, None, 16)
    block_spec = pl.BlockSpec(
        block_shape=out_block_shape, index_map=lambda *pids: pids
    )
    _, (_, in_block_spec), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=1,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values, in_type)

    self.assertEqual(in_block_spec.block_shape, (None, 16))

  def test_einshape_in_input_fusion_partial_unblocked_split(self):
    def f(x):
      return einshape_lib.einshape('(ab)c->abc', x, a=4, b=8)

    in_type = jax.ShapeDtypeStruct((32, 64), jnp.float32)
    f2, new_values, _ = block_spec_lib.get_fusion_values(f, in_type)
    out_block_shape = (None, 8, 16)
    block_spec = pl.BlockSpec(
        block_shape=out_block_shape, index_map=lambda *pids: pids
    )
    _, (_, in_block_spec), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=1,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values, in_type)

    self.assertEqual(in_block_spec.block_shape, (32, 16))

  def test_einshape_in_input_fusion_invalid_merge_block_size(self):
    def f(x):
      return einshape_lib.einshape('abc->(ab)c', x)

    in_type = jax.ShapeDtypeStruct((4, 8, 64), jnp.float32)
    f2, new_values, _ = block_spec_lib.get_fusion_values(f, in_type)
    out_block_shape = (64, 16)
    block_spec = pl.BlockSpec(
        block_shape=out_block_shape, index_map=lambda *pids: pids
    )
    with self.assertRaises(NotImplementedError):
      block_spec_lib.pull_block_spec(
          f2,
          block_spec,
          grid_len=1,
          scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
      )(new_values, in_type)

  @parameterized.named_parameters(
      ('transpose', 'ab->ba', (32, 32), (16, 16), {}, (16, 16)),
      (
          'bcnt_to_bn_ct',
          'bcnt->(bn)(ct)',
          (2, 4, 8, 16),
          (1, 2, 8, 16),
          {},
          (8, 32),
      ),
      (
          'split_dims',
          '(ab)c->abc',
          (32, 64),
          (16, 16),
          {'a': 4, 'b': 8},
          (2, 8, 16),
      ),
      ('merge_dims', 'abc->(ab)c', (4, 8, 64), (2, 8, 16), {}, (16, 16)),
      (
          'split_transpose_merge',
          'a(bc)->c(ba)',
          (16, 32),
          (16, 8),
          {'b': 4, 'c': 8},
          (8, 16),
      ),
      (
          'multi_split_merge',
          '(ab)(cd)->(ac)(bd)',
          (8, 128),
          (4, 32),
          {'a': 2, 'b': 4, 'c': 8, 'd': 16},
          (2, 64),
      ),
  )
  def test_einshape_in_output_fusion(
      self, equation, in_shape, in_block_shape, sizes, expected_out_block_shape
  ):
    def f(x):
      return einshape_lib.einshape(equation, x, **sizes)

    in_type = jax.ShapeDtypeStruct(in_shape, jnp.float32)
    f2, new_values, _ = block_spec_lib.get_fusion_values(f, in_type)

    grid = tuple(s // bs for s, bs in zip(in_shape, in_block_shape))
    block_spec = pl.BlockSpec(
        block_shape=in_block_shape, index_map=lambda *pids: pids
    )
    _, _, _, _, out_block_spec = block_spec_lib.push_pull_block_spec(
        f2,
        block_spec,
        grid_len=len(grid),
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values, in_type)

    self.assertEqual(out_block_spec.block_shape, expected_out_block_shape)

  def test_einshape_in_output_fusion_non_contiguous_raises(self):
    def f(x):
      return einshape_lib.einshape('abc->(ab)c', x)

    in_type = jax.ShapeDtypeStruct((4, 8, 64), jnp.float32)
    f2, new_values, _ = block_spec_lib.get_fusion_values(f, in_type)

    in_block_shape = (2, 4, 16)
    block_spec = pl.BlockSpec(
        block_shape=in_block_shape, index_map=lambda *pids: pids
    )
    with self.assertRaisesRegex(
        NotImplementedError, 'SplitDims slice .* is non-contiguous'
    ):
      block_spec_lib.push_pull_block_spec(
          f2,
          block_spec,
          grid_len=3,
          scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
      )(new_values, in_type)

  def test_einshape_in_output_fusion_unblocked_merge(self):
    def f(x):
      return einshape_lib.einshape('abc->(ab)c', x)

    in_type = jax.ShapeDtypeStruct((4, 8, 64), jnp.float32)
    f2, new_values, _ = block_spec_lib.get_fusion_values(f, in_type)
    in_block_shape = (None, None, 16)
    block_spec = pl.BlockSpec(
        block_shape=in_block_shape, index_map=lambda *pids: pids
    )
    _, _, _, _, out_block_spec = block_spec_lib.push_pull_block_spec(
        f2,
        block_spec,
        grid_len=3,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values, in_type)

    self.assertEqual(out_block_spec.block_shape, (None, 16))

  def test_einshape_in_output_fusion_partial_unblocked_merge(self):
    def f(x):
      return einshape_lib.einshape('abc->(ab)c', x)

    in_type = jax.ShapeDtypeStruct((4, 8, 64), jnp.float32)
    f2, new_values, _ = block_spec_lib.get_fusion_values(f, in_type)
    in_block_shape = (None, 8, 16)
    block_spec = pl.BlockSpec(
        block_shape=in_block_shape, index_map=lambda *pids: pids
    )
    # Pushing (None, 8, 16) produces (32, 16), which pulls back as (4, 8, 16)
    # rather than (None, 8, 16), so push_pull_block_spec rejects the mismatch.
    with self.assertRaisesRegex(
        ValueError, 'Inconsistent block specs in push_pull_block_spec'
    ):
      block_spec_lib.push_pull_block_spec(
          f2,
          block_spec,
          grid_len=3,
          scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
      )(new_values, in_type)

  def test_einshape_in_output_fusion_invalid_split_block_size(self):
    def f(x):
      return einshape_lib.einshape('(ab)c->abc', x, a=4, b=8)

    in_type = jax.ShapeDtypeStruct((32, 64), jnp.float32)
    f2, new_values, _ = block_spec_lib.get_fusion_values(f, in_type)
    in_block_shape = (64, 16)
    block_spec = pl.BlockSpec(
        block_shape=in_block_shape, index_map=lambda *pids: pids
    )
    with self.assertRaises(NotImplementedError):
      block_spec_lib.push_pull_block_spec(
          f2,
          block_spec,
          grid_len=2,
          scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
      )(new_values, in_type)

  @parameterized.named_parameters(
      ('transpose', 'ab->ba', (32, 32), (16, 16), {}, (16, 16)),
      (
          'bcnt_to_bn_ct',
          'bcnt->(bn)(ct)',
          (2, 4, 8, 16),
          (1, 2, 8, 16),
          {},
          (8, 32),
      ),
      (
          'split_dims',
          '(ab)c->abc',
          (32, 64),
          (16, 16),
          {'a': 4, 'b': 8},
          (2, 8, 16),
      ),
      ('merge_dims', 'abc->(ab)c', (4, 8, 64), (2, 8, 16), {}, (16, 16)),
      (
          'split_transpose_merge',
          'a(bc)->c(ba)',
          (16, 32),
          (16, 8),
          {'b': 4, 'c': 8},
          (8, 16),
      ),
      (
          'multi_split_merge',
          '(ab)(cd)->(ac)(bd)',
          (8, 128),
          (4, 32),
          {'a': 2, 'b': 4, 'c': 8, 'd': 16},
          (2, 64),
      ),
  )
  def test_einshape_push_pull_round_trip(
      self, equation, in_shape, in_block_shape, sizes, expected_out_block_shape
  ):
    def f(x):
      return einshape_lib.einshape(equation, x, **sizes)

    in_type = jax.ShapeDtypeStruct(in_shape, jnp.float32)
    f2, new_values, _ = block_spec_lib.get_fusion_values(f, in_type)
    grid = tuple(s // bs for s, bs in zip(in_shape, in_block_shape))
    in_block_spec = pl.BlockSpec(
        block_shape=in_block_shape, index_map=lambda *pids: pids
    )

    kernel_fn, _, _, _, out_block_spec = block_spec_lib.push_pull_block_spec(
        f2,
        in_block_spec,
        grid_len=len(grid),
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values, in_type)
    self.assertEqual(out_block_spec.block_shape, expected_out_block_shape)

    _, (_, round_trip_in_spec), _ = block_spec_lib.pull_block_spec(
        f2,
        out_block_spec,
        grid_len=len(grid),
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values, in_type)
    self.assertEqual(round_trip_in_spec.block_shape, in_block_shape)
    for pids in np.ndindex(*grid):
      self.assertEqual(
          tuple(int(v) for v in round_trip_in_spec.index_map(*pids)),
          pids,
      )

    x_tile = jnp.arange(
        int(np.prod(in_block_shape)), dtype=jnp.float32
    ).reshape(in_block_shape)
    out_tile = kernel_fn((0,) * len(grid), (), new_values, x_tile)
    self.assertEqual(out_tile.shape, expected_out_block_shape)

  def test_const(self):

    x = np.ones((512, 512), dtype=np.float32)

    def f():
      return x

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    self.assertLen(new_values, 1)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((128, 128), lambda i, j, k: (i, j))
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=3,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    self.assertLen(value_block_specs, 1)
    self.assertEmpty(scalar_prefetch_values)
    self.assertEqual(value_block_specs[0].block_shape, (128, 128))
    self.assertEqual(value_block_specs[0].index_map(0, 1, 2), (0, 1))

    x_block = np.ones((128, 128), dtype=np.float32)
    np.testing.assert_array_equal(
        kernel_fn(
            (0, 0, 0),
            scalar_prefetch_values,
            (np.ones((128, 128), dtype=np.float32),),
        ),
        x_block,
    )

  @parameterized.parameters([
      jnp.exp,
      jnp.tanh,
      functools.partial(pallas_primitives.multiple_of, values=(32,)),
  ])
  def test_elementwise(self, fn):

    def f(x):
      return fn(x)

    in_type = jax.ShapeDtypeStruct((512, 512), jnp.float32)
    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        f, in_type
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((128, 128), lambda i, j, k: (i, j))
    kernel_fn, (value_block_specs, in_block_spec), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=3,
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(
                0
            ),
        )(new_values, in_type)
    )
    self.assertEmpty(value_block_specs)
    self.assertEqual(in_block_spec.block_shape, (128, 128))
    self.assertEqual(in_block_spec.index_map(0, 1, 2), (0, 1))

    x = np.ones((128, 128), dtype=np.float32)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0), scalar_prefetch_values, (), x),
        fn(x),
    )

  @parameterized.parameters([jnp.exp, jnp.tanh])
  def test_elementwise_bias(self, fn):

    b = np.ones((512, 512), dtype=np.float32)

    def f(x):
      return fn(x) + b

    in_type = jax.ShapeDtypeStruct((512, 512), jnp.float32)
    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        f, in_type
    )
    self.assertLen(new_values, 1)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((128, 128), lambda i, j, k: (i, j))
    kernel_fn, (value_block_specs, in_block_spec), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=3,
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
        )(new_values, in_type)
    )
    self.assertLen(value_block_specs, 1)
    self.assertEqual(value_block_specs[0].block_shape, (128, 128))
    self.assertEqual(value_block_specs[0].index_map(0, 1, 2), (0, 1))
    self.assertEqual(in_block_spec.block_shape, (128, 128))
    self.assertEqual(in_block_spec.index_map(0, 1, 2), (0, 1))

    x = np.ones((128, 128), dtype=np.float32)
    b = np.ones((128, 128), dtype=np.float32)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0), scalar_prefetch_values, (b,), x),
        fn(x) + b,
    )

  def test_custom_fusion(self):
    @custom_fusion_lib.custom_fusion
    def fn(x, y):
      return x + y

    fn.def_pull_block_spec(lambda bss: (bss[0], bss[0]))
    fn.def_push_block_spec(lambda bss: (bss[0],))
    fn.def_eval_rule(lambda _, x, y: (fn(x, y),))

    in_type = (
        jax.ShapeDtypeStruct((512, 512), jnp.float32),
        jax.ShapeDtypeStruct((512, 512), jnp.float32),
    )
    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        fn, *in_type
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((128, 128), lambda i, j, k: (i, j))
    kernel_fn, (value_block_specs, *in_block_specs), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=3,
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
        )(new_values, *in_type)
    )
    self.assertEmpty(value_block_specs)
    self.assertLen(in_block_specs, 2)
    x_block_spec, y_block_spec = in_block_specs
    self.assertEqual(x_block_spec.block_shape, (128, 128))
    self.assertEqual(
        x_block_spec.index_map(0, 1, 2), block_spec.index_map(0, 1, 2)
    )
    self.assertEqual(y_block_spec.block_shape, (128, 128))
    self.assertEqual(
        y_block_spec.index_map(0, 1, 2), block_spec.index_map(0, 1, 2)
    )

    x = np.ones((128, 128), dtype=np.float32)
    y = np.ones((128, 128), dtype=np.float32)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0), scalar_prefetch_values, new_values, x, y), x + y
    )

  def test_custom_fusion_prefetch(self):
    @custom_fusion_lib.custom_fusion
    def fn(x):
      return x * 2.0

    fn.def_pull_block_spec(lambda bss: bss)
    fn.def_push_block_spec(lambda bss: bss)

    @fn.def_eval_rule
    def eval_rule(ctx, x):
      self.assertIsNotNone(ctx.scalar_prefetch)
      sp_handler = block_spec_lib.make_scalar_prefetch_handler(0)
      prefetch_val = sp_handler(*ctx.scalar_prefetch)
      return (fn(x) + prefetch_val,)

    in_type = jax.ShapeDtypeStruct((512, 512), jnp.float32)
    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        fn, in_type
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((128, 128), lambda i, j, k, *sp: (i, j))
    kernel_fn, (value_block_specs, in_block_spec), _ = (
        block_spec_lib.pull_block_spec(f2, block_spec, grid_len=3)(
            new_values, in_type
        )
    )
    self.assertEmpty(value_block_specs)
    self.assertEqual(in_block_spec.block_shape, (128, 128))

    x = np.ones((128, 128), dtype=np.float32)
    prefetch_val = np.float32(5.0)
    scalar_prefetch_inputs = (prefetch_val,)
    result = kernel_fn((0, 0, 0), scalar_prefetch_inputs, new_values, x)
    np.testing.assert_array_equal(result, x * 2.0 + 5.0)

  def _make_group_add_fusion(
      self,
      *,
      x_index_fn=None,
      eval_rule=None,
      scale=None,
      pallas_bias=None,
  ):
    @custom_fusion_lib.custom_fusion
    def group_add(x, w):
      out = x + w[0]
      return out if scale is None else out * scale

    if pallas_bias is not None:
      group_add.def_pallas_impl(
          lambda x, w: (
              (x + w[0]) * (1.0 if scale is None else scale) + pallas_bias
          )
      )

    @group_add.def_pull_block_spec_with_ctx
    def _(ctx, out_bts):
      (out,) = out_bts
      idx = out.block_index_transform
      x_bt = (
          out
          if x_index_fn is None
          else out.replace(block_index_transform=x_index_fn(ctx, idx))
      )
      w_bt = out.replace(
          block_shape=(None, *out.block_shape),
          block_index_transform=lambda *i: (
              ctx.get_extra_index('group_id'),
              *idx(*i),
          ),
      )
      return (x_bt, w_bt)

    group_add.def_push_block_spec(lambda in_bss: (in_bss[0],))
    group_add.def_eval_rule(
        eval_rule
        or (lambda _, x, w: (x + w if scale is None else (x + w) * scale,))
    )
    return group_add

  def test_custom_fusion_pull_ctx_extra_index_maps_and_program_ids(self):
    group_add = self._make_group_add_fusion(
        x_index_fn=lambda ctx, idx: lambda *i: (
            idx(*i)[0],
            ctx.program_ids[1],
        ),
    )

    row_offset = jnp.array(128, dtype=jnp.int32)
    x_arr = jax.ShapeDtypeStruct((512, 128), jnp.float32)
    w_arr = jax.ShapeDtypeStruct((4, 256, 128), jnp.float32)

    def fused(x, w):
      return group_add(lax.dynamic_slice(x, (row_offset, 0), (256, 128)), w)

    f2, values, sp_values = block_spec_lib.get_fusion_values(
        fused, x_arr, w_arr
    )
    self.assertEmpty(values)
    self.assertLen(sp_values, 1)

    bs = pl.BlockSpec((128, 128), lambda i, j, *sp: (i, 0))
    group_id_sp = block_spec_lib.make_scalar_prefetch_handler(0)
    fusion_sp = block_spec_lib.make_scalar_prefetch_handler(1)
    kernel_fn, (_, x_bs, w_bs), _ = block_spec_lib.pull_block_spec(
        f2,
        bs,
        scalar_prefetch_handler=fusion_sp,
        grid_len=2,
        extra_index_maps={'group_id': lambda i, j, *sp: group_id_sp(*sp)[i]},
    )(values, x_arr, w_arr)

    group_ids = jnp.array([2, 3], dtype=jnp.int32)
    kernel_sp = (group_ids, (jnp.array([128], dtype=jnp.int32),))
    # row_offset=128 shifts x's block row by 1; col comes from program_ids[1].
    self.assertEqual(x_bs.index_map(1, 0, *kernel_sp), (2, 0))
    self.assertEqual(x_bs.index_map(1, 7, *kernel_sp), (2, 7))
    self.assertEqual(w_bs.block_shape, (None, 128, 128))
    self.assertEqual(w_bs.index_map(0, 0, *kernel_sp), (2, 0, 0))
    self.assertEqual(w_bs.index_map(1, 0, *kernel_sp), (3, 1, 0))

    x_blk = np.ones((128, 128), dtype=np.float32)
    w_blk = np.full((128, 128), 3.0, dtype=np.float32)
    np.testing.assert_array_equal(
        kernel_fn((1, 0), kernel_sp, values, x_blk, w_blk), x_blk + w_blk
    )

  def test_custom_fusion_pull_ctx_strict_mode_dag(self):
    def make_cf(key: str | None, pid_axis: int = 0):
      @custom_fusion_lib.custom_fusion
      def cf(w):
        return w[0]

      @cf.def_pull_block_spec_with_ctx
      def _(ctx, out_bts):
        (out,) = out_bts
        idx = out.block_index_transform
        return (
            out.replace(
                block_shape=(None, *out.block_shape),
                block_index_transform=lambda *i: (
                    ctx.get_extra_index(key)
                    if key is not None
                    else ctx.program_ids[pid_axis],
                    *idx(*i),
                ),
            ),
        )

      cf.def_eval_rule(lambda _, w: (w,))
      return cf

    w_type = jax.ShapeDtypeStruct((4, 256, 128), jnp.float32)
    bs = pl.BlockSpec((128, 128), lambda i, j, *sp: (i, 0))
    extra = {
        'group_id': lambda i, j, gids: gids[i],
        'other_id': lambda i, j, gids: gids[j],
    }

    cf_g1, cf_g2 = make_cf('group_id'), make_cf('group_id')
    _, (w_bs,), _ = block_spec_lib.pull_block_spec(
        lambda w: cf_g1(w) + cf_g2(w),
        bs,
        grid_len=2,
        strict_mode=True,
        extra_index_maps=extra,
    )(w_type)
    self.assertEqual(w_bs.index_map(1, 0, jnp.array([2, 3])), (3, 1, 0))

    cf_other = make_cf('other_id')
    with self.assertRaisesRegex(ValueError, 'Fusion contains a DAG'):
      block_spec_lib.pull_block_spec(
          lambda w: cf_g1(w) + cf_other(w),
          bs,
          grid_len=2,
          strict_mode=True,
          extra_index_maps=extra,
      )(w_type)

    cf_p0, cf_p1 = make_cf(None, 0), make_cf(None, 1)
    with self.assertRaisesRegex(ValueError, 'Fusion contains a DAG'):
      block_spec_lib.pull_block_spec(
          lambda w: cf_p0(w) + cf_p1(w),
          bs,
          grid_len=2,
          strict_mode=True,
      )(w_type)

  def test_custom_fusion_pull_ctx_errors(self):
    def make_id_cf(pull_rule):
      cf = custom_fusion_lib.custom_fusion(lambda x: x)
      cf.def_pull_block_spec_with_ctx(pull_rule)
      cf.def_eval_rule(lambda _, x: (x,))
      return cf

    dup = custom_fusion_lib.custom_fusion(lambda x: x)
    dup.def_pull_block_spec(lambda bts: bts)
    with self.assertRaisesRegex(ValueError, 'already defined'):
      dup.def_pull_block_spec_with_ctx(lambda ctx, bts: bts)

    in_type = jax.ShapeDtypeStruct((256, 128), jnp.float32)
    bs = pl.BlockSpec((128, 128), lambda i: (i, 0))
    extra = {'group_id': lambda i: i}
    with self.assertRaisesRegex(ValueError, 'grid_len'):
      block_spec_lib.pull_block_spec(lambda x: x, bs, extra_index_maps=extra)(
          in_type
      )

    with self.assertRaisesRegex(ValueError, 'grid_len'):
      block_spec_lib.push_pull_block_spec(
          lambda values, x: x, bs, extra_index_maps=extra
      )((), in_type)

    eager_pid = make_id_cf(lambda ctx, bts: (ctx.program_ids, bts)[1])
    with self.assertRaisesRegex(ValueError, 'inside a block_index_transform'):
      block_spec_lib.pull_block_spec(eager_pid, bs, grid_len=1)(in_type)
    with self.assertRaisesRegex(ValueError, 'grid_len'):
      block_spec_lib.pull_block_spec(eager_pid, bs, grid_len=None)(in_type)

    bad_key = make_id_cf(
        lambda ctx, bts: (
            bts[0].replace(
                block_index_transform=lambda *i: (
                    ctx.get_extra_index('missing'),
                    0,
                )
            ),
        )
    )
    _, (bad_bs,), _ = block_spec_lib.pull_block_spec(
        bad_key, bs, grid_len=1, extra_index_maps=extra
    )(in_type)
    with self.assertRaisesRegex(KeyError, 'missing'):
      bad_bs.index_map(0)

    eager_extra = make_id_cf(
        lambda ctx, bts: (ctx.get_extra_index('group_id'), bts)[1]
    )
    with self.assertRaisesRegex(ValueError, 'inside a block_index_transform'):
      block_spec_lib.pull_block_spec(
          eager_extra, bs, grid_len=1, extra_index_maps=extra
      )(in_type)

  def test_custom_fusion_pull_ctx_nested_jit_and_push_pull(self):
    cf = self._make_group_add_fusion(
        x_index_fn=lambda ctx, idx: lambda *i: (
            ctx.get_extra_index('group_id'),
            idx(*i)[1],
        ),
        eval_rule=lambda ctx, x, w: (
            x + w + jnp.float32(ctx.out_block_indices[0][0]),
        ),
    )

    # Chaining cf(cf(x, w1), w2) forces the inner cf's eval_rule to evaluate
    # the outer cf's pulled index_map (which calls ctx.get_extra_index) inside
    # _call_jaxpr_eval_rule.
    @jax.jit
    def wrapped(x, w1, w2):
      return cf(cf(x, w1), w2)

    x_type = jax.ShapeDtypeStruct((256, 128), jnp.float32)
    w_type = jax.ShapeDtypeStruct((4, 256, 128), jnp.float32)
    bs = pl.BlockSpec((128, 128), lambda i, *sp: (i, 0))
    group_ids = jnp.array([1, 3], dtype=jnp.int32)
    extra = {'group_id': lambda i, gids: gids[i]}

    kernel_fn, (x_bs, w1_bs, w2_bs), _ = block_spec_lib.pull_block_spec(
        wrapped, bs, grid_len=1, extra_index_maps=extra
    )(x_type, w_type, w_type)
    self.assertEqual(x_bs.index_map(1, group_ids), (3, 0))
    self.assertEqual(w1_bs.index_map(1, group_ids), (3, 3, 0))
    self.assertEqual(w2_bs.index_map(1, group_ids), (3, 1, 0))
    x_blk = np.ones((128, 128), dtype=np.float32)
    w_blk = np.full((128, 128), 2.0, dtype=np.float32)
    # Inner cf sees out_idx[0] == group_ids[1] == 3; outer sees out_idx[0] == 1.
    np.testing.assert_array_equal(
        kernel_fn((1,), (group_ids,), x_blk, w_blk, w_blk),
        (x_blk + w_blk + 3.0) + w_blk + 1.0,
    )

    # Also verify push_pull_block_spec forwards extra_index_maps.
    pp_fn, (w_pp_bs,), _, _, _ = block_spec_lib.push_pull_block_spec(
        lambda values, acc: cf(acc, values[0]),
        bs,
        grid_len=1,
        extra_index_maps=extra,
    )((w_type,), x_type)
    self.assertEqual(w_pp_bs.index_map(1, group_ids), (3, 1, 0))
    np.testing.assert_array_equal(
        pp_fn((1,), (group_ids,), (w_blk,), x_blk),
        x_blk + w_blk + 1.0,
    )

  def test_custom_fusion_consts_arity(self):
    scale = jnp.array([[2.0]], dtype=jnp.float32)
    pallas_bias = jnp.array([[1.0]], dtype=jnp.float32)
    cf = self._make_group_add_fusion(scale=scale, pallas_bias=pallas_bias)

    x_type = jax.ShapeDtypeStruct((256, 128), jnp.float32)
    w_type = jax.ShapeDtypeStruct((4, 256, 128), jnp.float32)
    bs = pl.BlockSpec((128, 128), lambda i, *sp: (i, 0))
    group_ids = jnp.array([1, 3], dtype=jnp.int32)
    extra = {'group_id': lambda i, gids: gids[i]}

    pp_fn, (w_pp_bs,), _, _, _ = block_spec_lib.push_pull_block_spec(
        lambda values, acc: cf(acc, values[0]),
        bs,
        grid_len=1,
        extra_index_maps=extra,
    )((w_type,), x_type)
    self.assertEqual(w_pp_bs.index_map(1, group_ids), (3, 1, 0))
    x_blk = np.ones((128, 128), dtype=np.float32)
    w_blk = np.full((128, 128), 2.0, dtype=np.float32)
    np.testing.assert_array_equal(
        pp_fn((1,), (group_ids,), (w_blk,), x_blk),
        (x_blk + w_blk) * 2.0,
    )

  def test_custom_fusion_pull_ctx_shard_map_check_vma(self):
    n_dev = min(jax.device_count(), 2)
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:n_dev]), ('d',))
    spec = jax.sharding.PartitionSpec('d')
    cf = self._make_group_add_fusion()

    @jax.shard_map(
        mesh=mesh, in_specs=(spec, spec, spec), out_specs=spec, check_vma=True
    )
    def run(x_blk, w_blk, gids):
      x_type = jax.ShapeDtypeStruct((256, 128), jnp.float32)
      w_type = jax.ShapeDtypeStruct((4, 256, 128), jnp.float32)
      bs = pl.BlockSpec((128, 128), lambda i, *sp: (i, 0))
      kernel_fn, (_, w_bs), _ = block_spec_lib.pull_block_spec(
          cf,
          bs,
          grid_len=1,
          extra_index_maps={'group_id': lambda i, g: g[i]},
      )(x_type, w_type)
      idx = w_bs.index_map(1, gids)
      return kernel_fn((1,), (gids,), x_blk, w_blk) + idx[0].astype(jnp.float32)

    x_in = jnp.ones((128 * n_dev, 128), dtype=jnp.float32)
    w_in = jnp.full((128 * n_dev, 128), 2.0, dtype=jnp.float32)
    gids_in = jnp.array([1, 2, 3, 0][: 2 * n_dev], dtype=jnp.int32)
    out = run(x_in, w_in, gids_in)
    np.testing.assert_array_equal(out[:128], 3.0 + 2.0)
    if n_dev == 2:
      np.testing.assert_array_equal(out[128:], 3.0 + 0.0)

  def test_custom_fusion_with_closed_over_consts(self):
    bias = jnp.array([10.0, 20.0, 30.0, 40.0], dtype=jnp.float32)
    pallas_bias = jnp.ones((4,), dtype=jnp.float32)

    @custom_fusion_lib.custom_fusion
    def add_bias(x):
      return x + bias

    add_bias.def_pallas_impl(lambda x: x + pallas_bias)
    add_bias.def_eval_rule(lambda _, x: (x + 1.0,))
    add_bias.def_pull_block_spec(lambda out_bts: out_bts)
    add_bias.def_push_block_spec(lambda in_bss: in_bss)

    x = jnp.zeros(4, dtype=jnp.float32)
    spec = pl.BlockSpec((2,), lambda i: (i,))
    fn_pp, vals_pp, _ = block_spec_lib.get_fusion_values(add_bias, x)
    kfn_pp, _, _, _, out_pp = block_spec_lib.push_pull_block_spec(
        fn_pp, spec, grid_len=1
    )(vals_pp, x)
    self.assertEqual(out_pp.block_shape, (2,))
    np.testing.assert_array_equal(
        kfn_pp((0,), (), vals_pp, x[:2]), x[:2] + 1.0
    )

    # Unblocked branch keeps fun consts and computed pallas_consts live.
    def unblocked_fn(a, b, c):
      pb = c * 2.0

      @custom_fusion_lib.custom_fusion
      def add_pb(v):
        return v + bias

      add_pb.def_pallas_impl(lambda v: v + pb)
      add_pb.def_eval_rule(lambda _, v: (v + 1.0,))
      add_pb.def_pull_block_spec(lambda out_bts: out_bts)
      return a + jnp.sum(add_pb(b))

    kfn_ub, (a_bs, b_bs, c_bs), _ = block_spec_lib.pull_block_spec(
        unblocked_fn, spec, grid_len=1
    )(x, x, x)
    self.assertEqual((a_bs.block_shape, b_bs, c_bs),
                     ((2,), pl.no_block_spec, pl.no_block_spec))
    np.testing.assert_array_equal(kfn_ub((0,), (), x[:2], x, x), x[:2] + 100.0)

    # Pushing a blocked spec through a closed-over const is rejected.
    def outer_push(b, v):
      @custom_fusion_lib.custom_fusion
      def add_b(u):
        return u + b
      add_b.def_eval_rule(lambda _, u: (u,))
      add_b.def_pull_block_spec(lambda out_bts: out_bts)
      add_b.def_push_block_spec(lambda in_bss: in_bss)
      return add_b(v)
    with self.assertRaisesRegex(ValueError, 'closed-over custom_fusion'):
      block_spec_lib.push_block_spec(outer_push, spec, spec, grid_len=1)(x, x)

  @parameterized.product(
      fn=[
          lax.mul,
          lax.add,
          lax.sub,
          lax.div,
          lax.max,
          lax.min,
          lax.lt,
          lax.eq,
          lax.gt,
      ],
  )
  def test_binop(self, fn):
    in_type = (
        jax.ShapeDtypeStruct((512, 512), jnp.float32),
        jax.ShapeDtypeStruct((512, 512), jnp.float32),
    )
    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        fn, *in_type
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((128, 128), lambda i, j, k: (i, j))
    kernel_fn, (value_block_specs, *in_block_specs), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=3,
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
        )(new_values, *in_type)
    )
    self.assertEmpty(value_block_specs)
    self.assertLen(in_block_specs, 2)
    x_block_spec, y_block_spec = in_block_specs
    self.assertEqual(x_block_spec.block_shape, (128, 128))
    self.assertEqual(
        x_block_spec.index_map(0, 1, 2), block_spec.index_map(0, 1, 2)
    )
    self.assertEqual(y_block_spec.block_shape, (128, 128))
    self.assertEqual(
        y_block_spec.index_map(0, 1, 2), block_spec.index_map(0, 1, 2)
    )

    x = np.ones((128, 128), dtype=np.float32)
    y = np.ones((128, 128), dtype=np.float32)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0), scalar_prefetch_values, new_values, x, y),
        fn(x, y),
    )

  @parameterized.parameters(None, pl.Squeezed())
  def test_binop_bcast_mapped_dim(self, squeezed):
    in_type = (
        jax.ShapeDtypeStruct((128, 512), jnp.float32),
        jax.ShapeDtypeStruct((1, 512), jnp.float32),
    )
    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        lax.add, *in_type
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((squeezed, 128), lambda i, j: (i, j))
    kernel_fn, (value_block_specs, *in_block_specs), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=2,
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
        )(new_values, *in_type)
    )
    self.assertEmpty(value_block_specs)
    self.assertLen(in_block_specs, 2)
    x_block_spec, y_block_spec = in_block_specs
    self.assertEqual(x_block_spec.block_shape, (squeezed, 128))
    self.assertEqual(x_block_spec.index_map(2, 3), (2, 3))
    self.assertEqual(y_block_spec.block_shape, (squeezed, 128))
    self.assertEqual(y_block_spec.index_map(2, 3), (0, 3))

    x = y = np.ones((128,), dtype=np.float32)
    np.testing.assert_array_equal(
        kernel_fn((0, 0), scalar_prefetch_values, new_values, x, y), x + y
    )

  def test_slice(self):
    x = jax.random.normal(jax.random.key(0), (4, 512, 512), dtype=np.float32)

    def f():
      return jax.lax.slice(x, (1, 0, 0), (2, 512, 512))

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    self.assertLen(new_values, 1)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((1, 128, 128), lambda i, j, k: (0, i, j))
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=3,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(0),
    )(new_values)

    self.assertLen(value_block_specs, 1)
    self.assertLen(new_values, 1)
    self.assertEmpty(scalar_prefetch_values)
    x_block_spec = value_block_specs[0]
    self.assertEqual(x_block_spec.block_shape, (1, 128, 128))
    self.assertEqual(x_block_spec.index_map(4, 2, 3), (1, 4, 2))

    x = np.ones((1, 128, 128), dtype=np.float32)
    # Slice doesn't change value after pulling block spec.
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0), scalar_prefetch_values, (x,)), x
    )

  def test_slice_non_multiple_block_size(self):
    x = jax.random.normal(jax.random.key(0), (1, 12, 128), dtype=np.float32)

    def f():
      return jax.lax.slice(x, (0, 0, 0), (1, 12, 128))

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    block_spec = pl.BlockSpec((1, 8, 128), lambda i, j: (0, i, j))
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=2,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(0),
    )(new_values)

    self.assertLen(value_block_specs, 1)
    x_block_spec = value_block_specs[0]
    self.assertEqual(x_block_spec.block_shape, (1, 8, 128))
    self.assertEqual(x_block_spec.index_map(1, 0), (0, 1, 0))

    tile = np.ones((1, 8, 128), dtype=np.float32)
    np.testing.assert_array_equal(
        kernel_fn((0, 0), scalar_prefetch_values, (tile,)), tile
    )

  def test_dynamic_slice_non_multiple_block_size(self):
    x = jnp.zeros((1, 12, 128), dtype=jnp.float32)
    i, j, k = jnp.int32(0), jnp.int32(0), jnp.int32(0)

    def f():
      return jax.lax.dynamic_slice(x, (i, j, k), (1, 12, 128))

    f2, new_values, sp = block_spec_lib.get_fusion_values(f)
    block_spec = pl.BlockSpec((1, 8, 128), lambda a, b, *_: (a, b, 0))
    _, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=2,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    x_bs = value_block_specs[0]
    self.assertEqual(x_bs.block_shape, (1, 8, 128))
    sp_mem = jax.tree.map(lambda v: v[None], sp)
    self.assertEqual(x_bs.index_map(0, 1, *sp_mem), (0, 1, 0))

  def test_partial_slice_non_multiple_block_size_fails(self):
    x = jnp.zeros((1, 20, 128), dtype=jnp.float32)
    block_spec = pl.BlockSpec((1, 8, 128), lambda i, j: (0, i, j))

    # Static slice fails at pull_block_spec call time
    def f_static():
      return jax.lax.slice(x, (0, 0, 0), (1, 12, 128))

    f2, new_values, _ = block_spec_lib.get_fusion_values(f_static)
    with self.assertRaisesRegex(ValueError, 'not a multiple of block_size'):
      block_spec_lib.pull_block_spec(
          f2,
          block_spec,
          grid_len=2,
          scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
      )(new_values)

    # Dynamic slice with literal 0 start
    def f_dynamic():
      return jax.lax.dynamic_slice(x, (0, 0, 0), (1, 12, 128))

    f2_dyn, new_vals_dyn, _ = block_spec_lib.get_fusion_values(f_dynamic)
    _, (val_bs,), _ = block_spec_lib.pull_block_spec(
        f2_dyn,
        block_spec,
        grid_len=2,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_vals_dyn)
    with self.assertRaisesRegex(ValueError, 'not a multiple of block_size'):
      val_bs[0].index_map(0, 0)

  def test_slice_block_size_larger_than_full_size(self):
    x = jnp.zeros((1, 4, 128), dtype=jnp.float32)

    def f():
      return jax.lax.slice(x, (0, 0, 0), (1, 4, 128))

    f2, new_values, _ = block_spec_lib.get_fusion_values(f)
    block_spec = pl.BlockSpec((1, 8, 128), lambda i, j: (0, i, j))
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=2,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    self.assertEqual(value_block_specs[0].block_shape, (1, 8, 128))
    tile = np.ones((1, 8, 128), dtype=np.float32)
    np.testing.assert_array_equal(kernel_fn((0, 0), (), (tile,)), tile)

  def test_squeeze(self):

    x = jax.random.normal(jax.random.key(0), (1, 512, 512), dtype=np.float32)

    def f():
      return jnp.squeeze(x, axis=0)

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    self.assertLen(new_values, 1)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((128, 128), lambda i, j, k: (i, j))
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=3,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    self.assertLen(value_block_specs, 1)
    self.assertLen(new_values, 1)
    self.assertEmpty(scalar_prefetch_values)
    x_block_spec = value_block_specs[0]
    self.assertEqual(x_block_spec.block_shape, (None, 128, 128))
    self.assertEqual(x_block_spec.index_map(4, 2, 3), (0, 4, 2))

    x = np.ones((128, 128), dtype=np.float32)
    # Squeeze doesn't change value after pulling block spec and the squeezed
    # dimensions are removed.
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0), scalar_prefetch_values, (x,)), x
    )

  def test_dynamic_slice_only(self):

    x = jax.random.normal(jax.random.key(0), (3, 4, 512, 512), dtype=np.float32)
    i = jnp.array(1, dtype=jnp.int32)
    j = jnp.array(2, dtype=jnp.int32)

    def f():
      return jax.lax.dynamic_slice(x, (i, j, 0, 0), (1, 1, 512, 512))

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    self.assertLen(new_values, 1)
    self.assertLen(scalar_prefetch_values, 2)

    block_spec = pl.BlockSpec(
        (1, 1, 128, 128), lambda i, j, k, *_: (0, 0, i, j)
    )
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=3,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    scalar_prefetch_values = jax.tree.map(
        lambda x: x[None], scalar_prefetch_values
    )
    self.assertLen(value_block_specs, 1)
    x_block_spec = value_block_specs[0]
    self.assertEqual(x_block_spec.block_shape, (1, 1, 128, 128))
    self.assertEqual(
        x_block_spec.index_map(0, 1, 2, *scalar_prefetch_values), (1, 2, 0, 1)
    )

    x = np.ones((1, 1, 128, 128), dtype=np.float32)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0), scalar_prefetch_values, (x,)), x
    )

  def test_dynamic_slice_squeeze(self):
    x = jax.random.normal(jax.random.key(0), (3, 4, 512, 512), dtype=np.float32)
    i = jnp.array(1, dtype=jnp.int32)
    j = jnp.array(2, dtype=jnp.int32)

    def f():
      return jnp.squeeze(
          jax.lax.dynamic_slice(x, (i, j, 0, 0), (1, 1, 512, 512)), axis=(0, 1)
      )

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    self.assertLen(new_values, 1)
    self.assertLen(scalar_prefetch_values, 2)
    scalar_prefetch_values = jax.tree.map(
        lambda x: x[None], scalar_prefetch_values
    )

    block_spec = pl.BlockSpec((128, 128), lambda i, j, k, *_: (i, j))
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=3,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    self.assertLen(value_block_specs, 1)
    x_block_spec = value_block_specs[0]
    self.assertEqual(x_block_spec.block_shape, (None, None, 128, 128))
    self.assertEqual(
        x_block_spec.index_map(0, 1, 2, *scalar_prefetch_values), (1, 2, 0, 1)
    )

    x = np.ones((128, 128), dtype=np.float32)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0), scalar_prefetch_values, (x,)), x
    )

  def test_strict_mode_compares_index_maps_reading_prefetched_scalars(self):
    x = jax.random.normal(jax.random.key(0), (3, 4, 512, 512), dtype=np.float32)
    i = jnp.array(1, dtype=jnp.int32)
    j = jnp.array(2, dtype=jnp.int32)

    def f():
      # `x` is sliced twice, so pulling compares the two index maps it arrives
      # at, and both of them read the scalars `i` and `j`.
      a = jax.lax.dynamic_slice(x, (i, j, 0, 0), (1, 1, 512, 512))
      b = jax.lax.dynamic_slice(x, (i, j, 0, 0), (1, 1, 512, 512))
      return a * b

    f2, new_values, _ = block_spec_lib.get_fusion_values(f)
    block_spec = pl.BlockSpec(
        (1, 1, 128, 128), lambda a, b, c, *_: (0, 0, a, b)
    )
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2, block_spec, grid_len=3
    )(new_values)
    self.assertLen(kernel_fn.scalar_prefetch, 2)

    scalar_prefetch = jax.tree.map(lambda v: v[None], kernel_fn.scalar_prefetch)
    self.assertEqual(
        value_block_specs[0].index_map(0, 1, 2, *scalar_prefetch), (1, 2, 0, 1)
    )
    block = np.full((1, 1, 128, 128), 3.0, dtype=np.float32)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0), scalar_prefetch, (block,)), block * block
    )

  def test_strict_mode_rejects_differing_index_maps_reading_scalars(self):
    x = jax.random.normal(jax.random.key(0), (3, 4, 512, 512), dtype=np.float32)
    i = jnp.array(1, dtype=jnp.int32)
    j = jnp.array(2, dtype=jnp.int32)

    def f():
      # As above, but the two slices disagree, so the comparison must say so.
      a = jax.lax.dynamic_slice(x, (i, j, 0, 0), (1, 1, 512, 512))
      b = jax.lax.dynamic_slice(x, (j, i, 0, 0), (1, 1, 512, 512))
      return a * b

    f2, new_values, _ = block_spec_lib.get_fusion_values(f)
    block_spec = pl.BlockSpec(
        (1, 1, 128, 128), lambda a, b, c, *_: (0, 0, a, b)
    )
    with self.assertRaisesRegex(ValueError, "Fusion contains a DAG"):
      block_spec_lib.pull_block_spec(f2, block_spec, grid_len=3)(new_values)

  def test_input_needed_both_blocked_and_unblocked_raises(self):
    i = jnp.array(1, dtype=jnp.int32)

    def f(x):
      # The subtraction reads a block of `x`, but `x[i, 5]` reads all of it.
      return x - x[i, 5]

    in_type = jax.ShapeDtypeStruct((512, 512), jnp.float32)
    f2, new_values, _ = block_spec_lib.get_fusion_values(f, in_type)
    block_spec = pl.BlockSpec((128, 128), lambda i, j: (i, j))
    with self.assertRaisesRegex(ValueError, "Fusion contains a DAG"):
      block_spec_lib.pull_block_spec(f2, block_spec, grid_len=2)(
          new_values, in_type
      )

  def test_unblocked_operand_is_evaluated_unblocked(self):
    i = jnp.array(1, dtype=jnp.int32)

    def f(x, y):
      return x - y[i, 5]

    in_type = jax.ShapeDtypeStruct((512, 512), jnp.float32)
    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        f, in_type, in_type
    )
    block_spec = pl.BlockSpec((128, 128), lambda i, j: (i, j))
    kernel_fn, (_, x_block_spec, y_block_spec), _ = (
        block_spec_lib.pull_block_spec(f2, block_spec, grid_len=2)(
            new_values, in_type, in_type
        )
    )
    self.assertEqual(x_block_spec.index_map(0, 1), (0, 1))
    self.assertIs(y_block_spec, pl.no_block_spec)

    x, y = jax.random.normal(jax.random.key(0), (2, 512, 512), jnp.float32)
    x_block = x[:128, 128:256]
    np.testing.assert_array_equal(
        kernel_fn((0, 1), scalar_prefetch_values, new_values, x_block, y),
        x_block - y[1, 5],
    )

  def test_dynamic_slice_derived_scalar_prefetch(self):
    x = jax.random.normal(jax.random.key(0), (3, 4, 512, 512), dtype=np.float32)
    i = jnp.array(1, dtype=jnp.int32)
    j = jnp.array(2, dtype=jnp.int32)

    def f():
      return jax.lax.dynamic_slice(x, (i, j, 0, 0), (1, 1, 512, 512))

    f2, new_values, _ = block_spec_lib.get_fusion_values(f)
    block_spec = pl.BlockSpec(
        (1, 1, 128, 128), lambda i, j, k, *_: (0, 0, i, j)
    )
    # No handler: the fusion is handed only its own scalars, which the pull
    # derives and exposes as kernel_fn.scalar_prefetch.
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2, block_spec, grid_len=3
    )(new_values)
    self.assertLen(kernel_fn.scalar_prefetch, 2)
    self.assertEqual(kernel_fn.scalar_prefetch[0], 1)
    self.assertEqual(kernel_fn.scalar_prefetch[1], 2)

    scalar_prefetch = jax.tree.map(lambda x: x[None], kernel_fn.scalar_prefetch)
    self.assertEqual(
        value_block_specs[0].index_map(0, 1, 2, *scalar_prefetch), (1, 2, 0, 1)
    )
    x = np.ones((1, 1, 128, 128), dtype=np.float32)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0), scalar_prefetch, (x,)), x
    )

  def test_scalar_prefetch_used_in_body_is_read_from_smem_dedup(self):
    x = jnp.zeros((512, 512), dtype=np.float32)
    i = jnp.array(1, dtype=jnp.int32)

    def f():
      return jax.lax.dynamic_slice(x, (i, 0), (128, 512)) + i.astype(x.dtype)

    f2, new_values, _ = block_spec_lib.get_fusion_values(f)
    block_spec = pl.BlockSpec((128, 128), lambda i, j, *_: (0, j))
    kernel_fn, _, _ = block_spec_lib.pull_block_spec(
        f2, block_spec, grid_len=2
    )(new_values)
    self.assertLen(kernel_fn.scalar_prefetch, 1)

    # The body sees the staged value, not the one the fusion closed over.
    staged = (jnp.array([7], dtype=jnp.int32),)
    x = np.zeros((128, 128), dtype=np.float32)
    np.testing.assert_array_equal(kernel_fn((0, 0), staged, (x,)), x + 7)

  def test_scalar_prefetch_derived_by_binop_used_in_body(self):
    x = jnp.zeros(8, dtype=jnp.int32)
    a = jnp.int32(1)

    def f():
      i = a + 1
      return jax.lax.dynamic_slice(x, (i,), (1,)) + i

    _, _, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    self.assertLen(scalar_prefetch_values, 1)

  @parameterized.named_parameters(
      ('broadcast_in_dim', lambda x, i: jax.lax.broadcast_in_dim(i, (1,), ())),
      ('dynamic_slice', lambda x, i: jax.lax.dynamic_slice(x, (i,), (1,))),
      (
          'dynamic_update_slice',
          lambda x, i: jax.lax.dynamic_update_slice(x, x, (i,)),
      ),
  )
  def test_scalar_prefetch_derived_by_unsupported_op_used_in_body(self, op):
    x = jnp.zeros(1, dtype=jnp.int32)
    i = jnp.int32(0)

    def f():
      j = op(x, i)
      return jax.lax.dynamic_slice(x, (j[0],), (1,)) + j

    with self.assertRaisesRegex(NotImplementedError, 'scalar prefetch'):
      block_spec_lib.get_stateful_input_fusion_values(f)

  @parameterized.parameters(True, False)
  def test_scalar_prefetch_mixed_operands(self, use_literal):
    i = jnp.array(3.0, dtype=jnp.float32)

    def f():
      a = 10.0 if use_literal else i
      return jax.jit(lambda a, b: a + jnp.broadcast_to(b, (128, 128)))(
          a, i * 2.0
      )

    block_spec = pl.BlockSpec((128, 128), lambda *ij: ij)
    kernel_fn, (), _ = block_spec_lib.pull_block_spec(
        f, block_spec, grid_len=2
    )()
    staged = (jnp.array([3.0], dtype=jnp.float32),)
    expected = 16.0 if use_literal else 9.0
    np.testing.assert_array_equal(
        kernel_fn((0, 0), staged), jnp.full((128, 128), expected)
    )

  def test_scalar_prefetch_with_closed_over_body_scalar(self):
    x = jnp.zeros((3, 512), dtype=np.float32)
    i = jnp.array(1, dtype=jnp.int32)
    scale = jnp.array(5.0, dtype=np.float32)

    def f(values):
      (x_,) = values
      return jax.lax.dynamic_slice(x_, (i, 0), (1, 512)) * scale

    block_spec = pl.BlockSpec((1, 128), lambda i, *_: (0, i))
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f, block_spec, grid_len=1
    )((x,))
    self.assertLen(kernel_fn.scalar_prefetch, 1)
    self.assertEqual(kernel_fn.scalar_prefetch[0], 1)

    staged = (jnp.array([2], dtype=jnp.int32),)
    self.assertEqual(value_block_specs[0].index_map(0, *staged), (2, 0))
    blk = np.ones((1, 128), dtype=np.float32)
    np.testing.assert_array_equal(kernel_fn((0,), staged, (blk,)), blk * 5.0)

  def test_scalar_prefetch_wrong_count_raises(self):
    x = jax.random.normal(jax.random.key(0), (3, 512), dtype=np.float32)
    i = jnp.array(1, dtype=jnp.int32)

    def f():
      return jax.lax.dynamic_slice(x, (i, 0), (1, 512))

    f2, new_values, _ = block_spec_lib.get_fusion_values(f)
    block_spec = pl.BlockSpec((1, 128), lambda i, *_: (0, i))
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2, block_spec, grid_len=1
    )(new_values)
    with self.assertRaisesRegex(ValueError, 'prefetches 1 scalars but was'):
      value_block_specs[0].index_map(0)
    with self.assertRaisesRegex(ValueError, 'prefetches 1 scalars but was'):
      kernel_fn((0,), (), (np.ones((1, 128), np.float32),))

  def test_non_scalar_prefetch_raises(self):
    x = jax.random.normal(jax.random.key(0), (3, 512), dtype=np.float32)
    i = jnp.array([1], dtype=jnp.int32)

    def f():
      return jax.lax.dynamic_slice(x, (i[0], 0), (1, 512))

    f2, new_values, _ = block_spec_lib.get_fusion_values(f)
    block_spec = pl.BlockSpec((1, 128), lambda i, *_: (0, i))
    with self.assertRaisesRegex(ValueError, 'Only scalars can be prefetched'):
      block_spec_lib.pull_block_spec(f2, block_spec, grid_len=1)(new_values)

  def test_dynamic_update_slice_pull(self):
    operand = jax.random.normal(
        jax.random.key(0), (3, 4, 512, 512), dtype=np.float32
    )
    update = jax.random.normal(
        jax.random.key(1), (1, 1, 256, 256), dtype=np.float32
    )
    i, j, k, l = jnp.int32(1), jnp.int32(2), jnp.int32(128), jnp.int32(0)

    def f():
      return jax.lax.dynamic_update_slice(operand, update, (i, j, k, l))

    f2, new_values, scalar_prefetch = (
        block_spec_lib.get_stateful_input_fusion_values(f))
    self.assertLen(new_values, 2)
    self.assertLen(scalar_prefetch, 4)

    block_spec = pl.BlockSpec(
        (1, 1, 128, 128), lambda a, b, c, *_: (a, b, c, 0)
    )
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=3,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    scalar_prefetch = jax.tree.map(lambda x: x[None], scalar_prefetch)
    self.assertLen(value_block_specs, 2)
    op_bs, up_bs = value_block_specs
    self.assertEqual(op_bs, pl.no_block_spec)
    self.assertEqual(up_bs.block_shape, (1, 1, 128, 128))
    self.assertEqual(up_bs.index_map(2, 2, 2, *scalar_prefetch), (1, 0, 1, 0))

    op_tile = np.zeros((1, 1, 128, 128), dtype=np.float32)
    up_tile = np.ones((1, 1, 128, 128), dtype=np.float32)
    out = kernel_fn((2, 2, 2), scalar_prefetch, (op_tile, up_tile))
    np.testing.assert_array_equal(out, up_tile)

  def test_dynamic_update_slice_pull_clamping(self):
    operand = jax.random.normal(jax.random.key(0), (512, 512), dtype=np.float32)
    update = jax.random.normal(jax.random.key(1), (256, 256), dtype=np.float32)
    i, j = jnp.int32(1000), jnp.int32(1000)

    def f():
      return jax.lax.dynamic_update_slice(operand, update, (i, j))

    # Explicitly confirm standard JAX execution shifts (clamps) out-of-bounds
    # start indices. On an array of shape (512, 512) with update of shape (256,
    # 256), start index 1000 is clamped to 256.
    expected = f()
    np.testing.assert_array_equal(expected[256:, 256:], update)
    np.testing.assert_array_equal(expected[:256, :256], operand[:256, :256])

    f2, new_values, scalar_prefetch = (
        block_spec_lib.get_stateful_input_fusion_values(f))
    block_spec = pl.BlockSpec((128, 128), lambda a, b, *_: (a, b))
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=2,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    scalar_prefetch = jax.tree.map(lambda x: x[None], scalar_prefetch)
    op_bs, up_bs = value_block_specs
    self.assertEqual(op_bs, pl.no_block_spec)
    # For output block (2, 2), corresponding update block is:
    # (2 - 2, 2 - 2) = (0, 0).
    self.assertEqual(up_bs.index_map(2, 2, *scalar_prefetch), (0, 0))

    # Verify numerical equivalence of executing the Pallas kernel on tile (2, 2)
    op_tile = operand[256:384, 256:384]
    up_tile = update[0:128, 0:128]
    out_tile = kernel_fn((2, 2), scalar_prefetch, (op_tile, up_tile))
    np.testing.assert_array_equal(out_tile, expected[256:384, 256:384])

  def test_dynamic_update_slice_non_multiple_block_size(self):
    operand = jnp.zeros((1, 12, 128), dtype=np.float32)
    update = jnp.ones((1, 12, 128), dtype=np.float32)
    i, j, k = jnp.int32(0), jnp.int32(0), jnp.int32(0)

    def f():
      return jax.lax.dynamic_update_slice(operand, update, (i, j, k))

    f2, new_values, scalar_prefetch = (
        block_spec_lib.get_stateful_input_fusion_values(f)
    )
    block_spec = pl.BlockSpec((1, 8, 128), lambda a, b, *_: (a, b, 0))
    _, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=2,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    scalar_prefetch_mem = jax.tree.map(lambda x: x[None], scalar_prefetch)
    _, up_bs = value_block_specs
    self.assertEqual(up_bs.block_shape, (1, 8, 128))
    self.assertEqual(up_bs.index_map(0, 1, *scalar_prefetch_mem), (0, 1, 0))

    out_bs = block_spec_lib.push_block_spec(
        f2,
        (pl.no_block_spec, up_bs),
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
        grid_len=2,
    )(new_values)
    self.assertEqual(out_bs.block_shape, (1, 8, 128))
    self.assertEqual(out_bs.index_map(0, 1, *scalar_prefetch_mem), (0, 1, 0))

  def test_dynamic_update_slice_pull_unaligned(self):
    from jax.experimental import checkify

    operand = jnp.zeros((512, 512), dtype=np.float32)
    update_unaligned = jnp.ones((150, 150), dtype=np.float32)

    def f_unaligned_shape():
      return jax.lax.dynamic_update_slice(
          operand, update_unaligned, (jnp.int32(0), jnp.int32(0))
      )

    f2, new_values, scalar_prefetch = (
        block_spec_lib.get_stateful_input_fusion_values(f_unaligned_shape))
    block_spec = pl.BlockSpec((128, 128), lambda a, b, *_: (a, b))
    _, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=2,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    scalar_prefetch_mem = jax.tree.map(lambda x: x[None], scalar_prefetch)
    with self.assertRaisesRegex(ValueError, 'not a multiple of block_size'):
      value_block_specs[1].index_map(0, 0, *scalar_prefetch_mem)

    update = jnp.ones((256, 256), dtype=np.float32)

    def f_unaligned_idx():
      return jax.lax.dynamic_update_slice(
          operand, update, (jnp.int32(10), jnp.int32(0))
      )

    f2, new_values, scalar_prefetch = (
        block_spec_lib.get_stateful_input_fusion_values(f_unaligned_idx))
    _, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=2,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    scalar_prefetch_mem = jax.tree.map(lambda x: x[None], scalar_prefetch)
    err, _ = checkify.checkify(
        lambda: value_block_specs[1].index_map(0, 0, *scalar_prefetch_mem)
    )()
    with self.assertRaises(Exception):
      err.throw()

  def test_dynamic_update_slice_unsupported_params(self):
    with self.assertRaisesRegex(NotImplementedError, 'not supported yet'):
      block_spec_lib._dynamic_update_slice_usage_rule(
          None, {block_spec_lib.Usage.REGULAR}, allow_negative_indices=True
      )
    with self.assertRaisesRegex(NotImplementedError, 'not supported yet'):
      block_spec_lib._dynamic_update_slice_eval_rule(
          None, None, None, allow_negative_indices=True
      )
    with self.assertRaisesRegex(NotImplementedError, 'not supported yet'):
      block_spec_lib._dynamic_update_slice_rule(
          None, None, allow_negative_indices=True
      )

  @parameterized.parameters(128, pl.Blocked(128))
  def test_concatenate_spanning_blocks(self, block_size):
    x = jax.random.normal(jax.random.key(0), (256, 256), dtype=np.float32)
    y = jax.random.normal(jax.random.key(1), (256, 256), dtype=np.float32)

    def f(x, y):
      return jnp.concatenate([x, y], axis=0)

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        f, x, y
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((block_size, 128), lambda i, j, *_: (i, j))
    kernel_fn, (value_block_specs, *in_block_specs), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=2,
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(
                0
            ),
        )(new_values, x, y)
    )
    self.assertEmpty(value_block_specs)
    self.assertLen(in_block_specs, 2)
    x_block_spec, y_block_spec = in_block_specs
    self.assertEqual(x_block_spec.block_shape, (block_size, 128))
    self.assertEqual(y_block_spec.block_shape, (block_size, 128))
    # Indices in this concatenate should be clamped depending on if the
    # block is OOB.
    self.assertEqual(
        x_block_spec.index_map(0, 0, scalar_prefetch_values), (0, 0)
    )
    self.assertEqual(
        x_block_spec.index_map(1, 0, scalar_prefetch_values), (1, 0)
    )
    self.assertEqual(
        x_block_spec.index_map(2, 0, scalar_prefetch_values), (1, 0)
    )
    self.assertEqual(
        x_block_spec.index_map(3, 0, scalar_prefetch_values), (1, 0)
    )
    self.assertEqual(
        y_block_spec.index_map(0, 0, scalar_prefetch_values), (0, 0)
    )
    self.assertEqual(
        y_block_spec.index_map(1, 0, scalar_prefetch_values), (0, 0)
    )
    self.assertEqual(
        y_block_spec.index_map(2, 0, scalar_prefetch_values), (0, 0)
    )
    self.assertEqual(
        y_block_spec.index_map(3, 0, scalar_prefetch_values), (1, 0)
    )

    x = jax.random.normal(jax.random.key(0), (128, 128), dtype=np.float32)
    y = jax.random.normal(jax.random.key(1), (128, 128), dtype=np.float32)
    # Evaluating should just select the valid block.
    np.testing.assert_array_equal(
        kernel_fn((0, 0), scalar_prefetch_values, (), x, y), x
    )
    np.testing.assert_array_equal(
        kernel_fn((1, 0), scalar_prefetch_values, (), x, y), x
    )
    np.testing.assert_array_equal(
        kernel_fn((2, 0), scalar_prefetch_values, (), x, y), y
    )
    np.testing.assert_array_equal(
        kernel_fn((3, 0), scalar_prefetch_values, (), x, y), y
    )

  @parameterized.parameters(512, pl.Blocked(512))
  def test_concatenate_full_blocks(self, block_size):
    x = jax.random.normal(jax.random.key(0), (256, 256), dtype=np.float32)
    y = jax.random.normal(jax.random.key(1), (256, 256), dtype=np.float32)

    def f(x, y):
      return jnp.concatenate([x, y], axis=0)

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        f, x, y
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((block_size, 128), lambda i, j, *_: (i, j))
    kernel_fn, (value_block_specs, *in_block_specs), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=2,
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(
                0
            ),
        )(new_values, x, y)
    )
    self.assertEmpty(value_block_specs)
    self.assertLen(in_block_specs, 2)
    x_block_spec, y_block_spec = in_block_specs
    self.assertEqual(x_block_spec.block_shape, (256, 128))
    self.assertEqual(y_block_spec.block_shape, (256, 128))
    # Indices in this concatenate always just fetch the whole block on that
    # dimension.
    self.assertEqual(
        x_block_spec.index_map(0, 0, scalar_prefetch_values), (0, 0)
    )
    self.assertEqual(
        x_block_spec.index_map(0, 1, scalar_prefetch_values), (0, 1)
    )
    self.assertEqual(
        y_block_spec.index_map(0, 0, scalar_prefetch_values), (0, 0)
    )
    self.assertEqual(
        y_block_spec.index_map(0, 1, scalar_prefetch_values), (0, 1)
    )

    x = jax.random.normal(jax.random.key(0), (256, 128), dtype=np.float32)
    y = jax.random.normal(jax.random.key(1), (256, 128), dtype=np.float32)
    xy = jnp.concatenate([x, y], axis=0)
    # Evaluating should just select the valid block.
    np.testing.assert_array_equal(
        kernel_fn((0, 0), scalar_prefetch_values, (), x, y), xy
    )
    np.testing.assert_array_equal(
        kernel_fn((1, 0), scalar_prefetch_values, (), x, y), xy
    )

  @parameterized.product(
      squeezed=[None, pl.Squeezed()],
      in_shapes=[((2, 256), (3, 256)), ((1, 256),)],
  )
  def test_concatenate_squeezed_concat_dim(self, squeezed, in_shapes):
    xs = [
        jnp.arange(np.prod(s), dtype=jnp.float32).reshape(s) for s in in_shapes
    ]
    block_spec = pl.BlockSpec((squeezed, 128), lambda i, j: (i, j))
    kernel_fn, in_block_specs, _ = block_spec_lib.pull_block_spec(
        lambda *args: lax.concatenate(args, dimension=0),
        block_spec,
        grid_len=2,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(*xs)
    for bs in in_block_specs:
      self.assertEqual(bs.block_shape, (squeezed, 128))
    idx = len(xs) - 1
    row = sum(s[0] for s in in_shapes[:idx])
    self.assertEqual(in_block_specs[idx].index_map(row, 1), (0, 1))
    x_blocks = [x[0, 128:] for x in xs]
    np.testing.assert_array_equal(
        kernel_fn((row, 1), (), *x_blocks), x_blocks[idx]
    )

  @parameterized.product(
      op=['concat', 'stack', 'unstack', 'split', 'reduce_sum'],
      squeezed=[None, pl.Squeezed()],
      squeeze_axis=[0, 1],
  )
  def test_axis_ops_squeezed_dim(self, op, squeezed, squeeze_axis):
    fn, in_shapes = {
        'concat': (
            lambda *xs: lax.concatenate(xs, 2),
            [(4, 2, 4, 256), (4, 2, 2, 256)],
        ),
        'stack': (
            lambda *xs: lax.stack(xs, axis=2),
            [(4, 2, 256), (4, 2, 256)],
        ),
        'unstack': (lambda x: lax.unstack(x, axis=2)[1], [(4, 2, 2, 256)]),
        'split': (
            lambda x: lax.split(x, (4, 4, 4), axis=2)[1],
            [(4, 2, 12, 256)],
        ),
        'reduce_sum': (lambda x: x.sum(axis=2), [(4, 2, 8, 256)]),
    }[op]
    xs = [
        jnp.arange(np.prod(s), dtype=jnp.float32).reshape(s) for s in in_shapes
    ]
    out = fn(*xs)
    block_shape = list(out.shape)
    block_shape[squeeze_axis] = squeezed
    block_shape[-1] = 128

    def index_map(i, j):
      idx = [0] * out.ndim
      idx[squeeze_axis] = i
      idx[-1] = j
      return tuple(idx)

    block_spec = pl.BlockSpec(tuple(block_shape), index_map)
    kernel_fn, _, _ = block_spec_lib.pull_block_spec(
        fn,
        block_spec,
        grid_len=2,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(*xs)
    squeeze_idx = out.shape[squeeze_axis] - 1
    slc = (
        (squeeze_idx, slice(None))
        if squeeze_axis == 0
        else (slice(None), squeeze_idx)
    )
    x_blocks = [x[(*slc, ..., slice(128, 256))] for x in xs]
    expected = out[(*slc, ..., slice(128, 256))]
    np.testing.assert_array_equal(
        kernel_fn((squeeze_idx, 1), (), *x_blocks), expected
    )

  def test_transpose_minor(self):
    x = jax.random.normal(jax.random.key(0), (512, 256), dtype=np.float32)

    def f():
      return jax.lax.transpose(x, (1, 0))

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    self.assertLen(new_values, 1)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((128, 128), lambda i, j, k: (i, j))
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=3,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    self.assertLen(value_block_specs, 1)
    x_block_spec = value_block_specs[0]
    self.assertEqual(x_block_spec.block_shape, (128, 128))
    self.assertEqual(
        x_block_spec.index_map(0, 1, 2, *scalar_prefetch_values), (1, 0)
    )

    x = jax.random.normal(jax.random.key(0), (128, 128), dtype=np.float32)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0), scalar_prefetch_values, (x,)), x.T
    )

  def test_transpose_major(self):
    x = jax.random.normal(
        jax.random.key(0), (2, 3, 4, 512, 256), dtype=np.float32
    )

    def f():
      return jax.lax.transpose(x, (1, 2, 0, 3, 4))

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    self.assertLen(new_values, 1)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec(
        (None, 4, 2, 128, 128), lambda i, j, k, l, m: (i, j, k, l, m)
    )
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=5,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    self.assertLen(value_block_specs, 1)
    x_block_spec = value_block_specs[0]
    self.assertEqual(x_block_spec.block_shape, (2, None, 4, 128, 128))
    self.assertEqual(
        x_block_spec.index_map(0, 1, 2, 3, 4, *scalar_prefetch_values),
        (2, 0, 1, 3, 4),
    )

    with self.assertRaisesRegex(
        NotImplementedError, 'Cannot permute last two dimensions'
    ):
      block_spec_lib.pull_block_spec(
          lambda x: jax.lax.transpose(x, (0, 1, 3, 2, 4)), block_spec
      )(x)

    x = jax.random.normal(jax.random.key(0), (2, 4, 128, 128), dtype=np.float32)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0, 0, 0), scalar_prefetch_values, (x,)),
        x.swapaxes(0, 1),
    )

  @parameterized.parameters((None, 128), (pl.Squeezed(), pl.Blocked(128)))
  def test_iota(self, squeezed, blocked):

    def f():
      return jax.lax.broadcasted_iota(jnp.int32, (2, 2, 512, 512), 2)

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec(
        (squeezed, squeezed, blocked, blocked), lambda i, j, k, l: (i, j, k, l)
    )
    kernel_fn, ((),), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=4,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)

    x = jax.lax.broadcasted_iota(jnp.int32, (128, 128), 0)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0, 0), scalar_prefetch_values, ()), x
    )
    np.testing.assert_array_equal(
        kernel_fn((1, 1, 0, 0), scalar_prefetch_values, ()), x
    )
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0, 1), scalar_prefetch_values, ()), x
    )
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 1, 0), scalar_prefetch_values, ()), x + 128
    )
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 3, 0), scalar_prefetch_values, ()), x + 128 * 3
    )

  def test_iota_element_block_spec(self):
    def f():
      return jax.lax.broadcasted_iota(jnp.int32, (2, 2, 512, 512), 2)

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    handler = block_spec_lib.make_scalar_prefetch_handler()
    block_spec = pl.BlockSpec(
        (None, pl.Squeezed(), pl.Element(64), 128),
        lambda i, j, k, l: (i, j, k, l),
    )
    kernel_fn, ((),), _ = block_spec_lib.pull_block_spec(
        f2, block_spec, grid_len=4, scalar_prefetch_handler=handler
    )(new_values)

    x = jax.lax.broadcasted_iota(jnp.int32, (64, 128), 0)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0, 0), scalar_prefetch_values, ()), x
    )
    np.testing.assert_array_equal(
        kernel_fn((1, 1, 5, 1), scalar_prefetch_values, ()), x + 5
    )
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 96, 0), scalar_prefetch_values, ()), x + 96
    )
    np.testing.assert_array_equal(
        jax.jit(lambda k: kernel_fn((0, 0, k, 0), scalar_prefetch_values, ()))(
            jnp.int32(133)
        ),
        x + 133,
    )

    for bad_dim in (
        pl.Element(64, padding=(1, 0)),
        pl.Element(64, padding=(0, 1)),
        pl.BoundedSlice(64),
    ):
      with self.subTest(bad_dim=bad_dim):
        bad_bs = pl.BlockSpec(
            (None, None, bad_dim, 128), lambda i, j, k, l: (i, j, k, l)
        )
        with self.assertRaises(NotImplementedError):
          block_spec_lib.pull_block_spec(
              f2, bad_bs, grid_len=4, scalar_prefetch_handler=handler
          )(new_values)

  @parameterized.parameters(None, pl.Squeezed())
  def test_broadcast_size_one_dim_to_squeezed_dim(self, squeezed):
    x = jnp.arange(512, dtype=jnp.float32).reshape((1, 512))
    block_spec = pl.BlockSpec((squeezed, 128), lambda i, j: (i, j))
    kernel_fn, (x_block_spec,), _ = block_spec_lib.pull_block_spec(
        lambda x: lax.broadcast_in_dim(x, (4, 512), (0, 1)),
        block_spec,
        grid_len=2,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(x)
    self.assertEqual(x_block_spec.block_shape, (squeezed, 128))
    self.assertEqual(x_block_spec.index_map(3, 2), (0, 2))
    np.testing.assert_array_equal(
        kernel_fn((3, 2), (), x[0, 256:384]), x[0, 256:384]
    )

  def test_broadcast_scalar(self):

    def f():
      return jnp.full((1, 1, 512, 512), fill_value=1.2345, dtype=jnp.float32)

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec(
        (None, None, 128, 128), lambda i, j, k, l: (i, j, k, l)
    )
    kernel_fn, ((),), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=4,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)

    x = jnp.full((128, 128), fill_value=1.2345, dtype=jnp.float32)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0, 0), scalar_prefetch_values, ()), x
    )
    np.testing.assert_array_equal(
        kernel_fn((1, 1, 0, 0), scalar_prefetch_values, ()), x
    )
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0, 1), scalar_prefetch_values, ()), x
    )
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 1, 0), scalar_prefetch_values, ()), x
    )
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 3, 0), scalar_prefetch_values, ()), x
    )

  def test_broadcast_scalar_with_prefetch(self):

    a = jnp.array(1.2345)

    def f():
      return jnp.full((1, 1, 512, 512), fill_value=a, dtype=jnp.float32)

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    self.assertEmpty(new_values)
    self.assertLen(scalar_prefetch_values, 1)

    block_spec = pl.BlockSpec(
        (None, None, 128, 128), lambda i, j, k, l, *_: (i, j, k, l)
    )
    kernel_fn, ((),), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=4,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    scalar_prefetch_values = jax.tree.map(
        lambda x: x[None], scalar_prefetch_values
    )

    x = jnp.full((128, 128), fill_value=a, dtype=jnp.float32)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0, 0), scalar_prefetch_values, ()), x
    )
    np.testing.assert_array_equal(
        kernel_fn((1, 1, 0, 0), scalar_prefetch_values, ()), x
    )
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0, 1), scalar_prefetch_values, ()), x
    )
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 1, 0), scalar_prefetch_values, ()), x
    )
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 3, 0), scalar_prefetch_values, ()), x
    )

  @parameterized.parameters(
      (False, False), (False, True), (True, False), (True, True)
  )
  def test_broadcast_array(self, bcast0, bcast1):

    x = jnp.ones((1 if bcast0 else 512, 1 if bcast1 else 512))

    def f():
      return jax.lax.broadcast_in_dim(x, (2, 2, 512, 512), (2, 3))

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    self.assertLen(new_values, 1)
    self.assertEmpty(scalar_prefetch_values)

    block_shape = (None, 1, 128, 128)
    block_spec = pl.BlockSpec(block_shape, lambda i, j, k, l: (i, j, k, l))
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=4,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    self.assertLen(value_block_specs, 1)
    x_index_map = value_block_specs[0].index_map
    self.assertEqual(
        x_index_map(0, 0, 1, 2), (0 if bcast0 else 1, 0 if bcast1 else 2)
    )
    self.assertEqual(
        x_index_map(1, 2, 3, 3), (0 if bcast0 else 3, 0 if bcast1 else 3)
    )

    block_shape = (1 if bcast0 else 128, 1 if bcast1 else 128)
    self.assertEqual(block_shape, value_block_specs[0].block_shape)
    x = jnp.full(block_shape, fill_value=1.2345, dtype=jnp.float32)
    y = jax.lax.broadcast_in_dim(x, (1, 128, 128), (1, 2))
    np.testing.assert_array_equal(kernel_fn((0, 0, 0, 0), (), (x,)), y)
    np.testing.assert_array_equal(kernel_fn((1, 1, 0, 0), (), (x,)), y)
    np.testing.assert_array_equal(kernel_fn((0, 0, 0, 1), (), (x,)), y)
    np.testing.assert_array_equal(kernel_fn((0, 0, 1, 0), (), (x,)), y)
    np.testing.assert_array_equal(kernel_fn((0, 0, 3, 0), (), (x,)), y)

  @parameterized.parameters(0, 1, 2, 3)
  def test_broadcast_1d_array(self, bcast_dim):
    full_shape = (2, 2, 512, 512)
    x = jnp.ones((full_shape[bcast_dim],))

    def f():
      return jax.lax.broadcast_in_dim(x, full_shape, (bcast_dim,))

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    self.assertLen(new_values, 1)
    self.assertEmpty(scalar_prefetch_values)

    block_shape = (None, 1, 128, 128)
    block_spec = pl.BlockSpec(block_shape, lambda i, j, k, l: (i, j, k, l))
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=4,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    self.assertLen(value_block_specs, 1)
    x_index_map = value_block_specs[0].index_map
    self.assertEqual(x_index_map(0, 0, 1, 2), ((0, 0, 1, 2)[bcast_dim],))
    self.assertEqual(x_index_map(1, 2, 3, 3), ((1, 2, 3, 3)[bcast_dim],))

    if block_shape[bcast_dim] is None:
      x = jnp.ones(())
      y = jax.lax.broadcast_in_dim(x, (1, 128, 128), ())
    else:
      x = jnp.arange(block_shape[bcast_dim] or 1, dtype=jnp.float32)
      y = jax.lax.broadcast_in_dim(x, (1, 128, 128), (bcast_dim - 1,))

    np.testing.assert_array_equal(kernel_fn((0, 0, 0, 0), (), (x,)), y)
    np.testing.assert_array_equal(kernel_fn((1, 1, 0, 0), (), (x,)), y)
    np.testing.assert_array_equal(kernel_fn((0, 0, 0, 1), (), (x,)), y)
    np.testing.assert_array_equal(kernel_fn((0, 0, 1, 0), (), (x,)), y)
    np.testing.assert_array_equal(kernel_fn((0, 0, 3, 0), (), (x,)), y)

  def test_element_indexing(self):

    x = np.zeros((512, 512), dtype=np.float32)

    def f():
      return x

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    self.assertLen(new_values, 1)
    self.assertEmpty(scalar_prefetch_values)

    # Block spec with an offset on the first dimension
    block_spec = pl.BlockSpec(
        (pl.Element(128, (0, 16)), 128), lambda i, j, k: (128 * i + 16, j)
    )
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=3,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    self.assertLen(value_block_specs, 1)
    self.assertEmpty(scalar_prefetch_values)
    self.assertEqual(
        value_block_specs[0].block_shape, (pl.Element(128, (0, 16)), 128)
    )
    self.assertEqual(value_block_specs[0].index_map(0, 1, 2), (16, 1))
    self.assertEqual(value_block_specs[0].index_map(1, 1, 2), (128 + 16, 1))

    x_block = np.ones((128, 128), dtype=np.float32)
    np.testing.assert_array_equal(
        kernel_fn(
            (0, 0, 0),
            scalar_prefetch_values,
            (np.ones((128, 128), dtype=np.float32),),
        ),
        x_block,
    )

  @parameterized.parameters(
      # Merge two dimensions.
      ((8, 8, 128), (1, 2, 128), (1, 1, 2, 128), (0, 2, 3, 5)),
      ((2, 32, 128), (2, 4, 128), (2, 1, 4, 128), (2, 1, 1, 5)),
      ((2, 4, 1024), (2, 1, 128), (2, 1, 1, 128), (2, 3, 5, 0)),
      ((2, 4, 1024), (2, None, 128), (2, None, 1, 128), (2, 3, 5, 0)),
      (
          (2, 4, 1024),
          (2, pl.Squeezed(), 128),
          (2, pl.Squeezed(), 1, 128),
          (2, 3, 5, 0),
      ),
      # Merge three dimensions.
      ((64, 128), (4, 128), (1, 1, 4, 128), (0, 1, 0, 3)),
      ((2, 4096), (1, 64), (1, 1, 1, 64), (2, 0, 1, 1)),
      # Merge two pairs of dimensions.
      ((8, 1024), (1, 256), (1, 1, 2, 128), (0, 2, 3, 0)),
      # Merge three dims and expand in trailing dim.
      ((64, 128, 1), (4, 128, 1), (1, 1, 4, 128), (0, 1, 0, 3)),
      # Test propagating pl.BoundedSlice.
      (
          (8, 8, 128),
          (2, pl.BoundedSlice(2), 16),
          (1, 2, pl.BoundedSlice(2), 16),
          (1, 0, 3, 5),
      ),
  )
  def test_reshape(
      self, shape, block_shape, expected_x_block_shape, expected_x_index
  ):
    f = lambda x: x.reshape(shape)
    in_type = jax.ShapeDtypeStruct((2, 4, 8, 128), jnp.float32)
    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        f, in_type
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec(block_shape, lambda *pids: pids)
    kernel_fn, (value_block_specs, x_block_spec), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=len(shape),
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
        )(new_values, in_type)
    )
    pids = (2, 3, 5)[: len(shape)]
    self.assertEmpty(value_block_specs)
    self.assertEqual(x_block_spec.block_shape, expected_x_block_shape)
    self.assertEqual(x_block_spec.index_map(*pids), expected_x_index)

    concrete_block_shape = block_spec_lib._ref_block_shape(block_shape)
    concrete_expected_block_shape = block_spec_lib._ref_block_shape(
        expected_x_block_shape
    )

    x = jnp.arange(
        np.prod(concrete_block_shape),
        dtype=jnp.float32,
    )
    x = x.reshape(concrete_expected_block_shape)
    y = kernel_fn((0, 1, 2), scalar_prefetch_values, (), x)
    np.testing.assert_array_equal(y, x.reshape(concrete_block_shape))

  def test_unsupported_reshape_merge_error_message(self):

    def f(x):
      return x.reshape((2, 12))

    in_type = jax.ShapeDtypeStruct((2, 3, 4), jnp.float32)
    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        f, in_type
    )
    block_spec = pl.BlockSpec((1, 6), lambda i, j: (i, j))
    expected_msg = (
        r'Cannot pull BlockSpec with block_shape=\(1, 6\) across reshape merge'
        r' \(2, 3, 4\) -> \(2, 12\): Merging input dimensions \(3, 4\) into'
        r' output dimension 12 with block size 6 produces a non-rectangular'
        r' tile in the input buffer\. In Pallas, blocks must be rectangular'
        r' tiles, but a 1D block of size 6 cuts across inner dimension 4'
        r' \(remaining size 6 is not divisible by 4\)\.'
        r' Hint: Make the block size divisible by 4\.'
    )
    with self.assertRaisesRegex(NotImplementedError, expected_msg):
      block_spec_lib.pull_block_spec(
          f2,
          block_spec,
          grid_len=2,
          scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
      )(new_values, in_type)

  def test_basic_reshape_sublanes_to_lanes(self):

    def f(x):
      return x.reshape((512, 4096))

    in_type = jax.ShapeDtypeStruct((512, 32, 128), jnp.float32)
    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        f, in_type
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((256, 1024), lambda i, j, k: (i, k))
    kernel_fn, (value_block_specs, x_block_spec), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=3,
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
        )(new_values, in_type)
    )
    self.assertEmpty(value_block_specs)
    self.assertEqual(x_block_spec.block_shape, (256, 8, 128))
    self.assertEqual(x_block_spec.index_map(0, 1, 2), (0, 2, 0))
    self.assertEqual(x_block_spec.index_map(3, 2, 1), (3, 1, 0))

    x = jnp.arange((256 * 1024), dtype=jnp.float32).reshape((256, 8, 128))
    y = kernel_fn((0, 1, 2), scalar_prefetch_values, (), x)
    np.testing.assert_array_equal(y, x.reshape((256, 1024)))

  @parameterized.parameters(
      (
          (4096,),
          (32, 128),
          pl.BlockSpec((8, 128), lambda i, j: (j, 0)),
          (1024,),
      ),
      (
          (512, 4096),
          (512, 32, 128),
          pl.BlockSpec((256, 8, 128), lambda i, j, k: (i, k, 0)),
          (256, 1024),
      ),
      (
          (512, 4096),
          (512, 32, 128),
          pl.BlockSpec((256, 8, 128), lambda i, j, k: (i, k, j)),
          (256, 1024),
      ),
      (
          (512, 4096),
          (512, 16, 256),
          pl.BlockSpec((256, 4, 256), lambda i, j, k: (i, k, 0)),
          (256, 1024),
      ),
      (
          (4, 512, 4096),
          (4, 512, 32, 128),
          pl.BlockSpec((2, 256, 8, 128), lambda b, i, j, k: (b, i, k, 0)),
          (2, 256, 1024),
      ),
  )
  def test_basic_reshape_lanes_to_sublanes(
      self, in_shape, out_shape, out_block_spec, expected_in_block_shape
  ):
    in_type = jax.ShapeDtypeStruct(in_shape, jnp.float32)
    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        lambda x: x.reshape(out_shape), in_type
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    kernel_fn, (value_block_specs, x_block_spec), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            out_block_spec,
            grid_len=len(out_shape),
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
        )(new_values, in_type)
    )
    self.assertEmpty(value_block_specs)
    self.assertEqual(x_block_spec.block_shape, expected_in_block_shape)
    pids = (*range(1, len(out_shape) - 1), 0, 2)
    expected_idx = (*range(1, len(out_shape) - 1), 2)
    self.assertEqual(x_block_spec.index_map(*pids), expected_idx)
    self.assertEqual(jax.jit(x_block_spec.index_map)(*pids), expected_idx)

    x = jnp.arange(np.prod(expected_in_block_shape), dtype=jnp.float32).reshape(
        expected_in_block_shape
    )
    y = kernel_fn(pids, scalar_prefetch_values, (), x)
    np.testing.assert_array_equal(y, x.reshape(out_block_spec.block_shape))

  def test_reshape_lanes_to_sublanes_errors(self):
    in_type = jax.ShapeDtypeStruct((512, 4096), jnp.float32)
    f2, new_values, _ = block_spec_lib.get_fusion_values(
        lambda x: x.reshape((512, 32, 128)), in_type
    )

    block_spec = pl.BlockSpec((256, 4, 256), lambda i, j, k: (i, j, k))
    with self.assertRaises(NotImplementedError):
      _ = block_spec_lib.pull_block_spec(
          f2,
          block_spec,
          grid_len=3,
          scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
      )(new_values, in_type)

    block_spec = pl.BlockSpec((256, 8, 128), lambda i, j, k: (i, k, 1))
    _, (_, x_block_spec), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=3,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values, in_type)
    with self.assertRaisesRegex(
        NotImplementedError,
        'Must select entire block on last dimension for reshape',
    ):
      x_block_spec.index_map(0, 1, 2)

  def test_basic_swap(self):
    value = jnp.arange((512 * 1024), dtype=jnp.int32).reshape((512, 1024)) * 2
    x = jnp.zeros((256, 512), dtype=jnp.int32)

    def outer(refs):
      ref, y_ref = refs

      def f(values, x):
        ref, = values
        return ref.swap(x)

      in_type = jax.ShapeDtypeStruct((512, 1024), jnp.int32)
      scalar_prefetch_values = ()
      block_spec = pl.BlockSpec((256, 512), lambda i, j, k: (i, k))
      kernel_fn, (value_block_specs, x_block_spec), _ = (
          block_spec_lib.pull_block_spec(
              f,
              block_spec,
              grid_len=3,
              scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
          )((ref,), in_type)
      )
      self.assertLen(value_block_specs, 1)
      self.assertEqual(x_block_spec.index_map(0, 1, 2), (0, 2))
      self.assertEqual(x_block_spec.index_map(3, 2, 1), (3, 1))

      y_ref[...] = kernel_fn((0, 1, 1), scalar_prefetch_values, (ref,), x)

    y = jnp.zeros((256, 512), jnp.int32)
    _, y = pl.run_state(outer)((value, y))
    np.testing.assert_array_equal(y, value[:256, 512:1024])

  @parameterized.parameters((None, 512), (pl.Squeezed(), pl.Blocked(512)))
  def test_swap_with_squeezed_block_dim(self, squeezed, blocked):
    x = jnp.arange(512, dtype=jnp.int32)

    def outer(ref):
      kernel_fn, _, _ = block_spec_lib.pull_block_spec(
          ref.swap,
          pl.BlockSpec((squeezed, blocked), lambda i, j: (i, j)),
          grid_len=2,
          scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
      )(jax.ShapeDtypeStruct((4, 1024), jnp.int32))
      kernel_fn((2, 1), (), x)

    out = pl.run_state(outer)(jnp.zeros((4, 1024), jnp.int32))
    np.testing.assert_array_equal(out[2, 512:], x)

  def test_basic_get(self):
    value = jnp.arange((512 * 1024), dtype=jnp.int32).reshape((512, 1024)) * 2

    def outer(refs):
      ref, y_ref = refs

      def f():
        return ref.get()

      block_spec = pl.BlockSpec((256, 512), lambda i, j, k: (i, k))
      kernel_fn, (), _ = block_spec_lib.pull_block_spec(
          f,
          block_spec,
          grid_len=3,
          scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
      )()
      y_ref[...] = kernel_fn((0, 1, 1), ())

    y = jnp.zeros((256, 512), jnp.int32)
    _, y = pl.run_state(outer)((value, y))
    np.testing.assert_array_equal(y, value[:256, 512:1024])

  def test_get_with_squeezed_block_spec(self):
    value = (
        jnp.arange((4 * 512 * 1024), dtype=jnp.int32).reshape((4, 512, 1024))
        * 2
    )

    def outer(refs):
      ref, y_ref = refs

      def f():
        return ref.get()

      block_spec = pl.BlockSpec(
          (pl.Squeezed(), 256, 512), lambda i, j, k: (j, i, k)
      )
      kernel_fn, (), _ = block_spec_lib.pull_block_spec(
          f,
          block_spec,
          grid_len=3,
          scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
      )()
      y_ref[...] = kernel_fn((0, 3, 1), ())

    y = jnp.zeros((256, 512), jnp.int32)
    _, y = pl.run_state(outer)((value, y))
    np.testing.assert_array_equal(y, value[3, :256, 512:1024])

  def test_get_with_squeezed_indexer(self):
    value = (
        jnp.arange((4 * 512 * 1024), dtype=jnp.int32).reshape((4, 512, 1024))
        * 2
    )

    def outer(refs):
      ref, y_ref = refs

      def f():
        return ref[3]

      block_spec = pl.BlockSpec((256, 512), lambda i, j, k: (i, k))
      kernel_fn, (), _ = block_spec_lib.pull_block_spec(
          f,
          block_spec,
          grid_len=3,
          scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
      )()
      y_ref[...] = kernel_fn((0, 2, 1), ())

    y = jnp.zeros((256, 512), jnp.int32)
    _, y = pl.run_state(outer)((value, y))
    np.testing.assert_array_equal(y, value[3, :256, 512:1024])

  def test_get_with_squeezed_indexer_index_map(self):
    ref_aval = state.AbstractRef(jax.core.ShapedArray((4, 512, 1024), jnp.int32))

    def f(r):
      return r[3]

    block_spec = pl.BlockSpec((256, 512), lambda i, j: (i, j))
    kernel_fn, (ref_bs,), _ = block_spec_lib.pull_block_spec(
        f,
        block_spec,
        grid_len=2,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(ref_aval)
    self.assertEqual(tuple(ref_bs.block_shape), (pl.Squeezed(), 256, 512))
    self.assertEqual(ref_bs.index_map(0, 1), (3, 0, 1))

  def test_ref_arg_sliced_get_swap_and_slice_size(self):
    x = jnp.arange(8, dtype=jnp.float32)
    x2 = jnp.arange(32, dtype=jnp.float32).reshape(4, 8)
    bs = pl.BlockSpec((2,), lambda i: (i,))
    bs2 = pl.BlockSpec((4,), lambda i: (i,))

    def _run_get(fn, arr, out_bs, out_shape):
      kfn, (r_bs,), _ = block_spec_lib.pull_block_spec(
          fn, out_bs, grid_len=1
      )(jax.new_ref(arr))

      def kernel(r_ref, o_ref):
        o_ref[...] = kfn((pl.program_id(0),), (), r_ref)

      return r_bs, pl.pallas_call(
          kernel,
          out_shape=jax.ShapeDtypeStruct(out_shape, jnp.float32),
          grid=(2,), in_specs=(r_bs,), out_specs=out_bs, interpret=True,
      )(arr)

    # Sliced & scalar-indexed Ref args offset index_map & avoid double-index.
    r_bs_g, got_g = _run_get(lambda r: r[4:8], x, bs, (4,))
    self.assertEqual(r_bs_g.index_map(0), (2,))
    np.testing.assert_array_equal(got_g, x[4:8])

    r_bs_sc, got_sc = _run_get(lambda r: r[2], x2, bs2, (8,))
    self.assertEqual(r_bs_sc.index_map(1), (2, 1))
    np.testing.assert_array_equal(got_sc, x2[2])

    # Sliced Ref swap arg in pallas_call updates the exact slice in place.
    v = jnp.full((4,), 9.0, dtype=jnp.float32)
    kfn_sw, (r_bs_sw, v_bs_sw), _ = block_spec_lib.pull_block_spec(
        lambda r, val: r.at[4:8].swap(val), bs, grid_len=1
    )(jax.new_ref(x), v)
    self.assertEqual(r_bs_sw.index_map(0), (2,))
    def swap_kernel(r_ref, v_ref, r_out_ref, o_ref):
      del r_ref
      o_ref[...] = kfn_sw((pl.program_id(0),), (), r_out_ref, v_ref[...])
    sw_new, sw_old = pl.pallas_call(
        swap_kernel,
        out_shape=(jax.ShapeDtypeStruct((8,), jnp.float32),
                   jax.ShapeDtypeStruct((4,), jnp.float32)),
        grid=(2,), in_specs=(r_bs_sw, v_bs_sw), out_specs=(r_bs_sw, bs),
        input_output_aliases={0: 0}, interpret=True,
    )(x, v)
    np.testing.assert_array_equal(sw_old, x[4:8])
    np.testing.assert_array_equal(sw_new, x.at[4:8].set(v))

    # Dynamic index & 0-D np.ndarray static start on Ref arguments.
    _, (dyn_bs, _), _ = block_spec_lib.pull_block_spec(
        lambda r, i: r[pl.ds(i, 4)], bs, grid_len=1
    )(jax.new_ref(x), jax.ShapeDtypeStruct((), jnp.int32))
    self.assertIs(dyn_bs, pl.no_block_spec)
    _, (r_bs_np,), _ = block_spec_lib.pull_block_spec(
        lambda r: r[pl.ds(np.array(4, dtype=np.int32), 4)], bs, grid_len=1
    )(jax.new_ref(x))
    self.assertEqual(r_bs_np.index_map(0), (2,))

    # Closed-over VMEM Refs: dynamic multi-reads, multi-slices (incl. inside
    # jax.jit), and negative scalar indices (static, 0-D ndarray, dynamic).
    def _run_vmem(refs):
      ref, r2d, out_d, out_s, out_n0, out_n1, out_n2 = refs
      off = jnp.int32(4)
      kfn_d, (), _ = block_spec_lib.pull_block_spec(
          lambda: ref[pl.ds(off, 4)] + ref[pl.ds(off, 4)], bs, grid_len=1
      )()
      out_d[...] = kfn_d((0,), ())
      kfn_m, (), _ = block_spec_lib.pull_block_spec(
          lambda: (
              jax.jit(lambda: ref[0:4])()
              + jax.jit(lambda: ref[4:8])()
              + ref[pl.ds(off, 4)]
          ),
          bs, grid_len=1,
      )()
      out_s[...] = kfn_m((0,), ())
      for dst, fn_n in (
          (out_n0, lambda: r2d[-1]),
          (out_n1, lambda: r2d[np.array(-1, dtype=np.int32)]),
          (out_n2, lambda: r2d[jnp.int32(-1)]),
      ):
        kfn_n, (), _ = block_spec_lib.pull_block_spec(fn_n, bs2, grid_len=1)()
        dst[...] = kfn_n((0,), ())

    _, _, got_d, got_ms, *got_negs = pl.run_state(_run_vmem)(
        (x, x2, jnp.zeros((2,), jnp.float32), jnp.zeros((2,), jnp.float32),
         *(jnp.zeros((4,), jnp.float32) for _ in range(3)))
    )
    np.testing.assert_array_equal(got_d, x[4:6] * 2.0)
    np.testing.assert_array_equal(got_ms, x[0:2] + x[4:6] * 2.0)
    for got_neg in got_negs:
      np.testing.assert_array_equal(got_neg, x2[3, :4])

    # Pull-time rejections: DAGs, zero-sized block dims, Element > slice_size,
    # non-multiple slice_size.
    x44 = jnp.zeros((4, 4), dtype=jnp.float32)
    bs22 = pl.BlockSpec((2, 2), lambda i, j: (i, j))
    bs4 = pl.BlockSpec((4,), lambda i: (i,))
    val6 = jax.ShapeDtypeStruct((6,), jnp.float32)
    for fn, args, out_bs, err, pat in (
        (lambda r: (lambda s: s + s.T)(r[0:4, 0:4]), (jax.new_ref(x44),),
         bs22, ValueError, 'Fusion contains a DAG'),
        (lambda r: r[0:4] + r[4:8], (jax.new_ref(x),),
         bs, ValueError, 'Fusion contains a DAG'),
        (lambda r: r[0:0], (jax.new_ref(x),),
         pl.BlockSpec((0,), lambda i: (0,)), NotImplementedError, 'Zero-sized'),
        (lambda r: r[0:0], (jax.new_ref(x),),
         pl.BlockSpec((pl.Element(0),), lambda i: (0,)),
         NotImplementedError, 'Zero-sized'),
        (lambda r: r[0:4], (jax.new_ref(x),),
         pl.BlockSpec((pl.Element(8),), lambda i: (0,)),
         ValueError, 'exceeds slice_size=4'),
        (lambda r, val: r.at[0:6].swap(val), (jax.new_ref(x), val6),
         bs4, ValueError, 'slice_size=6'),
        (lambda r: r[0:6], (jax.new_ref(x),),
         bs4, ValueError, 'slice_size=6'),
        (lambda r: r.reshape(2, 4)[...], (jax.new_ref(x),),
         pl.BlockSpec((1, 2), lambda i, j: (i, j)),
         NotImplementedError, 'get not supported yet'),
    ):
      with self.assertRaisesRegex(err, pat):
        block_spec_lib.pull_block_spec(
            fn, out_bs, grid_len=len(out_bs.block_shape)
        )(*args)

    # Eval-time out-of-slice bounds on Element and Blocked partial slices.
    for fn, args, out_bs, pids, pat in (
        (lambda r, val: r.at[0:6].swap(val), (val6,),
         pl.BlockSpec((pl.Element(4),), lambda i: (i * 4,)), (1,),
         'outside ref slice size=6'),
        (lambda r: r[0:4], (), bs, (2,), 'outside ref slice size=4'),
    ):
      with self.assertRaisesRegex(ValueError, pat):
        def _run_oob(ref, _fn=fn, _args=args, _bs=out_bs, _pids=pids):
          kfn_o, _, _ = block_spec_lib.pull_block_spec(
              lambda *a: _fn(ref, *a), _bs, grid_len=1
          )(*_args)
          kfn_o(_pids, (), *(jnp.ones((4,), jnp.float32) for _ in _args))
        pl.run_state(_run_oob)(x)

  def test_get_on_sliced_ref(self):
    value = jnp.arange((640 * 1024), dtype=jnp.int32).reshape((640, 1024)) * 2

    def outer(refs):
      ref, y_ref = refs
      i = jnp.int32(128)
      sliced_ref = ref.at[pl.ds(i, 512), :]

      def f():
        return sliced_ref.get()

      block_spec = pl.BlockSpec((128, 512), lambda i, j: (i, j))
      kernel_fn, (), _ = block_spec_lib.pull_block_spec(
          f,
          block_spec,
          grid_len=2,
          scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
      )()
      y_ref[...] = kernel_fn((0, 1), ())

    y = jnp.zeros((128, 512), jnp.int32)
    _, y = pl.run_state(outer)((value, y))
    np.testing.assert_array_equal(y, value[128:256, 512:1024])

  def test_get_on_sliced_ref_misaligned_raises(self):
    value = jnp.arange((512 * 1024), dtype=jnp.int32).reshape((512, 1024)) * 2

    def outer(refs):
      ref, y_ref = refs
      i = jnp.int32(5)
      sliced_ref = ref.at[pl.ds(i, 512), :]

      def f():
        return sliced_ref.get()

      block_spec = pl.BlockSpec((128, 512), lambda i, j: (i, j))
      kernel_fn, (), _ = block_spec_lib.pull_block_spec(
          f,
          block_spec,
          grid_len=2,
          scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
      )()
      err, _ = checkify.checkify(lambda: kernel_fn((0, 1), ()))()
      err.throw()

    y = jnp.zeros((128, 512), jnp.int32)
    with self.assertRaisesRegex(
        checkify.JaxRuntimeError,
        "slice_start=5 is not a multiple of block_size=128",
    ):
      pl.run_state(outer)((value, y))

  def test_swap_on_sliced_ref(self):
    value = jnp.zeros((640, 1024), dtype=jnp.int32)
    update = jnp.arange(128 * 512, dtype=jnp.int32).reshape((128, 512))
    val_full = jax.core.ShapedArray((512, 1024), jnp.int32)

    def outer(refs):
      ref, _ = refs
      i = jnp.int32(128)
      sliced_ref = ref.at[pl.ds(i, 512), :]

      def f(val):
        return sliced_ref.swap(val)

      block_spec = pl.BlockSpec((128, 512), lambda i, j: (i, j))
      kernel_fn, (in_bs,), _ = block_spec_lib.pull_block_spec(
          f,
          block_spec,
          grid_len=2,
          scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
      )(val_full)
      _ = kernel_fn((0, 1), (), update)

    value_out, _ = pl.run_state(outer)((value, value))
    np.testing.assert_array_equal(value_out[128:256, 512:1024], update)

  def test_swap_with_squeezed_indexer(self):
    value = jnp.zeros((2, 640, 1024), dtype=jnp.int32)
    update = jnp.arange(128 * 512, dtype=jnp.int32).reshape((128, 512))
    val_full = jax.core.ShapedArray((512, 1024), jnp.int32)

    def outer(refs):
      ref, _ = refs
      slot = jnp.int32(1)
      i = jnp.int32(128)
      sliced_ref = ref.at[slot, pl.ds(i, 512), :]

      def f(val):
        return sliced_ref.swap(val)

      block_spec = pl.BlockSpec((128, 512), lambda i, j: (i, j))
      kernel_fn, (in_bs,), _ = block_spec_lib.pull_block_spec(
          f,
          block_spec,
          grid_len=2,
          scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
      )(val_full)
      del in_bs
      _ = kernel_fn((0, 1), (), update)

    value_out, _ = pl.run_state(outer)((value, value))
    np.testing.assert_array_equal(value_out[1, 128:256, 512:1024], update)
    np.testing.assert_array_equal(value_out[0], jnp.zeros((640, 1024), jnp.int32))

  @parameterized.parameters(None, pl.Squeezed())
  def test_swap_with_squeezed_block_spec(self, squeezed_dim):
    ref = jax.new_ref(jnp.zeros((4, 8), dtype=jnp.int32))
    update = jnp.arange(4, dtype=jnp.int32)

    @jax.jit
    def run(ref):
      block_spec = pl.BlockSpec((squeezed_dim, 4), lambda *ij: ij)
      kernel_fn, _, _ = block_spec_lib.pull_block_spec(
          lambda val: ref.at[1:4].swap(val), block_spec, grid_len=2
      )(jax.ShapeDtypeStruct((3, 8), jnp.int32))
      kernel_fn((2, 1), (), update)

    run(ref)
    np.testing.assert_array_equal(ref[3, 4:8], update)

  @parameterized.parameters(False, True)
  def test_get_and_swap_with_element_block_spec(self, dynamic_start):
    value = jnp.arange(640 * 1024, dtype=jnp.int32).reshape((640, 1024))
    update = -jnp.arange(96 * 512, dtype=jnp.int32).reshape((96, 512))
    val_full = jax.core.ShapedArray((512, 1024), jnp.int32)
    handler = block_spec_lib.make_scalar_prefetch_handler()

    def outer(refs):
      ref, y_ref = refs
      start = jnp.int32(5) if dynamic_start else 5
      sliced_ref = ref.at[pl.ds(start, 512), :]
      bs = pl.BlockSpec((pl.Element(96), 512), lambda i, j: (i, j))
      get_fn, (), _ = block_spec_lib.pull_block_spec(
          sliced_ref.get, bs, grid_len=2, scalar_prefetch_handler=handler
      )()
      err, res = checkify.checkify(lambda: get_fn((128, 1), ()))()
      err.throw()
      y_ref[...] = res
      swap_fn, _, _ = block_spec_lib.pull_block_spec(
          sliced_ref.swap, bs, grid_len=2, scalar_prefetch_handler=handler
      )(val_full)
      _ = swap_fn((128, 1), (), update)

    value_out, y = pl.run_state(outer)((value, jnp.zeros((96, 512), jnp.int32)))
    np.testing.assert_array_equal(y, value[133:229, 512:1024])
    np.testing.assert_array_equal(value_out[133:229, 512:1024], update)

    ref_aval = state.AbstractRef(val_full)
    padded_bs = pl.BlockSpec(
        (pl.Element(96, (0, 16)), 512), lambda i, j: (i, j)
    )
    with self.assertRaises(NotImplementedError):
      block_spec_lib.pull_block_spec(lambda r: r.get(), padded_bs, grid_len=2)(
          ref_aval
      )
    with self.assertRaises(NotImplementedError):
      block_spec_lib.pull_block_spec(
          lambda r, v: r.swap(v), padded_bs, grid_len=2
      )(ref_aval, val_full)

  def test_get_key_ref(self):
    """Tests get_p on a key ref (block_shape=None, MemorySpace.KEY).

    This exercises the _get_pull_rule early return when block_shape is None,
    and the _get_eval_rule short-circuit when block_shape is None.
    """
    key = jax.random.key(0, impl='threefry2x32')

    @jax.jit
    def outer(y_ref):
      key_ref = jax.new_ref(key, memory_space=pl.MemorySpace.KEY)

      def f():
        k = key_ref.get()
        return jax.random.uniform(k, (512, 512), dtype=jnp.float32)

      block_spec = pl.BlockSpec((512, 256), lambda i: (0, i))
      kernel_fn, (), _ = block_spec_lib.pull_block_spec(
          f,
          block_spec,
          grid_len=1,
          scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
      )()
      for i in range(2):
        y_ref[:, i * 256 : (i + 1) * 256] = kernel_fn((i,), ())

    @jax.jit
    def gen(idx):
      k = key
      for i in idx:
        k = jax.random.fold_in(k, i)
      return jax.random.uniform(k, (512, 256), dtype=jnp.float32)

    y_ref = jax.new_ref(jnp.zeros((512, 512), dtype=jnp.float32))
    outer(y_ref)
    for i in range(2):
      block = y_ref[:, i * 256 : (i + 1) * 256]
      expected_block = gen((0, i))
      np.testing.assert_array_equal(block, expected_block)

  def test_random_noise(self):
    key = jax.random.key(0, impl='threefry2x32')

    def f(key):
      return jax.random.uniform(key, (512, 512), dtype=jnp.float32)

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        f, key
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((128, 256), lambda i, j: (i, j))
    kernel_fn, (value_block_specs, key_block_spec), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=2,
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
        )(new_values, key)
    )
    self.assertEmpty(value_block_specs)
    self.assertEqual(key_block_spec.memory_space, pl.MemorySpace.KEY)
    self.assertIsNone(key_block_spec.block_shape)

    @jax.jit
    def gen(idx):
      k = key
      for i in idx:
        k = jax.random.fold_in(k, i)
      return jax.random.uniform(k, (128, 256), dtype=jnp.float32)

    for i in range(4):
      for j in range(2):
        out = kernel_fn((i, j), scalar_prefetch_values, (), key)
        out_ref = gen((i, j))
        np.testing.assert_array_equal(out, out_ref)

  @parameterized.parameters((None, 128), (pl.Squeezed(), pl.Blocked(128)))
  def test_random_noise_with_squeezed_block_dim(self, squeezed, blocked):
    key = jax.random.key(0, impl='threefry2x32')
    kernel_fn, _, _ = block_spec_lib.pull_block_spec(
        lambda key: jax.random.uniform(key, (4, 512, 256)),
        pl.BlockSpec((squeezed, blocked, 256), lambda i, j: (i, j, 0)),
        grid_len=2,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(key)
    block_key = functools.reduce(jax.random.fold_in, (2, 1, 0), key)
    np.testing.assert_array_equal(
        kernel_fn((2, 1), (), key), jax.random.uniform(block_key, (128, 256))
    )

  def test_random_fold_in(self):
    key = jax.random.key(0, impl='threefry2x32')
    msg = jnp.array(42, dtype=jnp.int32)

    def f(msg):
      folded_key = jax.random.fold_in(key, msg)
      return jax.random.uniform(folded_key, (512, 512), dtype=jnp.float32)

    in_type = jax.ShapeDtypeStruct((), jnp.int32)
    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        f, in_type
    )

    block_spec = pl.BlockSpec((128, 256), lambda i, j: (i, j))
    kernel_fn, (value_block_specs, in_block_spec), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=2,
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
        )(new_values, in_type)
    )

    self.assertLen(value_block_specs, 1)
    self.assertEqual(value_block_specs[0].memory_space, pl.MemorySpace.KEY)
    self.assertIsNone(value_block_specs[0].block_shape)
    self.assertEqual(in_block_spec, pl.no_block_spec)

    @jax.jit
    def gen(idx):
      k = jax.random.fold_in(key, msg)

      # When `uniform` gets split into blocks, it produces this loop of
      # `fold_in`s.
      for i in idx:
        k = jax.random.fold_in(k, i)
      return jax.random.uniform(k, (128, 256), dtype=jnp.float32)

    for i in range(4):
      for j in range(2):
        out = kernel_fn(
            (i, j), scalar_prefetch_values, tuple(v for v in new_values), msg
        )
        out_ref = gen((i, j))
        np.testing.assert_array_equal(out, out_ref)

  def test_reduce_sum(self):

    x = jnp.arange(1024 * 256, dtype=jnp.float32).reshape((1024, 256))

    def f():
      return x.sum(axis=1)

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    self.assertLen(new_values, 1)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((128,), lambda i: (i,))
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=1,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    self.assertLen(value_block_specs, 1)
    y = x[128:256]
    out = kernel_fn((1,), scalar_prefetch_values, (y,))
    np.testing.assert_array_equal(out, y.sum(axis=1))

  @parameterized.parameters((512, 128), (128, 512), (128, 128), (256, 128))
  def test_tile(self, *value_shape):
    x = jax.random.normal(jax.random.key(0), value_shape, dtype=np.float32)
    full_shape = (512, 512)
    block_shape = (128, 256)
    reps = tuple(full_dim // dim for full_dim, dim in zip(full_shape, value_shape))

    def f():
      return jnp.tile(x, reps)

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    self.assertLen(new_values, 1)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec(block_shape, lambda i, j: (i, j))
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=3,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    self.assertLen(value_block_specs, 1)
    x_block_spec = value_block_specs[0]
    # Expect to load a slice of the input on the non-tiled dimensions
    # and the whole input on the tiled dimensions.
    expected_value_block_shape = tuple(
        min(value_dim, block_dim)
        for value_dim, block_dim in zip(value_shape, block_shape)
    )
    self.assertEqual(x_block_spec.block_shape, expected_value_block_shape)
    for idxs in itertools.product(*(
        range(full_dim // block_dim)
        for full_dim, block_dim in zip(full_shape, block_shape)
    )):
      expected_block_indices = tuple(
          idx % (value_dim // block_dim) if value_dim >= block_dim else 0
          for idx, value_dim, block_dim in zip(idxs, value_shape, block_shape)
      )
      self.assertEqual(
          x_block_spec.index_map(*idxs, *scalar_prefetch_values),
          expected_block_indices,
      )
    block_reps = tuple(
        block_dim // value_block_dim
        for block_dim, value_block_dim
        in zip(block_shape, expected_value_block_shape)
    )
    x_block = jax.random.normal(
        jax.random.key(0), expected_value_block_shape, dtype=np.float32
    )
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0), scalar_prefetch_values, (x_block,)),
        jnp.tile(x_block, block_reps),
    )

  @parameterized.parameters((pl.Squeezed(), 128), (None, pl.Blocked(128)))
  def test_tile_with_squeezed(self, squeezed, blocked):
    x = jax.random.normal(jax.random.key(0), (1, 64, 256), dtype=np.float32)
    block_shape = (squeezed, blocked, blocked)
    reps = (4, 4, 2)  # logical shape after tiling: (4, 256, 512)

    def f():
      return jnp.tile(x, reps)

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    self.assertLen(new_values, 1)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec(block_shape, lambda i, j, k: (i, j, k))
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=3,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    self.assertLen(value_block_specs, 1)
    x_block_spec = value_block_specs[0]

    self.assertEqual(x_block_spec.block_shape, (squeezed, 64, 128))

    for i, j, k in itertools.product(range(4), range(2), range(4)):
      self.assertEqual(x_block_spec.index_map(i, j, k), (0, 0, k % 2))

    x_block = jax.random.normal(jax.random.key(0), (64, 128), dtype=np.float32)
    out = kernel_fn((0, 0, 0), (), (x_block,))
    np.testing.assert_array_equal(out, jnp.tile(x_block, (2, 1)))

  def test_pipeline_mode(self):
    def f(x):
      return jnp.tanh(x) + x
    in_type = jax.ShapeDtypeStruct((512, 512), jnp.float32)
    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        f, in_type
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)
    pmode = pl.Buffered(2)
    block_spec = pl.BlockSpec(
        (128, 128), lambda i, j, k: (i, j), pipeline_mode=pmode)
    _, (value_block_specs, in_block_spec), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=3,
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
        )(new_values, in_type)
    )
    self.assertEmpty(value_block_specs)
    self.assertEqual(in_block_spec.block_shape, (128, 128))
    self.assertEqual(in_block_spec.pipeline_mode, pmode)

  def test_block_index_transform_slice_symbolic_equivalence(self):
    in_type = (jax.ShapeDtypeStruct((2, 512, 512), jnp.float32),)

    def fn(x):
      # test symbolic equivalence of block index transforms, the below will
      # not create BlockIndexTransforms that are equal as objects
      y = x[0]
      z = x[0]
      return lax.add(y, z)

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        fn, *in_type
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((128, 128), lambda i, j, k: (i, j))
    kernel_fn, (value_block_specs, *in_block_specs), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=3,
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
        )(new_values, *in_type)
    )
    self.assertEmpty(value_block_specs)
    x_block_spec_1 = in_block_specs[0]

    self.assertEqual(x_block_spec_1.block_shape, (None, 128, 128))
    self.assertEqual(x_block_spec_1.index_map(0, 1, 2), (0, 0, 1))
    x = np.ones((2, 128, 128), dtype=np.float32)
    # kernel_fn does no slicing/squeezing, that is left to blockspec machinery
    x_block = np.ones((128, 128), dtype=np.float32)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0), scalar_prefetch_values, (), x_block),
        fn(x),
    )

  def test_block_index_transform_slice_symbolic_non_equivalence(self):
    in_type = (jax.ShapeDtypeStruct((2, 512, 512), jnp.float32),)

    def fn(x):
      # test symbolic non-equivalence of block index transforms, the below will
      # create different BlockIndexTransforms
      y = x[0]
      z = x[1]
      return lax.add(y, z)

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        fn, *in_type
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((128, 128), lambda i, j, k: (i, j))
    with self.assertRaisesRegex(ValueError, 'cannot uniquely pull block specs'):
      kernel_fn, (value_block_specs, *in_block_specs), _ = (
          block_spec_lib.pull_block_spec(
              f2,
              block_spec,
              grid_len=3,
              scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
          )(new_values, *in_type)
      )
      del kernel_fn, value_block_specs, in_block_specs

  @parameterized.named_parameters(
      ('row_norm', lambda a: a / a.sum(-1, keepdims=True)),
      ('row_center', lambda a: a - a.mean(-1, keepdims=True)),
      (
          'row_softmax',
          lambda a: jnp.exp(a) / jnp.exp(a).sum(-1, keepdims=True),
      ),
  )
  def test_dag_through_full_row_reduction_is_accepted(self, fn):
    a = jax.random.normal(jax.random.key(0), (32, 128), dtype=jnp.float32)
    block_spec = pl.BlockSpec((8, 128), lambda i: (i, 0))
    kernel_fn, (a_spec,), _ = block_spec_lib.pull_block_spec(fn, block_spec)(a)
    self.assertEqual(a_spec.index_map(2), (2, 0))
    np.testing.assert_allclose(
        kernel_fn((2,), (), a[16:24]), fn(a)[16:24], rtol=1e-5, atol=1e-5
    )

  def test_dag_through_full_row_reduction_with_scalar_prefetch_index_map(self):
    a_type = jax.ShapeDtypeStruct((32, 128), jnp.float32)
    block_spec = pl.BlockSpec((8, 128), lambda i, sp_ref: (sp_ref[i], 0))
    _, (a_spec,), _ = block_spec_lib.pull_block_spec(
        lambda a: a / a.sum(-1, keepdims=True), block_spec
    )(a_type)
    self.assertEqual(a_spec.index_map(1, np.array([3, 2])), (2, 0))

  def test_dag_with_conflicting_column_blocks_is_rejected(self):
    a_type = jax.ShapeDtypeStruct((8, 256), jnp.float32)
    row_spec = pl.BlockSpec((8, 128), lambda i: (i, 0))
    with self.assertRaisesRegex(ValueError, 'Fusion contains a DAG'):
      block_spec_lib.pull_block_spec(
          lambda a: a[:, :128] + a[:, 128:], row_spec
      )(a_type)

  def test_dot_general_pull(self):
    lhs_type = jax.ShapeDtypeStruct((512, 256), jnp.float32)
    rhs_type = jax.ShapeDtypeStruct((256, 128), jnp.float32)

    def f(x, y):
      return jax.lax.dot_general(x, y, (((1,), (0,)), ((), ())))

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        f, lhs_type, rhs_type
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((128, 64), lambda i, j, k: (i, j))
    kernel_fn, (value_block_specs, *in_block_specs), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=3,
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
        )(new_values, lhs_type, rhs_type)
    )
    self.assertEmpty(value_block_specs)
    self.assertLen(in_block_specs, 2)
    lhs_block_spec, rhs_block_spec = in_block_specs

    self.assertEqual(lhs_block_spec.block_shape, (128, 256))
    self.assertEqual(lhs_block_spec.index_map(0, 1, 2), (0, 0))

    self.assertEqual(rhs_block_spec.block_shape, (256, 64))
    self.assertEqual(rhs_block_spec.index_map(0, 1, 2), (0, 1))

    x = np.ones((128, 256), dtype=np.float32)
    y = np.ones((256, 64), dtype=np.float32)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0), scalar_prefetch_values, new_values, x, y),
        jax.lax.dot_general(x, y, (((1,), (0,)), ((), ()))),
    )

  @parameterized.parameters(True, False)
  def test_clamp_pull(self, scalar_limits):
    in_shape = (256, 128)
    in_type = jax.ShapeDtypeStruct((256, 128), jnp.float32)
    lim_shape = () if scalar_limits else in_shape
    lim_type = jax.ShapeDtypeStruct(lim_shape, jnp.float32)

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        jax.lax.clamp, lim_type, in_type, lim_type
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((128, 128), lambda i, j, k: (i, j))
    scalar_prefetch_handler = block_spec_lib.make_scalar_prefetch_handler()
    kernel_fn, (value_block_specs, *in_block_specs), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=3,
            scalar_prefetch_handler=scalar_prefetch_handler,
        )(new_values, lim_type, in_type, lim_type)
    )
    self.assertEmpty(value_block_specs)
    min_block_spec, x_block_spec, max_block_spec = in_block_specs
    self.assertEqual(x_block_spec.block_shape, (128, 128))
    self.assertEqual(x_block_spec.index_map(0, 1, 2), (0, 1))
    if scalar_limits:
      self.assertEqual(min_block_spec, pl.no_block_spec)
      self.assertEqual(max_block_spec, pl.no_block_spec)
    else:
      self.assertEqual(min_block_spec.block_shape, (128, 128))
      self.assertEqual(min_block_spec.index_map(0, 1, 2), (0, 1))
      self.assertEqual(max_block_spec.block_shape, (128, 128))
      self.assertEqual(max_block_spec.index_map(0, 1, 2), (0, 1))

    x = jax.random.normal(jax.random.key(0), in_shape, dtype=np.float32)
    l = jnp.zeros(lim_shape)
    u = jnp.ones(lim_shape)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0), scalar_prefetch_values, new_values, l, x, u),
        jax.lax.clamp(l, x, u),
    )

  def test_split_pull(self):
    sizes = (8, 8, 16)
    x = jnp.arange(32 * 256, dtype=jnp.float32).reshape((32, 256))

    def f(x):
      splits = jax.lax.split(x, axis=0, sizes=sizes)
      return splits[1]

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        f, x
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec((8, 128), lambda i: (0, i))
    scalar_prefetch_handler = block_spec_lib.make_scalar_prefetch_handler()
    kernel_fn, (value_block_specs, in_block_spec), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=1,
            scalar_prefetch_handler=scalar_prefetch_handler,
        )(new_values, x)
    )
    self.assertEmpty(value_block_specs)
    self.assertEqual(in_block_spec.block_shape, (pl.Blocked(32), 128))
    self.assertEqual(in_block_spec.index_map(1), (0, 1))
    y = x[:, 128:256]
    out = kernel_fn((1,), scalar_prefetch_values, new_values, y)
    np.testing.assert_array_equal(out, jax.lax.split(y, axis=0, sizes=sizes)[1])

  @parameterized.product(
      block_size=[1, pl.Blocked(1), None, pl.Squeezed()],
      axis=[0, 1],
  )
  def test_split_pull_size_one_output(self, block_size, axis):
    shape = (4, 256) if axis == 0 else (256, 4)
    x = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape)
    out_block_shape = (block_size, 128) if axis == 0 else (128, block_size)
    out_idx_map = (lambda i: (0, i)) if axis == 0 else (lambda i: (i, 0))
    kernel_fn, (in_block_spec,), _ = block_spec_lib.pull_block_spec(
        lambda x: lax.split(x, sizes=(1, 3), axis=axis)[0],
        pl.BlockSpec(out_block_shape, out_idx_map),
        grid_len=1,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(x)
    expected_in_bs = (
        (pl.Blocked(4), 128) if axis == 0 else (128, pl.Blocked(4))
    )
    self.assertEqual(in_block_spec.block_shape, expected_in_bs)
    x_block = x[:, 128:] if axis == 0 else x[128:, :]
    expected = lax.split(x_block, sizes=(1, 3), axis=axis)[0]
    if block_size in (None, pl.Squeezed()):
      expected = jnp.squeeze(expected, axis=axis)
    np.testing.assert_array_equal(kernel_fn((1,), (), x_block), expected)

  @parameterized.parameters(2, pl.Blocked(2))
  def test_stack_pull(self, block_size):
    x = jnp.arange(2 * 256, dtype=jnp.float32).reshape((2, 256))
    kernel_fn, in_block_specs, _ = block_spec_lib.pull_block_spec(
        lambda *xs: lax.stack(xs),
        pl.BlockSpec((block_size, 128), lambda i: (0, i)),
        grid_len=1,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(*x)
    for bs in in_block_specs:
      self.assertEqual(bs.block_shape, (128,))
      self.assertEqual(bs.index_map(1), (1,))
    np.testing.assert_array_equal(kernel_fn((1,), (), *x[:, 128:]), x[:, 128:])

  @parameterized.product(
      block_size=[1, pl.Blocked(1), None, pl.Squeezed()],
      axis=[0, 1],
  )
  def test_stack_pull_single_input(self, block_size, axis):
    x = jnp.arange(256, dtype=jnp.float32)
    out_block_shape = (block_size, 128) if axis == 0 else (128, block_size)
    out_idx_map = (lambda i: (0, i)) if axis == 0 else (lambda i: (i, 0))
    kernel_fn, (in_block_spec,), _ = block_spec_lib.pull_block_spec(
        lambda x: lax.stack([x], axis=axis),
        pl.BlockSpec(out_block_shape, out_idx_map),
        grid_len=1,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(x)
    self.assertEqual(in_block_spec.block_shape, (128,))
    self.assertEqual(in_block_spec.index_map(1), (1,))
    x_block = x[128:]
    expected = (
        x_block
        if block_size in (None, pl.Squeezed())
        else jnp.expand_dims(x_block, axis)
    )
    np.testing.assert_array_equal(kernel_fn((1,), (), x_block), expected)

  def test_pull_dag_with_none_and_squeezed_block_dims(self):
    x_type = jax.ShapeDtypeStruct((4, 512, 512), jnp.float32)
    idx_map = lambda i, j: (1, i, j)
    out_specs = (
        pl.BlockSpec((None, 128, 128), idx_map),
        pl.BlockSpec((pl.Squeezed(), 128, 128), idx_map),
    )
    kernel_fn, (x_block_spec,), _ = block_spec_lib.pull_block_spec(
        lambda x: (x + 1, x * 2),
        out_specs,
        grid_len=2,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(x_type)
    self.assertEqual(x_block_spec.index_map(2, 3), (1, 2, 3))
    x = jnp.ones((128, 128), dtype=jnp.float32)
    out1, out2 = kernel_fn((2, 3), (), x)
    np.testing.assert_array_equal(out1, x + 1)
    np.testing.assert_array_equal(out2, x * 2)

  def test_make_kernel_function_preserves_source_info(self):
    def f(x):
      with jax.named_scope('outer_fusion'):
        with jax.named_scope('inner_add'):
          y = x + 1.0
        with jax.named_scope('inner_sin'):
          return jnp.sin(y)

    in_type = jax.ShapeDtypeStruct((512, 512), jnp.float32)
    block_spec = pl.BlockSpec((128, 128), lambda i, j: (i, j))
    kernel_fn, _, _ = block_spec_lib.pull_block_spec(
        f,
        block_spec,
        grid_len=2,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(in_type)

    def trace_kernel(x):
      with jax.named_scope('kernel'):
        return kernel_fn((0, 0), (), x)

    x_block = jax.ShapeDtypeStruct((128, 128), jnp.float32)
    closed_jaxpr = jax.make_jaxpr(trace_kernel)(x_block)
    eqns_by_prim = {eqn.primitive: eqn for eqn in closed_jaxpr.jaxpr.eqns}
    self.assertIn(lax.add_p, eqns_by_prim)
    self.assertIn(lax.sin_p, eqns_by_prim)

    add_eqn = eqns_by_prim[lax.add_p]
    sin_eqn = eqns_by_prim[lax.sin_p]
    self.assertEqual(
        str(add_eqn.source_info.name_stack), 'kernel/outer_fusion/inner_add'
    )
    self.assertEqual(
        str(sin_eqn.source_info.name_stack), 'kernel/outer_fusion/inner_sin'
    )

    add_frame = source_info_util.user_frame(add_eqn.source_info.traceback)
    sin_frame = source_info_util.user_frame(sin_eqn.source_info.traceback)
    self.assertIsNotNone(add_frame)
    self.assertIsNotNone(sin_frame)
    assert add_frame is not None and sin_frame is not None
    self.assertTrue(add_frame.file_name.endswith('fuser_block_spec_test.py'))
    self.assertTrue(sin_frame.file_name.endswith('fuser_block_spec_test.py'))
    self.assertTrue(add_frame.function_name.endswith('.f'))
    self.assertTrue(sin_frame.function_name.endswith('.f'))
    self.assertLess(add_frame.start_line, sin_frame.start_line)

  def test_make_kernel_function_preserves_source_info_nested_jit(self):
    @jax.jit
    def inner(x):
      with jax.named_scope('inner_jit_op'):
        return jnp.sin(x)

    def f(x):
      with jax.named_scope('outer_fusion'):
        return inner(x)

    in_type = jax.ShapeDtypeStruct((512, 512), jnp.float32)
    block_spec = pl.BlockSpec((128, 128), lambda i, j: (i, j))
    kernel_fn, _, _ = block_spec_lib.pull_block_spec(
        f,
        block_spec,
        grid_len=2,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(in_type)

    def trace_kernel(x):
      with jax.named_scope('kernel'):
        return kernel_fn((0, 0), (), x)

    x_block = jax.ShapeDtypeStruct((128, 128), jnp.float32)
    closed_jaxpr = jax.make_jaxpr(trace_kernel)(x_block)
    sin_eqns = [
        eqn for eqn in closed_jaxpr.jaxpr.eqns if eqn.primitive is lax.sin_p
    ]
    self.assertLen(sin_eqns, 1)
    sin_eqn = sin_eqns[0]
    self.assertEqual(
        str(sin_eqn.source_info.name_stack),
        'kernel/outer_fusion/inner_jit_op',
    )
    sin_frame = source_info_util.user_frame(sin_eqn.source_info.traceback)
    self.assertIsNotNone(sin_frame)
    assert sin_frame is not None
    self.assertTrue(sin_frame.function_name.endswith('.inner'))


class PullBlockSpecHOPTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    if config.enable_x64.value:
      self.skipTest('x64 not supported')

  def test_jit(self):
    def f(x):
      return jax.jit(jnp.sin)(x)

    in_type = jax.ShapeDtypeStruct((512, 512), jnp.float32)
    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        f, in_type
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec(
        (None, 1, 128, 128), lambda i, j, k, l, _: (i, j, k, l)
    )
    kernel_fn, (value_block_specs, *in_block_specs), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=4,
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
        )(new_values, in_type)
    )
    self.assertEmpty(value_block_specs)
    x_block_spec = in_block_specs[0]
    self.assertEqual(x_block_spec.index_map(0, 0, 1, 2, ()), (0, 0, 1, 2))
    self.assertEqual(x_block_spec.index_map(1, 2, 3, 3, ()), (1, 2, 3, 3))

    x = jax.random.normal(jax.random.key(0), (1, 128, 128), dtype=np.float32)
    sin_x = jnp.sin(x)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0, 0), scalar_prefetch_values, (), x), sin_x
    )

  def test_custom_jvp(self):
    def f(x):
      return jax.nn.relu(x)

    in_type = jax.ShapeDtypeStruct((512, 512), jnp.float32)
    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        f, in_type
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec(
        (None, 1, 128, 128), lambda i, j, k, l, _: (i, j, k, l)
    )
    kernel_fn, (value_block_specs, *in_block_specs), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=4,
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
        )(new_values, in_type)
    )
    self.assertEmpty(value_block_specs)
    x_block_spec = in_block_specs[0]
    self.assertEqual(x_block_spec.index_map(0, 0, 1, 2, ()), (0, 0, 1, 2))
    self.assertEqual(x_block_spec.index_map(1, 2, 3, 3, ()), (1, 2, 3, 3))

    x = jax.random.normal(jax.random.key(0), (1, 128, 128), dtype=np.float32)
    relu_x = jax.nn.relu(x)
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0, 0), scalar_prefetch_values, (), x), relu_x
    )

  def test_custom_vjp(self):
    @jax.custom_vjp
    def act(x):
      return jax.nn.relu(x) * x

    def act_fwd(x):
      return jax.nn.relu(x) * x, (x,)

    def act_bwd(res, dy):
      (x,) = res
      return (dy * x * 2.34,)

    act.defvjp(act_fwd, act_bwd)

    def f(x):
      return act(x)

    in_type = jax.ShapeDtypeStruct((512, 512), jnp.float32)
    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(
        f, in_type
    )
    self.assertEmpty(new_values)
    self.assertEmpty(scalar_prefetch_values)

    block_spec = pl.BlockSpec(
        (None, 1, 128, 128), lambda i, j, k, l, _: (i, j, k, l)
    )
    kernel_fn, (value_block_specs, *in_block_specs), _ = (
        block_spec_lib.pull_block_spec(
            f2,
            block_spec,
            grid_len=4,
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
        )(new_values, in_type)
    )
    self.assertEmpty(value_block_specs)
    x_block_spec = in_block_specs[0]
    self.assertEqual(x_block_spec.index_map(0, 0, 1, 2, ()), (0, 0, 1, 2))
    self.assertEqual(x_block_spec.index_map(1, 2, 3, 3, ()), (1, 2, 3, 3))

    x = jax.random.normal(jax.random.key(0), (1, 128, 128), dtype=np.float32)
    relu_x_x = jax.nn.relu(x) * x
    np.testing.assert_array_equal(
        kernel_fn((0, 0, 0, 0), scalar_prefetch_values, (), x), relu_x_x
    )

  @parameterized.parameters(
      'jit', 'custom_jvp', 'custom_jvp3', 'custom_vjp', 'custom_vjp3'
  )
  def test_higher_order_with_consts_raises(self, wrapper):
    c = jnp.ones((512, 512), dtype=jnp.float32)
    in_type = jax.ShapeDtypeStruct((512, 512), jnp.float32)
    block_spec = pl.BlockSpec((128, 128), lambda i, j: (i, j))

    with (
        config.custom_jvp3(wrapper == 'custom_jvp3'),
        config.custom_vjp3(wrapper == 'custom_vjp3'),
    ):
      if wrapper == 'jit':
        fn = jax.jit(lambda x: x + c)
      elif wrapper in ('custom_jvp', 'custom_jvp3'):
        fn = jax.custom_jvp(lambda x: x + c)
        fn.defjvp(lambda p, t: (fn(*p), *t))
      elif wrapper in ('custom_vjp', 'custom_vjp3'):
        fn = jax.custom_vjp(lambda x: x + c)
        fn.defvjp(lambda x: (fn(x), ()), lambda _, g: (g,))

      with self.assertRaisesRegex(
          NotImplementedError, 'with consts not supported yet'
      ):
        block_spec_lib.pull_block_spec(fn, block_spec, grid_len=2)(in_type)
      with self.assertRaisesRegex(
          NotImplementedError, 'with consts not supported yet'
      ):
        block_spec_lib.push_block_spec(fn, block_spec)(in_type)

  @parameterized.parameters(
      'jit', 'custom_jvp', 'custom_jvp3', 'custom_vjp', 'custom_vjp3'
  )
  def test_higher_order_pull_and_eval_usage(self, wrapper):
    def dus_pair(operand, update):
      dus = jax.lax.dynamic_update_slice(operand + 1.0, update, (0, 0))
      return dus, update * 2.0

    with (
        config.custom_jvp3(wrapper == 'custom_jvp3'),
        config.custom_vjp3(wrapper == 'custom_vjp3'),
    ):
      if wrapper == 'jit':
        dus_pair = jax.jit(dus_pair)
      elif wrapper in ('custom_jvp', 'custom_jvp3'):
        dus_pair = jax.custom_jvp(dus_pair)
        dus_pair.defjvp(lambda p, t: (dus_pair(*p), t))
      elif wrapper in ('custom_vjp', 'custom_vjp3'):
        dus_pair = jax.custom_vjp(dus_pair)
        dus_pair.defvjp(lambda *args: (dus_pair(*args), ()), lambda _, g: g)

      def f(operand, update):
        a, b = dus_pair(operand * 3.0, update)
        return a + b

      in_type = jax.ShapeDtypeStruct((512, 512), jnp.float32)
      block_spec = pl.BlockSpec((128, 128), lambda i, j: (i, j))
      kernel_fn, (op_bs, up_bs), _ = block_spec_lib.pull_block_spec(
          f, block_spec, grid_len=2
      )(in_type, in_type)
      self.assertIs(op_bs, pl.no_block_spec)
      self.assertEqual(up_bs.block_shape, (128, 128))
      update_blk = np.full((128, 128), 3.0, dtype=np.float32)
      np.testing.assert_array_equal(
          kernel_fn((0, 0), (), None, update_blk), update_blk + update_blk * 2.0
      )

  @parameterized.parameters(
      'jit', 'custom_jvp', 'custom_jvp3', 'custom_vjp', 'custom_vjp3'
  )
  def test_higher_order_push_usage(self, wrapper):
    def dus(operand, update, i, j):
      return jax.lax.dynamic_update_slice(operand, update, (i, j))

    with (
        config.custom_jvp3(wrapper == 'custom_jvp3'),
        config.custom_vjp3(wrapper == 'custom_vjp3'),
    ):
      if wrapper == 'jit':
        dus = jax.jit(dus)
      elif wrapper in ('custom_jvp', 'custom_jvp3'):
        dus = jax.custom_jvp(dus)
        dus.defjvp(lambda p, t: (dus(*p), t[0]))
      elif wrapper in ('custom_vjp', 'custom_vjp3'):
        dus = jax.custom_vjp(dus)
        dus.defvjp(
            lambda *args: (dus(*args), ()), lambda _, g: (g, None, None, None)
        )

      update = jnp.ones((128, 128), dtype=jnp.float32)
      i, j = jnp.int32(128), jnp.int32(0)

      def f(operand):
        return dus(operand, update, i, j)

      in_type = jax.ShapeDtypeStruct((512, 512), jnp.float32)
      block_spec = pl.BlockSpec((128, 128), lambda i, j: (i, j))
      out_block_spec = block_spec_lib.push_block_spec(f, block_spec)(in_type)
      self.assertIs(out_block_spec, block_spec)

  def test_pull_block_spec_handles_closed_over_constants(self):
    x = jnp.ones((2, 512, 512))
    i = jnp.array(1)

    def f():
      return x[i]

    f2, new_values, scalar_prefetch_values = block_spec_lib.get_fusion_values(f)
    self.assertLen(new_values, 1)
    self.assertLen(scalar_prefetch_values, 1)

    block_spec = pl.BlockSpec(
        (None, 1, 128, 128), lambda i, j, k, l, _: (i, j, k, l)
    )
    kernel_fn, (value_block_specs,), _ = block_spec_lib.pull_block_spec(
        f2,
        block_spec,
        grid_len=4,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values)
    self.assertLen(value_block_specs, 1)
    scalar_prefetch_values = jax.tree.map(
        lambda x: x[None], scalar_prefetch_values
    )
    fn = lambda x: kernel_fn((0, 0, 0, 0), scalar_prefetch_values, x)
    new_values_type = (jax.ShapeDtypeStruct((1, 128, 128), jnp.float32),)
    # Try pulling again
    # This should not raise an error.
    _ = block_spec_lib.pull_block_spec(
        fn,
        block_spec,
        grid_len=1,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(new_values_type)

  @parameterized.parameters('custom_vjp', 'custom_vjp3')
  def test_custom_vjp_eval_raises_and_primal_fuses(self, wrapper):
    with config.custom_vjp3(wrapper == 'custom_vjp3'):
      # Derivative at x=0 hits rsqrt(0)=inf -> NaN under primal autodiff,
      # while defvjp returns exact 0.
      @jax.custom_vjp
      def act(x):
        y = jnp.maximum(x, 0.0)
        return y * y * y * lax.rsqrt(y)

      def act_bwd(res, g):
        (x,) = res
        y = jnp.maximum(x, 0.0)
        return (g * 2.5 * y * jnp.sqrt(y),)

      act.defvjp(lambda x: (act(x), (x,)), act_bwd)
      x = jnp.array([0.0, 4.0, -1.0, 9.0], dtype=jnp.float32)
      bs = pl.BlockSpec((2,), lambda i: (i,))
      kfn, _, _ = block_spec_lib.pull_block_spec(act, bs, grid_len=1)(x)
      def k_body(in_r, out_r):
        out_r[...] = kfn((pl.program_id(0),), (), in_r[...])

      got = pl.pallas_call(
          k_body,
          out_shape=jax.ShapeDtypeStruct((4,), jnp.float32),
          in_specs=[bs], out_specs=bs, grid=(2,), interpret=True,
      )(x)
      np.testing.assert_allclose(got, act(x), rtol=1e-6)

      if wrapper == 'custom_vjp3':
        # remat_transform creates CustomVJPTraced with nested empty fwd_consts
        # in_avals[1]=((), ()); leaf counting must not miscount or crash usage.
        policy = jax.ad_checkpoint.checkpoint_policies.everything_saveable
        _, remat_act = remat_transform(policy, act, x, custom_vjp_rules=True)
        r_kfn, _, _ = block_spec_lib.pull_block_spec(remat_act, bs, grid_len=1)(
            x
        )
        np.testing.assert_allclose(
            r_kfn((0,), (), x[:2]), act(x[:2]), rtol=1e-6
        )

        # Primal custom_vjp downstream of pl.ds (checkify.check) must not fail
        # under custom_vjp3=True.
        @jax.custom_vjp
        def add_iota_vjp(a):
          return a + lax.broadcasted_iota(jnp.float32, (8, 4), 0)

        add_iota_vjp.defvjp(lambda a: (add_iota_vjp(a), ()), lambda _, g: (g,))

        @jax.jit
        def run_vjp_with_ds(arr, off):
          f_val, vals, _ = block_spec_lib.get_fusion_values(
              lambda a: add_iota_vjp(a)[pl.ds(off, 4), :], arr
          )
          kfn_ds, _, _ = block_spec_lib.pull_block_spec(
              f_val, pl.BlockSpec((2, 2), lambda i, j, *_: (i, j)), grid_len=2,
              scalar_prefetch_handler=(
                  block_spec_lib.make_scalar_prefetch_handler(0)
              ),
          )(vals, arr)
          return kfn_ds((0, 0), ((jax.new_ref(off[None]),),), (), arr[:2, :2])

        got_ds = run_vjp_with_ds(jnp.ones((8, 4), jnp.float32), jnp.int32(4))
        np.testing.assert_array_equal(
            got_ds, 1.0 + lax.broadcasted_iota(jnp.float32, (2, 2), 0) + 4.0
        )

      _, vjp_fn = jax.vjp(act, x)
      g_in = jnp.ones((4,), dtype=jnp.float32)
      bwd_fn, bwd_vals, _ = block_spec_lib.get_fusion_values(
          lambda g: vjp_fn(g)[0], g_in
      )
      bwd_kfn, _, _ = block_spec_lib.pull_block_spec(
          bwd_fn, bs, grid_len=1
      )(bwd_vals, g_in)
      np.testing.assert_allclose(
          bwd_kfn((0,), (), (x[:2],), g_in[:2]), [0.0, 20.0], rtol=1e-6
      )

      for ad_fn in (
          lambda: jax.grad(lambda xb: jnp.sum(kfn((0,), (), xb)))(x[:2]),
          lambda: jax.grad(jax.jit(lambda xb: jnp.sum(kfn((0,), (), xb))))(
              x[:2]
          ),
          lambda: jax.jvp(
              lambda xb: kfn((0,), (), xb),
              (x[:2],), (jnp.ones(2, jnp.float32),),
          ),
      ):
        with self.assertRaisesRegex(NotImplementedError, 'Differentiating'):
          ad_fn()

  @parameterized.parameters(False, True)
  def test_custom_jvp_symbolic_zeros(self, jvp3):
    with config.custom_jvp3(jvp3):
      @jax.custom_jvp
      def add_exp(a, b):
        return a + jnp.exp(b)

      def add_exp_jvp(primals, tangents):
        (a, b), (da, db) = primals, tangents
        exp_b = jnp.exp(b)
        return a + exp_b, (
            da if isinstance(db, custom_derivatives.SymbolicZero)
            else da + db * exp_b
        )

      add_exp.defjvp(add_exp_jvp, symbolic_zeros=True)
      x = jnp.arange(4, dtype=jnp.float32)
      y = jnp.full(4, 100.0, dtype=jnp.float32)  # exp(100) overflows float32.
      dx = jnp.ones(4, dtype=jnp.float32)
      in_type = jax.ShapeDtypeStruct((4,), jnp.float32)
      bs = pl.BlockSpec((2,), lambda i: (i,))
      kfn, _, _ = block_spec_lib.pull_block_spec(
          add_exp, bs, grid_len=1
      )(in_type, in_type)
      _, fused_t = jax.jvp(
          lambda blk: kfn((0,), (), blk, y[:2]), (x[:2],), (dx[:2],)
      )
      np.testing.assert_array_equal(fused_t, jnp.ones(2, jnp.float32))
      np.testing.assert_array_equal(
          jax.grad(lambda blk: jnp.sum(kfn((0,), (), blk, y[:2])))(x[:2]),
          jnp.ones(2, jnp.float32),
      )
      _, fused_both = jax.jvp(
          lambda a, b: kfn((0,), (), a, b),
          (x[:2], jnp.zeros(2, jnp.float32)), (dx[:2], dx[:2] * 3.0),
      )
      np.testing.assert_array_equal(fused_both, jnp.full(2, 4.0, jnp.float32))

      # Output SymbolicZero propagates downstream and survives unused outputs.
      @jax.custom_jvp
      def zero_first(a, b):
        return a, b

      zero_first.defjvp(
          lambda p, t: (
              p,
              (
                  custom_derivatives.SymbolicZero(
                      core.typeof(p[0]).to_tangent_aval()
                  ),
                  t[1],
              ),
          ),
          symbolic_zeros=True,
      )
      seen_sz = []

      @jax.custom_jvp
      def probe(u, v):
        return u + v

      def probe_jvp(primals, tangents):
        seen_sz.append(isinstance(tangents[0], custom_derivatives.SymbolicZero))
        return primals[0] + primals[1], tangents[1]

      probe.defjvp(probe_jvp, symbolic_zeros=True)
      kfn_zf, _, _ = block_spec_lib.pull_block_spec(
          zero_first, (bs, bs), grid_len=1
      )(in_type, in_type)
      jax.jvp(
          lambda a, b: probe(*kfn_zf((0,), (), a, b)),
          (x[:2], x[:2]), (dx[:2], dx[:2]),
      )
      self.assertEqual(seen_sz, [True])

      kfn_un, _, _ = block_spec_lib.pull_block_spec(
          lambda a, b: zero_first(a, b)[1], bs, grid_len=1
      )(in_type, in_type)
      p_un, t_un = jax.jvp(
          lambda a, b: kfn_un((0,), (), a, b),
          (x[:2], x[:2]), (dx[:2], dx[:2] * 2.0),
      )
      np.testing.assert_array_equal(p_un, x[:2])
      np.testing.assert_array_equal(t_un, dx[:2] * 2.0)

      # relu AD works under both classic custom_jvp and custom_jvp3.
      kfn_relu, _, _ = block_spec_lib.pull_block_spec(
          jax.nn.relu, bs, grid_len=1
      )(in_type)
      _, t_relu = jax.jvp(
          lambda a: kfn_relu((0,), (), a),
          (jnp.array([-1.0, 2.0], jnp.float32),), (dx[:2],),
      )
      np.testing.assert_array_equal(t_relu, jnp.array([0.0, 1.0], jnp.float32))
      jp = jax.make_jaxpr(lambda a: kfn_relu((0,), (), a))(x[:2]).jaxpr
      (jvp_eqn,) = [
          e for e in jp.eqns
          if e.primitive is custom_derivatives.custom_jvp_call_p
      ]
      self.assertFalse(jvp_eqn.params['symbolic_zeros'])

      # Unused pass-through output in multi-output custom_jvp must not poison
      # the live output's block spec under custom_jvp3.
      @jax.custom_jvp
      def pair_pass(a):
        return a, a + 1.0

      pair_pass.defjvp(
          lambda p, t: ((p[0], p[0] + 1.0), (t[0], t[0] * 2.0))
      )
      kfn_pp, _, _ = block_spec_lib.pull_block_spec(
          lambda a: pair_pass(a)[1], bs, grid_len=1
      )(in_type)
      p_pp, t_pp = jax.jvp(
          lambda a: kfn_pp((0,), (), a), (x[:2],), (dx[:2],)
      )
      np.testing.assert_array_equal(p_pp, x[:2] + 1.0)
      np.testing.assert_array_equal(t_pp, dx[:2] * 2.0)

  @parameterized.parameters(False, True)
  def test_custom_jvp_strict_pull_and_input_spec_validation(self, jvp3):
    with config.custom_jvp3(jvp3):
      x = jnp.arange(16, dtype=jnp.float32).reshape(4, 4)
      dx = jnp.ones((2, 2), dtype=jnp.float32)
      bs = pl.BlockSpec((2, 2), lambda i, j: (i, j))

      def make_op(jvp_tangent_fn):
        @jax.custom_jvp
        def op(a):
          return a * 2.0

        op.defjvp(lambda p, t: (p[0] * 2.0, jvp_tangent_fn(p[0], t[0])))
        return op

      # Internal DAG (da + da.T) raises in jvp/grad; single da.T (even on
      # diagonal (0, 0)) and unblocked sum(da) raise via input-spec check.
      kfn_dag, _, _ = block_spec_lib.pull_block_spec(
          make_op(lambda _, da: da + da.T), bs, strict_mode=True
      )(x)
      with self.assertRaisesRegex(ValueError, 'Fusion contains a DAG'):
        jax.jvp(lambda xb: kfn_dag((0, 1), (), xb), (x[:2, 2:4],), (dx,))
      with self.assertRaisesRegex(ValueError, 'Fusion contains a DAG'):
        jax.grad(lambda xb: jnp.sum(kfn_dag((0, 1), (), xb)))(x[:2, 2:4])

      for tangent_fn, pids in (
          (lambda _, da: da.T, (0, 1)),
          (lambda _, da: da.T, (0, 0)),
          (lambda _, da: jnp.broadcast_to(jnp.sum(da), da.shape), (0, 1)),
      ):
        kfn, _, _ = block_spec_lib.pull_block_spec(
            make_op(tangent_fn), bs, strict_mode=True
        )(x)
        with self.assertRaisesRegex(ValueError, 'Inconsistent input block'):
          jax.jvp(lambda xb: kfn(pids, (), xb), (x[:2, :2],), (dx,))

      # Unused tangent + scalar_prefetch=None.
      kfn_u, _, _ = block_spec_lib.pull_block_spec(
          make_op(lambda a, _: jnp.zeros_like(a)), bs, strict_mode=True
      )(x)
      p_u, t_u = jax.jvp(
          lambda xb: kfn_u((0, 1), None, xb), (x[:2, 2:4],), (dx,)
      )
      np.testing.assert_array_equal(p_u, x[:2, 2:4] * 2.0)
      np.testing.assert_array_equal(t_u, jnp.zeros((2, 2), jnp.float32))

      # Multi-output custom_jvp sharing input, plus multi-shape DAG check.
      @jax.custom_jvp
      def pair_op(a):
        return a, a + 1.0

      pair_op.defjvp(lambda p, t: ((p[0], p[0] + 1.0), (t[0], t[0] * 2.0)))
      def sum_pair(a):
        u, v = pair_op(a)
        return u + v

      kfn_pair, _, _ = block_spec_lib.pull_block_spec(
          sum_pair, bs, strict_mode=True
      )(x)
      _, t_pair = jax.jvp(
          lambda xb: kfn_pair((0, 1), (), xb), (x[:2, 2:4],), (dx,)
      )
      np.testing.assert_array_equal(t_pair, dx * 3.0)

      @jax.custom_jvp
      def multi_shape(a, b):
        return a[:4], b

      multi_shape.defjvp(
          lambda p, t: ((p[0][:4], p[1]), (t[0][:4], t[0] + t[1]))
      )
      bs1 = pl.BlockSpec((4,), lambda i: (i,))
      x8 = jnp.arange(8, dtype=jnp.float32)
      kfn_ms, _, _ = block_spec_lib.pull_block_spec(
          multi_shape, (bs1, bs1), strict_mode=True
      )(x8, x8)
      with self.assertRaisesRegex(ValueError, 'Fusion contains a DAG'):
        jax.jvp(
            lambda a, b: kfn_ms((1,), (), a, b),
            (x8[4:8], x8[4:8]), (jnp.ones(4, jnp.float32),) * 2,
        )

      # custom_jvp downstream of pl.ds (checkify.check in index_map) must not
      # fail input-spec verification due to duplicate index_map calls.
      @jax.jit
      def run_jvp_with_ds(arr, off):
        f_val, vals, _ = block_spec_lib.get_fusion_values(
            lambda a: make_op(lambda _, da: da * 2.0)(a)[pl.ds(off, 4), :], arr
        )
        kfn_ds, _, _ = block_spec_lib.pull_block_spec(
            f_val, pl.BlockSpec((2, 2), lambda i, j, *_: (i, j)), grid_len=2,
            scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(
                0
            ),
            strict_mode=True,
        )(vals, arr)
        return jax.jvp(
            lambda xb: kfn_ds((0, 0), ((jax.new_ref(off[None]),),), (), xb),
            (arr[:2, :2],), (dx,),
        )

      _, t_ds = run_jvp_with_ds(jnp.ones((8, 4), jnp.float32), jnp.int32(4))
      np.testing.assert_array_equal(t_ds, dx * 2.0)

      # BlockSpec(None) and index_map=None in pull and eval (get_out_indices).
      kfn_whole, _, _ = block_spec_lib.pull_block_spec(
          pair_op, (pl.BlockSpec(None), pl.BlockSpec(None)), strict_mode=True
      )(x)
      _, (t_w0, t_w1) = jax.jvp(
          lambda xb: kfn_whole((), (), xb), (x,), (jnp.ones_like(x),)
      )
      np.testing.assert_array_equal(t_w0, jnp.ones_like(x))
      np.testing.assert_array_equal(t_w1, jnp.full_like(x, 2.0))
      for fn in (lambda a: a * 2.0, lambda a: jax.nn.relu(a.T)):
        _, (in_bs,), _ = block_spec_lib.pull_block_spec(
            fn, pl.BlockSpec((2, 2)), grid_len=1
        )(x)
        self.assertEqual(in_bs.index_map(0), (0, 0))
      kfn_iota, _, _ = block_spec_lib.pull_block_spec(
          make_op(
              lambda _, da: da + lax.broadcasted_iota(jnp.float32, (2, 2), 0)
          ),
          pl.BlockSpec((2, 2)), grid_len=0,
      )(jnp.ones((2, 2), jnp.float32))
      _, t_iota = jax.jvp(
          lambda xb: kfn_iota((), (), xb),
          (jnp.ones((2, 2), jnp.float32),), (dx,),
      )
      np.testing.assert_array_equal(
          t_iota, dx + lax.broadcasted_iota(jnp.float32, (2, 2), 0)
      )


class PushBlockSpecTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    if config.enable_x64.value:
      self.skipTest('x64 not supported')

  def test_binop(self):

    def f(x):
      return x + jnp.ones_like(x)

    block_spec = pl.BlockSpec((128, 128), lambda i, j: (i, j))
    x_type = jax.ShapeDtypeStruct((512, 512), jnp.float32)
    out_block_spec = block_spec_lib.push_block_spec(f, block_spec)(x_type)
    self.assertEqual(out_block_spec.block_shape, block_spec.block_shape)

    def f(x, y):
      return x + y

    x_block_spec = pl.BlockSpec((128, 128), lambda i, j: (i, j))
    y_block_spec = pl.BlockSpec((128, 1), lambda i, j: (i, 0))
    x_type = jax.ShapeDtypeStruct((512, 512), jnp.float32)
    y_type = jax.ShapeDtypeStruct((512, 1), jnp.float32)
    with self.assertRaisesRegex(
        ValueError, 'Cannot propagate block spec through RHS broadcast.'
    ):
      block_spec_lib.push_block_spec(f, pl.no_block_spec, y_block_spec)(
          x_type, y_type
      )
    out_block_spec = block_spec_lib.push_block_spec(
        f, x_block_spec, pl.no_block_spec
    )(x_type, y_type)
    self.assertIs(x_block_spec, out_block_spec)

    x_block_spec = pl.BlockSpec((1, 128), lambda i, j: (0, j))
    y_block_spec = pl.BlockSpec((128, 128), lambda i, j: (i, j))
    x_type = jax.ShapeDtypeStruct((1, 512), jnp.float32)
    y_type = jax.ShapeDtypeStruct((512, 512), jnp.float32)
    with self.assertRaisesRegex(
        ValueError, 'Cannot propagate block spec through LHS broadcast.'
    ):
      block_spec_lib.push_block_spec(f, x_block_spec, pl.no_block_spec)(
          x_type, y_type
      )
    out_block_spec = block_spec_lib.push_block_spec(
        f, pl.no_block_spec, y_block_spec
    )(x_type, y_type)
    self.assertIs(out_block_spec, y_block_spec)

  def test_jit(self):

    def f(x):
      return jax.jit(jnp.sin)(x)

    block_spec = pl.BlockSpec(
        (None, 1, 128, 128), lambda i, j, k, l, _: (i, l, k, j)
    )
    x_type = jax.ShapeDtypeStruct((1, 1, 512, 512), jnp.float32)
    out_block_spec = block_spec_lib.push_block_spec(f, block_spec)(x_type)
    self.assertEqual(out_block_spec.block_shape, block_spec.block_shape)

  def test_custom_jvp(self):
    def f(x):
      return jax.nn.relu(x)

    x_type = jax.ShapeDtypeStruct((1, 1, 512, 512), jnp.float32)
    block_spec = pl.BlockSpec(
        (None, 1, 128, 128), lambda i, j, k, l, _: (i, l, k, j)
    )
    out_block_spec = block_spec_lib.push_block_spec(f, block_spec)(x_type)
    self.assertEqual(out_block_spec.block_shape, block_spec.block_shape)

  @parameterized.parameters(
      ((4096,), (32, 128), (1024,), (8, 128)),
      ((512, 4096), (512, 32, 128), (256, 1024), (256, 8, 128)),
      ((512, 4096), (512, 16, 256), (256, 1024), (256, 4, 256)),
      ((4, 512, 4096), (4, 512, 32, 128), (2, 256, 1024), (2, 256, 8, 128)),
  )
  def test_push_reshape_lanes_to_sublanes(
      self, in_shape, out_shape, in_block_shape, expected_block_shape
  ):
    x_type = jax.ShapeDtypeStruct(in_shape, jnp.float32)
    block_spec = pl.BlockSpec(in_block_shape, lambda *pids: pids)
    out_block_spec = block_spec_lib.push_block_spec(
        lambda x: x.reshape(out_shape), block_spec
    )(x_type)
    self.assertEqual(out_block_spec.block_shape, expected_block_shape)
    pids = tuple(range(1, len(in_shape) + 1))
    self.assertEqual(out_block_spec.index_map(*pids), (*pids, 0))

  def test_custom_vjp(self):
    @jax.custom_vjp
    def act(x):
      return jax.nn.relu(x) * x

    def act_fwd(x):
      return jax.nn.relu(x) * x, (x,)

    def act_bwd(res, dy):
      (x,) = res
      return (dy * x * 2.34,)

    act.defvjp(act_fwd, act_bwd)

    def f(x):
      return act(x)

    x_type = jax.ShapeDtypeStruct((1, 1, 512, 512), jnp.float32)
    block_spec = pl.BlockSpec(
        (None, 1, 128, 128), lambda i, j, k, l, _: (i, l, k, j)
    )
    out_block_spec = block_spec_lib.push_block_spec(f, block_spec)(x_type)
    self.assertEqual(out_block_spec.block_shape, block_spec.block_shape)

  def test_reduce_sum_push(self):
    def f(x):
      return x.sum(axis=0)

    x_type = jax.ShapeDtypeStruct((256, 512), jnp.float32)
    block_spec = pl.BlockSpec((256, 256), lambda i, j: (i, j))
    out_block_spec = block_spec_lib.push_block_spec(f, block_spec)(x_type)
    self.assertEqual(out_block_spec.block_shape, (256,))
    self.assertEqual(out_block_spec.index_map(2, 3), (3,))

    def f(x):
      return x.sum(axis=1)

    x_type = jax.ShapeDtypeStruct((128, 512), jnp.float32)
    block_spec = pl.BlockSpec((64, 512), lambda i, j: (i, j))
    out_block_spec = block_spec_lib.push_block_spec(f, block_spec)(x_type)
    self.assertEqual(out_block_spec.block_shape, (64,))
    self.assertEqual(out_block_spec.index_map(2, 3), (2,))

  def test_broadcast_in_dim_push(self):
    def f(x):
      return jnp.broadcast_to(x, (128, 512))

    x_type = jax.ShapeDtypeStruct((512,), jnp.float32)
    block_spec = pl.BlockSpec((128,), lambda i: (i,))
    out_block_spec = block_spec_lib.push_block_spec(f, block_spec)(x_type)
    self.assertEqual(out_block_spec.block_shape, (128, 128))
    self.assertEqual(out_block_spec.index_map(3), (0, 3))

    def f(x):
      return jnp.broadcast_to(x, (128, 512))

    x_type = jax.ShapeDtypeStruct((1, 512), jnp.float32)
    block_spec = pl.BlockSpec((1, 128), lambda i, j: (i, j))
    out_block_spec = block_spec_lib.push_block_spec(f, block_spec)(x_type)
    self.assertEqual(out_block_spec.block_shape, (128, 128))
    self.assertEqual(out_block_spec.index_map(0, 3), (0, 3))

    block_spec = pl.BlockSpec(
        (pl.Element(1), pl.Element(128)), lambda i, j: (i, j)
    )
    out_block_spec = block_spec_lib.push_block_spec(f, block_spec)(x_type)
    self.assertEqual(
        out_block_spec.block_shape, (pl.Element(128), pl.Element(128))
    )
    self.assertEqual(out_block_spec.index_map(0, 3), (0, 3))

    def f(x):
      x = jnp.expand_dims(x, axis=1)
      return jnp.broadcast_to(x, (128, 512))

    x_type = jax.ShapeDtypeStruct((128,), jnp.float32)
    block_spec = pl.BlockSpec((64,), lambda i: (i,))
    out_block_spec = block_spec_lib.push_block_spec(f, block_spec)(x_type)
    self.assertEqual(out_block_spec.block_shape, (64, 512))
    self.assertEqual(out_block_spec.index_map(1), (1, 0))

    def f(x):
      x = jnp.expand_dims(x, axis=0)
      return jnp.broadcast_to(x, (128, 512))

    x_type = jax.ShapeDtypeStruct((512,), jnp.float32)
    block_spec = pl.BlockSpec((256,), lambda i: (i,))
    out_block_spec = block_spec_lib.push_block_spec(f, block_spec)(x_type)
    self.assertEqual(out_block_spec.block_shape, (128, 256))
    self.assertEqual(out_block_spec.index_map(1), (0, 1))

  def test_concatenate_push(self):
    def f(x1, x2):
      return jnp.concatenate((x1, x2), axis=0)

    x_type = jax.ShapeDtypeStruct((512,), jnp.float32)
    block_spec = pl.BlockSpec((128,), lambda i: (i,))
    with self.assertRaisesRegex(
        NotImplementedError, 'concatenate not supported yet'
    ):
      block_spec_lib.push_block_spec(f, block_spec, block_spec)(x_type, x_type)
    x_type = jax.ShapeDtypeStruct((512,), jnp.float32)
    block_spec = pl.BlockSpec((512,), lambda i: (i,))
    out_block_spec = block_spec_lib.push_block_spec(f, block_spec, block_spec)(
        x_type, x_type
    )
    self.assertEqual(out_block_spec.block_shape, (1024,))
    self.assertEqual(out_block_spec.index_map(0), (0,))

    def f(x1, x2):
      return jnp.stack([x1, x2], axis=0)

    x_type = jax.ShapeDtypeStruct((512,), jnp.float32)
    block_spec = pl.BlockSpec((128,), lambda i: (i,))
    out_block_spec = block_spec_lib.push_block_spec(f, block_spec, block_spec)(
        x_type, x_type
    )
    self.assertEqual(out_block_spec.block_shape, (2, 128))
    self.assertEqual(out_block_spec.index_map(3), (0, 3))

    def f(x1, x2):
      return jnp.stack([x1, x2], axis=1)

    x_type = jax.ShapeDtypeStruct((512,), jnp.float32)
    block_spec = pl.BlockSpec((128,), lambda i: (i,))
    out_block_spec = block_spec_lib.push_block_spec(f, block_spec, block_spec)(
        x_type, x_type
    )
    self.assertEqual(out_block_spec.block_shape, (128, 2))
    self.assertEqual(out_block_spec.index_map(3), (3, 0))

    # Distinct closures with identical arithmetic (concatenate, jnp.stack, and
    # direct lax.stack_p), 0 vs jnp.int32(0), index_map=None, and pytree args.
    cat_fn = lambda a, b: jnp.concatenate([a, b], axis=0)
    x2_type = jax.ShapeDtypeStruct((4, 128), jnp.float32)
    s_type = jax.ShapeDtypeStruct((256,), jnp.float32)
    cat_spec = block_spec_lib.push_block_spec(
        cat_fn,
        pl.BlockSpec((4, 64), lambda i, j: (0, j + 1)),
        pl.BlockSpec((4, 64), lambda i, j: (jnp.int32(0), j + 1)),
        grid_len=2,
    )(x2_type, x2_type)
    self.assertEqual(cat_spec.block_shape, (8, 64))
    self.assertEqual(cat_spec.index_map(0, 1), (0, 2))
    for stack_fn in (
        lambda a, b: jnp.stack([a, b], axis=0),
        lambda a, b: lax.stack_p.bind(a, b, axis=0),
    ):
      s_spec = block_spec_lib.push_block_spec(
          stack_fn, pl.BlockSpec((64,), lambda i: (i + 1,)),
          pl.BlockSpec((64,), lambda i: (i + 1,)), grid_len=1,
      )(s_type, s_type)
      self.assertEqual(
          (s_spec.block_shape, s_spec.index_map(2)), ((2, 64), (0, 3))
      )
    self.assertIsNone(
        block_spec_lib.push_block_spec(
            cat_fn, pl.BlockSpec((4, 64)), pl.BlockSpec((4, 64))
        )(x2_type, x2_type).index_map
    )
    for eq_map in (
        lambda i, j: (0, 0), lambda i, j: (jnp.int32(0), jnp.int32(0)),
    ):
      mixed = block_spec_lib.push_block_spec(
          cat_fn, pl.BlockSpec((4, 64)), pl.BlockSpec((4, 64), eq_map)
      )(x2_type, x2_type)
      self.assertEqual(mixed.index_map(0, 1), (0, 0))
    pytree_spec = block_spec_lib.push_block_spec(
        cat_fn, pl.BlockSpec((4, 64), lambda i, j, *_: (0, j + 1)),
        pl.BlockSpec((4, 64), lambda i, j, *_: (0, j + 1)),
    )(x2_type, x2_type)
    self.assertEqual(pytree_spec.index_map(0, 1, (), ((),)), (0, 2))
    ds_spec = block_spec_lib.push_block_spec(
        cat_fn,
        pl.BlockSpec((4, pl.BoundedSlice(64)), lambda i, j: (0, pl.ds(j, 64))),
        pl.BlockSpec((4, pl.BoundedSlice(64)), lambda i, j: (0, pl.ds(j, 64))),
        grid_len=2,
    )(x2_type, x2_type)
    self.assertEqual(ds_spec.index_map(0, 1), (0, pl.ds(1, 64)))

    # Mismatched closures/shapes, stack_p index_map=None, and no_block_spec.
    for fn_b, t_b, bs0, bs1, g_b, args_b in (
        (cat_fn, x2_type, pl.BlockSpec((4, 64), lambda i, j: (0, j + 1)),
         pl.BlockSpec((4, 64), lambda i, j: (0, 2 * j)), 2, (0, 1)),
        (lambda a, b: lax.stack_p.bind(a, b, axis=0), s_type,
         pl.BlockSpec((64,)), pl.BlockSpec((64,), lambda i: (i + 1,)), 1, (0,)),
    ):
      bad = block_spec_lib.push_block_spec(
          fn_b, bs0, bs1, grid_len=g_b
      )(t_b, t_b)
      with self.assertRaisesRegex(ValueError, 'Cannot statically prove'):
        bad.index_map(*args_b)
    with self.assertRaisesRegex(
        ValueError, 'different block shapes on non-concat axes'
    ):
      block_spec_lib.push_block_spec(
          cat_fn, pl.BlockSpec((4, 32), lambda i, j: (0, j)),
          pl.BlockSpec((4, 64), lambda i, j: (0, j)), grid_len=2,
      )(x2_type, x2_type)
    for bad_in in (pl.no_block_spec, pl.BlockSpec(None, lambda i, j: ())):
      with self.assertRaisesRegex(ValueError, 'No block spec found'):
        block_spec_lib.push_block_spec(
            cat_fn, bad_in, pl.BlockSpec((4, 64), lambda i, j: (0, j)),
            grid_len=2,
        )(x2_type, x2_type)

    # Distinct callsites emitting _maybe_static_check must compare equal.
    def _make_checked_im():
      def _im(i, j):
        block_spec_lib._maybe_static_check(i >= 0, 'bad idx')
        return (0, j)
      return _im

    chk = block_spec_lib.push_block_spec(
        cat_fn, pl.BlockSpec((4, 64), _make_checked_im()),
        pl.BlockSpec((4, 64), _make_checked_im()), grid_len=2,
    )(x2_type, x2_type)
    self.assertEqual(chk.index_map(0, 1), (0, 1))

    # Dynamic DUS + concatenate with non-zero scalar_prefetch_handler slot.
    @jax.jit
    def push_cat_dus(c1, c2, z1, z2, off):
      def g(a, b):
        return jnp.concatenate(
            [lax.dynamic_update_slice(c1, a, (off, 0)),
             lax.dynamic_update_slice(c2, b, (off, 0))], axis=1,
        )
      z_bs = pl.BlockSpec((4, 128), lambda i, j, *_: (i, 0))
      sp_h = block_spec_lib.make_scalar_prefetch_handler(2)
      o_bs = block_spec_lib.push_block_spec(
          g, z_bs, z_bs, grid_len=2, scalar_prefetch_handler=sp_h
      )(z1, z2)
      return o_bs.index_map(0, 1, (), (), (jax.new_ref(off[None]),))

    c8, z4 = jnp.zeros((8, 128), jnp.float32), jnp.ones((4, 128), jnp.float32)
    self.assertEqual(
        tuple(int(v) for v in push_cat_dus(c8, c8, z4, z4, jnp.int32(4))),
        (1, 0),
    )

  def test_clamp_push(self):
    def f(x1, x2, x3):
      return jax.lax.clamp(x1, x2, x3)

    x_type = jax.ShapeDtypeStruct((512,), jnp.float32)
    block_spec = pl.BlockSpec((128,), lambda i: (i,))
    out_block_spec = block_spec_lib.push_block_spec(
        f, block_spec, block_spec, block_spec
    )(x_type, x_type, x_type)
    self.assertEqual(out_block_spec.block_shape, (128,))
    self.assertEqual(out_block_spec.index_map(0), (0,))

  def test_split_push(self):
    sizes = (2, 8, 2)

    def f(x):
      return jax.lax.split(x, axis=0, sizes=sizes)

    x_type = jax.ShapeDtypeStruct((12, 512), jnp.float32)
    block_spec = pl.BlockSpec((12, 128), lambda i: (0, i))
    out_block_specs = block_spec_lib.push_block_spec(f, block_spec)(x_type)
    for size, out_block_spec in zip(sizes, out_block_specs):
      self.assertEqual(out_block_spec.block_shape, (size, pl.Blocked(128)))
      self.assertEqual(out_block_spec.index_map(1), (0, 1))

  def test_push_pull_block_spec_on_custom_vjp_traced(self):
    with config.custom_vjp3(True):
      @jax.custom_vjp
      def custom_act(x):
        return jax.nn.relu(x)
      def custom_act_fwd(x):
        return custom_act(x), (x,)
      def custom_act_bwd(res, g):
        (x,) = res
        return (g * (x > 0),)
      custom_act.defvjp(custom_act_fwd, custom_act_bwd)
      def f(x):
        return custom_act(x)
      x_struct = jax.ShapeDtypeStruct((256, 256), jnp.float32)
      block_spec = pl.BlockSpec((128, 128), lambda i, j: (i, j))

      out_spec = block_spec_lib.push_block_spec(f, block_spec)(x_struct)
      self.assertEqual(out_spec.block_shape, (128, 128))
      _, (in_spec,), _ = block_spec_lib.pull_block_spec(f, block_spec)(x_struct)
      self.assertEqual(in_spec.block_shape, (128, 128))

  def test_dynamic_update_slice_push(self):
    operand = jax.random.normal(jax.random.key(0), (512, 512), dtype=np.float32)
    update = jax.random.normal(jax.random.key(1), (256, 256), dtype=np.float32)
    i, j = jnp.int32(128), jnp.int32(128)

    def f():
      return jax.lax.dynamic_update_slice(operand, update, (i, j))

    f2, new_values, _ = block_spec_lib.get_stateful_input_fusion_values(f)
    update_bs = pl.BlockSpec((128, 128), lambda g, *_: (0, 0))

    out_bs = block_spec_lib.push_block_spec(
        f2,
        (pl.no_block_spec, update_bs),
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
        grid_len=1,
    )(new_values)

    self.assertEqual(out_bs.block_shape, (128, 128))
    scalar_prefetch = (
        jnp.array([128], dtype=jnp.int32),
        jnp.array([128], dtype=jnp.int32),
    )
    # update block (0, 0) pushed to operand starting at offset 128 // 128 = 1 -> (1, 1).
    self.assertEqual(out_bs.index_map(0, *scalar_prefetch), (1, 1))

  def test_dynamic_update_slice_push_errors(self):
    bs = pl.BlockSpec((128, 128), lambda g: (0, 0))
    with self.assertRaisesRegex(ValueError, 'simultaneously'):
      block_spec_lib._dynamic_update_slice_push_rule(
          None, bs, bs, pl.no_block_spec, pl.no_block_spec
      )
    with self.assertRaisesRegex(ValueError, 'cannot have block specs'):
      block_spec_lib._dynamic_update_slice_push_rule(
          None, pl.no_block_spec, bs, bs, pl.no_block_spec
      )

  @parameterized.parameters(
      ((128, 128), (128, 128)),
      ((None, 128), (pl.Squeezed(), 128)),
  )
  def test_binop_push_converging_identical_specs(self, bs1_shape, bs2_shape):
    x_struct = jax.ShapeDtypeStruct((256, 256), jnp.float32)
    y_struct = jax.ShapeDtypeStruct((256, 256), jnp.float32)
    def f(x, y):
      return x + y
    idx_map = lambda i, j: (i, j)
    bs1 = pl.BlockSpec(bs1_shape, idx_map)
    bs2 = pl.BlockSpec(bs2_shape, idx_map)
    self.assertIsNot(bs1, bs2)
    out_spec = block_spec_lib.push_block_spec(f, bs1, bs2)(
        x_struct, y_struct
    )
    self.assertEqual(out_spec.block_shape, bs1_shape)

  def test_transpose_push(self):
    x_type = jax.ShapeDtypeStruct((2, 3, 512, 256), jnp.float32)
    block_spec = pl.BlockSpec((None, 3, 128, 256), lambda i, j, k, l: (i, j, k, l))
    out_spec = block_spec_lib.push_block_spec(
        lambda x: jax.lax.transpose(x, (1, 0, 3, 2)), block_spec
    )(x_type)
    self.assertEqual(out_spec.block_shape, (3, None, 256, 128))
    self.assertEqual(out_spec.index_map(0, 1, 2, 3), (1, 0, 3, 2))

    with self.assertRaisesRegex(
        NotImplementedError, 'Cannot permute last two dimensions'
    ):
      block_spec_lib.push_block_spec(
          lambda x: jax.lax.transpose(x, (0, 2, 1, 3)), block_spec
      )(x_type)

  def test_no_block_spec_for_output_raises(self):
    x_type = jax.ShapeDtypeStruct((128, 128), jnp.float32)
    y_type = jax.ShapeDtypeStruct((64,), jnp.float32)
    block_spec = pl.BlockSpec((64, 64), lambda i, j: (i, j))

    with self.assertRaisesRegex(ValueError, 'No block spec found for output'):
      block_spec_lib.push_block_spec(lambda x: x, pl.no_block_spec)(x_type)

    with self.assertRaisesRegex(ValueError, 'No block spec found for output'):
      block_spec_lib.push_block_spec(
          lambda x, y: (x + 1, y + 1), block_spec, pl.no_block_spec
      )(x_type, y_type)

  @parameterized.parameters(
      (lambda x, y: x + y, ValueError, 'Illegal binary push'),
      (jax.jit(lambda x, y: x + y), ValueError, 'Illegal binary push'),
      (
          lambda x, y: jnp.where(x > 0, x, y),
          NotImplementedError,
          'select_n with multiple differing inputs',
      ),
      (
          lambda x, y: jax.lax.clamp(x, x, y),
          NotImplementedError,
          'clamp with multiple differing inputs',
      ),
  )
  def test_push_strict_mode(self, fn, err_type, err_regex):
    x_type = jax.ShapeDtypeStruct((256, 256), jnp.float32)
    bs1 = pl.BlockSpec((128, 128), lambda i, j: (i, j))
    bs2 = pl.BlockSpec((128, 128), lambda i, j: (j, i))

    with self.assertRaisesRegex(err_type, err_regex):
      block_spec_lib.push_block_spec(fn, bs1, bs2, strict_mode=True)(
          x_type, x_type
      )

    out_spec = block_spec_lib.push_block_spec(fn, bs1, bs2, strict_mode=False)(
        x_type, x_type
    )
    self.assertEqual(out_spec.block_shape, (128, 128))
    self.assertEqual(out_spec.index_map(0, 1), (0, 1))

  @parameterized.named_parameters(
      ('read_arg', lambda v, x, y: jnp.sum(x + y, axis=0) + v),
      ('unused_arg', lambda v, x, y: jnp.sum(x, axis=0) + v),
      ('shape_only_arg', lambda v, x, y: jnp.sum(x + jnp.zeros_like(y), 0) + v),
  )
  def test_push_pull_accepts_matching_block_specs(self, f):
    v, x = jnp.ones((4,)), jnp.arange(4.0).reshape(1, 4)
    x_bs = pl.BlockSpec((1, 4), lambda i: (0, i))
    kernel_fn, *_ = block_spec_lib.push_pull_block_spec(
        f, x_bs, x_bs, grid_len=1
    )(v, x, x)
    np.testing.assert_array_equal(kernel_fn((0,), (), v, x, x), f(v, x, x))

  @parameterized.named_parameters(
      # Push keeps the squeezed dim of `x`, but pull rebuilds it as Blocked(1).
      dict(
          testcase_name='reduce_sum',
          f=lambda v, x: jnp.sum(x, 0) + v,
          v_shape=(4,),
          x_shape=(1, 4),
          block_shape=(None, 4),
      ),
      dict(
          testcase_name='broadcast',
          f=lambda v, x: jnp.broadcast_to(x, (2, 4)),
          v_shape=(),
          x_shape=(1, 4),
          block_shape=(None, 4),
      ),
      # Push forwards the block spec of `x`, but pull gives it no_block_spec.
      dict(
          testcase_name='dus',
          f=lambda v, x: lax.dynamic_update_slice(x, v, (0, 0)),
          v_shape=(2, 2),
          x_shape=(4, 4),
          block_shape=(2, 2),
      ),
  )
  def test_push_pull_rejects_mismatched_block_specs(
      self, f, v_shape, x_shape, block_shape
  ):
    x_bs = pl.BlockSpec(block_shape, lambda i, j: (i, j))
    with self.assertRaisesRegex(
        ValueError,
        r'Inconsistent block specs in push_pull_block_spec:.*uses kernel'
        r' output at path \[0\] with',
    ):
      block_spec_lib.push_pull_block_spec(f, x_bs, grid_len=2)(
          jnp.zeros(v_shape), jnp.zeros(x_shape)
      )
    with self.assertRaisesRegex(
        ValueError,
        r'Inconsistent block specs in push_pull_block_spec:.*uses kernel'
        r" output at path \['x'\] with",
    ):
      block_spec_lib.push_pull_block_spec(
          lambda v, *, x: f(v, x), x=x_bs, grid_len=2
      )(jnp.zeros(v_shape), x=jnp.zeros(x_shape))

  def test_sliced_ref_write_static_and_mixed_starts(self):
    c = jnp.arange(48 * 256, dtype=jnp.float32).reshape(48, 256)
    z = jnp.full((16, 256), 5.0, dtype=jnp.float32)
    z_bs = pl.BlockSpec((8, 128), lambda i, j, *_: (i, j))

    # Static starts stay literal through state discharge (0 scalar prefetch).
    g_static = jax.new_ref(c)
    fn_s, _, sp_s, _ = block_spec_lib.get_stateful_output_fusion_values(
        lambda zv: g_static.at[16:32, :].set(zv), z
    )
    self.assertEmpty(sp_s)
    kfn_s, v_bs_s, _, _, (_, (o_bs_s,)) = block_spec_lib.push_pull_block_spec(
        fn_s, z_bs, grid_len=2
    )((c,), z)
    self.assertEqual(v_bs_s, (pl.no_block_spec,))
    self.assertEqual(o_bs_s.index_map(1, 0), (3, 0))
    _, (extra_s,) = kfn_s((1, 0), (), (c[24:32, :128],), z[8:16, :128])
    np.testing.assert_array_equal(extra_s, z[8:16, :128])

    # Mixed dynamic + static-literal starts fold the static axis and subtract
    # positive starts without uint32 underflow during DUS pull.
    @jax.jit
    def pull_mixed(c_, z_, off_):
      g_dyn = jax.new_ref(c_)
      def fus(zv):
        g_dyn[pl.ds(off_, 16), :] = zv
      fn_d, _, sp_d, _ = block_spec_lib.get_stateful_output_fusion_values(
          fus, z_
      )
      self.assertLen(sp_d, 1)
      sp_h = block_spec_lib.make_scalar_prefetch_handler(0)
      _, v_bs_d, _, _, (_, (o_bs_d,)) = block_spec_lib.push_pull_block_spec(
          fn_d, z_bs, grid_len=2, scalar_prefetch_handler=sp_h
      )((c_,), z_)
      self.assertEqual(v_bs_d, (pl.no_block_spec,))
      return o_bs_d.index_map(1, 0, (jax.new_ref(off_[None]),))

    self.assertEqual(
        tuple(int(x) for x in pull_mixed(c, z, jnp.int32(16))), (3, 0)
    )

    @jax.jit
    def pull_uint32_dus(c_, z_, off_):
      fn_u, _, sp_u, _ = block_spec_lib.get_stateful_output_fusion_values(
          lambda zv: lax.dynamic_update_slice(c_, zv, (off_, jnp.uint32(0))),
          z_,
      )
      self.assertLen(sp_u, 1)
      sp_h = block_spec_lib.make_scalar_prefetch_handler(0)
      _, (_, z_bs_u), _ = block_spec_lib.pull_block_spec(
          fn_u,
          (pl.BlockSpec((8, 128), lambda i, j, *_: (i, j)), ()),
          grid_len=2,
          scalar_prefetch_handler=sp_h,
      )((c_,), z_)
      return z_bs_u.index_map(3, 0, (jax.new_ref(off_[None]),))

    self.assertEqual(
        tuple(int(x) for x in pull_uint32_dus(c, z, jnp.uint32(16))), (1, 0)
    )

  @parameterized.named_parameters(('sep', False), ('push_pull', True))
  def test_sliced_ref_rmw_static(self, use_push_pull):
    c = jnp.arange(48 * 256, dtype=jnp.float32).reshape(48, 256)
    z = jnp.full((16, 256), 5.0, dtype=jnp.float32)
    z_bs = pl.BlockSpec((8, 128), lambda i, j: (i, j))
    g_ref = jax.new_ref(c)

    def fus(zv):
      g_ref[pl.ds(16, 16), :] += zv

    fn, _, sp_vals, _ = block_spec_lib.get_stateful_output_fusion_values(fus, z)
    self.assertEmpty(sp_vals)
    if use_push_pull:
      kfn, (v_bs,), _, _, (_, (o_bs,)) = block_spec_lib.push_pull_block_spec(
          fn, z_bs, grid_len=2
      )((c,), z)
    else:
      o_specs = block_spec_lib.push_block_spec(
          fn, (pl.no_block_spec,), z_bs, grid_len=2
      )((c,), z)
      kfn, ((v_bs,), _), _ = block_spec_lib.pull_block_spec(
          fn, o_specs, grid_len=2
      )((c,), z)
      _, (o_bs,) = o_specs
    self.assertEqual(v_bs.index_map(1, 0), (3, 0))
    self.assertEqual(o_bs.index_map(1, 0), (3, 0))
    self.assertEqual(
        str(jax.make_jaxpr(v_bs.index_map)(0, 0)),
        str(jax.make_jaxpr(o_bs.index_map)(0, 0)),
    )
    _, (extra,) = kfn((1, 0), (), (c[24:32, :128],), z[8:16, :128])
    np.testing.assert_array_equal(extra, c[24:32, :128] + z[8:16, :128])

  def test_sliced_ref_rmw_dynamic_rejected(self):
    c = jnp.arange(48 * 256, dtype=jnp.float32).reshape(48, 256)
    z = jnp.full((16, 256), 5.0, dtype=jnp.float32)
    z_bs = pl.BlockSpec((8, 128), lambda i, j, *_: (i, j))

    @jax.jit
    def pull_dyn(c_, z_, off_):
      g_ref = jax.new_ref(c_)
      def fus(zv):
        g_ref[pl.ds(off_, 16), :] += zv
      fn, _, sp_vals, _ = block_spec_lib.get_stateful_output_fusion_values(
          fus, z_
      )
      sp_h = block_spec_lib.make_scalar_prefetch_handler(0)
      o_specs = block_spec_lib.push_block_spec(
          fn,
          (pl.no_block_spec,),
          z_bs,
          grid_len=2,
          scalar_prefetch_handler=sp_h,
      )((c_,), z_)
      self.assertLen(sp_vals, 1)
      return block_spec_lib.pull_block_spec(
          fn, o_specs, grid_len=2, scalar_prefetch_handler=sp_h
      )((c_,), z_)

    with self.assertRaisesRegex(ValueError, 'Fusion contains a DAG'):
      pull_dyn(c, z, jnp.int32(16))

  @parameterized.named_parameters(('direct', False), ('at_view', True))
  def test_sliced_ref_rmw_stacked_heads(self, use_at_view):
    out_init = jnp.arange(4 * 16 * 128, dtype=jnp.float32).reshape(4, 16, 128)
    o0 = jnp.full((16, 128), 3.0, dtype=jnp.float32)
    o1 = jnp.full((16, 128), 7.0, dtype=jnp.float32)
    o_bs = pl.BlockSpec((8, 64), lambda i, j: (i, j))

    ref = jax.new_ref(out_init)
    if use_at_view:
      view = ref.at[2:4, :, :]
      def fus(a, b):
        view[slice(None)] += jnp.stack([a, b])
    else:
      def fus(a, b):
        ref[slice(2, 4)] += jnp.stack([a, b])
    fn, _, sp_vals, _ = block_spec_lib.get_stateful_output_fusion_values(
        fus, o0, o1
    )
    self.assertEmpty(sp_vals)
    o_specs = block_spec_lib.push_block_spec(
        fn, (pl.no_block_spec,), o_bs, o_bs, grid_len=2
    )((out_init,), o0, o1)
    kfn, ((v_bs,), _, _), _ = block_spec_lib.pull_block_spec(
        fn, o_specs, grid_len=2
    )((out_init,), o0, o1)
    _, (o_bs_out,) = o_specs
    self.assertEqual(v_bs.block_shape, (2, 8, 64))
    self.assertEqual(v_bs.index_map(1, 1), (1, 1, 1))
    self.assertEqual(
        str(jax.make_jaxpr(v_bs.index_map)(0, 0)),
        str(jax.make_jaxpr(o_bs_out.index_map)(0, 0)),
    )
    blk = out_init[2:4, 8:16, 64:128]
    _, (extra,) = kfn((1, 1), (), (blk,), o0[8:16, 64:128], o1[8:16, 64:128])
    want = blk + jnp.stack([o0, o1])[:, 8:16, 64:128]
    np.testing.assert_array_equal(extra, want)

  def test_sliced_ref_rmw_nonlinear_and_comparison_handler(self):
    # Static .T.T + multi-read + nonlinear RMW (jnp.maximum), and non-zero
    # scalar-prefetch handler slot during index-map comparison.
    c = jnp.arange(64, dtype=jnp.float32).reshape(8, 8)
    z = jnp.full((4, 4), 2.0, dtype=jnp.float32)
    z_bs = pl.BlockSpec((2, 2), lambda i, j, *_: (i, j))
    ref = jax.new_ref(c)
    def fus(zv):
      s = ref[4:8, 0:4]
      ref[4:8, 0:4] = jnp.maximum(s.T.T + s * 2.0, zv)
    fn, _, _, _ = block_spec_lib.get_stateful_output_fusion_values(fus, z)
    # Verify wrapper immunity.
    kfn, (v_bs,), _, _, (_, (o_bs,)) = block_spec_lib.push_pull_block_spec(
        lambda vs, zv: fn(vs, zv), z_bs, grid_len=2
    )((c,), z)
    self.assertEqual(v_bs.index_map(0, 0), (2, 0))
    self.assertEqual(o_bs.index_map(0, 0), (2, 0))
    _, (extra,) = kfn((0, 0), (), (c[4:6, 0:2],), z[0:2, 0:2])
    np.testing.assert_array_equal(
        extra, jnp.maximum(c[4:6, 0:2] * 3.0, z[0:2, 0:2])
    )

    @jax.jit
    def check_handler(c_, off_):
      def f_in():
        s = c_[pl.ds(off_, 4), 0:4]
        return s.T.T + s
      fn_in, vals_in, _ = block_spec_lib.get_fusion_values(f_in)
      sp_h = block_spec_lib.make_scalar_prefetch_handler(2)
      _, ((v_in,),), _ = block_spec_lib.pull_block_spec(
          fn_in, z_bs, grid_len=2, scalar_prefetch_handler=sp_h
      )(vals_in)
      return v_in.index_map(0, 0, (), (), (jax.new_ref(off_[None]),))

    self.assertEqual(
        tuple(int(x) for x in check_handler(c, jnp.int32(4))), (2, 0)
    )

  @parameterized.named_parameters(
      (
          'mismatched_static',
          lambda r, z: r.at[4:8, 0:4].set(r[0:4, 0:4] + z),
          None,
          'do not match',
      ),
      (
          'mixed_matching_and_mismatch',
          lambda r, z: r.at[4:8, 0:4].set(r[4:8, 0:4] + r[0:4, 0:4] + z),
          None,
          'Fusion contains a DAG',
      ),
      (
          'partial_transpose',
          lambda r, z: r.at[4:8, 0:4].set(r[4:8, 0:4].T + z),
          None,
          'do not match',
      ),
      (
          'unblocked_read',
          lambda r, z: r.at[4:8, 0:4].set(z + jnp.sum(r[4:8, 0:4])),
          None,
          'do not match',
      ),
      (
          'double_write_pull',
          lambda r, z: (r.at[0:4, 0:4].set(z), r.at[4:8, 0:4].set(z))[0],
          'r_only',
          'unconsumed top-level',
      ),
      (
          'post_full_read',
          lambda r, z: (r.at[4:8, 0:4].set(z), r[...] + 1.0)[1],
          None,
          'unconsumed top-level',
      ),
      (
          'post_return_self',
          lambda r, z: (r.at[4:8, 0:4].set(z), r[...])[1],
          None,
          'unconsumed top-level',
      ),
      (
          'post_raw',
          lambda r, z: (r.at[4:8, 0:4].set(z), r[0:4, 0:4])[1],
          'z_and_r',
          'Fusion contains a DAG',
      ),
      (
          'pre_return_self',
          lambda r, z: (r[...], r.at[4:8, 0:4].set(z))[0],
          'r_and_r',
          'unconsumed top-level',
      ),
  )
  def test_sliced_ref_rmw_rejections(self, body, pull_mode, err_regex):
    c = jnp.zeros((8, 8), dtype=jnp.float32)
    z = jnp.ones((4, 4), dtype=jnp.float32)
    z_bs = pl.BlockSpec((2, 2), lambda i, j: (i, j))
    r_bs = pl.BlockSpec((2, 2), lambda i, j: (i + 2, j))
    ref = jax.new_ref(c)
    fn, _, _, _ = block_spec_lib.get_stateful_output_fusion_values(
        lambda zv: body(ref, zv), z
    )
    out_specs = {
        None: None,
        'r_only': (None, (r_bs,)),
        'z_and_r': (z_bs, (r_bs,)),
        'r_and_r': (r_bs, (r_bs,)),
    }[pull_mode]
    with self.assertRaisesRegex(ValueError, err_regex):
      if out_specs is None:
        block_spec_lib.push_pull_block_spec(fn, z_bs, grid_len=2)((c,), z)
      else:
        block_spec_lib.pull_block_spec(fn, out_specs, grid_len=2)((c,), z)

  def test_sliced_ref_rmw_oow_and_raw_neg_dus(self):
    c = jnp.zeros((8, 4), dtype=jnp.float32)
    z = jnp.ones((4, 4), dtype=jnp.float32)
    z_bs = pl.BlockSpec((2, 2), lambda i, j, *_: (i, j))

    # Static and dynamic out-of-window pull on DUS.
    ref_s = jax.new_ref(c)
    fn_s, _, _, _ = block_spec_lib.get_stateful_output_fusion_values(
        lambda zv: ref_s.at[4:8, :].set(zv), z
    )
    oow_bs = pl.BlockSpec((2, 2), lambda i, j: (i, j))
    _, (_, up_bs), _ = block_spec_lib.pull_block_spec(
        fn_s, (None, (oow_bs,)), grid_len=2
    )((c,), z)
    with self.assertRaisesRegex(ValueError, 'outside update window'):
      up_bs.index_map(0, 0)

    @jax.jit
    def check_dyn_oow(c_, z_, off_):
      ref_d = jax.new_ref(c_)
      def fus(zv):
        ref_d[pl.ds(off_, 4), :] = zv
      fn_d, _, _, _ = block_spec_lib.get_stateful_output_fusion_values(fus, z_)
      sp_h = block_spec_lib.make_scalar_prefetch_handler(0)
      _, (_, up_bs), _ = block_spec_lib.pull_block_spec(
          fn_d, (None, (z_bs,)), grid_len=2, scalar_prefetch_handler=sp_h
      )((c_,), z_)
      sp_ref = (jax.new_ref(off_[None]),)
      return up_bs.index_map(0, 0, sp_ref)

    err, _ = checkify.checkify(check_dyn_oow)(c, z, jnp.int32(4))
    with self.assertRaisesRegex(
        checkify.JaxRuntimeError, 'outside update window'
    ):
      err.throw()

    # Raw negative literal on dynamic_update_slice_p clamps to 0 (no wrap), so
    # it must not match a `slice(4:8)` read at offset 4.
    def raw_neg_dus(y_, z_):
      s = lax.slice(y_, (4, 0), (8, 4))
      return lax.dynamic_update_slice_p.bind(y_, s + z_, -4, 0)

    with self.assertRaisesRegex(ValueError, 'do not match'):
      block_spec_lib.pull_block_spec(
          raw_neg_dus, pl.BlockSpec((2, 2), lambda i, j: (i, j)), grid_len=2
      )(c, z)

  def test_full_ref_transpose(self):
    # Full-Ref transpose has no DUS and stays allowed.
    b_init = jnp.arange(16, dtype=jnp.float32).reshape(4, 4)
    z = jnp.ones((4, 4), dtype=jnp.float32)
    z_bs = pl.BlockSpec((2, 2), lambda i, j: (i, j))
    b_ref = jax.new_ref(b_init)
    def fus_sym(zv):
      b_ref[...] = zv + b_ref[...].T
    fn, _, _, _ = block_spec_lib.get_stateful_output_fusion_values(fus_sym, z)
    o_specs = block_spec_lib.push_block_spec(
        fn, (pl.no_block_spec,), z_bs, grid_len=2
    )((b_init,), z)
    _, ((v_bs,), _), _ = block_spec_lib.pull_block_spec(
        fn, o_specs, grid_len=2, strict_mode=False
    )((b_init,), z)
    _, (o_bs,) = o_specs
    self.assertEqual(v_bs.index_map(0, 1), (1, 0))
    self.assertEqual(o_bs.index_map(0, 1), (0, 1))

  def test_sliced_ref_rmw_edge_cases(self):
    # Full-shape static DUS RMW and unblocked/index-map-less DUS rejections.
    c = jnp.arange(32, dtype=jnp.float32).reshape(8, 4)
    z8 = jnp.ones((8, 4), dtype=jnp.float32)
    z4 = jnp.ones((4, 4), dtype=jnp.float32)
    bs = pl.BlockSpec((2, 4), lambda i, *_: (i, 0))

    ref_full = jax.new_ref(c)
    def fus_full(zv):
      ref_full[pl.ds(0, 8), :] += zv
    fn_full, _, _, _ = block_spec_lib.get_stateful_output_fusion_values(
        fus_full, z8
    )
    _, (v_full,), _, _, (_, (o_full,)) = block_spec_lib.push_pull_block_spec(
        fn_full, bs, grid_len=1
    )((c,), z8)
    self.assertEqual(v_full.index_map(2), (2, 0))
    self.assertEqual(o_full.index_map(2), (2, 0))

    ref_p = jax.new_ref(c)
    fn_p, _, _, _ = block_spec_lib.get_stateful_output_fusion_values(
        lambda zv: ref_p.at[4:8, :].set(zv), z4
    )
    with self.assertRaisesRegex(NotImplementedError, 'Unblocked partial'):
      block_spec_lib.pull_block_spec(
          fn_p, (None, (pl.no_block_spec,)), grid_len=1
      )((c,), z4)
    with self.assertRaisesRegex(NotImplementedError, 'Unblocked'):
      block_spec_lib.pull_block_spec(
          fn_p, (None, (pl.BlockSpec(None),)), grid_len=1
      )((c,), z4)
    with self.assertRaisesRegex(NotImplementedError, 'Unblocked'):
      block_spec_lib.push_block_spec(
          fn_p, (pl.no_block_spec,), pl.BlockSpec(None, lambda i: ()),
          grid_len=1,
      )((c,), z4)
    with self.assertRaisesRegex(NotImplementedError, 'requires an index_map'):
      block_spec_lib.push_block_spec(
          fn_p, (pl.no_block_spec,), pl.BlockSpec((2, 4), None), grid_len=1
      )((c,), z4)
    padded_bs = pl.BlockSpec(
        (pl.Element(2, padding=(1, 1)), 4), lambda i: (i, 0)
    )
    with self.assertRaisesRegex(NotImplementedError, 'padded Element'):
      block_spec_lib.pull_block_spec(
          fn_p, (None, (padded_bs,)), grid_len=1
      )((c,), z4)
    with self.assertRaisesRegex(NotImplementedError, 'padded Element'):
      block_spec_lib.push_block_spec(
          fn_p, (pl.no_block_spec,), padded_bs, grid_len=1
      )((c,), z4)

    # bfloat16 zero-base DUS (custom ml_dtypes dtype) is preserved, non-zero
    # constant-base DUS is rejected, and zero-base DUS+y DAG is rejected.
    z4_bf16 = z4.astype(jnp.bfloat16)
    kfn_bf16, (z_bf16_bs,), _ = block_spec_lib.pull_block_spec(
        lambda zv: lax.dynamic_update_slice(
            jnp.zeros((8, 4), dtype=jnp.bfloat16), zv, (4, 0)
        ),
        bs,
        grid_len=1,
    )(z4_bf16)
    self.assertEqual(z_bf16_bs.index_map(2), (0, 0))
    np.testing.assert_array_equal(
        kfn_bf16((2,), (), z4_bf16[:2]), z4_bf16[:2]
    )
    with self.assertRaisesRegex(ValueError, 'unconsumed top-level'):
      block_spec_lib.pull_block_spec(
          lambda zv: lax.dynamic_update_slice(
              jnp.ones((8, 4), dtype=jnp.float32), zv, (4, 0)
          ),
          bs,
          grid_len=1,
      )(z4)
    def zero_dus_dag(zv):
      y0 = jnp.zeros((8, 4), dtype=jnp.float32)
      return lax.dynamic_update_slice(y0, zv, (4, 0)) + y0

    with self.assertRaisesRegex(ValueError, 'Fusion contains a DAG'):
      block_spec_lib.pull_block_spec(zero_dus_dag, bs, grid_len=1)(z4)
    # 0-D non-zero Literal operand 0 must not crash on Literal hashing.
    _, (scalar_bs,), _ = block_spec_lib.pull_block_spec(
        lambda zv: lax.dynamic_update_slice_p.bind(1.0, zv),
        pl.BlockSpec((), lambda: ()),
        grid_len=0,
    )(jnp.float32(2.0))
    self.assertEqual(scalar_bs.block_shape, ())

    # Constant-RHS RMW (`ref[2:4] += 1.0`) preserves static in-window checks.
    def run_const_rmw(row_idx):
      r = jax.new_ref(c)
      fn_c, _, _, _ = block_spec_lib.get_stateful_output_fusion_values(
          lambda: r.at[2:4, :].set(r[2:4, :] + 1.0)
      )
      out_bs = pl.BlockSpec((2, 4), lambda j: (row_idx, j))
      kfn_c, ((v_c,),), _ = block_spec_lib.pull_block_spec(
          fn_c, (None, (out_bs,)), grid_len=1
      )((c,))
      return pl.pallas_call(
          lambda in_r, out_r: out_r.set(
              kfn_c((pl.program_id(0),), (), (in_r[...],))[1][0]
          ),
          out_shape=jax.ShapeDtypeStruct(c.shape, c.dtype),
          in_specs=[v_c],
          out_specs=out_bs,
          input_output_aliases={0: 0},
          grid=(1,),
          interpret=True,
      )(c)

    with self.assertRaisesRegex(ValueError, 'outside update window'):
      run_const_rmw(0)
    expected_c = c.at[2:4, :].add(1.0)
    np.testing.assert_array_equal(run_const_rmw(1), expected_c)

    # Zero-sized block dim raises NotImplementedError, not ZeroDivisionError.
    r0 = jax.new_ref(c)
    fn0, _, _, _ = block_spec_lib.get_stateful_output_fusion_values(
        lambda zv: r0.at[2:2, :].set(r0[2:2, :] + zv),
        jnp.zeros((0, 4), jnp.float32),
    )
    bs0 = pl.BlockSpec((0, 4), lambda j: (0, j))
    with self.assertRaisesRegex(NotImplementedError, 'Zero-sized'):
      _, ((v0,), _), _ = block_spec_lib.pull_block_spec(
          fn0, (None, (bs0,)), grid_len=1
      )((c,), jnp.zeros((0, 4), jnp.float32))
      v0.index_map(0)

    # BlockSpec(None) works on elementwise/jit and fails cleanly on others.
    unblocked_bs = pl.BlockSpec(None, lambda: ())
    _, (jit_bs,), _ = block_spec_lib.pull_block_spec(
        jax.jit(lambda a: a + 1.0), unblocked_bs, grid_len=0
    )(c)
    self.assertIsNone(jit_bs.block_shape)
    for bad_fn in (
        lambda a: a[0:4],
        lambda a: jnp.concatenate([a, a], axis=0),
        lambda a: jnp.stack([a, a], axis=0),
        lambda a: a.reshape(4, 8),
        lambda a: jnp.broadcast_to(a, (2, 8, 4)),
        lambda a: a.reshape(8, 4, 1).squeeze(-1),
        lambda a: a @ a.T,
    ):
      with self.assertRaisesRegex(NotImplementedError, 'Unblocked'):
        block_spec_lib.pull_block_spec(bad_fn, unblocked_bs, grid_len=0)(c)

  def test_sliced_ref_rmw_scalar_indexed(self):
    # Static scalar-indexed RMW (`r[1]`, `r[-1]`, `r[1, :, 2]`, `r[1:2, 2, :]`).
    r_init = jnp.arange(32, dtype=jnp.float32).reshape(4, 8)
    z1 = jnp.full((8,), 5.0, dtype=jnp.float32)
    z_bs = pl.BlockSpec((4,), lambda j: (j,))

    def check_rmw(r, z, bs, idx, want_bs, want_idx, r_blk, z_blk):
      ref = jax.new_ref(r)
      def fus(zv):
        ref[idx] += zv
      fn, _, sp, _ = block_spec_lib.get_stateful_output_fusion_values(fus, z)
      self.assertEmpty(sp)
      kfn, (v_bs,), _, _, (_, (o_bs,)) = block_spec_lib.push_pull_block_spec(
          fn, bs, grid_len=1
      )((r,), z)
      self.assertEqual(v_bs.block_shape, want_bs)
      self.assertEqual(
          str(jax.make_jaxpr(v_bs.index_map)(0)),
          str(jax.make_jaxpr(o_bs.index_map)(0)),
      )
      self.assertEqual(v_bs.index_map(1), want_idx)
      _, (extra,) = kfn((1,), (), (r_blk,), z_blk)
      np.testing.assert_array_equal(extra, r_blk + z_blk.reshape(want_bs))

    check_rmw(r_init, z1, z_bs, 1, (1, 4), (1, 1), r_init[1:2, 4:8], z1[4:8])
    check_rmw(r_init, z1, z_bs, -1, (1, 4), (3, 1), r_init[3:4, 4:8], z1[4:8])
    r3 = jnp.arange(3 * 8 * 4, dtype=jnp.float32).reshape(3, 8, 4)
    z3 = jnp.full((8,), 2.0, dtype=jnp.float32)
    check_rmw(
        r3, z3, z_bs, (1, slice(None), 2),
        (1, 4, 1), (1, 1, 2), r3[1:2, 4:8, 2:3], z3[4:8],
    )
    r_mix = jnp.arange(4 * 3 * 8, dtype=jnp.float32).reshape(4, 3, 8)
    z_mix = jnp.full((1, 8), 3.0, dtype=jnp.float32)
    check_rmw(
        r_mix, z_mix, pl.BlockSpec((1, 4), lambda j: (0, j)),
        (slice(1, 2), 2, slice(None)),
        (1, 1, 4), (1, 2, 1), r_mix[1:2, 2:3, 4:8], z_mix[:, 4:8],
    )

    # Returning the slice alongside scalar RMW preserves its Squeezed
    # output BlockSpec.
    def fus_ret_slice(r_, zv):
      sl = lax.slice(r_, (1, 0), (2, 8))
      sq = lax.squeeze(sl, (0,))
      upd = lax.dynamic_update_slice(r_, jnp.expand_dims(sq + zv, 0), (1, 0))
      return upd, sl

    out_bs_ret = (
        pl.BlockSpec((1, 4), lambda j: (1, j)),
        pl.BlockSpec((None, 4), lambda j: (0, j)),
    )
    kfn_ret, (r_ret_bs, _), _ = block_spec_lib.pull_block_spec(
        fus_ret_slice, out_bs_ret, grid_len=1, strict_mode=False
    )(r_init, z1)
    self.assertEqual(r_ret_bs.block_shape, (1, 4))
    out_dus, out_sl = kfn_ret((1,), (), r_init[1:2, 4:8], z1[4:8])
    np.testing.assert_array_equal(out_sl, r_init[1, 4:8])
    np.testing.assert_array_equal(out_dus, r_init[1:2, 4:8] + z1[None, 4:8])

    # Squeezed() and Element(1) on scalar-indexed axes are supported via pull.
    ref_e = jax.new_ref(r_init)
    def fus_e(zv):
      ref_e[1] += zv
    fn_e, _, _, _ = block_spec_lib.get_stateful_output_fusion_values(fus_e, z1)
    for dim, r_blk, want in (
        (None, r_init[1, 4:8], r_init[1, 4:8] + z1[4:8]),
        (pl.Element(1), r_init[1:2, 4:8], r_init[1:2, 4:8] + z1[None, 4:8]),
    ):
      kfn_e, ((v_e,), _), _ = block_spec_lib.pull_block_spec(
          fn_e, (None, (pl.BlockSpec((dim, 4), lambda j: (1, j)),)), grid_len=1
      )((r_init,), z1)
      self.assertEqual(v_e.block_shape, (dim, 4))
      _, (extra_e,) = kfn_e((1,), (), (r_blk,), z1[4:8])
      np.testing.assert_array_equal(extra_e, want)

    # Mismatched scalar read/write and unsqueezed axis-swap are rejected.
    ref_sc = jax.new_ref(r_init)
    fn_sc, _, _, _ = block_spec_lib.get_stateful_output_fusion_values(
        lambda zv: ref_sc.at[1].set(ref_sc[2] + zv), z1
    )
    with self.assertRaisesRegex(ValueError, 'do not match'):
      block_spec_lib.push_pull_block_spec(fn_sc, z_bs, grid_len=1)(
          (r_init,), z1
      )
    r4 = jnp.zeros((8, 4, 4), dtype=jnp.float32)
    z4 = jnp.ones((8, 1, 1), dtype=jnp.float32)
    ref_tr = jax.new_ref(r4)
    fn_tr, _, _, _ = block_spec_lib.get_stateful_output_fusion_values(
        lambda zv: ref_tr.at[:, 1:2, 1:2].set(
            ref_tr[:, 1:2, 1:2].transpose((0, 2, 1)) + zv
        ),
        z4,
    )
    with self.assertRaisesRegex(ValueError, 'do not match'):
      block_spec_lib.pull_block_spec(
          fn_tr,
          (None, (pl.BlockSpec((4, 1, 1), lambda i, j: (0, i, j)),)),
          grid_len=2,
      )((r4,), z4)

    # Constant-RHS scalar RMW (`ref[1] += 1.0`) catches static wrong row 0.
    def run_scalar_const_rmw(row_idx):
      r_s = jax.new_ref(r_init)
      fn_s, _, _, _ = block_spec_lib.get_stateful_output_fusion_values(
          lambda: r_s.at[1].set(r_s[1] + 1.0)
      )
      out_s = pl.BlockSpec((1, 4), lambda j: (row_idx, j))
      kfn_s, ((v_s,),), _ = block_spec_lib.pull_block_spec(
          fn_s, (None, (out_s,)), grid_len=1
      )((r_init,))
      return pl.pallas_call(
          lambda in_r, out_r: out_r.set(
              kfn_s((pl.program_id(0),), (), (in_r[...],))[1][0]
          ),
          out_shape=jax.ShapeDtypeStruct(r_init.shape, r_init.dtype),
          in_specs=[v_s],
          out_specs=out_s,
          input_output_aliases={0: 0},
          grid=(2,),
          interpret=True,
      )(r_init)

    with self.assertRaisesRegex(ValueError, 'outside update window'):
      run_scalar_const_rmw(0)
    np.testing.assert_array_equal(
        run_scalar_const_rmw(1), r_init.at[1].add(1.0)
    )

    # Returning the squeezed read alongside scalar RMW raises DAG ValueError.
    ref_dag = jax.new_ref(r_init)
    def fus_ret_old(zv):
      old = ref_dag[1]
      ref_dag[1] = old + zv
      return old
    fn_dag, _, _, _ = block_spec_lib.get_stateful_output_fusion_values(
        fus_ret_old, z1
    )
    with self.assertRaisesRegex(
        ValueError, 'do not match|Fusion contains a DAG'
    ):
      block_spec_lib.pull_block_spec(
          fn_dag,
          (pl.BlockSpec((4,), lambda j: (j,)),
           (pl.BlockSpec((1, 4), lambda j: (1, j)),)),
          grid_len=1,
      )((r_init,), z1)

  def test_pull_dag_conflicts_rejected(self):
    # Intermediate DAG on iota raises ValueError instead of TypeError.
    def iota_dag(a):
      z = lax.broadcasted_iota(jnp.float32, (4, 8), 1)
      return a * z - z[1, 5]

    with self.assertRaisesRegex(ValueError, 'Fusion contains a DAG'):
      block_spec_lib.pull_block_spec(
          iota_dag, pl.BlockSpec((2, 8), lambda i: (i, 0)), grid_len=1
      )(jax.ShapeDtypeStruct((4, 8), jnp.float32))

    # Duplicate output var with conflicting specs raises DAG; identical passes.
    def dup_out(a):
      y = a + 1.0
      return y, y

    bs0 = pl.BlockSpec((2,), lambda i: (i,))
    bs1 = pl.BlockSpec((2,), lambda i: (1 - i,))
    x4 = jax.ShapeDtypeStruct((4,), jnp.float32)
    with self.assertRaisesRegex(ValueError, 'Fusion contains a DAG'):
      block_spec_lib.pull_block_spec(dup_out, (bs0, bs1), grid_len=1)(x4)
    _, (in_dup,), _ = block_spec_lib.pull_block_spec(
        dup_out, (bs0, bs0), grid_len=1
    )(x4)
    self.assertEqual((in_dup.block_shape, in_dup.index_map(1)), ((2,), (1,)))

    # Equal output BlockSpecs on different shapes must not alias single-block
    # index folding across outputs (also verified through nested jit).
    bs_s = pl.BlockSpec((4,), lambda i: (i,))
    x8 = jax.ShapeDtypeStruct((8,), jnp.float32)
    for fn in (
        lambda a, b: (b, a + jnp.tile(a[:4], (2,))),
        lambda a, b: (b, jax.jit(lambda x: x + jnp.tile(x[:4], (2,)))(a)),
    ):
      with self.assertRaisesRegex(ValueError, 'Fusion contains a DAG'):
        block_spec_lib.pull_block_spec(fn, (bs_s, bs_s), grid_len=1)(x8, x4)

    # Multi-output split/unstack: conflicting/mixed-unblocked rejected, matching
    # (including heterogeneous split sizes and nested jit) accepted.
    bs22 = pl.BlockSpec((2, 2), lambda i: (0, i))
    x44 = jax.ShapeDtypeStruct((4, 4), jnp.float32)
    x224 = jax.ShapeDtypeStruct((2, 2, 4), jnp.float32)
    split2 = lambda a: lax.split(a, (2, 2), 0)
    unstack0 = lambda a: lax.unstack(a, 0)
    for fn, aval in (
        (lambda a: (u := split2(a))[0][:, :2] + u[1][:, 2:], x44),
        (lambda a: (u := split2(a))[0] + u[1][0, 0], x44),
        (lambda a: (u := unstack0(a))[0][:, :2] + u[1][:, 2:], x224),
        (lambda a: (u := unstack0(a))[0] + u[1][0, 0], x224),
        (
            lambda a: jax.jit(
                lambda x: (u := split2(x))[0][:, :2] + u[1][:, 2:]
            )(a),
            x44,
        ),
    ):
      with self.assertRaisesRegex(ValueError, 'Fusion contains a DAG'):
        block_spec_lib.pull_block_spec(fn, bs22, grid_len=1)(aval)

    # Matching split with heterogeneous sizes (2, 4) succeeds.
    _, (in_sp,), _ = block_spec_lib.pull_block_spec(
        lambda a: ((u := lax.split(a, (2, 4), 0))[0][:, :2], u[1][:, :2]),
        (bs22, pl.BlockSpec((4, 2), lambda i: (0, i))),
        grid_len=1,
    )(jax.ShapeDtypeStruct((6, 4), jnp.float32))
    self.assertEqual(
        (in_sp.block_shape, in_sp.index_map(1)), ((pl.Blocked(6), 2), (0, 1))
    )

    # Split rejects padded Element/BoundedSlice; split/unstack preserve Element.
    for bad_bs in (
        pl.BlockSpec((pl.Element(2, (1, 1)), 2), lambda i: (0, i)),
        pl.BlockSpec((pl.BoundedSlice(2), 2), lambda i: (pl.ds(0, 2), i)),
    ):
      with self.assertRaisesRegex(NotImplementedError, 'split axis'):
        block_spec_lib.pull_block_spec(
            lambda a: (u := split2(a))[0] + u[1], bad_bs, grid_len=1
        )(x44)
    bs_el = pl.BlockSpec((pl.Element(2), pl.Element(2)), lambda i: (0, 2 * i))
    _, (in_el,), _ = block_spec_lib.pull_block_spec(
        lambda a: (u := split2(a))[0] + u[1], bs_el, grid_len=1
    )(x44)
    self.assertEqual(
        (in_el.block_shape, in_el.index_map(1)),
        ((pl.Element(4), pl.Element(2)), (0, 2)),
    )
    _, (in_un_el,), _ = block_spec_lib.pull_block_spec(
        lambda a: (u := unstack0(a))[0] + u[1], bs_el, grid_len=1
    )(x224)
    self.assertEqual(in_un_el.block_shape, (pl.Element(2),) * 3)

    # Whole-array BlockSpec(None) rejected cleanly for 0-D broadcast & random.
    bs_none = pl.BlockSpec(None, None)
    with self.assertRaisesRegex(NotImplementedError, 'broadcast_in_dim'):
      block_spec_lib.pull_block_spec(
          lambda s: jnp.broadcast_to(s, (4, 4)), bs_none, grid_len=1
      )(jax.ShapeDtypeStruct((), jnp.float32))
    with self.assertRaisesRegex(NotImplementedError, 'random_bits'):
      block_spec_lib.pull_block_spec(
          lambda k: jax.random.bits(k, (4, 4)), bs_none, grid_len=1
      )(jax.ShapeDtypeStruct((), jax.random.key(0).dtype))

    # Nested jit forwarding outer scalar_prefetch_avals during DAG comparison.
    off = jnp.int32(4)
    c84 = jnp.zeros((8, 4), dtype=jnp.float32)
    f_sp, vals_sp, _ = block_spec_lib.get_fusion_values(
        lambda a: jax.jit(lambda x: x.T.T + x)(a)[pl.ds(off, 4), :], c84
    )
    _, (_, in_sp_jit), _ = block_spec_lib.pull_block_spec(
        f_sp,
        pl.BlockSpec((2, 2), lambda i, j, *_: (i, j)),
        grid_len=2,
        scalar_prefetch_handler=block_spec_lib.make_scalar_prefetch_handler(),
    )(vals_sp, c84)
    self.assertEqual(in_sp_jit.index_map(0, 1, jnp.array([4])), (2, 1))

  def test_iota_eval_preserves_narrow_dtypes(self):
    for dtype in (jnp.int8, jnp.uint8, jnp.int16, jnp.uint32):
      fn = lambda dt=dtype: lax.broadcasted_iota(dt, (8,), 0)
      kfn, _, _ = block_spec_lib.pull_block_spec(
          fn, pl.BlockSpec((4,), lambda i: (i,)), grid_len=1
      )()
      got = kfn((jnp.int32(1),), ())
      self.assertEqual(got.dtype, dtype)
      np.testing.assert_array_equal(got, fn()[4:8])

  def test_mutated_ref_as_scalar_prefetch_rejected(self):
    idx_ref = jax.new_ref(jnp.array(0, dtype=jnp.int32))
    table = jnp.arange(8, dtype=jnp.float32)

    def output_fusion(y):
      s = idx_ref[...]
      idx_ref[...] = s + 1
      return y + lax.dynamic_slice(table, (s,), (4,))

    with self.assertRaisesRegex(ValueError, 'scalar prefetch'):
      block_spec_lib.get_stateful_output_fusion_values(
          output_fusion, jax.ShapeDtypeStruct((4,), jnp.float32)
      )

    # Mutating a Ref in an input fusion (allow_additional_outputs=False) fails.
    with self.assertRaisesRegex(ValueError, 'Cannot mutate a Ref'):
      block_spec_lib.get_stateful_input_fusion_values(
          lambda: output_fusion(jnp.zeros((4,), jnp.float32))
      )

    # Mutating a Ref argument (invar, not closed-over) succeeds cleanly.
    def arg_ref_fusion(y, r):
      r[...] = r[...] + y
      return y

    _, _, _, aliases = block_spec_lib.get_stateful_output_fusion_values(
        arg_ref_fusion,
        jax.ShapeDtypeStruct((4,), jnp.float32),
        jax.new_ref(jnp.zeros((4,), jnp.float32)),
    )
    self.assertEqual(aliases, {1: 1})

  def test_stack_push_validates_inputs(self):
    aval = jax.ShapeDtypeStruct((8, 4), jnp.float32)
    a_none = pl.BlockSpec((4, 4))
    b_dyn = pl.BlockSpec((4, 4), lambda i: (i, 0))
    b_const = pl.BlockSpec((4, 4), lambda i: (0, 0))
    b_diff = pl.BlockSpec((2, 4), lambda i: (i, 0))

    # Conflicting index_map when first input has index_map=None.
    _, _, _, _, out_spec = block_spec_lib.push_pull_block_spec(
        lambda vals, a, b: jnp.stack([a, b], axis=0),
        a_none, b_dyn, grid_len=1,
    )((), aval, aval)
    self.assertIsNotNone(out_spec.index_map)
    with self.assertRaisesRegex(ValueError, 'all input blocks to stack'):
      jax.make_jaxpr(out_spec.index_map)(0)

    # Matching constant (0, 0) index_map succeeds cleanly.
    _, _, _, _, ok_spec = block_spec_lib.push_pull_block_spec(
        lambda vals, a, b: jnp.stack([a, b], axis=0),
        a_none, b_const, grid_len=1,
    )((), aval, aval)
    self.assertEqual(ok_spec.index_map(1), (0, 0, 0))

    # Closed-over input (no_block_spec) returns no_block_spec -> clean error.
    with self.assertRaisesRegex(ValueError, 'No block spec found'):
      block_spec_lib.push_pull_block_spec(
          lambda side, out: lax.stack([out, side], axis=0),
          b_dyn, grid_len=1,
      )(aval, aval)

    # Mismatched block shapes are rejected.
    with self.assertRaisesRegex(ValueError, 'different block shapes'):
      block_spec_lib.push_block_spec(
          lambda a, b: jnp.stack([a, b], axis=0), a_none, b_diff, grid_len=1
      )(aval, aval)

    # Element inputs produce homogeneous Element output block shape.
    b_el = pl.BlockSpec(
        (pl.Element(4), pl.Element(4)), lambda i: (i * 4, 0)
    )
    out_el = block_spec_lib.push_block_spec(
        lambda a, b: lax.stack([a, b], axis=0), b_el, b_el, grid_len=1
    )(aval, aval)
    self.assertEqual(
        out_el.block_shape, (pl.Element(2), pl.Element(4), pl.Element(4))
    )

  def test_binop_0d_push_preserves_rhs_and_checks_conflict(self):
    scalar = jax.ShapeDtypeStruct((), jnp.float32)
    spec = pl.BlockSpec((), lambda i: ())

    # 0-D + 0-D is symmetric for blocked RHS and blocked LHS.
    for fn in (lambda vals, x: vals[0] + x, lambda vals, x: x + vals[0]):
      _, (v_bs,), _, _, out_spec = block_spec_lib.push_pull_block_spec(
          fn, spec, grid_len=1
      )((scalar,), scalar)
      self.assertEqual(v_bs.block_shape, ())
      self.assertEqual(out_spec.block_shape, ())

    # Both 0-D blocked with distinct index_map specs are rejected.
    with self.assertRaisesRegex(ValueError, 'Illegal binary push'):
      block_spec_lib.push_block_spec(
          lambda x, y: x + y, spec, pl.BlockSpec((), None), grid_len=1
      )(scalar, scalar)

  def test_reshape_pull_edge_cases(self):
    # Merged block size exceeding merged dim and zero-sized block dims fail.
    for bs, msg in (((16,), 'block size exceeds'), ((0,), 'Zero-sized')):
      with self.assertRaisesRegex(NotImplementedError, msg):
        block_spec_lib.pull_block_spec(
            lambda a: a.reshape(8), pl.BlockSpec(bs, lambda i: (i,)),
            grid_len=1,
        )(jax.ShapeDtypeStruct((2, 4), jnp.float32))

    # Oversized (e.g. TPU lane-padded) & padded trailing size-1 dims fail.
    for in_shape, out_shape, bs in (
        ((8, 128), (8, 128, 1), (8, 128, 128)),
        (
            (4, 8),
            (4, 8, 1),
            (pl.Element(2), pl.Element(4), pl.Element(1, (1, 0))),
        ),
    ):
      with self.assertRaisesRegex(NotImplementedError, 'trailing size-1'):
        block_spec_lib.pull_block_spec(
            lambda a, s=out_shape: a.reshape(s),
            pl.BlockSpec(bs, lambda *args: (0,) * len(bs)),
            grid_len=1,
        )(jax.ShapeDtypeStruct(in_shape, jnp.float32))

    # Squeezed block dim on unmerged axes works under default strict_mode=True
    # (single-output DAG) and under strict_mode=False (multi-output).
    kfn_sq, (a_spec,), _ = block_spec_lib.pull_block_spec(
        lambda a: (
            jnp.sum(a.reshape(4, 8), axis=1) + jnp.sum(a * 2.0, axis=(1, 2))
        ),
        pl.BlockSpec((None,), lambda i: (i,)),
        grid_len=1,
    )(jax.ShapeDtypeStruct((4, 2, 4), jnp.float32))
    self.assertEqual(a_spec.block_shape, (None, 2, 4))
    blk_sq = jnp.arange(8, dtype=jnp.float32).reshape(2, 4)
    np.testing.assert_array_equal(
        kfn_sq((0,), (), blk_sq), jnp.sum(blk_sq) * 3.0
    )
    _, (a_spec2,), _ = block_spec_lib.pull_block_spec(
        lambda a: (a.reshape(4, 8), a * 2.0),
        (
            pl.BlockSpec((None, 8), lambda i: (i, 0)),
            pl.BlockSpec((None, 2, 4), lambda i: (i, 0, 0)),
        ),
        grid_len=1,
        strict_mode=False,
    )(jax.ShapeDtypeStruct((4, 2, 4), jnp.float32))
    self.assertEqual(a_spec2.block_shape, (None, 2, 4))

    # Dropping trailing size-1 dims works for Blocked, Squeezed, Element, and
    # padded Blocked block shapes without introducing unravel_index ops.
    for in_shape, out_shape, bs, want_bs, want_idx in (
        ((4, 1), (4,), (2,), (2, 1), (1, 0)),
        ((4, 1), (4,), (None,), (None, 1), (1, 0)),
        (
            (4, 1),
            (4,),
            (pl.Element(2),),
            (pl.Element(2), pl.Element(1)),
            (1, 0),
        ),
        ((4, 1), (4,), (8,), (8, 1), (0, 0)),
        ((2, 4, 1), (2, 4), (1, 2), (1, 2, 1), (1, 1, 0)),
    ):
      kfn, (r_spec,), _ = block_spec_lib.pull_block_spec(
          lambda a, s=out_shape: a.reshape(s),
          pl.BlockSpec(bs, lambda *p: p),
          grid_len=len(out_shape),
      )(jax.ShapeDtypeStruct(in_shape, jnp.float32))
      self.assertEqual(r_spec.block_shape, want_bs)
      pids = (0,) if bs == (8,) else (1,) * len(out_shape)
      self.assertEqual(r_spec.index_map(*pids), want_idx)
      ref_in = block_spec_lib._ref_block_shape(want_bs)
      ref_out = block_spec_lib._ref_block_shape(bs)
      blk = jnp.arange(int(np.prod(ref_in)), dtype=jnp.float32).reshape(ref_in)
      np.testing.assert_array_equal(kfn(pids, (), blk), blk.reshape(ref_out))

    # Zero-sized reshapes fail cleanly instead of corrupting rank or / 0.
    with self.assertRaisesRegex(NotImplementedError, 'Zero-sized reshape'):
      block_spec_lib.pull_block_spec(
          lambda a: a.reshape(0, 1),
          pl.BlockSpec((0, 1), lambda: (0, 0)),
          grid_len=0,
      )(jax.ShapeDtypeStruct((0, 4), jnp.float32))

  def test_dot_bitcast_and_concat_edge_cases(self):
    t48 = jax.ShapeDtypeStruct((4, 8), jnp.float32)
    t84 = jax.ShapeDtypeStruct((8, 4), jnp.float32)
    # dot_general rejects squeezed dims and preserves homogeneous Element dims.
    with self.assertRaisesRegex(NotImplementedError, 'squeezed'):
      block_spec_lib.pull_block_spec(
          lambda a, b: a @ b, pl.BlockSpec((None, 4), lambda i: (i, 0)),
          grid_len=1,
      )(t48, t84)
    _, (lhs_e, rhs_e), _ = block_spec_lib.pull_block_spec(
        lambda a, b: a @ b,
        pl.BlockSpec((pl.Element(2), pl.Element(4)), lambda i: (i * 2, 0)),
        grid_len=1,
    )(t48, t84)
    self.assertEqual(lhs_e.block_shape, (pl.Element(2), pl.Element(8)))
    self.assertEqual(rhs_e.block_shape, (pl.Element(8), pl.Element(4)))

    # Sub-byte bitwidth changes (int8 -> int4) are rejected.
    with self.assertRaisesRegex(NotImplementedError, 'different bitwidths'):
      block_spec_lib.pull_block_spec(
          lambda a: lax.bitcast_convert_type(a, jnp.int4),
          pl.BlockSpec((2, 4, 2), lambda i: (i, 0, 0)),
          grid_len=1,
      )(jax.ShapeDtypeStruct((4, 4), jnp.int8))

    # BoundedSlice is rejected in both concatenate and stack.
    t1d = jax.ShapeDtypeStruct((8,), jnp.float32)
    for fn, bs in (
        (
            lambda a, b: jnp.concatenate([a, b], axis=0),
            pl.BlockSpec((pl.BoundedSlice(4),), lambda i: (pl.ds(i * 4, 2),)),
        ),
        (
            lambda a, b: jnp.stack([a, b], axis=0),
            pl.BlockSpec(
                (2, pl.BoundedSlice(4)), lambda i: (0, pl.ds(i * 4, 2))
            ),
        ),
    ):
      with self.assertRaisesRegex(NotImplementedError, 'BoundedSlice'):
        block_spec_lib.pull_block_spec(fn, bs, grid_len=1)(t1d, t1d)

  def test_reduce_all_axes_keepdims_and_scalar_broadcast(self):
    a_val = jnp.arange(16, dtype=jnp.float32).reshape(4, 4)
    in_type = jax.ShapeDtypeStruct((4, 4), jnp.float32)
    out_spec = pl.BlockSpec((1, 1), lambda i: (0, 0))

    # All-axis keepdims reduction (direct and inside jit) stays REGULAR.
    for fn in (
        lambda a: jnp.sum(a, axis=(0, 1), keepdims=True),
        lambda a: jax.jit(lambda x: jnp.sum(x, axis=(0, 1), keepdims=True))(a),
    ):
      kfn, (a_bs,), _ = block_spec_lib.pull_block_spec(
          fn, out_spec, grid_len=1
      )(in_type)
      self.assertIs(a_bs, pl.no_block_spec)
      np.testing.assert_array_equal(kfn((0,), (), a_val), fn(a_val))

    # Closed-over non-scalar constvar stays REGULAR (not scalar-prefetched).
    f_c, reg, sp = block_spec_lib.get_fusion_values(
        lambda: jnp.sum(a_val, axis=(0, 1), keepdims=True)
    )
    self.assertLen(reg, 1)
    self.assertEmpty(sp)
    kfn_c, (v_bs,), _ = block_spec_lib.pull_block_spec(
        f_c, out_spec, grid_len=1
    )(reg)
    self.assertEqual(v_bs, (pl.no_block_spec,))
    np.testing.assert_array_equal(
        kfn_c((0,), (), (a_val,)), jnp.sum(a_val, axis=(0, 1), keepdims=True)
    )

    # 0-D fusion invar stays REGULAR (not scalar-prefetched).
    kfn_s, (s_bs,), _ = block_spec_lib.pull_block_spec(
        lambda s: jnp.broadcast_to(s, (4, 4)),
        pl.BlockSpec((2, 2), lambda i, j: (i, j)),
        grid_len=2,
    )(jax.ShapeDtypeStruct((), jnp.float32))
    self.assertIs(s_bs, pl.no_block_spec)
    np.testing.assert_array_equal(
        kfn_s((0, 0), (), jnp.float32(7.0)), jnp.full((2, 2), 7.0)
    )

    # Sub-jaxpr closing over a non-scalar array with empty invars stays REGULAR.
    jit_jaxpr = jax.make_jaxpr(
        lambda: jnp.broadcast_to(jax.jit(lambda: jnp.sum(a_val))(), (4, 4))
    )().jaxpr
    jit_usage = block_spec_lib.compute_usage(
        jit_jaxpr, ({block_spec_lib.Usage.REGULAR},)
    )
    self.assertEqual(
        jit_usage(jit_jaxpr.eqns[0].outvars[0]),
        {block_spec_lib.Usage.REGULAR},
    )
    c_const = jnp.array(True)
    _, reg_cond, sp_cond = block_spec_lib.get_fusion_values(
        lambda: jnp.broadcast_to(
            lax.cond(c_const, lambda: jnp.sum(a_val), lambda: jnp.float32(0)),
            (4, 4),
        )
    )
    self.assertLen(reg_cond, 2)
    self.assertEmpty(sp_cond)

    # Closed-over PRNGKeyArray is non-numeric and must stay REGULAR.
    key = jax.random.key(0)
    _, reg_key, sp_key = block_spec_lib.get_fusion_values(
        lambda x: x + jnp.broadcast_to(jax.random.bits(key, ()), (4, 4)),
        in_type,
    )
    self.assertLen(reg_key, 1)
    self.assertEmpty(sp_key)

    # Real remat_transform CustomVJPTraced with non-empty fwd_consts.
    c_scalar = jnp.float32(2.0)
    with config.custom_vjp3(True):
      def _remat_call(fc, x):
        @jax.custom_vjp
        def scaled_add(u):
          return u + jnp.broadcast_to(c_scalar, u.shape)

        scaled_add.defvjp(
            lambda u: (scaled_add(u), (fc + 1.0,)), lambda _, g: (g,)
        )
        policy = jax.ad_checkpoint.checkpoint_policies.everything_saveable
        _, remat_fn = remat_transform(
            policy, scaled_add, x, custom_vjp_rules=True
        )
        return remat_fn(x)

      jp_fwd = jax.make_jaxpr(_remat_call)(in_type, in_type).jaxpr
      hi_eqn = jp_fwd.eqns[-1]
      self.assertGreater(
          len(jax.tree.leaves(hi_eqn.params['_prim'].in_avals[1])), 0
      )
      fwd_usage = block_spec_lib.compute_usage(
          jp_fwd, ({block_spec_lib.Usage.REGULAR},)
      )
      self.assertEqual(
          fwd_usage(jp_fwd.constvars[0]), {block_spec_lib.Usage.SCALAR_PREFETCH}
      )
      self.assertEqual(fwd_usage(jp_fwd.invars[0]), set())
      self.assertEqual(
          fwd_usage(jp_fwd.invars[1]), {block_spec_lib.Usage.REGULAR}
      )


if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
