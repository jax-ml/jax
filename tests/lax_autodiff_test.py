# Copyright 2020 The JAX Authors.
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


import base64
import collections
from functools import partial
import itertools
import math
from unittest import SkipTest, skipIf

from absl.testing import absltest
from absl.testing import parameterized

import numpy as np

import jax
import jax.numpy as jnp
from jax import dtypes
from jax import lax
from jax._src import config
from jax._src import lax as lax_internal
from jax._src import test_util as jtu
from jax.test_util import check_grads

jax.config.parse_flags_with_absl()


compatible_shapes = [[(3,)],
                     [(), (3, 4), (3, 1), (1, 4)],
                     [(2, 3, 4), (2, 1, 4)]]


GradTestSpec = collections.namedtuple(
    "GradTestSpec",
    ["op", "nargs", "order", "rng_factory", "dtypes", "name", "tol"])
def grad_test_spec(op, nargs, order, rng_factory, dtypes, name=None, tol=None):
  return GradTestSpec(
      op, nargs, order, rng_factory, dtypes, name or op.__name__, tol)

float_dtypes = jtu.dtypes.all_floating
inexact_dtypes = jtu.dtypes.all_inexact
grad_float_dtypes = jtu.dtypes.floating
grad_complex_dtypes = jtu.dtypes.complex
grad_inexact_dtypes = jtu.dtypes.inexact

LAX_GRAD_OPS_WITH_OUT_DTYPE = [
    grad_test_spec(lax.mul, nargs=2, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_float_dtypes),
]

LAX_GRAD_OPS = [
    grad_test_spec(lax.neg, nargs=1, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_inexact_dtypes),
    grad_test_spec(lax.floor, nargs=1, order=2,
                   rng_factory=partial(jtu.rand_uniform, low=0.1, high=0.4),
                   dtypes=grad_float_dtypes),
    grad_test_spec(lax.ceil, nargs=1, order=2,
                   rng_factory=partial(jtu.rand_uniform, low=0.1, high=0.4),
                   dtypes=grad_float_dtypes),
    grad_test_spec(lax.round, nargs=1, order=2,
                   rng_factory=partial(jtu.rand_uniform, low=0.1, high=0.4),
                   dtypes=grad_float_dtypes),

    grad_test_spec(lax.exp, nargs=1, order=2, rng_factory=jtu.rand_small,
                   dtypes=grad_inexact_dtypes),
    grad_test_spec(lax.exp2, nargs=1, order=2, rng_factory=jtu.rand_small,
                   dtypes=grad_inexact_dtypes),
    grad_test_spec(lax.expm1, nargs=1, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_inexact_dtypes),
    grad_test_spec(lax.log, nargs=1, order=2, rng_factory=jtu.rand_positive,
                   dtypes=grad_inexact_dtypes),
    grad_test_spec(lax.log1p, nargs=1, order=2, rng_factory=jtu.rand_positive,
                   dtypes=grad_inexact_dtypes),
    grad_test_spec(lax.sinh, nargs=1, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_float_dtypes + [np.complex64], tol=1e-5),
    grad_test_spec(lax.cosh, nargs=1, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_inexact_dtypes, tol=1e-5),
    grad_test_spec(lax.tanh, nargs=1, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_inexact_dtypes, tol=2e-4),
    grad_test_spec(lax.sin, nargs=1, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_inexact_dtypes, tol={np.float32: 5e-1}),
    grad_test_spec(lax.cos, nargs=1, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_inexact_dtypes),
    grad_test_spec(lax.tan, nargs=1, order=2,
                   rng_factory=partial(jtu.rand_uniform, low=-1.3, high=1.3),
                   dtypes=grad_inexact_dtypes, tol=1e-3),
    grad_test_spec(lax.asin, nargs=1, order=2,
                   rng_factory=partial(jtu.rand_uniform, low=-1.3, high=1.3),
                   dtypes=grad_float_dtypes, tol=1e-3),
    grad_test_spec(lax.acos, nargs=1, order=2,
                   rng_factory=partial(jtu.rand_uniform, low=-1.3, high=1.3),
                   dtypes=grad_float_dtypes, tol=2e-2),
    # TODO(proteneer): atan2 input is already a representation of a
    # complex number. Need to think harder about what this even means
    # if each input itself is a complex number.
    grad_test_spec(lax.atan2, nargs=2, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_float_dtypes),

    grad_test_spec(lax.erf, nargs=1, order=2, rng_factory=jtu.rand_small,
                   dtypes=grad_float_dtypes),
    grad_test_spec(lax.erfc, nargs=1, order=2, rng_factory=jtu.rand_small,
                   dtypes=grad_float_dtypes),
    grad_test_spec(lax.erf_inv, nargs=1, order=2, rng_factory=jtu.rand_small,
                   dtypes=grad_float_dtypes),
    # grad_test_spec(lax.lgamma, nargs=1, order=2, rng_factory=jtu.rand_small,
    #                dtypes=grad_float_dtypes),  # TODO(mattjj): enable
    grad_test_spec(lax.bessel_i0e, nargs=1, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_float_dtypes),
    grad_test_spec(lax.bessel_i1e, nargs=1, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_float_dtypes),

    grad_test_spec(lax.real, nargs=1, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_complex_dtypes),
    grad_test_spec(lax.imag, nargs=1, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_complex_dtypes),
    grad_test_spec(lax.complex, nargs=2, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_float_dtypes),
    grad_test_spec(lax.conj, nargs=1, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_inexact_dtypes),
    grad_test_spec(lax.abs, nargs=1, order=2, rng_factory=jtu.rand_positive,
                   dtypes=grad_inexact_dtypes),
    grad_test_spec(lax.pow, nargs=2, order=2, rng_factory=jtu.rand_positive,
                   dtypes=grad_inexact_dtypes, tol={np.float32: 3e-1}),
    grad_test_spec(lax.sqrt, nargs=1, order=2, rng_factory=jtu.rand_positive,
                   dtypes=grad_float_dtypes),
    grad_test_spec(lax.sqrt, nargs=1, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_complex_dtypes),
    grad_test_spec(lax.rsqrt, nargs=1, order=2, rng_factory=jtu.rand_positive,
                   dtypes=grad_float_dtypes),
    grad_test_spec(lax.rsqrt, nargs=1, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_complex_dtypes, tol={np.float64: 2e-3}),
    grad_test_spec(lax.cbrt, nargs=1, order=2, rng_factory=jtu.rand_not_small,
                   dtypes=grad_float_dtypes, tol={np.float64: 5e-3}),
    grad_test_spec(lax.logistic, nargs=1, order=2,
                   rng_factory=jtu.rand_default,
                   dtypes=grad_inexact_dtypes),

    grad_test_spec(lax.add, nargs=2, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_inexact_dtypes),
    grad_test_spec(lax.sub, nargs=2, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_inexact_dtypes),
    grad_test_spec(lax.mul, nargs=2, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_inexact_dtypes),
    grad_test_spec(lax.fma, nargs=3, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_float_dtypes),
    grad_test_spec(lax.fmuladd, nargs=3, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_float_dtypes),
    grad_test_spec(lax.div, nargs=2, order=1, rng_factory=jtu.rand_not_small,
                   dtypes=grad_inexact_dtypes),

    grad_test_spec(lax.max, nargs=2, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_float_dtypes),
    grad_test_spec(lax.min, nargs=2, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_float_dtypes),
    grad_test_spec(lax.nextafter, nargs=2, order=1, rng_factory=jtu.rand_default,
                   dtypes=grad_float_dtypes),
    # TODO(mattjj): make some-equal checks more robust, enable second-order
    # grad_test_spec(lax.max, nargs=2, order=1, rng_factory=jtu.rand_some_equal,
    #                dtypes=grad_float_dtypes, name="MaxSomeEqual"),
    # grad_test_spec(lax.min, nargs=2, order=1, rng_factory=jtu.rand_some_equal,
    #                dtypes=grad_float_dtypes, name="MinSomeEqual"),
    grad_test_spec(lax.one_minus_square, nargs=1, order=2,
                   rng_factory=jtu.rand_default, dtypes=grad_inexact_dtypes),
    # For real inputs, avoid finite differences across the discontinuity at 0.
    grad_test_spec(lax.sign, nargs=1, order=2, rng_factory=jtu.rand_not_small,
                   dtypes=grad_float_dtypes),
    grad_test_spec(lax.sign, nargs=1, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_complex_dtypes),
    grad_test_spec(lax.sinpi, nargs=1, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_float_dtypes, tol={np.float32: 5e-1}),
    grad_test_spec(lax.cospi, nargs=1, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_float_dtypes, tol={np.float32: 5e-1}),
    grad_test_spec(lax.tanpi, nargs=1, order=2,
                   rng_factory=partial(jtu.rand_uniform, low=-0.4, high=0.4),
                   dtypes=grad_float_dtypes, tol=2e-3),
    grad_test_spec(lax.asinpi, nargs=1, order=2,
                   rng_factory=partial(jtu.rand_uniform, low=-1.3, high=1.3),
                   dtypes=grad_float_dtypes, tol=1e-3),
    grad_test_spec(lax.acospi, nargs=1, order=2,
                   rng_factory=partial(jtu.rand_uniform, low=-1.3, high=1.3),
                   dtypes=grad_float_dtypes, tol=2e-2),
    grad_test_spec(lax.atanpi, nargs=1, order=2, rng_factory=jtu.rand_small,
                   dtypes=grad_float_dtypes),
    grad_test_spec(lax.atan2pi, nargs=2, order=2, rng_factory=jtu.rand_default,
                   dtypes=grad_float_dtypes),
    grad_test_spec(lax.exp2m1, nargs=1, order=2, rng_factory=jtu.rand_small,
                   dtypes=grad_float_dtypes),
    grad_test_spec(lax.log2p1, nargs=1, order=2,
                   rng_factory=partial(jtu.rand_uniform, low=-0.8, high=4.0),
                   dtypes=grad_float_dtypes),
]

GradSpecialValuesTestSpec = collections.namedtuple(
    "GradSpecialValuesTestSpec", ["op", "values", "tol"])
def grad_special_values_test_spec(op, values, tol=None):
  return GradSpecialValuesTestSpec(op, values, tol)

LAX_GRAD_SPECIAL_VALUE_TESTS = [
    grad_special_values_test_spec(lax.sinh, [0.]),
    grad_special_values_test_spec(lax.cosh, [0.]),
    grad_special_values_test_spec(lax.tanh, [0., 1000.], tol=5e-3),
    grad_special_values_test_spec(lax.sin, [0., np.pi, np.pi/2., np.pi/4.]),
    grad_special_values_test_spec(lax.cos, [0., np.pi, np.pi/2., np.pi/4.]),
    grad_special_values_test_spec(lax.tan, [0.]),
    grad_special_values_test_spec(lax.asin, [0.]),
    grad_special_values_test_spec(lax.acos, [0.]),
    grad_special_values_test_spec(lax.atan, [0., 1000.]),
    grad_special_values_test_spec(lax.erf, [0., 10.]),
    grad_special_values_test_spec(lax.erfc, [0., 10.]),
    grad_special_values_test_spec(lax.sinpi, [0., 1., 0.5, 0.25]),
    grad_special_values_test_spec(lax.cospi, [0., 1., 0.5, 0.25]),
    grad_special_values_test_spec(lax.tanpi, [0., 0.25]),
    grad_special_values_test_spec(lax.asinpi, [0.]),
    grad_special_values_test_spec(lax.acospi, [0.]),
    grad_special_values_test_spec(lax.atanpi, [0., 1000.]),
    grad_special_values_test_spec(lax.exp2m1, [0.]),
    grad_special_values_test_spec(lax.log2p1, [0.]),
]


def check_grads_bilinear(f, args, order,
                         modes=("fwd", "rev"), atol=None, rtol=None):
  # Can use large eps to make up for numerical inaccuracies since the op is
  # bilinear (relying on the fact that we only check one arg at a time)
  lhs, rhs = args
  check_grads(lambda lhs: f(lhs, rhs), (lhs,), order,
              modes=modes, atol=atol, rtol=rtol, eps=1.)
  check_grads(lambda rhs: f(lhs, rhs), (rhs,), order,
              modes=modes, atol=atol, rtol=rtol, eps=1.)


class LaxAutodiffTest(jtu.JaxTestCase):

  @parameterized.parameters(itertools.chain.from_iterable(
    jtu.sample_product_testcases(
      [dict(op=rec.op, rng_factory=rec.rng_factory, order=rec.order, tol=rec.tol)],
      shapes=[
        shapes for shape_group in compatible_shapes
        for shapes in itertools.combinations_with_replacement(shape_group, rec.nargs)
      ],
      lhs_dtype=rec.dtypes,
      rhs_dtype=rec.dtypes,
      out_dtype=rec.dtypes,
    )
    for rec in LAX_GRAD_OPS_WITH_OUT_DTYPE
  ))
  def testOpGradOutDtype(self, op, rng_factory, shapes, lhs_dtype, rhs_dtype, out_dtype, order, tol):
    rng = rng_factory(self.rng())

    dtypes = [lhs_dtype, rhs_dtype]
    bits = min(jtu.num_float_bits(dtype) for dtype in [lhs_dtype, rhs_dtype, out_dtype])
    tol = jtu.join_tolerance(1.5e-1, tol) if bits == 32 else tol
    args = tuple(rng(shape, dtype) for shape, dtype in zip(shapes, dtypes))
    check_grads(partial(op, out_dtype=out_dtype), args, order, ["fwd", "rev"], tol, tol)

  @parameterized.parameters(itertools.chain.from_iterable(
    jtu.sample_product_testcases(
      [dict(op=rec.op, rng_factory=rec.rng_factory, order=rec.order, tol=rec.tol)],
      shapes=[
        shapes for shape_group in compatible_shapes
        for shapes in itertools.combinations_with_replacement(shape_group, rec.nargs)
      ],
      dtype=rec.dtypes,
    )
    for rec in LAX_GRAD_OPS
  ))
  def testOpGrad(self, op, rng_factory, shapes, dtype, order, tol):
    if op is lax.fma and not jtu.stablehlo_version_at_least("1.24.0"):
      raise SkipTest("fma requires StableHLO >= 1.24.0")
    rng = rng_factory(self.rng())
    if jtu.test_device_matches(["cpu", "gpu", "tpu"]):
      if op is lax.cosh and dtype == np.complex64:
        tol = 4e-1  # 2nd-order gradients are noisy on CPU, GPU, and TPU
    if jtu.test_device_matches(["tpu"]):
      if op is lax.pow:
        raise SkipTest("pow grad imprecise on tpu")
      if op is lax.cos:
        order = 1  # 2nd-order gradient is imprecise on TPU.
      if op is lax.sin:
        order = 1  # 2nd-order gradient is imprecise on TPUv5p.
      if op is lax.log:
        order = 1  # 2nd-order gradient is imprecise on TPU.

    tol = jtu.join_tolerance(1.5e-1, tol) if jtu.num_float_bits(dtype) == 32 else tol
    args = tuple(rng(shape, dtype) for shape in shapes)
    check_grads(op, args, order, ["fwd", "rev"], tol, tol)

  def testIntegerPowLinearizeEliminatesIntegerPow(self):
    x = np.float32(3.0)
    _, f_lin = jax.linearize(lambda x: 2 * x**0 + 3 * x**1 + 4 * x**2, x)
    jaxpr = jax.make_jaxpr(f_lin)(x)
    prims = [eqn.primitive for eqn in jaxpr.eqns]
    self.assertNotIn(lax.integer_pow_p, prims)

  @parameterized.parameters(itertools.chain.from_iterable(
    jtu.sample_product_testcases(
      [dict(op=rec.op, tol=rec.tol)],
      special_value=rec.values,
    )
    for rec in LAX_GRAD_SPECIAL_VALUE_TESTS
  ))
  def testOpGradSpecialValue(self, op, special_value, tol):
    if op in (lax.sinh, lax.cosh) and jtu.test_device_matches(["tpu"]):
      tol = {np.float32: 1e-2}
    check_grads(op, (special_value,), 2, ["fwd", "rev"], rtol=tol, atol=tol)

  @jtu.sample_product(
    from_dtype=inexact_dtypes,
    to_dtype=inexact_dtypes,
  )
  def testConvertElementTypeGrad(self, from_dtype, to_dtype):
    rng = jtu.rand_default(self.rng())
    tol = max(jtu.tolerance(to_dtype, jtu.default_gradient_tolerance),
              jtu.tolerance(from_dtype, jtu.default_gradient_tolerance))
    args = (rng((2, 3), from_dtype),)
    convert_element_type = lambda x: lax.convert_element_type(x, to_dtype)
    convert_element_type = jtu.ignore_warning(category=np.exceptions.ComplexWarning)(
      convert_element_type)
    check_grads(convert_element_type, args, 2, ["fwd", "rev"], tol, tol, eps=1.)

  @jtu.sample_product(
    shape=[(), (2, 3)],
    dtype=grad_float_dtypes,
  )
  def testClampGrad(self, shape, dtype):
    rng = jtu.rand_default(self.rng())
    operand = rng(shape, dtype)
    low = operand - dtype(10)
    high = operand + dtype(10)
    # Avoids points near the boundary where the gradient may be inaccurate.
    check_grads(lax.clamp, (operand, low, high), 2, ["fwd", "rev"], eps=1e-2)
    check_grads(lax.clamp, (low, operand, high), 2, ["fwd", "rev"], eps=1e-2)
    check_grads(lax.clamp, (low, high, operand), 2, ["fwd", "rev"], eps=1e-2)

  @jtu.sample_product(
    [dict(base_shape=base_shape, dim=dim)
      for base_shape in [(4,), (3, 4), (2, 3, 4)]
      for dim in range(len(base_shape))
    ],
    num_arrs=[3],
    dtype=float_dtypes,
  )
  def testConcatenateGrad(self, dim, base_shape, dtype, num_arrs):
    rng = jtu.rand_default(self.rng())
    shapes = [base_shape[:dim] + (size,) + base_shape[dim+1:]
              for size, _ in zip(itertools.cycle([3, 1, 4]), range(num_arrs))]
    operands = tuple(rng(shape, dtype) for shape in shapes)
    concatenate = lambda *args: lax.concatenate(args, dim)
    check_grads(concatenate, operands, 2, ["fwd", "rev"], eps=1.)

  @jtu.sample_product(
    [dict(base_shape=base_shape, axis=axis)
      for base_shape in [(4,), (3, 4), (2, 3, 4)]
      for axis in range(len(base_shape))
    ],
    num_pieces=range(3),
    dtype=float_dtypes,
  )
  def testSplitGrad(self, axis, base_shape, dtype, num_pieces):
    sizes = jtu.rand_int(self.rng(), 5)((num_pieces + 1,), np.int64)
    shape = list(base_shape)
    shape[axis] = np.sum(sizes)
    rng = jtu.rand_default(self.rng())
    operands = (rng(shape, dtype),)
    split = lambda x: lax.split(x, sizes, axis)
    check_grads(split, operands, 2, ["fwd", "rev"], eps=1.)


  @jtu.sample_product(
    [dict(lhs_shape=lhs_shape, rhs_shape=rhs_shape, strides=strides)
       for lhs_shape, rhs_shape, all_strides in itertools.chain(
           [((b, i, 3, 4), (j, i, 1, 2), [(1, 1), (1, 2), (2, 1)])
            for b, i, j in itertools.product([2, 3], repeat=3)],
           [((4, 2, 1), (3, 2, 1), [(1,)])])
       for strides in all_strides
    ],
    dtype=float_dtypes,
    padding=["VALID", "SAME"],
  )
  def testConvGrad(self, lhs_shape, rhs_shape, dtype, strides, padding):
    rng = jtu.rand_small(self.rng())
    lhs = rng(lhs_shape, dtype)
    rhs = rng(rhs_shape, dtype)
    conv = partial(lax.conv, window_strides=strides, padding=padding,
                   precision=lax.Precision.HIGHEST)
    check_grads_bilinear(conv, (lhs, rhs), order=2, modes=["fwd", "rev"],
                         atol=1e-2, rtol=1e-2)

  @jtu.sample_product(
    [dict(lhs_shape=lhs_shape, rhs_shape=rhs_shape, strides=strides,
          padding=padding, lhs_dil=lhs_dil, rhs_dil=rhs_dil)
       for lhs_shape, rhs_shape, all_strides, all_pads, lhs_dils, rhs_dils in
        itertools.chain(
           [((b, i, 3, 4), (j, i, 1, 2), [(1, 1), (1, 2), (2, 1)],
             [((0, 0), (0, 0)), ((-1, 0), (0, -1)), ((1, 0), (0, 1))],
             [(1, 1), (2, 1)], [(1, 1)])
            for b, i, j in itertools.product([2, 3], repeat=3)],
           [((4, 2, 1), (3, 2, 1), [(1,)], [((1, 1),), ((0, 0),)],
             [(1,), (2,)], [(1,), (2,)])])
       for strides in all_strides
       for rhs_dil in rhs_dils
       for lhs_dil in lhs_dils
       for padding in all_pads
    ],
    dtype=float_dtypes,
  )
  def testConvWithGeneralPaddingGrad(self, lhs_shape, rhs_shape, dtype, strides,
                                     padding, lhs_dil, rhs_dil):
    rng = jtu.rand_small(self.rng())
    lhs = rng(lhs_shape, dtype)
    rhs = rng(rhs_shape, dtype)
    conv = partial(lax.conv_with_general_padding, window_strides=strides,
                   padding=padding, lhs_dilation=lhs_dil, rhs_dilation=rhs_dil,
                   precision=lax.Precision.HIGHEST)
    check_grads_bilinear(conv, (lhs, rhs), order=2, modes=["fwd", "rev"],
                         atol=1e-2, rtol=1e-2)

  @jtu.sample_product(
    [dict(lhs_shape=lhs_shape, rhs_shape=rhs_shape, strides=strides,
          padding=padding, lhs_dil=lhs_dil, rhs_dil=rhs_dil,
          feature_group_count=feature_group_count,
          batch_group_count=batch_group_count)
      for batch_group_count, feature_group_count in ([(1, 1), (2, 1), (1, 2)])
      for lhs_shapes, rhs_shape, all_strides, lhs_dils, rhs_dils in [
          ([(b * batch_group_count, i * feature_group_count, 6, 7),
            (b * batch_group_count, i * feature_group_count, 0, 4)],  # lhs_shape
           (j * batch_group_count * feature_group_count, i, 1, 2),  # rhs_shape
           [(1, 1), (1, 2), (2, 1)],  # strides
           [(1, 1), (2, 1)],  # lhs_dils
           [(1, 1), (2, 2)])  # rhs_dils
          for b, i, j in itertools.product([1, 2], repeat=3)]
      for lhs_shape in lhs_shapes
      for strides in all_strides
      for rhs_dil in rhs_dils
      for lhs_dil in lhs_dils
      for padding in ([((0, 0), (0, 0)), ((1, 0), (0, 1))] +
                     ([((0, -1), (0, 0))] if lhs_shape[2] != 0 else []))
    ],
    [dict(dimension_numbers=dim_nums, perms=perms)
      for dim_nums, perms in [
        (("NCHW", "OIHW", "NCHW"), ([0, 1, 2, 3], [0, 1, 2, 3])),
        (("NHWC", "HWIO", "NHWC"), ([0, 2, 3, 1], [2, 3, 1, 0])),
        (("NHWC", "OIHW", "NCHW"), ([0, 2, 3, 1], [0, 1, 2, 3]))]
    ],
    dtype=grad_inexact_dtypes,
  )
  def testConvGeneralDilatedGrad(self, lhs_shape, rhs_shape, dtype, strides,
                                 padding, lhs_dil, rhs_dil, dimension_numbers,
                                 perms, feature_group_count, batch_group_count):
    if dtype == np.float16:
      raise SkipTest("float16 numerical issues")  # TODO(mattjj): resolve

    rng = jtu.rand_default(self.rng())
    tol = {dtypes.bfloat16: 1e-0, np.float16: 5e-1, np.float32: 1e-3}

    # permute shapes to match dim_spec, scale by feature_group_count
    lhs_perm, rhs_perm = perms
    lhs_shape = list(np.take(lhs_shape, lhs_perm))
    rhs_shape = list(np.take(rhs_shape, rhs_perm))

    lhs = rng(lhs_shape, dtype)
    rhs = rng(rhs_shape, dtype)
    conv = partial(lax.conv_general_dilated, window_strides=strides,
                   padding=padding, lhs_dilation=lhs_dil, rhs_dilation=rhs_dil,
                   dimension_numbers=dimension_numbers,
                   feature_group_count=feature_group_count,
                   batch_group_count=batch_group_count,
                   precision=lax.Precision.HIGHEST)
    check_grads_bilinear(conv, (lhs, rhs), order=2, modes=["fwd", "rev"],
                         atol=tol, rtol=tol)

  @jtu.sample_product(
    lhs_shape=[(2,), (3, 2)],
    rhs_shape=[(2,), (2, 4)],
    dtype=float_dtypes,
  )
  def testDotGrad(self, lhs_shape, rhs_shape, dtype):
    rng = jtu.rand_default(self.rng())
    tol = {np.float16: 1e-1, np.float32: 1e-4}
    lhs = rng(lhs_shape, dtype)
    rhs = rng(rhs_shape, dtype)
    dot = partial(lax.dot, precision=lax.Precision.HIGHEST)
    check_grads_bilinear(dot, (lhs, rhs), order=2, modes=["fwd", "rev"],
                         atol=tol, rtol=tol)
    # check that precision config is preserved
    result, pullback = jax.vjp(dot, lhs, rhs)
    s = str(jax.make_jaxpr(pullback)(result))
    assert "Precision.HIGHEST" in s

  @jtu.sample_product(
    [dict(lhs_shape=lhs_shape, rhs_shape=rhs_shape,
          dimension_numbers=dimension_numbers)
      for lhs_shape, rhs_shape, dimension_numbers in [
          ((3, 2), (2, 4), (([1], [0]), ([], []))),
          ((3, 5), (2, 5), (([1], [1]), ([], []))),
          ((5, 3), (5, 2), (([0], [0]), ([], []))),
          ((3, 3, 2), (3, 2, 4), (([2], [1]), ([0], [0]))),
          ((3, 5, 2), (2, 4, 5), (([2], [0]), ([1], [2]))),
          ((7, 3, 5, 2), (2, 2, 4, 5), (([3], [0]), ([2], [3]))),
      ]
    ],
    dtype=float_dtypes,
  )
  def testDotGeneralContractAndBatchGrads(self, lhs_shape, rhs_shape, dtype,
                                          dimension_numbers):
    rng = jtu.rand_small(self.rng())
    lhs = rng(lhs_shape, dtype)
    rhs = rng(rhs_shape, dtype)
    dot_general = partial(lax.dot_general, dimension_numbers=dimension_numbers,
                          precision=lax.Precision.HIGHEST)
    atol = {np.float16: 5E-2} if jtu.test_device_matches(['tpu']) else None
    check_grads_bilinear(dot_general, (lhs, rhs), order=2,
                         modes=["fwd", "rev"], atol=atol)
    # check that precision config is preserved
    result, pullback = jax.vjp(dot_general, lhs, rhs)
    s = str(jax.make_jaxpr(pullback)(result))
    assert "Precision.HIGHEST" in s

  @parameterized.parameters(
      ((lax.Precision.DEFAULT, lax.Precision.HIGHEST),
       (lax.Precision.HIGHEST, lax.Precision.DEFAULT)),
      (lax.DotAlgorithm(jnp.bfloat16, np.float32, np.float32, 1, 3, 3),
       lax.DotAlgorithm(np.float32, jnp.bfloat16, np.float32, 3, 1, 3)),
  )
  def testDotGeneralAsymmetricPrecisionTranspose(self, fwd, rev):
    x = jax.ShapeDtypeStruct((2, 3), jnp.float32)
    y = jax.ShapeDtypeStruct((3, 4), jnp.float32)
    g = jax.ShapeDtypeStruct((2, 4), jnp.float32)
    dims = (((1,), (0,)), ((), ()))
    def vjp_both(x, y, g):
      _, pb = jax.vjp(
          lambda a, b: lax.dot_general(a, b, dims, precision=fwd), x, y)
      return pb(g)
    jaxpr = jax.make_jaxpr(vjp_both)(x, y, g)
    xv, yv, gv = jaxpr.jaxpr.invars
    by_invars = {tuple(e.invars): e.params['precision']
                 for e in jaxpr.eqns if e.primitive.name == 'dot_general'}
    self.assertEqual(by_invars, {(xv, yv): fwd, (gv, yv): fwd, (gv, xv): rev})

  def testDotPreferredElementType(self):
    # https://github.com/jax-ml/jax/issues/10818
    x = jax.numpy.ones((), jax.numpy.float16)
    def f(x):
      return jax.lax.dot_general(x, x, (((), ()), ((), ())),
                                 preferred_element_type=jax.numpy.float32)
    jax.jacrev(f)(x)  # don't crash!

  def testConvPreferredElementType(self):
    # Regression test for https://github.com/jax-ml/jax/issues/31592
    x = jax.numpy.ones((1, 8, 4), dtype=jax.numpy.bfloat16)
    w = jax.numpy.ones((3, 4, 8), dtype=jax.numpy.bfloat16)

    def f(x, w):
      return jax.lax.conv_general_dilated(
          x, w, window_strides=(1,), padding="VALID",
          rhs_dilation=(1,), dimension_numbers=("NLC", "LIO", "NLC"),
          preferred_element_type=jax.numpy.float32,
      ).sum()

    jax.grad(f, argnums=(0, 1))(x, w)  # don't crash!

  @jtu.sample_product(
    shape=[(), (2, 3)],
    dtype=float_dtypes,
    broadcast_sizes=[(), (2,), (1, 2)],
  )
  def testBroadcastGrad(self, shape, dtype, broadcast_sizes):
    rng = jtu.rand_default(self.rng())
    args = (rng(shape, dtype),)
    broadcast = lambda x: lax.broadcast(x, broadcast_sizes)
    check_grads(broadcast, args, 2, ["fwd", "rev"], eps=1.)

  @jtu.sample_product(
    [dict(inshape=inshape, outshape=outshape, dimensions=broadcast_dimensions)
      for inshape, outshape, broadcast_dimensions in [
          ([2], [2, 2], [0]),
          ([2], [2, 2], [1]),
          ([2], [2, 3], [0]),
          ([], [2, 3], []),
      ]
    ],
    dtype=float_dtypes,
  )
  def testBroadcastInDimGrad(self, inshape, dtype, outshape, dimensions):
    rng = jtu.rand_default(self.rng())
    operand = rng(inshape, dtype)
    broadcast_in_dim = lambda x: lax.broadcast_in_dim(x, outshape, dimensions)
    check_grads(broadcast_in_dim, (operand,), 2, ["fwd", "rev"], eps=1.)

  @jtu.sample_product(
    [dict(arg_shape=arg_shape, out_shape=out_shape, permutation=permutation)
      for arg_shape, out_shape, permutation in [
          [(3, 4), (12,), None],
          [(2, 1, 4), (8,), None],
          [(2, 2, 4), (2, 8), None],
          [(3, 4), (12,), (0, 1)],
          [(3, 4), (12,), (1, 0)],
          [(2, 1, 4), (8,), (0, 2, 1)],
          [(2, 1, 4), (8,), (2, 0, 1)],
          [(2, 2, 4), (2, 8), (0, 2, 1)],
          [(2, 2, 4), (2, 8), (2, 0, 1)],
      ]
    ],
    dtype=float_dtypes,
  )
  def testReshapeGrad(self, arg_shape, out_shape, permutation, dtype):
    rng = jtu.rand_default(self.rng())
    operand = rng(arg_shape, dtype)
    reshape = lambda x: lax.reshape(x, out_shape, permutation)
    check_grads(reshape, (operand,), 2, ["fwd", "rev"], eps=1.)

  @jtu.sample_product(
    [dict(shape=shape, pads=pads)
      for shape, paddings in [
        [(), [()]],
        ((2, 3), [[(1, 2, 1), (0, 1, 0)], [(-1, 0, 0), (-1, 0, 2)]]),
      ]
      for pads in paddings
    ],
    dtype=float_dtypes,
  )
  def testPadGrad(self, shape, dtype, pads):
    rng = jtu.rand_small(self.rng())
    operand = rng(shape, dtype)
    pad = lambda operand: lax.pad(operand, np.array(0, dtype), pads)
    check_grads(pad, (operand,), 2, ["fwd", "rev"], eps=1.)

    operand = rng(shape, dtype)
    padding_value = np.array(0., dtype)
    pad = lambda operand, padding_value: lax.pad(operand, padding_value, pads)
    check_grads(pad, (operand, padding_value), 2, ["fwd", "rev"], eps=1.)

  def testReverseGrad(self):
    rev = lambda operand: lax.rev(operand, dimensions)

    dimensions = [0]
    check_grads(rev, (np.array([3., 2., 1.]),), 2)

    dimensions = [0, 1]
    check_grads(rev, (np.array([[6., 5., 4.], [3., 2., 1.]]),), 2,
                rtol={np.float32: 3e-3})

  def testPowSecondDerivative(self):
    # https://github.com/jax-ml/jax/issues/12033
    x, y = 4.0, 0.0
    expected = ((0.0, 1/x), (1/x, np.log(x) ** 2))

    with self.subTest("jacfwd"):
      result_fwd = jax.jacfwd(jax.jacfwd(lax.pow, (0, 1)), (0, 1))(x, y)
      self.assertAllClose(result_fwd, expected)

    with self.subTest("jacrev"):
      result_rev = jax.jacrev(jax.jacrev(lax.pow, (0, 1)), (0, 1))(x, y)
      self.assertAllClose(result_rev, expected)

    with self.subTest("zero to the zero"):
      result = jax.grad(lax.pow)(0.0, 0.0)
      # TODO(jakevdp) special-case zero in a way that doesn't break other cases
      # See https://github.com/jax-ml/jax/pull/12041#issuecomment-1222766191
      # self.assertEqual(result, 0.0)
      self.assertAllClose(result, np.nan)

  def testPowIntPowerAtZero(self):
    # https://github.com/jax-ml/jax/issues/14397
    ans = jax.grad(jax.jit(lambda x, n: x ** n))(0., 0)
    self.assertAllClose(ans, 0., check_dtypes=False)

  @jax.numpy_dtype_promotion('standard')  # This test explicitly exercises mixed type promotion
  def testPowIntPowerAtZero2(self):
    # https://github.com/jax-ml/jax/issues/17995
    a = lambda z: jax.numpy.sum(z**jax.numpy.arange(0, 2, dtype=int))
    b = lambda z: jax.numpy.sum(z**jax.numpy.arange(0, 2, dtype=float))
    c = lambda z: 1 + z
    d = lambda z: z ** 0 + z
    e = lambda z: z ** 0. + z

    self.assertAllClose(jax.grad(a)(3.14), 1., check_dtypes=False)
    self.assertAllClose(jax.grad(b)(3.14), 1., check_dtypes=False)
    self.assertAllClose(jax.grad(c)(3.14), 1., check_dtypes=False)
    self.assertAllClose(jax.grad(d)(3.14), 1., check_dtypes=False)
    self.assertAllClose(jax.grad(e)(3.14), 1., check_dtypes=False)

  @jtu.sample_product(
    [dict(arg_shape=arg_shape, pred_shape=pred_shape)
      for arg_shape in [(), (3,), (2, 3)]
      for pred_shape in ([(), arg_shape] if arg_shape else [()])
    ],
    dtype=float_dtypes,
  )
  def testSelectGrad(self, pred_shape, arg_shape, dtype):
    rng = jtu.rand_default(self.rng())
    pred = rng(pred_shape, np.bool_)
    on_true = rng(arg_shape, dtype)
    on_false = rng(arg_shape, dtype)
    select = lambda on_true, on_false: lax.select(pred, on_true, on_false)
    check_grads(select, (on_true, on_false), 2, ["fwd", "rev"], eps=1.)

  @jtu.sample_product(
      [
          dict(arg_shape=arg_shape, pred_shape=pred_shape)
          for arg_shape in [(), (3,), (2, 3)]
          for pred_shape in ([(), arg_shape] if arg_shape else [()])
      ],
      [
          dict(pred_dtype=pred_dtype, num_args=num_args)
          for (pred_dtype, num_args) in (
              list(
                  itertools.product(
                      [np.dtype(np.bool_), np.dtype(np.int32), np.dtype(np.uint32)],
                      [1, 2],
                  )
              )
              + [(np.dtype(np.int32), 6), (np.dtype(np.uint32), 6)]
          )
      ],
      dtype=float_dtypes,
  )
  def testSelectNGrad(self, pred_dtype, pred_shape, arg_shape, dtype, num_args):
    # Regression test for https://github.com/jax-ml/jax/issues/10993:
    # select_n clamps out-of-range integer `which` indices to
    # [0, len(cases) - 1] (matching np.choose(..., mode='clip')), so its
    # transpose rule must also clamp `which` rather than dropping cotangents for
    # out-of-range indices, and must handle len(cases) == 1 with boolean `which`.
    if pred_dtype == np.bool_:
      pred_rng = jtu.rand_default(self.rng())
    elif np.issubdtype(pred_dtype, np.signedinteger):
      pred_rng = jtu.rand_int(self.rng(), low=-1, high=num_args + 1)
    else:
      pred_rng = jtu.rand_int(self.rng(), low=0, high=num_args + 2)
    rng = jtu.rand_default(self.rng())
    pred = pred_rng(pred_shape, pred_dtype)
    args = [rng(arg_shape, dtype) for _ in range(num_args)]
    select_n = lambda *xs: lax.select_n(pred, *xs)
    check_grads(select_n, args, 2, ["fwd", "rev"], eps=1.)

  @jtu.sample_product(
    [dict(shape=shape, starts=start_indices, limits=limit_indices,
          strides=strides)
      for shape, start_indices, limit_indices, strides in [
        [(3,), (1,), (2,), None],
        [(7,), (4,), (7,), None],
        [(5,), (1,), (5,), (2,)],
        [(8,), (1,), (6,), (2,)],
        [(5, 3), (1, 1), (3, 2), None],
        [(5, 3), (1, 1), (3, 1), None],
        [(7, 5, 3), (4, 0, 1), (7, 1, 3), None],
        [(5, 3), (1, 1), (2, 1), (1, 1)],
        [(5, 3), (1, 1), (5, 3), (2, 1)],
        [(3, 3, 5), (0, 2, 0), (3, 2, 5), (1, 2, 1)]
      ]
    ],
    dtype=float_dtypes,
  )
  def testSliceGrad(self, shape, dtype, starts, limits, strides):
    rng = jtu.rand_default(self.rng())
    operand = rng(shape, dtype)
    slice = lambda x: lax.slice(x, starts, limits, strides)
    check_grads(slice, (operand,), 2, ["fwd", "rev"], eps=1.)

  @jtu.sample_product(
    [dict(shape=shape, start_indices=start_indices, size_indices=size_indices)
      for shape, start_indices, size_indices in [
        [(3,), (1,), (1,)],
        [(5, 3), (1, 1), (3, 1)],
        [(7, 5, 3), (4, 1, 0), (2, 0, 1)],
      ]
    ],
    dtype=float_dtypes,
  )
  def testDynamicSliceGrad(self, shape, dtype, start_indices, size_indices):
    rng = jtu.rand_default(self.rng())
    operand = rng(shape, dtype)
    dynamic_slice = lambda x: lax.dynamic_slice(x, start_indices, size_indices)
    check_grads(dynamic_slice, (operand,), 2, ["fwd", "rev"], eps=1.)

  @jtu.sample_product(
    [dict(shape=shape, start_indices=start_indices, update_shape=update_shape)
      for shape, start_indices, update_shape in [
        [(3,), (1,), (1,)],
        [(5, 3), (1, 1), (3, 1)],
        [(7, 5, 3), (4, 1, 0), (2, 0, 1)],
      ]
    ],
    dtype=float_dtypes,
  )
  def testDynamicUpdateSliceGrad(self, shape, dtype, start_indices,
                                 update_shape):
    rng = jtu.rand_default(self.rng())
    operand = rng(shape, dtype)
    update = rng(update_shape, dtype)
    start_indices = np.array(start_indices)

    dus = lambda x, y: lax.dynamic_update_slice(x, y, start_indices)
    check_grads(dus, (operand, update), 2, ["fwd", "rev"], eps=1.)

    dus = lambda x: lax.dynamic_update_slice(x, update, start_indices)
    check_grads(dus, (operand,), 2, ["fwd", "rev"], eps=1.)

    dus = lambda y: lax.dynamic_update_slice(operand, y, start_indices)
    check_grads(dus, (update,), 2, ["fwd", "rev"], eps=1.)

  def testDynamicSliceValueAndGrad(self):
    # Regression test for https://github.com/jax-ml/jax/issues/10984
    # Issue arose due to an out-of-range negative index.
    rng = jtu.rand_default(self.rng())
    shape = (5, 5)
    axis = 0
    index = -(shape[axis] + 3)
    def f(x):
      return lax.dynamic_index_in_dim(x, index, axis).sum()
    x = rng(shape, np.float32)

    result1 = f(x)
    result2, _ = jax.value_and_grad(f, 0)(x)
    self.assertAllClose(result1, result2)

  def testDynamicUpdateSliceValueAndGrad(self):
    # Regression test for https://github.com/jax-ml/jax/issues/10984
    # Issue arose due to an out-of-range negative index.
    rng = jtu.rand_default(self.rng())
    shape = (5, 5)
    axis = 0
    index = -(shape[axis] + 3)
    def f(x, y):
      return lax.dynamic_update_index_in_dim(x, y, index, axis).sum()
    x = rng(shape, np.float32)
    y = rng([1 for s in shape], np.float32)

    result1 = f(x, y)
    result2, _ = jax.value_and_grad(f, 0)(x, y)
    self.assertAllClose(result1, result2)

  def testGradOfVmapOfDynamicSlice(self):
    # Regression test for https://github.com/jax-ml/jax/issues/34228.
    def f(x, i):
      return jax.lax.dynamic_index_in_dim(x, i, axis=0, keepdims=False)

    x = jax.numpy.array([1.0])
    i = jax.numpy.array([1])  # out-of-bound index
    expected = jax.numpy.array([[1.0]])

    self.assertArraysEqual(jax.jacrev(f)(x, i[0]), expected[0, 0])
    self.assertArraysEqual(jax.jacrev(jax.vmap(f, (None, 0)))(x, i), expected)

  @jtu.sample_product(
    [dict(shape=shape, perm=perm)
      for shape, perm in [
        [(3, 4), (1, 0)],
        [(3, 4), (0, 1)],
        [(3, 4, 5), (2, 1, 0)],
        [(3, 4, 5), (1, 0, 2)],
      ]
    ],
    dtype=float_dtypes,
  )
  def testTransposeGrad(self, shape, dtype, perm):
    rng = jtu.rand_default(self.rng())
    operand = rng(shape, dtype)
    transpose = lambda x: lax.transpose(x, perm)
    check_grads(transpose, (operand,), 2, ["fwd", "rev"], eps=1.)

  @jtu.sample_product(
    [dict(init_val=init_val, op=op, dtype=dtype, rng_factory=rng_factory)
      for init_val, op, dtypes, rng_factory in [
          (0, lax.add, float_dtypes + jtu.dtypes.complex, jtu.rand_default),
          (-np.inf, lax.max, grad_inexact_dtypes, jtu.rand_unique_int),
          (np.inf, lax.min, grad_inexact_dtypes, jtu.rand_unique_int),
          (1, lax.mul, grad_float_dtypes, partial(jtu.rand_default, scale=1)),
      ]
      for dtype in dtypes
    ],
    [dict(shape=shape, dims=dims)
      for shape, dims in [
          [(), ()],
          [(3, 4, 5), ()],
          [(3, 4, 5), (0,)],
          [(3, 4, 5), (1, 2)],
          [(3, 4, 5), (0, 2)],
          [(3, 4, 5), (0, 1, 2)],
          [(3, 1), (1,)],
          [(3, 0, 5), (1,)],
      ]
    ],
  )
  def testReduceGrad(self, op, init_val, shape, dtype, dims, rng_factory):
    rng = rng_factory(self.rng())
    if jtu.test_device_matches(["tpu"]) and op is lax.mul:
      raise SkipTest("unimplemented case")
    tol = {dtypes.bfloat16: 2e-1, np.float16: 1e-1, np.float32: 1e-1,
           np.float64: 1e-3, np.complex64: 1e-1}
    operand = rng(shape, dtype)
    init_val = np.asarray(init_val, dtype=dtype)
    reduce = lambda operand: lax.reduce(operand, init_val, op, dims)
    eps = (1.0 if dtypes.finfo(dtype).bits == 16 and op is lax.add else
           1e-1 if dtype == dtypes.bfloat16 else
           1e-2 if dtypes.finfo(dtype).bits == 32 else None)
    if op not in (lax.max, lax.min) or all(d > 0 for d in shape):
      check_grads(reduce, (operand,), 2, ["fwd", "rev"], tol, tol, eps)

  @jtu.sample_product(
    [dict(shape=shape, dims=dims)
      for shape, dims in [
          [(3, 4, 5), ()],
          [(3, 4, 5), (0,)],
          [(3, 4, 5), (1, 2)],
          [(3, 4, 5), (0, 2)],
          [(3, 4, 5), (0, 1, 2)],
          [(3, 1), (1,)],
          [(3, 0, 5), (1,)],
      ]
    ],
    dtype=grad_float_dtypes,
  )
  def testReducePairGrad(self, shape, dtype, dims):
    rng = jtu.rand_default(self.rng(), scale=1)
    tol = {np.float32: 1e-2, np.float64: 1e-4}
    operands = (rng(shape, dtype), rng(shape, dtype))
    init_vals = (np.array(0, dtype), np.array(1, dtype))
    def op(xs, ys):
      return (xs[0] + ys[0], xs[1] * ys[1])
    reduce = lambda xs, ys: lax.reduce((xs, ys), init_vals, op, dims)
    check_grads(reduce, operands, 2, ["fwd", "rev"], tol, tol)

  @jtu.sample_product(
    [dict(init_val=init_val, op=op, dtype=dtype, rng_factory=rng_factory,
          shape=shape, dims=dims, strides=strides, padding=padding,
          base_dilation=base_dilation, window_dilation=window_dilation)
      for init_val, op, dtypes, rng_factory in [
          (0, lax.add, grad_float_dtypes, jtu.rand_small),
          (-np.inf, lax.max, grad_float_dtypes, jtu.rand_unique_int),
          (np.inf, lax.min, grad_float_dtypes, jtu.rand_unique_int),
      ]
      for dtype in dtypes
      for shape, dims, strides, padding, base_dilation, window_dilation in (
        itertools.chain(
          itertools.product(
            [(4, 6)],
            [(2, 1), (1, 2)],
            [(1, 1), (2, 1), (1, 2)],
            ["VALID", "SAME", [(0, 3), (1, 2)]],
            [(1, 1)] + ([(2, 3)]),
            [(1, 1)] + ([(1, 2)] if op is lax.add else [])),
          itertools.product(
            [(3, 2, 4, 6)],
            [(1, 1, 2, 1), (2, 1, 2, 1)],
            [(1, 2, 2, 1), (1, 1, 1, 1)],
            ["VALID", "SAME", [(0, 1), (1, 0), (2, 3), (0, 2)]],
            [(1, 1, 1, 1)] + ([(2, 1, 3, 2)]),
            [(1, 1, 1, 1)] + ([(1, 2, 2, 1)] if op is lax.add else []))))
    ],
  )
  @jtu.ignore_warning(category=UserWarning,
                      message="Using reduced precision for gradient.*")
  def testReduceWindowGrad(
      self, op, init_val, dtype, shape, dims, strides,
      padding, base_dilation, window_dilation, rng_factory):
    rng = rng_factory(self.rng())
    init_val = np.asarray(init_val, dtype=dtype)

    gradient_order = 3
    # We need this conditional and the corresponding loop logic to be in the
    # test method, rather than at the parameterized test level, because it
    # depends on FLAGS for the device under test.
    # TODO(b/31565929): enable when fixed.
    if jtu.test_device_matches(["tpu"]) and op is not lax.add:
      if (len(shape) != 4 or dims != (1, 1, 2, 1)
          or not isinstance(padding, str)):
        raise SkipTest("Only R4 SelectAndScatter implemented on TPU")

    def fun(operand):
      return lax.reduce_window(operand, init_val, op, dims, strides, padding,
                               base_dilation, window_dilation)

    operand = rng(shape, dtype)
    if op is lax.add:
      eps = 1.
      tol = None
    else:
      # this test can fail if there are duplicates in operand
      self.assertEqual(np.unique(operand).size, operand.size,
                       msg="test requires operand elements to be unique.")
      eps = 1e-2
      tol = {np.float16: 1e-1, np.float32: 6e-2, np.float64: 6e-2}
    check_grads(fun, (operand,), gradient_order, ["fwd", "rev"], tol, tol,
                eps)

  @jtu.sample_product(
    [dict(init_val=init_val, op=op, shape=shape, dims=dims, strides=strides,
          padding=padding, base_dilation=base_dilation,
          window_dilation=window_dilation)
      # Custom computations take the generic reduce_window path rather than
      # the reduce_window_{sum,max,min} primitives.
      for init_val, op in [
          (0, lambda x, y: x + y),
          (1, lambda x, y: x * y),
      ]
      for shape, dims, strides, padding, base_dilation, window_dilation in (
        itertools.chain(
          itertools.product(
            [(4, 6)],
            [(2, 1), (1, 2)],
            [(1, 1), (2, 1), (1, 2)],
            ["VALID", "SAME", [(0, 3), (1, 2)]],
            [(1, 1), (2, 3)],
            [(1, 1), (1, 2)]),
          itertools.product(
            [(3, 2, 4, 6)],
            [(1, 1, 2, 1), (2, 1, 2, 1)],
            [(1, 2, 2, 1), (1, 1, 1, 1)],
            ["VALID", "SAME", [(0, 1), (1, 0), (2, 3), (0, 2)]],
            [(1, 1, 1, 1), (2, 1, 3, 2)],
            [(1, 1, 1, 1), (1, 2, 2, 1)])))
    ],
    dtype=grad_float_dtypes,
  )
  @jtu.skip_on_devices('cuda') # jax.lax.mul has an XLA bug on CUDA GPU b/339071103
  @jtu.skip_on_devices('tpu') # b/39342488
  def testReduceWindowGeneralGrad(
      self, op, init_val, dtype, shape, dims, strides, padding, base_dilation,
      window_dilation):
    # Values in [-1, 1] keep windowed products small, so the numerical
    # derivatives that check_grads compares against stay accurate.
    rng = jtu.rand_uniform(self.rng(), low=-1, high=1)
    tol = {np.float32: 6e-2, np.float64: 1e-4}
    init_val = np.asarray(init_val, dtype=dtype)

    def fun(operand):
      return lax.reduce_window(operand, init_val, op, dims, strides, padding,
                               base_dilation, window_dilation)

    operand = rng(shape, dtype)
    check_grads(fun, (operand,), 2, ["fwd", "rev"], tol, tol)

  @jtu.sample_product(dtype=grad_float_dtypes)
  @jtu.skip_on_devices('cuda') # jax.lax.mul has an XLA bug on CUDA GPU b/339071103
  @jtu.skip_on_devices('tpu') # b/39342488
  def testReduceWindowPairGrad(self, dtype):
    rng = jtu.rand_default(self.rng(), scale=1)
    tol = {np.float32: 1e-2, np.float64: 1e-4}
    operands = (rng((4, 6), dtype), rng((4, 6), dtype))
    init_vals = (np.array(0, dtype), np.array(1, dtype))
    def op(xs, ys):
      return (xs[0] + ys[0], xs[1] * ys[1])
    reduce_window = lambda xs, ys: lax.reduce_window(
        (xs, ys), init_vals, op, (2, 2), (1, 2), "SAME")
    check_grads(reduce_window, operands, 2, ["fwd", "rev"], tol, tol)

  def testReduceWindowGradWithConstantOperand(self):
    # Regression test for https://github.com/jax-ml/jax/issues/32548: an operand
    # with a symbolic zero tangent (here, the constant indices of a windowed
    # argmax) must not break the JVP or the gradient.
    x = jnp.array([3., 1., 4., 1.5, 5., 9.], np.float32)
    indices = jnp.arange(6, dtype=np.int32)

    def argmax_reducer(a, b):
      (a_val, a_idx), (b_val, b_idx) = a, b
      pick_a = a_val >= b_val
      return (lax.select(pick_a, a_val, b_val),
              lax.select(pick_a, a_idx, b_idx))

    def windowed_max(x):
      values, idx = lax.reduce_window(
          (x, indices), (np.float32(-np.inf), np.int32(-1)), argmax_reducer,
          (2,), (1,), "VALID")
      return values, idx

    values, idx = windowed_max(x)
    self.assertArraysEqual(values, np.array([3., 4., 4., 5., 9.], np.float32))
    self.assertArraysEqual(idx, np.array([0, 2, 2, 4, 5], np.int32))
    _, values_dot = jax.jvp(lambda x: windowed_max(x)[0], (x,),
                            (jnp.ones_like(x),))
    self.assertArraysEqual(values_dot, np.ones(5, np.float32))
    grad = jax.grad(lambda x: windowed_max(x)[0].sum())(x)
    self.assertArraysEqual(grad, np.array([1., 0., 2., 0., 1., 1.], np.float32))

  @jtu.sample_product(
    [dict(op=op, dtype=dtype)
      for op, types in [
          (lax.cumsum, [np.float32, np.float64]),
          (lax.cumprod, [np.float32, np.float64]),
      ]
      for dtype in types
    ],
    [dict(shape=shape, axis=axis)
      for shape in [[10], [3, 4, 5]]
      for axis in range(len(shape))
    ],
    reverse=[False, True],
  )
  def testCumulativeReduceGrad(self, op, shape, dtype, axis, reverse):
    rng_factory = (jtu.rand_default if dtypes.issubdtype(dtype, np.integer)
                   else jtu.rand_small)
    rng = rng_factory(self.rng())
    check_grads(partial(op, axis=axis, reverse=reverse), (rng(shape, dtype),),
                order=2)


  # TODO(b/205052657): enable more tests when supported
  @jtu.sample_product(
    [dict(shape=shape, axis=axis)
      for shape in [(0,), (5,), (5, 7), (4, 9, 3)]
      for axis in [len(shape) - 1]
    ],
    dtype=[np.float32],
    is_stable=[False, True],
  )
  def testSortGrad(self, shape, dtype, axis, is_stable):
    rng = jtu.rand_unique_int(self.rng())
    operand = rng(shape, dtype)
    sort = lambda x: lax.sort(x, dimension=axis, is_stable=is_stable)
    check_grads(sort, (operand,), 2, ["fwd", "rev"], eps=1e-2)

  # TODO(b/205052657): enable more tests when supported
  @jtu.sample_product(
    [dict(shape=shape, axis=axis)
      for shape in [(3,), (5, 3), (4, 9, 3)]
      for axis in [len(shape) - 1]
    ],
    key_dtype=[np.float32],
    val_dtype=[np.float32],
    is_stable=[False, True],
  )
  def testSortKeyValGrad(self, shape, key_dtype, val_dtype, axis, is_stable):
    rng = jtu.rand_default(self.rng())
    # This test relies on the property that wherever keys are tied, values are
    # too, since we don't guarantee the same ordering of values with equal keys.
    # To avoid that case, we generate unique keys (globally in the key array).
    def args_maker():
      flat_keys = np.arange(math.prod(shape), dtype=key_dtype)
      keys = self.rng().permutation(flat_keys).reshape(shape)
      values = rng(shape, val_dtype)
      return keys, values
    keys, values = args_maker()

    fun = lambda keys, values: lax.sort_key_val(keys, values, axis, is_stable)
    check_grads(fun, (keys, values), 2, ["fwd", "rev"], 1e-2, 1e-2, 1e-2)

  @jtu.sample_product(
    dtype=[np.float32,],
    shape=[(4,), (5, 5), (3, 1, 4)],
    k=[1, 3],
    axis=[0, -1]
  )
  def testTopKGrad(self, shape, dtype, k, axis):
    flat_values = np.arange(math.prod(shape), dtype=dtype)
    values = self.rng().permutation(flat_values).reshape(shape)
    fun = lambda vs: lax.top_k(vs, k=k, axis=axis)[0]
    check_grads(fun, (values,), 2, ["fwd", "rev"], eps=1e-2)

  @jtu.sample_product(
    [dict(shape=shape, idxs=idxs, axes=axes)
      for shape, idxs, axes in [
          [(3, 4, 5), (np.array([0, 2, 1]),), (0,)],
          [(3, 4, 5), (np.array([-1, -2]),), (0,)],
          [(3, 4, 5), (np.array([0, 2]), np.array([1, 3])), (0, 1)],
          [(3, 4, 5), (np.array([0, 2]), np.array([1, 3])), (0, 2)],
      ]
    ],
    dtype=float_dtypes,
  )
  @jax.numpy_rank_promotion('allow')  # Test explicitly exercises implicit rank promotion.
  def testIndexTakeGrad(self, shape, dtype, idxs, axes):
    rng = jtu.rand_default(self.rng())
    src = rng(shape, dtype)
    index_take = lambda src: lax.index_take(src, idxs, axes)
    check_grads(index_take, (src,), 2, ["fwd", "rev"], eps=1.)

  @jtu.sample_product(
    [dict(shape=shape, idxs_shape=idxs.shape, idxs_dtype=idxs.dtype,
          dnums=dnums, slice_sizes=slice_sizes, max_idx=max_idx)
      for shape, idxs, dnums, slice_sizes, max_idx in [
          ((5,), np.array([[0], [2]]), lax.GatherDimensionNumbers(
            offset_dims=(), collapsed_slice_dims=(0,), start_index_map=(0,)),
            (1,), 5),
          ((10,), np.array([[0], [0], [0]]), lax.GatherDimensionNumbers(
            offset_dims=(1,), collapsed_slice_dims=(), start_index_map=(0,)),
            (2,), 9),
          ((10, 5,), np.array([[0], [2], [1]]), lax.GatherDimensionNumbers(
            offset_dims=(1,), collapsed_slice_dims=(0,), start_index_map=(0,)),
            (1, 3), 3),
      ]
    ],
    dtype=grad_float_dtypes,
    mode=["clip", "fill", "promise_in_bounds"],
    iteration=range(5),
  )
  def testGatherGrad(self, shape, dtype, idxs_shape, idxs_dtype, dnums,
                     slice_sizes, mode, max_idx, iteration):
    rng = jtu.rand_default(self.rng())
    if mode == "promise_in_bounds":
      rng_idx = jtu.rand_int(self.rng(), high=max_idx)
    else:
      # Only test out-of-bounds indices if using a mode that guarantees correct
      # gradients for out-of-bounds indices.
      rng_idx = jtu.rand_int(self.rng(), low=-max_idx, high=2 * max_idx)
    idxs = rng_idx(idxs_shape, idxs_dtype)
    # Use an arbitrary finite fill_value, since NaNs won't work in a numerical
    # gradient test.
    gather = lambda x: lax.gather(x, idxs, dimension_numbers=dnums,
                                  slice_sizes=slice_sizes, mode=mode,
                                  fill_value=-1)
    x = rng(shape, dtype)
    check_grads(gather, (x,), 2, ["fwd", "rev"], 1e-2, 1e-2, 1.)

  def testGatherGradTPURegression(self):
    # Regression test for https://github.com/jax-ml/jax/issues/39025
    B, D, K = 256, 8, 128
    xi = jax.numpy.arange(D)
    gather = lambda x: x[:, xi, :]

    rng = jtu.rand_default(self.rng())
    x = rng((B, D, K), jax.numpy.float32)
    g = rng((B, D, K), jax.numpy.float32)

    _, back = jax.vjp(gather, x)
    dx_eager = back(g)[0]

    # This assertion will fail on TPU in eager mode if the bug is present
    self.assertAllClose(dx_eager, g, atol=1e-3)

  def testGatherTransposeCotangentDtype(self):
    # cotangents can flow in a different (e.g. higher-precision) dtype than
    # the primal; the gather and dynamic_slice transposes must follow the
    # cotangent's dtype rather than the primal's
    @jax.custom_vjp
    def h(x):
      return x.astype(np.float32).sum()
    def h_fwd(x):
      return h(x), x.shape
    def h_bwd(shape, g):
      return (lax.full(shape, g, np.float32),)  # f32 cotangent, bf16 primal
    h.defvjp(h_fwd, h_bwd)

    x = np.ones((7, 4), dtypes.bfloat16)
    idx = np.array([1, 2, 1])

    g = jax.grad(lambda t: h(t[idx]))(x)  # gather
    self.assertEqual(g.dtype, np.float32)
    expected = np.zeros((7, 4), np.float32)
    expected[1], expected[2] = 2., 1.
    self.assertAllClose(g, expected)

    g = jax.grad(jax.jit(  # dynamic_slice, via the traced start index
        lambda t, i: h(lax.dynamic_slice(t, (i, 0), (2, 4)))))(x, 1)
    self.assertEqual(g.dtype, np.float32)
    expected = np.zeros((7, 4), np.float32)
    expected[1:3] = 1.
    self.assertAllClose(g, expected)

  @jtu.sample_product(
    [dict(arg_shape=arg_shape, idxs_shape=idxs.shape, idxs_dtype=idxs.dtype,
          dnums=dnums, update_shape=update_shape, max_idx=max_idx)
      for arg_shape, idxs, update_shape, dnums, max_idx in [
          ((5,), np.array([[0], [2]]), (2,),
           lax.ScatterDimensionNumbers(update_window_dims=(),
                                       inserted_window_dims=(0,),
                                       scatter_dims_to_operand_dims=(0,)), 4),
          ((10,), np.array([[0], [0], [0]]), (3, 2),
           lax.ScatterDimensionNumbers(update_window_dims=(1,),
                                       inserted_window_dims=(),
                                       scatter_dims_to_operand_dims=(0,)), 9),
          ((10, 5,), np.array([[0], [2], [1]]), (3, 3),
           lax.ScatterDimensionNumbers(update_window_dims=(1,),
                                       inserted_window_dims=(0,),
                                       scatter_dims_to_operand_dims=(0,)), 3),
      ]
    ],
    dtype=grad_float_dtypes,
    mode=["clip", "fill", "promise_in_bounds"],
    iteration=range(5),
  )
  def testScatterAddGrad(self, arg_shape, dtype, idxs_shape, idxs_dtype,
                         update_shape, dnums, max_idx, mode, iteration):
    rng = jtu.rand_default(self.rng())
    if mode == "promise_in_bounds":
      rng_idx = jtu.rand_int(self.rng(), high=max_idx)
    else:
      # Only test out-of-bounds indices if using a mode that guarantees correct
      # gradients for out-of-bounds indices.
      rng_idx = jtu.rand_int(self.rng(), low=-max_idx, high=2 * max_idx)
    idxs = rng_idx(idxs_shape, idxs_dtype)
    scatter_add = lambda x, y: lax.scatter_add(
      x, idxs, y, dimension_numbers=dnums, mode=mode)
    x = rng(arg_shape, dtype)
    y = rng(update_shape, dtype)
    check_grads(scatter_add, (x, y), 2, ["fwd", "rev"], 1e-2, 1e-2, 1.)

  @jtu.sample_product(
    [dict(arg_shape=arg_shape, idxs=idxs, dnums=dnums,
          update_shape=update_shape, max_idx=max_idx, multiplier=multiplier)
      for arg_shape, idxs, update_shape, dnums, max_idx, multiplier in [
          ((5,), np.array([[0], [2]]), (2,), lax.ScatterDimensionNumbers(
            update_window_dims=(), inserted_window_dims=(0,),
            scatter_dims_to_operand_dims=(0,)), 4, 1),
          ((10,), np.array([[0], [0], [0]]), (3, 2), lax.ScatterDimensionNumbers(
            update_window_dims=(1,), inserted_window_dims=(),
            scatter_dims_to_operand_dims=(0,)), 4, 2),
          ((10, 5,), np.array([[0], [2], [1]]), (3, 3), lax.ScatterDimensionNumbers(
            update_window_dims=(1,), inserted_window_dims=(0,),
            scatter_dims_to_operand_dims=(0,)), 9, 1),
      ]
    ],
    dtype=grad_float_dtypes,
  )
  def testScatterGrad(self, arg_shape, dtype, idxs, update_shape, dnums,
                      max_idx, multiplier):
    # Scatters with conflicting indices are not deterministic on GPU, so we
    # use indices that do not collide.
    rng_idx = jtu.rand_unique_int(self.rng(), high=max_idx)
    rng = jtu.rand_default(self.rng())
    # The multiplier ensures we don't pick overlapping windows if the update
    # window is not of size 1.
    idxs = rng_idx(idxs.shape, idxs.dtype) * multiplier
    scatter = lambda x, y: lax.scatter(x, idxs, y, dimension_numbers=dnums)
    x = rng(arg_shape, dtype)
    y = rng(update_shape, dtype)
    check_grads(scatter, (x, y), 2, ["fwd", "rev"], 1e-2, 1e-2, 1.)

  def testScatterGradSymbolicZeroUpdate(self):
    # https://github.com/jax-ml/jax/issues/1901
    def f(x):
      n = x.shape[0]
      y = np.arange(n, dtype=x.dtype)
      return jax.device_put(x).at[np.diag_indices(n)].set(y)
    rng = jtu.rand_default(self.rng())
    check_grads(f, (rng((5, 5), np.float32),), 2, ["fwd", "rev"], 1e-2, 1e-2,
                1.)

  @jtu.sample_product(
    [dict(arg_shape=arg_shape, idxs=idxs, dnums=dnums,
          update_shape=update_shape)
      for arg_shape, idxs, update_shape, dnums in [
          ((5,), np.array([[0], [2]]), (2,), lax.ScatterDimensionNumbers(
            update_window_dims=(), inserted_window_dims=(0,),
            scatter_dims_to_operand_dims=(0,))),
          ((10,), np.array([[0], [0], [0]]), (3, 2), lax.ScatterDimensionNumbers(
            update_window_dims=(1,), inserted_window_dims=(),
            scatter_dims_to_operand_dims=(0,))),
          ((10, 5,), np.array([[0], [2], [1]]), (3, 3), lax.ScatterDimensionNumbers(
            update_window_dims=(1,), inserted_window_dims=(0,),
            scatter_dims_to_operand_dims=(0,))),
      ]
    ],
    dtype=grad_float_dtypes,
  )
  def testScatterMax(self, arg_shape, dtype, idxs, update_shape, dnums):
    rng = jtu.rand_default(self.rng())
    rng_idx = jtu.rand_int(self.rng(), high=max(arg_shape))
    idxs = rng_idx(idxs.shape, idxs.dtype)
    scatter_max = lambda x, y: lax.scatter_max(x, idxs, y, dnums)
    x = rng(arg_shape, dtype)
    y = rng(update_shape, dtype)
    check_grads(scatter_max, (x, y), 2, ["fwd", "rev"], 1e-2, 1e-2)

  @jtu.sample_product(
    [dict(arg_shape=arg_shape, idxs=idxs, dnums=dnums,
          update_shape=update_shape)
      for arg_shape, idxs, update_shape, dnums in [
          ((5,), np.array([[0], [2]]), (2,), lax.ScatterDimensionNumbers(
            update_window_dims=(), inserted_window_dims=(0,),
            scatter_dims_to_operand_dims=(0,))),
          ((10,), np.array([[0], [0], [0]]), (3, 2), lax.ScatterDimensionNumbers(
            update_window_dims=(1,), inserted_window_dims=(),
            scatter_dims_to_operand_dims=(0,))),
          ((10, 5,), np.array([[0], [2], [1]]), (3, 3), lax.ScatterDimensionNumbers(
            update_window_dims=(1,), inserted_window_dims=(0,),
            scatter_dims_to_operand_dims=(0,))),
      ]
    ],
    dtype=grad_float_dtypes,
  )
  def testScatterMin(self, arg_shape, dtype, idxs, update_shape, dnums):
    rng = jtu.rand_default(self.rng())
    rng_idx = jtu.rand_int(self.rng(), high=max(arg_shape))
    idxs = rng_idx(idxs.shape, idxs.dtype)
    scatter_min = lambda x, y: lax.scatter_min(x, idxs, y, dnums)
    x = rng(arg_shape, dtype)
    y = rng(update_shape, dtype)
    check_grads(scatter_min, (x, y), 2, ["fwd", "rev"], 1e-2, 1e-2)

  @parameterized.parameters(
      (lax.scatter_max, [2., 5.]), (lax.scatter_min, [0., 3.]))
  def testScatterExtremalClipMode(self, scatter_op, updates):
    # https://github.com/jax-ml/jax/issues/40626
    dnums = lax.ScatterDimensionNumbers(
        update_window_dims=(), inserted_window_dims=(0,),
        scatter_dims_to_operand_dims=(0,))
    idxs = np.array([[-3], [8]])  # clipped to [[0], [2]]
    f = lambda x, y: scatter_op(x, idxs, y, dnums, mode="clip")
    x = np.array([1., 3., 4.], np.float32)
    y = np.array(updates, np.float32)
    gx, gy = jax.grad(lambda x, y: f(x, y).sum(), argnums=(0, 1))(x, y)
    self.assertAllClose(gx, np.array([0., 1., 0.], np.float32))
    self.assertAllClose(gy, np.array([1., 1.], np.float32))
    check_grads(f, (x, y), 2, ["fwd", "rev"], 1e-2, 1e-2)

  def testStopGradient(self):
    def f(x):
      return lax.sin(x) * lax.cos(lax.stop_gradient(x))

    def f2(x, y):
      return lax.sin(x) * lax.cos(y)

    x = 3.14
    ans = jax.grad(f)(x)
    expected = jax.grad(f2)(x, x)
    self.assertAllClose(ans, expected)

    ans = jax.grad(jax.grad(f))(x)
    expected = jax.grad(jax.grad(f2))(x, x)
    self.assertAllClose(ans, expected)

    ans = jax.grad(lambda x: lax.stop_gradient({'foo':x})['foo'])(3.)
    expected = np.array(0.0)
    self.assertAllClose(ans, expected, check_dtypes=False)

    with jax.enable_checks(False):
      with self.assertRaises(TypeError):
        lax.stop_gradient(lambda x: x)

  # TODO(mattjj): make this a more systematic test
  def testRemainder(self):
    def gen_x(rng, size):
      return rng.uniform(-9, 9, size=size)

    def gen_y(rng, size):
      # avoid values near zero because gradients diverge
      return rng.uniform(0.1, 5, size=size) * rng.choice([-1, 1], size=size)

    rng = self.rng()
    x = gen_x(rng, (5, 8))
    y = gen_y(rng, (1, 8))
    assert not set(np.unique(x)) & set(np.unique(y))
    check_grads(lax.rem, (x, y), 2, ["fwd", "rev"])

    rng = self.rng()
    x = gen_x(rng, (1, 8))
    y = gen_y(rng, (5, 8))
    assert not set(np.unique(x)) & set(np.unique(y))
    check_grads(lax.rem, (x, y), 2, ["fwd", "rev"])

  def testHigherOrderGradientOfReciprocal(self):
    # Regression test for https://github.com/jax-ml/jax/issues/3136
    def inv(x):
      # N.B.: intentionally written as 1/x, not x ** -1 or reciprocal(x)
      return 1 / x
    grad_fn = jax.grad(jax.grad(jax.grad(jax.grad(jax.grad(jax.grad(inv))))))
    self.assertAllClose(np.float32(0.0439453125), grad_fn(np.float32(4.)))

  def test_linear_transpose_real(self):
    f = lambda x: x.real
    transpose = jax.linear_transpose(f, 1.j)
    actual, = transpose(1.)
    expected = 1.
    self.assertEqual(actual, expected)

  def test_linear_transpose_imag(self):
    f = lambda x: x.imag
    transpose = jax.linear_transpose(f, 1.j)
    actual, = transpose(1.)
    expected = -1.j
    self.assertEqual(actual, expected)

  def test_scatter_apply_jvp(self):
    def f(x):
      return x.at[1].apply(jax.numpy.sin)

    x = jax.numpy.array([1.0, 2.0])
    with self.assertRaises(NotImplementedError):
      jax.jacfwd(f)(x)

  def test_scatter_apply_vjp(self):
    def f(x):
      return x.at[1].apply(jax.numpy.sin)

    x = jax.numpy.array([1.0, 2.0])

    with self.assertRaises(NotImplementedError):
      jax.jacrev(f)(x)

  def testPowShapeMismatch(self):
    # Regression test for https://github.com/jax-ml/jax/issues/17294
    x = lax.iota('float32', 4)
    y = 2
    actual = jax.jacrev(jax.jit(jax.lax.pow))(x, y)  # no error
    expected = jax.numpy.diag(y * x ** (y - 1))
    self.assertArraysEqual(actual, expected)

  @jtu.sample_product(
      [
          dict(arg_shape=arg_shape, reps=reps)
          for arg_shape, reps in [
              [(3,), (2,)],
              [(2, 3), (1, 2)],
              [(1, 1, 4), (1, 3, 1)],
          ]
      ],
      dtype=grad_float_dtypes,
  )
  def testTileAutodiff(self, arg_shape, reps, dtype):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(arg_shape, dtype)]
    op = lambda x: lax.tile(x, reps)
    check_grads(op, args_maker(), order=3, modes=["fwd", "rev"], eps=1.)

  @skipIf(not jax.config.x64_enabled, "requires x64")
  def test_max_min_jvp(self):
    # Regression test for https://github.com/jax-ml/jax/issues/40564
    X_B64 = "ELHRv7ZM3z4EdVc/2Gr3PqIYTj+bXU6/A26LPkcphT8wbaY/ie6avuVKXj9bOHC8F1fEPldM+z0kEbS/u99sv9k7ML//GGu9UBF6P4Cy5Du20pE+hXVDv9ZJmj7P4Ya/Morsvg0uwj8IHSXAQEa+P74dgD9Ff+6//IqDP1q8RD93Bws+A8/oPLBRxr2xP5W+lXLoP8Q1r7/yPhlA/kzoPg=="
    X_SHAPE = (8, 5)
    Z_B64 = "C9iXPgWdxL70Oxq/RQHxPaA80L6AGy28VfMOvQGrxT3RZxm+AluWPr474L2RrQ++ckmPvnxlDL5fy6S9zLegPSjeib7Rw1U8VqKRPlPrOr46HL69aAA3Pvnhhz6xGQC/3supPV/fe74Di4O+Yf0WPLxXDz65fUK+3MiGPr2ecT5Pm8Y+mdnSvdzkfb4PiX6+N0UZv0n1jL22HhE+SFSrvf5QOr5yDmc+hhGlvmtB2b7LUaW9Mn+nvn+FiL8xNmg9PoqcvepjHT1jhPk+UpWcvjOpbL41xC2+i7ABv33KtL51TQK+ZrWWvj4R8D0W8pK7RPDqPQxNQ70yh7y9/1LjvaL8zj26mCc++GQiPtYrt77KcoC+Ie10PaDqET8S67W+dXuVvaT1Dz4qRDG/IU1OvV5OTz14AlQ9gNcFv7rtSD4Urz09oejaPMwR7D7GfZy+LnUsvqjjOT7riSe+zULrvpiThznzkZY99guLvvVQKT4fJZS5h/56vcJGvT79MiS/H3AOvkYHi74jGJw+bB8dPtcafr0MR5o+RUfsvXzdUT2zzoW+PwGnO4AwJb30pJM8UE4oPoQmnD1B1Ai/yYb5veSGkr77p6A+AZmOvlYUEryWHI0+PQK/vRYger6I2Ea9SbaRPoCsMr+u/h+8GA7jPbs9cz537Wg6n4f4PfBjLD5W/4M+ulG4PfPiY77Gt1k+CBUcv1kVuD7BR8M9ggy2PfO9Tr2kPqC+TYp+PHmsRL4+ASy+hR/IvpBwgL0dSAU+zFX2vXmiA71zx8Q+1RsWPlLdrz30gPu+3JIWPuuGET7S7am+jax5vhbIvL21a5M+4rPTPgVMHD/yE/Q+ayZdPA=="
    Z_SHAPE = (32, 5)

    def load(b64, shape):
      return np.frombuffer(base64.b64decode(b64), np.float32).reshape(shape)

    x32 = jnp.asarray(load(X_B64, X_SHAPE))
    z32 = jnp.asarray(load(Z_B64, Z_SHAPE))

    def loss(z, x):
      zn = jnp.maximum(jnp.linalg.norm(z, ord=2, axis=-1, keepdims=True), 1e-15).T
      dot = jnp.einsum("bi,oi->bo", x, z, precision=jax.lax.Precision.HIGHEST)
      return jnp.sum((zn * jnp.arcsinh(dot / zn)) ** 2)

    g_jit = np.asarray(jax.jit(jax.grad(loss))(z32, x32), np.float64)
    g_ref = np.asarray(jax.grad(loss)(z32.astype(np.float64), x32.astype(np.float64)), np.float64)
    relerr = np.abs(g_jit - g_ref).max() / np.abs(g_ref).max()
    self.assertLess(relerr, 1e-4)

  @parameterized.named_parameters(
      {"testcase_name": f"_{op.__name__}", "op": op}
      for op in [lax.max, lax.min]
  )
  def test_max_min_nan_gradient(self, op):
    # Verify that NaN operands produce 0.0 gradients rather than 0.5 (tie).
    x = jnp.array([2.0, 0.0, np.nan, 1.0, np.nan])
    y = jnp.array([1.0, 0.0, 1.0, np.nan, np.nan])

    if op is lax.max:
      expected_gx = np.array([1.0, 0.5, 0.0, 0.0, 0.0])
      expected_gy = np.array([0.0, 0.5, 0.0, 0.0, 0.0])
    else:
      expected_gx = np.array([0.0, 0.5, 0.0, 0.0, 0.0])
      expected_gy = np.array([1.0, 0.5, 0.0, 0.0, 0.0])

    # Reverse-mode (vjp / grad)
    gx, gy = jax.grad(lambda a, b: jnp.sum(op(a, b)), argnums=(0, 1))(x, y)
    self.assertAllClose(gx, expected_gx)
    self.assertAllClose(gy, expected_gy)

    # Forward-mode (jvp)
    _, tx = jax.jvp(op, (x, y), (jnp.ones_like(x), jnp.zeros_like(y)))
    _, ty = jax.jvp(op, (x, y), (jnp.zeros_like(x), jnp.ones_like(y)))
    self.assertAllClose(tx, expected_gx)
    self.assertAllClose(ty, expected_gy)

  def testOneMinusSquareAccuracy(self):
    # 1. Near +/-1: evaluating 1 - x^2 as (1 + x) * (1 - x) avoids rounding away
    # lower bits of x^2 against 1.0 before subtraction.
    x = jax.numpy.float32(0.9999)
    exact = np.float32(1.0 - np.float64(x) ** 2)
    val = lax.one_minus_square(x)
    naive = 1.0 - x * x
    self.assertAllClose(val, exact, rtol=1e-6)
    self.assertLess(abs(val - exact), abs(naive - exact))

    # 2. Near 0: differentiating one_minus_square avoids the (1 - x) - (1 + x)
    # catastrophic cancellation of differentiating (1 + x) * (1 - x) via the
    # product rule.
    tiny = jax.numpy.float32(1e-10)
    self.assertEqual(
        jax.grad(lambda z: (1.0 + z) * (1.0 - z))(tiny), 0.0
    )
    self.assertAllClose(
        jax.grad(lax.one_minus_square)(tiny), -2.0 * tiny, atol=0.0, rtol=1e-5
    )
    self.assertAllClose(
        jax.jvp(lax.one_minus_square, (tiny,), (jnp.ones_like(tiny),))[1],
        -2.0 * tiny,
        atol=0.0,
        rtol=1e-5,
    )
    self.assertAllClose(
        jax.grad(jax.grad(lax.one_minus_square))(tiny),
        jnp.float32(-2.0),
        atol=0.0,
        rtol=1e-5,
    )
    self.assertAllClose(
        jax.jvp(
            lambda z: jax.jvp(lax.one_minus_square, (z,), (jnp.ones_like(z),))[1],
            (tiny,),
            (jnp.ones_like(tiny),),
        )[1],
        jnp.float32(-2.0),
        atol=0.0,
        rtol=1e-5,
    )

  def testPolynomial(self):
    coeffs = (1.0, -2.0, 3.0, -4.0)
    f = lambda x: lax.polynomial(x, coeffs)
    x = jnp.float32(0.5)
    self.assertAllClose(jax.grad(jax.grad(jax.grad(f)))(x), -24.0, check_dtypes=False)
    self.assertAllClose(jax.grad(jax.grad(jax.grad(jax.grad(f))))(x), 0.0, check_dtypes=False)
    p = jnp.array(coeffs, dtype=jnp.float32)
    jtu.check_grads(
        lambda x_in, p_in: lax.polynomial(x_in, p_in),
        (x, p),
        order=2,
        atol=1e-3,
        rtol=1e-3,
    )

  def testPolynomialBroadcast(self):
    # Regression test for https://github.com/jax-ml/jax/issues/42480
    x = jnp.array([0.5], dtype=jnp.float32)
    a0 = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32)
    jtu.check_grads(
        lambda z: lax.polynomial(z, [a0, 2.0]),
        (x,),
        order=2,
        atol=1e-3,
        rtol=1e-3,
    )
    jtu.check_grads(
        lambda z, c0: lax.polynomial(z, [c0, 2.0]),
        (x, a0),
        order=2,
        atol=1e-3,
        rtol=1e-3,
    )

  @parameterized.named_parameters(
      dict(testcase_name="tanh", fn=lax.tanh, x=5.0,
           d1=lambda x: (1 - lax.tanh(x)) * (1 + lax.tanh(x)), d2=lambda t: -2 * t),
      dict(testcase_name="atanh", fn=lax.atanh, x=0.9999,
           d1=lambda x: 1 / ((1 - x) * (1 + x)), d2=lambda t: 2 * t),
      dict(testcase_name="asin", fn=lax.asin, x=0.9999,
           d1=lambda x: lax.rsqrt((1 - x) * (1 + x)), d2=lambda t: t),
      dict(testcase_name="acos", fn=lax.acos, x=0.9999,
           d1=lambda x: -lax.rsqrt((1 - x) * (1 + x)), d2=lambda t: -t),
      dict(testcase_name="asinpi", fn=lax.asinpi, x=0.9999,
           d1=lambda x: lax.rsqrt((1 - x) * (1 + x)) / np.pi,
           d2=lambda t: t / np.pi),
      dict(testcase_name="acospi", fn=lax.acospi, x=0.9999,
           d1=lambda x: -lax.rsqrt((1 - x) * (1 + x)) / np.pi,
           d2=lambda t: -t / np.pi),
      dict(testcase_name="acosh", fn=lax.acosh, x=1.0001,
           d1=lambda x: lax.rsqrt((x - 1) * (x + 1)), d2=None),
  )
  def testOneMinusSquareDerivativesAccuracy(self, fn, x, d1, d2):
    # Regression test for https://github.com/jax-ml/jax/issues/39801.
    x = jax.numpy.float32(x)
    self.assertAllClose(jax.grad(fn)(x), d1(x))
    self.assertAllClose(jax.jvp(fn, (x,), (jnp.ones_like(x),))[1], d1(x))
    if d2 is not None:
      tiny = jax.numpy.float32(1e-10)
      self.assertAllClose(
          jax.grad(jax.grad(fn))(tiny), d2(tiny), atol=0.0, rtol=1e-5
      )
      self.assertAllClose(
          jax.jvp(
              lambda z: jax.jvp(fn, (z,), (jnp.ones_like(z),))[1],
              (tiny,),
              (jnp.ones_like(tiny),),
          )[1],
          d2(tiny),
          atol=0.0,
          rtol=1e-5,
      )

  @parameterized.parameters(lax.asinh, lax.acosh)
  def testAsinhAcoshGradLargeValues(self, fn):
    # float16: x^2 overflows for x > ~256
    x16 = jnp.float16(300.0)
    g16 = jax.grad(fn)(x16)
    _, t16 = jax.jvp(fn, (x16,), (jnp.ones_like(x16),))
    self.assertAllClose(g16, np.float16(1.0 / 300.0), rtol=1e-2)
    self.assertAllClose(t16, np.float16(1.0 / 300.0), rtol=1e-2)

    # float32: x^2 overflows for x > ~1.84e19
    x32 = jnp.float32(1e25)
    g32 = jax.grad(fn)(x32)
    _, t32 = jax.jvp(fn, (x32,), (jnp.ones_like(x32),))
    self.assertAllClose(g32, jnp.float32(1e-25), rtol=1e-5)
    self.assertAllClose(t32, jnp.float32(1e-25), rtol=1e-5)

  @parameterized.parameters(lax.asinh, lax.acosh)
  @jtu.skip_on_devices("tpu")
  def testAsinhAcoshGradLargeValuesFloat64(self, fn):
    # float64: x^2 overflows for x > ~1.34e154
    with jax.enable_x64():
      x64 = jnp.float64(1e200)
      g64 = jax.grad(fn)(x64)
      _, t64 = jax.jvp(fn, (x64,), (jnp.ones_like(x64),))
      self.assertAllClose(g64, jnp.float64(1e-200), rtol=1e-5)
      self.assertAllClose(t64, jnp.float64(1e-200), rtol=1e-5)

  def testAcoshDerivatives(self):
    # 1. Near x = 1: avoids catastrophic cancellation
    x_near1 = jnp.float32(1.0001)
    true_val = np.float32(1.0 / np.sqrt(np.float64(x_near1) ** 2 - 1.0))
    self.assertAllClose(jax.grad(lax.acosh)(x_near1), true_val, rtol=1e-6)

    # 2. Complex plane with negative real part: correct branch cut
    z = jnp.complex64(-2.0 + 1.0j)
    expected_acosh = 1.0 / (np.sqrt(complex(z) - 1.0) * np.sqrt(complex(z) + 1.0))
    _, t_acosh = jax.jvp(lax.acosh, (z,), (jnp.complex64(1.0),))
    self.assertAllClose(t_acosh, expected_acosh, rtol=1e-5, check_dtypes=False)

    # 3. Large complex value
    z_large = jnp.complex64(1e25 + 1e25j)
    expected_large = 1.0 / complex(z_large)
    _, t_large = jax.jvp(lax.acosh, (z_large,), (jnp.complex64(1.0),))
    self.assertAllClose(t_large, expected_large, rtol=1e-5, check_dtypes=False)

    # 4. Second derivative
    d2 = jax.grad(jax.grad(lax.acosh))(jnp.float32(2.0))
    self.assertAllClose(d2, jnp.float32(-2.0 / 3.0 ** 1.5), rtol=1e-5)

  def testAsinhDerivatives(self):
    # 1. Near x = 0
    self.assertAllClose(jax.grad(lax.asinh)(jnp.float32(0.0)), jnp.float32(1.0))
    self.assertAllClose(jax.grad(lax.asinh)(jnp.float32(1e-10)), jnp.float32(1.0))

    # 2. Large negative value
    x32_neg = jnp.float32(-1e25)
    self.assertAllClose(jax.grad(lax.asinh)(x32_neg), jnp.float32(1e-25), rtol=1e-5)

    # 3. Large complex value (positive real part)
    z_large = jnp.complex64(1e25 + 1e25j)
    expected_large = 1.0 / complex(z_large)
    _, t_large = jax.jvp(lax.asinh, (z_large,), (jnp.complex64(1.0),))
    self.assertAllClose(t_large, expected_large, rtol=1e-5, check_dtypes=False)

    # 4. Large complex value (negative real part)
    z_neg = jnp.complex64(-1e25 + 1e25j)
    expected_neg = -1.0 / complex(z_neg)
    _, t_neg = jax.jvp(lax.asinh, (z_neg,), (jnp.complex64(1.0),))
    self.assertAllClose(t_neg, expected_neg, rtol=1e-5, check_dtypes=False)

    # 5. Second derivative
    d2_zero = jax.grad(jax.grad(lax.asinh))(jnp.float32(0.0))
    self.assertAllClose(d2_zero, jnp.float32(0.0), atol=1e-7)
    d2_one = jax.grad(jax.grad(lax.asinh))(jnp.float32(1.0))
    self.assertAllClose(d2_one, jnp.float32(-1.0 / 2.0 ** 1.5), rtol=1e-5)

    # 6. Infinite values (real and complex)
    for x_inf in [jnp.float32(jnp.inf), jnp.float32(-jnp.inf)]:
      self.assertEqual(jax.grad(lax.asinh)(x_inf), jnp.float32(0.0))
    for z_inf in [
        jnp.complex64(complex(jnp.inf, 0.0)),
        jnp.complex64(complex(-jnp.inf, 0.0)),
        jnp.complex64(complex(0.0, jnp.inf)),
        jnp.complex64(complex(jnp.inf, jnp.inf)),
    ]:
      _, t_inf = jax.jvp(lax.asinh, (z_inf,), (jnp.complex64(1.0),))
      self.assertEqual(t_inf, jnp.complex64(0.0))

  @jtu.sample_product(dtype=grad_complex_dtypes)
  def testSignGradComplex(self, dtype):
    # Regression test for https://github.com/jax-ml/jax/issues/41000.
    real_dtype = np.finfo(dtype).dtype
    tol = {np.float32: 1e-5, np.float64: 1e-12}

    def real_view(ab):
      s = lax.sign(lax.complex(ab[0], ab[1]))
      return jnp.stack([lax.real(s), lax.imag(s)])

    # For z = a + ib != 0, sign(z) = z / |z|, so with r = |z|:
    #   d(Re sign(z), Im sign(z)) / d(a, b) = [[b^2, -ab], [-ab, a^2]] / r^3.
    a, b = 0.3, 0.4
    ab = np.array([a, b], dtype=real_dtype)
    expected = (np.array([[b * b, -a * b], [-a * b, a * a]])
                / (a * a + b * b) ** 1.5).astype(real_dtype)
    self.assertAllClose(jax.jacfwd(real_view)(ab), expected, atol=tol, rtol=tol)
    self.assertAllClose(jax.jacrev(real_view)(ab), expected, atol=tol, rtol=tol)

    # sign is discontinuous at z == 0, where (as for real inputs) we define the
    # derivative to be zero. In particular, it should not be NaN.
    zeros = np.zeros((2,), dtype=real_dtype)
    self.assertAllClose(jax.jacfwd(real_view)(zeros),
                        np.zeros((2, 2), real_dtype))
    self.assertAllClose(jax.jacrev(real_view)(zeros),
                        np.zeros((2, 2), real_dtype))
    self.assertAllClose(jax.hessian(real_view)(zeros),
                        np.zeros((2, 2, 2), real_dtype))

  def testDivDerivativesOpCountAndBroadcast(self):
    x = jnp.array([[1.5], [-3.0], [4.5]], dtype=jnp.float32)
    y = jnp.array([[2.0, -1.5, 3.0, -2.5]], dtype=jnp.float32)
    dx = jnp.array([[0.5], [-0.25], [1.0]], dtype=jnp.float32)
    dy = jnp.array([[-0.5, 0.75, -0.25, 1.0]], dtype=jnp.float32)

    jaxpr_both = jax.make_jaxpr(
        lambda a, b, da, db: jax.jvp(lax.div, (a, b), (da, db))
    )(x, y, dx, dy)
    self.assertEqual(
        [e.primitive for e in jaxpr_both.eqns].count(lax.div_p), 2
    )
    self.assertNotIn(lax.integer_pow_p, [e.primitive for e in jaxpr_both.eqns])

    jaxpr_rhs = jax.make_jaxpr(
        lambda a, b, db: jax.jvp(lambda v: lax.div(a, v), (b,), (db,))
    )(x, y, dy)
    self.assertEqual(
        [e.outvars[0].aval.shape for e in jaxpr_rhs.eqns if e.primitive is lax.div_p],
        [(3, 4), y.shape],
    )
    self.assertNotIn(lax.integer_pow_p, [e.primitive for e in jaxpr_rhs.eqns])

    grad_fn = jax.grad(lambda a, b: lax.div(a, b).sum(), argnums=(0, 1))
    jaxpr_grad = jax.make_jaxpr(grad_fn)(x, y)
    self.assertEqual([e.primitive for e in jaxpr_grad.eqns].count(lax.div_p), 2)

    grad_rhs_fn = jax.grad(lambda a, b: lax.div(a, b).sum(), argnums=1)
    jaxpr_grad_rhs = jax.make_jaxpr(grad_rhs_fn)(x, y)
    self.assertEqual(
        [e.outvars[0].aval.shape for e in jaxpr_grad_rhs.eqns if e.primitive is lax.div_p],
        [(3, 4), y.shape],
    )

    check_grads(lax.div, (x, y), order=2, modes=["fwd", "rev"],
                atol=1e-3, rtol=1e-3, eps=1e-2)
    xc = x.astype(jnp.complex64) * (1.0 - 0.5j)
    yc = y.astype(jnp.complex64) * (0.5 + 1.0j)
    check_grads(lax.div, (xc, yc), order=2, modes=["fwd", "rev"],
                atol=1e-3, rtol=1e-3, eps=1e-2)

  def testDivDerivativesOverflowAndUnderflow(self):
    # 1. Large |y| > sqrt(maxfloat): y^2 would overflow.
    cases = [
        (jnp.float16, 300.0),
        (jnp.bfloat16, 1e20),
        (jnp.float32, 1e20),
    ]
    for dtype, val in cases:
      x = y = jnp.asarray(val, dtype=dtype)
      inv_y = np.asarray(1.0 / float(val), dtype=dtype)
      rtol = 2e-2 if dtype in (jnp.float16, jnp.bfloat16) else 1e-5

      _, ty = jax.jvp(lax.div, (x, y), (jnp.zeros_like(x), jnp.ones_like(y)))
      self.assertAllClose(ty, -inv_y, rtol=rtol, atol=0.0)

      _, txy = jax.jvp(
          lax.div, (x, y), (jnp.asarray(2.0, dtype=dtype), jnp.ones_like(y))
      )
      self.assertAllClose(txy, inv_y, rtol=rtol, atol=0.0)

      gx, gy = jax.grad(lax.div, argnums=(0, 1))(x, y)
      self.assertAllClose(gx, inv_y, rtol=rtol, atol=0.0)
      self.assertAllClose(gy, -inv_y, rtol=rtol, atol=0.0)

    # 2. Second derivative where y^3 would overflow in float16 (50^3 > 65504).
    x16 = jnp.float16(1000.0)
    y16 = jnp.float16(50.0)
    d2_rev = jax.grad(jax.grad(lambda b: lax.div(x16, b)))(y16)
    d2_fwd = jax.jvp(
        lambda b: jax.jvp(lambda u: lax.div(x16, u), (b,), (jnp.float16(1.0),))[1],
        (y16,),
        (jnp.float16(1.0),),
    )[1]
    self.assertAllClose(d2_rev, np.float16(0.016), rtol=1e-2, atol=0.0)
    self.assertAllClose(d2_fwd, np.float16(0.016), rtol=1e-2, atol=0.0)

    # Regression test for https://github.com/jax-ml/jax/issues/37909:
    # 2 * s0^-3 overflows float16 even though s0^-3 and the Hessian are finite.
    def f_37909(x):
      s0 = (x / jnp.atan2(x, x)) / 2.0
      return jnp.float16(1.0) / s0

    x_37909 = jnp.float16(-0.12)
    expected_h = np.float16(-3.0 * math.pi / float(x_37909) ** 3)
    self.assertAllClose(jax.hessian(f_37909)(x_37909), expected_h, rtol=1e-2)
    self.assertAllClose(
        jax.grad(jax.grad(f_37909))(x_37909), expected_h, rtol=1e-2
    )
    self.assertAllClose(
        jax.jit(jax.hessian(f_37909))(x_37909), expected_h, rtol=1e-2
    )

    # 3. Complex large denominator where y^2 overflows.
    zc = jnp.complex64(1e20 + 1e20j)
    expected_tc = np.complex64(-1.0 / complex(1e20, 1e20))
    _, tc = jax.jvp(lax.div, (zc, zc), (jnp.complex64(0.0), jnp.complex64(1.0)))
    self.assertAllClose(tc, expected_tc, rtol=1e-5, atol=0.0)

    # 4. Tiny |y| < sqrt(minnormal): y^2 underflows to 0, so y^-2 is inf.
    tiny = jnp.float32(1e-25)
    _, t_tiny = jax.jvp(lax.div, (tiny, tiny), (jnp.float32(0.0), tiny))
    self.assertAllClose(t_tiny, jnp.float32(-1.0), rtol=1e-5, atol=0.0)
    _, vjp_fn = jax.vjp(lax.div, tiny, tiny)
    gx_tiny, gy_tiny = vjp_fn(tiny)
    self.assertAllClose(gx_tiny, jnp.float32(1.0), rtol=1e-5, atol=0.0)
    self.assertAllClose(gy_tiny, jnp.float32(-1.0), rtol=1e-5, atol=0.0)

    # Zero numerator with tiny denominator must not produce 0 * inf = NaN.
    z0 = jnp.float32(0.0)
    _, t_zero = jax.jvp(lax.div, (z0, tiny), (z0, jnp.float32(1.0)))
    self.assertEqual(t_zero, jnp.float32(0.0))
    gx0, gy0 = jax.grad(lax.div, argnums=(0, 1))(z0, tiny)
    self.assertAllClose(gx0, jnp.float32(1e25), rtol=1e-5, atol=0.0)
    self.assertEqual(gy0, jnp.float32(0.0))

    # 5. Infinite denominator.
    y_inf = jnp.float32(jnp.inf)
    _, t_inf = jax.jvp(
        lax.div, (jnp.float32(1.0), y_inf), (jnp.float32(1.0), jnp.float32(1.0))
    )
    self.assertEqual(t_inf, jnp.float32(0.0))
    gx_inf, gy_inf = jax.grad(lax.div, argnums=(0, 1))(jnp.float32(1.0), y_inf)
    self.assertEqual(gx_inf, jnp.float32(0.0))
    self.assertEqual(gy_inf, jnp.float32(0.0))

  @jtu.skip_on_devices("tpu")
  def testDivDerivativesOverflowAndUnderflowFloat64(self):
    with jax.enable_x64():
      x = y = jnp.float64(1e200)
      _, ty = jax.jvp(lax.div, (x, y), (jnp.float64(0.0), jnp.float64(1.0)))
      self.assertAllClose(ty, jnp.float64(-1e-200), rtol=1e-12, atol=0.0)
      gx, gy = jax.grad(lax.div, argnums=(0, 1))(x, y)
      self.assertAllClose(gx, jnp.float64(1e-200), rtol=1e-12, atol=0.0)
      self.assertAllClose(gy, jnp.float64(-1e-200), rtol=1e-12, atol=0.0)

      tiny = jnp.float64(1e-200)
      _, gy0 = jax.grad(lax.div, argnums=(0, 1))(jnp.float64(0.0), tiny)
      self.assertEqual(gy0, jnp.float64(0.0))

  @jtu.sample_product(op=[lax.reduce_max, lax.reduce_min], dtype=grad_float_dtypes)
  def testReduceMinMaxGradientConventionTies1D(self, op, dtype):
    x = jnp.array([1.0, 3.0, 3.0, 2.0], dtype=dtype)
    if op is lax.reduce_min:
      x = -x
    t = jnp.array([10.0, 20.0, 30.0, 40.0], dtype=dtype)

    # Default ('distribute'): splits gradient equally among ties.
    g_dist = jax.grad(lambda a: op(a, (0,)))(x)
    self.assertAllClose(g_dist, jnp.array([0.0, 0.5, 0.5, 0.0], dtype=dtype))
    val_dist, jvp_dist = jax.jvp(lambda a: op(a, (0,)), (x,), (t,))
    self.assertAllClose(jvp_dist, jnp.array(25.0, dtype=dtype))
    self.assertAllClose(
        jax.grad(lambda a: op(a, (0,), gradient_convention='distribute'))(x), g_dist)

    # 'first': gradient goes only to the first extremum.
    f_first = lambda a: op(a, (0,), gradient_convention='first')
    self.assertAllClose(jax.grad(f_first)(x), jnp.array([0.0, 1.0, 0.0, 0.0], dtype=dtype))
    val_first, jvp_first = jax.jvp(f_first, (x,), (t,))
    self.assertAllClose((val_first, jvp_first), (val_dist, jnp.array(20.0, dtype=dtype)))

  @jtu.sample_product(
      op=[lax.reduce_max, lax.reduce_min],
      axes=[(), (0,), (1,), (2,), (0, 1), (1, 0), (0, 2), (1, 2), (0, 1, 2)],
      dtype=grad_float_dtypes,
  )
  def testReduceMinMaxGradientConventionMultiAxis(self, op, axes, dtype):
    shape = (2, 3, 4)
    x = jnp.arange(math.prod(shape), dtype=dtype).reshape(shape)
    f = lambda a: op(a, axes, gradient_convention='first')
    tol = {np.float32: 1e-2, np.float64: 1e-4}
    check_grads(f, (x,), order=2, modes=['fwd', 'rev'], atol=tol, rtol=tol,
                eps=1e-2 if dtype == np.float32 else None)

    # All-equal values: 'first' selects index 0 along every reduced axis.
    x_eq = jnp.full(shape, 2.0, dtype=dtype)
    idx = tuple(0 if i in axes else slice(None) for i in range(len(shape)))
    expected_grad = np.zeros(shape, dtype=dtype)
    expected_grad[idx] = 1.0
    self.assertAllClose(jax.grad(lambda a: jnp.sum(f(a)))(x_eq), expected_grad)
    self.assertAllClose(jax.jvp(f, (x_eq,), (x,))[1], x[idx])

  @jtu.sample_product(op=[lax.reduce_max, lax.reduce_min], axes=[(1,), (0, 2)])
  def testReduceMinMaxGradientConventionHigherOrder(self, op, axes):
    x = jnp.array(
        [[[1.0, 2.0, 2.0], [3.0, 3.0, 1.0]],
         [[3.0, 1.0, 3.0], [2.0, 2.0, 2.0]]], dtype=np.float32)
    f = lambda a: jnp.sum(op(a ** 2, axes, gradient_convention='first'))
    expected = 2.0 * jax.grad(
        lambda a: jnp.sum(op(a, axes, gradient_convention='first')))(x ** 2)
    self.assertAllClose(jax.jvp(jax.grad(f), (x,), (jnp.ones_like(x),))[1], expected)
    self.assertAllClose(jax.grad(lambda a: jnp.sum(jax.grad(f)(a)))(x), expected)

  @jtu.sample_product(op=[lax.reduce_max, lax.reduce_min])
  def testReduceMinMaxGradientConventionEdgeCases(self, op):
    f0 = lambda a: op(a, (0,), gradient_convention='first')

    # vmap + jit + grad.
    x = jnp.array([[1.0, 3.0, 3.0], [2.0, 2.0, 2.0]], dtype=np.float32)
    if op is lax.reduce_min:
      x = -x
    expected = jnp.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    self.assertAllClose(jax.jit(jax.vmap(jax.grad(f0)))(x), expected)
    self.assertAllClose(jax.jit(jax.grad(lambda a: jnp.sum(jax.vmap(f0)(a))))(x), expected)

    # NaN: propagates NaN and routes gradient to the NaN element.
    x_nan = jnp.array([1.0, jnp.nan, 3.0], dtype=np.float32)
    val, g = jax.value_and_grad(f0)(x_nan)
    self.assertTrue(np.isnan(val))
    self.assertAllClose(g, jnp.array([0.0, 1.0, 0.0], dtype=np.float32))
    self.assertAllClose(
        jax.jvp(f0, (x_nan,), (jnp.array([10., 20., 30.], np.float32),))[1],
        jnp.array(20.0, np.float32))

    # Zero-sized reduced axis and zero-sized kept axis.
    f1 = lambda a: op(a, (1,), gradient_convention='first')
    for in_shape, out_shape in [((3, 0, 5), (3, 5)), ((0, 5), (0,))]:
      xz = jnp.zeros(in_shape, dtype=np.float32)
      val_z, jvp_z = jax.jvp(f1, (xz,), (jnp.ones_like(xz),))
      self.assertEqual(val_z.shape, out_shape)
      self.assertAllClose(jvp_z, jnp.zeros(out_shape, dtype=np.float32))
      self.assertEqual(jax.grad(lambda a: jnp.sum(f1(a)))(xz).shape, in_shape)

    # Weakly-typed inputs preserve weak_type on primal output.
    xw = lax.broadcast(1.0, (4,))
    self.assertTrue(xw.aval.weak_type)
    val_w, jvp_w = jax.jvp(f0, (xw,), (jnp.ones_like(xw),))
    self.assertTrue(val_w.aval.weak_type)
    self.assertAllClose(jvp_w, 1.0)

    # Complex inputs are not supported under autodiff with 'first'.
    xc = jnp.array([1+2j, 3+1j], dtype=np.complex64)
    with self.assertRaisesRegex(NotImplementedError, 'complex dtypes'):
      jax.grad(lambda a: jnp.real(f0(a)))(xc)

  @jtu.sample_product(op=[lax.reduce_max, lax.reduce_min], axes=[(0, 1), (1, 0)])
  def testReduceMinMaxGradientConventionMultiAxisRowMajorTies(self, op, axes):
    # Ties at (0, 2) and (1, 0): row-major first is (0, 2) regardless of axes order.
    x = jnp.array([[1.0, 2.0, 5.0], [5.0, 3.0, 5.0]], dtype=np.float32)
    if op is lax.reduce_min:
      x = -x
    f = lambda a: op(a, axes, gradient_convention='first')
    self.assertAllClose(jax.jit(f)(x), x[0, 2])
    self.assertAllClose(
        jax.grad(f)(x), jnp.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], np.float32))
    t = jnp.arange(6, dtype=np.float32).reshape(2, 3)
    self.assertAllClose(jax.jvp(f, (x,), (t,))[1], t[0, 2])

  @jtu.sample_product(
      op=[lax.reduce_max, lax.reduce_min],
      dtype=float_dtypes,
  )
  def testReduceMinMaxGradientConventionInfAndLowPrecision(self, op, dtype):
    val = -np.inf if op is lax.reduce_max else np.inf
    x = jnp.array([val, val, val], dtype=dtype)
    out, g = jax.value_and_grad(lambda a: op(a, (0,), gradient_convention='first'))(x)
    self.assertEqual(out, np.asarray(val, dtype=dtype))
    self.assertAllClose(g, jnp.array([1.0, 0.0, 0.0], dtype=dtype))

  @jtu.sample_product(op=[lax.reduce_max, lax.reduce_min], axes=[(0, 1), (0, 2)])
  def testReduceMinMaxGradientConventionSymbolicExport(self, op, axes):
    b, c = jax.export.symbolic_shape('b, c')
    f = jax.grad(lambda a: jnp.sum(op(a, axes, gradient_convention='first')))
    exp = jax.export.export(jax.jit(f))(jax.ShapeDtypeStruct((b, c, 4), np.float32))
    x = jnp.array(
        [[[1.0, 3.0, 3.0, 2.0], [2.0, 2.0, 2.0, 2.0]],
         [[3.0, 1.0, 2.0, 3.0], [2.0, 1.0, 2.0, 2.0]]], dtype=np.float32)
    self.assertAllClose(exp.call(x), f(x))

  @jtu.sample_product(op=[lax.reduce_max, lax.reduce_min])
  def testReduceMinMaxGradientConventionExplicitSharding(self, op):
    if jax.device_count() < 2:
      self.skipTest('Requires at least 2 devices')
    mesh = jtu.create_mesh(
        (2,), ('x',), axis_types=(jax.sharding.AxisType.Explicit,))
    P = jax.sharding.PartitionSpec
    with jax.set_mesh(mesh):
      x_base = jnp.array([[1.0, 3.0, 3.0, 2.0], [3.0, 2.0, 3.0, 2.0]], dtype=np.float32)
      if op is lax.reduce_min:
        x_base = -x_base
      expected = jnp.array([[0.0, 1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
      # Sharded reduced axis (with default and explicit out_sharding) and sharded kept axis.
      for in_s, out_s in [(P('x', None), None), (P('x', None), P('x')), (P(None, 'x'), None)]:
        x = jax.device_put(x_base, in_s)
        f = lambda a, out_s=out_s: jnp.sum(
            op(a, (0,), out_sharding=out_s, gradient_convention='first'))
        self.assertAllClose(jax.jit(jax.grad(f))(x), expected)
      x = jax.device_put(x_base, P('x', None))
      f_empty = lambda a: jnp.sum(
          op(a, (), out_sharding=P(None, 'x'), gradient_convention='first'))
      self.assertAllClose(jax.jit(jax.grad(f_empty))(x), jnp.ones_like(x))
      # 2nd-order AD under explicit sharding.
      sign = 1.0 if op is lax.reduce_max else -1.0
      f2 = lambda a: jnp.sum(op(sign * a ** 2, (0,), gradient_convention='first'))
      hvp = jax.jit(lambda a: jax.jvp(jax.grad(f2), (a,), (jnp.ones_like(a),))[1])(x)
      self.assertAllClose(hvp, 2.0 * sign * expected)
      # vmap(grad(...)) under explicit sharding preserves batch-dim sharding.
      f_row = lambda a: op(a, (0,), gradient_convention='first')
      expected_row = jnp.array([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], np.float32)
      self.assertAllClose(jax.jit(jax.vmap(jax.grad(f_row)))(x), expected_row)
      # Unreduced and reduced sharding raise NotImplementedError under autodiff.
      with self.assertRaisesRegex(NotImplementedError, 'unreduced or reduced'):
        jax.jit(jax.grad(lambda a: jnp.sum(
            op(a, (0,), out_sharding=P(unreduced={'x'}), gradient_convention='first'))))(x)
      x_red = jax.device_put(x_base, P(reduced={'x'}))
      with self.assertRaisesRegex(NotImplementedError, 'unreduced or reduced'):
        jax.jit(jax.grad(lambda a: jnp.sum(
            op(a, (0,), gradient_convention='first'))))(x_red)

    # shard_map with check_vma=True (1D and multi-axis).
    manual_mesh = jtu.create_mesh((2,), ('x',))
    for axes in ((0,), (0, 1)):
      x_sm = jax.device_put(
          x_base, jax.sharding.NamedSharding(manual_mesh, P('x', None)))
      sm_fn = jax.shard_map(
          lambda a, axes=axes: jax.grad(
              lambda b: jnp.sum(op(b, axes, gradient_convention='first')))(a),
          mesh=manual_mesh, in_specs=P('x', None), out_specs=P('x', None),
          check_vma=True)
      self.assertEqual(jax.jit(sm_fn)(x_sm).shape, x_base.shape)

  @jtu.sample_product(op=[lax.reduce_max, lax.reduce_min])
  def testReduceMinMaxGradientConventionJaxprAndValidation(self, op):
    x = jnp.array([1.0, 3.0, 3.0, 2.0], dtype=np.float32)
    for kw in ({}, {'gradient_convention': 'distribute'}):
      self.assertNotIn('gradient_convention',
                       jax.make_jaxpr(lambda a: op(a, (0,), **kw))(x).eqns[0].params)
    self.assertEqual(
        jax.make_jaxpr(lambda a: op(a, (0,), gradient_convention='first'))(x)
        .eqns[0].params['gradient_convention'], 'first')

    prim_names = {
        e.primitive.name
        for e in jax.make_jaxpr(
            jax.grad(lambda a: op(a, (0,), gradient_convention='first')))(x).eqns}
    self.assertIn('scatter-add', prim_names)
    self.assertNotIn('eq', prim_names)

    error_cases = [
        (lambda a: op(a, (0,), gradient_convention='invalid'), ValueError, 'Invalid gradient_convention'),
        (jax.grad(lambda a: op(a, (0, 0), gradient_convention='first')), ValueError, 'duplicate value'),
        (jax.grad(lambda a: op(a, (-1,), gradient_convention='first')), ValueError, 'out-of-bounds'),
    ]
    if op is lax.reduce_max:
      error_cases.append((
          jax.grad(lambda a: op(a, (0,), reduction_order='linear', gradient_convention='first')),
          NotImplementedError, 'reduction_order'))
    for fn, exc, msg in error_cases:
      with self.assertRaisesRegex(exc, msg):
        fn(x)

  def test_fix_value_basic(self):
    def f(x):
      y = lax_internal.fix_value(jnp.sin(x))
      return y * y + jnp.cos(y)

    x = jnp.array([0.5, 1.0, -0.3], dtype=jnp.float32)
    self.assertAllClose(f(x), jax.jit(f)(x))
    self.assertAllClose(jax.vmap(f)(x), jax.jit(jax.vmap(f))(x))
    tree = {'a': x, 'b': (x + 1.0,)}
    self.assertAllClose(jax.jit(lax_internal.fix_value)(tree), tree)
    check_grads(f, (x,), order=2, modes=['fwd', 'rev'])
    check_grads(jax.jit(f), (x,), order=2, modes=['fwd', 'rev'])

    # Flag off: reduce_max JVP should not emit fix_value.
    with config.fix_reduce_chooser_jvp(False):
      jaxpr = jax.make_jaxpr(jax.grad(jnp.max))(x)
      self.assertNotIn(lax_internal.fix_value_p, [e.primitive for e in jaxpr.jaxpr.eqns])

    # Zero-tangent fast path for reduce_max / reduce_min should not emit fix_value.
    with config.fix_reduce_chooser_jvp(True):
      jaxpr = jax.make_jaxpr(jax.grad(lambda x, y: jnp.max(x) + jnp.sum(y), argnums=1))(x, x)
      self.assertNotIn(lax_internal.fix_value_p, [e.primitive for e in jaxpr.jaxpr.eqns])

    # Partitioning (jax_partitioning=True) must preserve the optimization_barrier.
    with config.jax_partitioning(True):
      hlo_text = jax.jit(lax_internal.fix_value).lower(x).as_text()
      self.assertIn('optimization_barrier', hlo_text)
      self.assertIn('xla_fix_value', hlo_text)

  @jtu.sample_product(use_remat3=[False, True])
  def test_fix_value_prevents_remat(self, use_remat3):
    with config.remat3(use_remat3):
      @partial(jax.checkpoint, policy=jax.checkpoint_policies.nothing_saveable)
      def f(x):
        y = lax_internal.fix_value(jnp.sin(x) + 1.0)
        return jnp.sum(y * y)

      x = jnp.array([0.5, 1.0, -0.3], dtype=jnp.float32)
      expected = jax.value_and_grad(lambda x: jnp.sum((jnp.sin(x) + 1.0) ** 2))(x)
      self.assertAllClose(jax.jit(jax.value_and_grad(f))(x), expected)
      if not use_remat3:
        remat_eqns = [e for e in jax.make_jaxpr(jax.grad(f))(x).jaxpr.eqns
                      if e.primitive.name == 'remat2']
        self.assertLen(remat_eqns, 1)
        self.assertGreaterEqual(len(remat_eqns[0].invars), 2)

  @jtu.skip_on_devices("tpu")
  def test_reduce_max_jvp_under_jit(self):
    # Regression test for https://github.com/jax-ml/jax/issues/43431
    a = 0.9
    rng = np.random.default_rng(1)
    u = rng.standard_normal((300, 3))
    qs = np.zeros((300, 4))
    qs[:, 1:] = rng.uniform(1.5, 4.0, (300, 1)) * u / np.linalg.norm(u, axis=1)[:, None]
    with jax.enable_x64(), config.fix_reduce_chooser_jvp(True):
      qs = jnp.asarray(qs)
      for op in (jnp.max, jnp.min):
        def f(q, op=op):
          d = q[1] * q[1] + q[2] * q[2] + q[3] * q[3] - a * a
          w = 2 * a * q[3]
          return op(jnp.stack([d, w])) * jnp.sqrt(1 + jnp.square(w / d))
        expected = jax.vmap(jax.jacfwd(f))(qs)
        self.assertAllClose(jax.jit(jax.vmap(jax.grad(f)))(qs), expected, rtol=1e-10)
        grad_f = jax.jit(jax.grad(f))
        self.assertAllClose(jnp.stack([grad_f(q) for q in qs]), expected, rtol=1e-10)

  @jtu.sample_product(use_remat3=[False, True])
  def test_reduce_max_checkpoint_propagates_bool_mask(self, use_remat3):
    with config.remat3(use_remat3), config.fix_reduce_chooser_jvp(True):
      @partial(jax.checkpoint, policy=jax.checkpoint_policies.nothing_saveable)
      def f(x):
        return jnp.sum(jnp.max(jnp.sin(x) * jnp.cos(x) + x, axis=-1))

      x = jnp.linspace(-1.0, 1.0, 24, dtype=jnp.float32).reshape(4, 6)
      self.assertAllClose(jax.jit(jax.grad(f))(x), jax.jacfwd(f)(x), rtol=1e-5)
      if not use_remat3:
        remat_eqns = [e for e in jax.make_jaxpr(jax.grad(f))(x).jaxpr.eqns
                      if e.primitive.name == 'remat2']
        self.assertLen(remat_eqns, 1)
        res_avals = [v.aval for v in remat_eqns[0].invars]
        # Saved residuals: bool mask and input x (not float intermediate y).
        self.assertLen([a for a in res_avals if a.shape == x.shape and a.dtype == np.bool_], 1)
        self.assertLen([a for a in res_avals if a.shape == x.shape and a.dtype == np.float32], 1)

  def test_reduce_max_bfloat16_grad_under_jit(self):
    # Regression test for https://github.com/jax-ml/jax/issues/43431
    x = jax.random.normal(jax.random.key(0), (64, 128), jnp.bfloat16)
    w = (jax.random.normal(jax.random.key(1), (128, 128)) / 11).astype(jnp.bfloat16)
    f = lambda x: jax.nn.gelu(x @ w)
    f_jit = jax.jit(f)
    loss = lambda x: jnp.max(f(x), axis=-1).astype(jnp.float32).sum()
    # Evaluate `f` under jit for the eager reference so intermediate bfloat16
    # rounding in un-jitted `gelu` does not create 1-ULP differences that break
    # row-max ties differently between eager and jitted execution.
    loss_ref = lambda x: jnp.max(f_jit(x), axis=-1).astype(jnp.float32).sum()
    with config.fix_reduce_chooser_jvp(True):
      g_eager, g_jit = jax.grad(loss_ref)(x), jax.jit(jax.grad(loss))(x)
    for g in (g_eager, g_jit):
      self.assertEqual(int((g == 0).all(axis=1).sum()), 0)
    self.assertAllClose(g_jit, g_eager, rtol=1e-2, atol=1e-2)

  def test_reduce_max_masked_grad_under_jit(self):
    # Regression test for https://github.com/jax-ml/jax/issues/41706
    k1, k2, k3, k4 = jax.random.split(jax.random.key(0), 4)
    x = jax.random.normal(k1, (48, 6, 5), dtype=jnp.float32)
    w = jax.random.normal(k2, (5, 8), dtype=jnp.float32)
    b = jax.random.normal(k3, (8,), dtype=jnp.float32)
    mask = jax.random.bernoulli(k4, 0.6, (48, 6, 1)).at[:, 0].set(True)

    def f(b):
      with jax.numpy_rank_promotion('allow'):
        y = x @ w + 1.3862944 * b
      return jnp.max(y, axis=1, where=mask, initial=-jnp.inf).sum()

    expected = jnp.full((8,), 48 * 1.3862944, dtype=jnp.float32)
    with config.fix_reduce_chooser_jvp(True):
      for g in (jax.grad(f)(b), jax.jit(jax.grad(f))(b)):
        self.assertAllClose(g, expected, rtol=1e-4)

if __name__ == '__main__':
  absltest.main(testLoader=jtu.JaxTestLoader())
