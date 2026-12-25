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


import collections
from functools import partial
import itertools
import unittest

from absl.testing import absltest
from absl.testing import parameterized

import numpy as np

import jax
from jax import numpy as jnp

from jax._src import config
from jax._src import dtypes
from jax._src import test_util as jtu

config.parse_flags_with_absl()


nonempty_nonscalar_array_shapes = [(4,), (3, 4), (3, 1), (1, 4), (2, 1, 4), (2, 3, 4)]
nonempty_array_shapes = [()] + nonempty_nonscalar_array_shapes
one_dim_array_shapes = [(1,), (6,), (12,)]
empty_array_shapes = [(0,), (0, 4), (3, 0),]

scalar_shapes = [jtu.NUMPY_SCALAR_SHAPE, jtu.PYTHON_SCALAR_SHAPE]
array_shapes = nonempty_array_shapes + empty_array_shapes
nonzerodim_shapes = nonempty_nonscalar_array_shapes + empty_array_shapes
nonempty_shapes = scalar_shapes + nonempty_array_shapes
all_shapes = scalar_shapes + array_shapes

custom_float_dtypes = jtu.dtypes.custom_floats
float_dtypes = jtu.dtypes.all_floating
complex_dtypes = jtu.dtypes.complex
int_dtypes = jtu.dtypes.all_integer
unsigned_dtypes = jtu.dtypes.all_unsigned
bool_dtypes = jtu.dtypes.boolean
default_dtypes = float_dtypes + int_dtypes
inexact_dtypes = float_dtypes + complex_dtypes
number_dtypes = float_dtypes + complex_dtypes + int_dtypes + unsigned_dtypes
all_dtypes = number_dtypes + bool_dtypes

python_scalar_dtypes = [jnp.bool_, jnp.int_, jnp.float_, jnp.complex_]

def _valid_dtypes_for_shape(shape, dtypes):
  # Not all (shape, dtype) pairs are valid. In particular, Python scalars only
  # have one type in each category (float, bool, etc.)
  if shape is jtu.PYTHON_SCALAR_SHAPE:
    return [t for t in dtypes if t in python_scalar_dtypes]
  return dtypes

def _shape_and_dtypes(shapes, dtypes):
  for shape in shapes:
    for dtype in _valid_dtypes_for_shape(shape, dtypes):
      yield (shape, dtype)

def _compatible_shapes(shape):
  if np.ndim(shape) == 0 or shape in scalar_shapes:
    return [shape]
  return (shape[n:] for n in range(len(shape) + 1))

def _get_y_shapes(y_dtype, shape, rowvar):
  # Helper function for testCov.
  if y_dtype is None:
    return [None]
  if len(shape) == 1:
    return [shape]
  elif rowvar or shape[0] == 1:
    return [(1, shape[-1]), (2, shape[-1]), (5, shape[-1])]
  return [(shape[0], 1), (shape[0], 2), (shape[0], 5)]

def _numpy_minmax(a, axis=None, **kwargs):
  if jtu.numpy_version() >= (2, 6, 0):
    return np.minmax(a, axis, **kwargs)
  if isinstance(kwargs.get("initial", None), tuple):
    initial_min, initial_max = kwargs.pop("initial")
    kwargs_min = {**kwargs, "initial": initial_min}
    kwargs_max = {**kwargs, "initial": initial_max}
  else:
    kwargs_min = kwargs_max = kwargs
  return np.min(a, axis, **kwargs_min), np.max(a, axis, **kwargs_max)

def get_np_op(name):
  if name == "minmax" and not hasattr(np, name):
    return _numpy_minmax
  return getattr(np, name)

def get_jnp_op(name, use_method=False):
  if use_method:
    return lambda x, *args, **kwargs: getattr(jnp.asarray(x), name)(*args, **kwargs)
  return getattr(jnp, name)

def _to_dtype(arrs, dtype):
  return jax.tree.map(lambda x: x.astype(dtype), arrs)


OpRecord = collections.namedtuple(
  "OpRecord",
  ["name", "nargs", "dtypes", "shapes", "rng_factory", "diff_modes",
   "test_name", "check_dtypes", "tolerance", "inexact", "kwargs", "use_method"])

def op_record(name, nargs, dtypes, shapes, rng_factory, diff_modes,
              test_name=None, check_dtypes=True,
              tolerance=None, inexact=False, kwargs=None, use_method=False):
  test_name = test_name or name
  return OpRecord(name, nargs, dtypes, shapes, rng_factory, diff_modes,
                  test_name, check_dtypes, tolerance, inexact, kwargs, use_method)

JAX_REDUCER_RECORDS = [
    op_record("mean", 1, number_dtypes, nonempty_shapes, jtu.rand_default, [],
              inexact=True),
    op_record("prod", 1, all_dtypes, all_shapes, jtu.rand_small_positive, []),
    op_record("sum", 1, all_dtypes, all_shapes, jtu.rand_default, []),
    op_record("nanmean", 1, inexact_dtypes, nonempty_shapes, jtu.rand_some_nan,
              [], inexact=True),
    op_record("nanprod", 1, all_dtypes, all_shapes, jtu.rand_some_nan, []),
    op_record("nansum", 1, number_dtypes, all_shapes, jtu.rand_some_nan, []),
    # Array method versions
    op_record("mean", 1, number_dtypes, nonempty_shapes, jtu.rand_default, [],
              inexact=True, use_method=True),
    op_record("prod", 1, all_dtypes, all_shapes, jtu.rand_small_positive, [],
              use_method=True),
    op_record("sum", 1, all_dtypes, all_shapes, jtu.rand_default, [],
              use_method=True),
]

JAX_REDUCER_INITIAL_RECORDS = [
    op_record("prod", 1, all_dtypes, all_shapes, jtu.rand_small_positive, []),
    op_record("sum", 1, all_dtypes, all_shapes, jtu.rand_default, [],
              tolerance={jnp.bfloat16: 2e-2}),
    op_record("max", 1, all_dtypes + custom_float_dtypes, all_shapes, jtu.rand_default, []),
    op_record("min", 1, all_dtypes + custom_float_dtypes, all_shapes, jtu.rand_default, []),
    op_record("minmax", 1, all_dtypes + custom_float_dtypes, all_shapes, jtu.rand_default, []),
    op_record("nanprod", 1, inexact_dtypes, all_shapes, jtu.rand_small_positive, []),
    op_record("nansum", 1, inexact_dtypes, all_shapes, jtu.rand_default, [],
              tolerance={jnp.bfloat16: 3e-2}),
    op_record("nanmax", 1, inexact_dtypes, all_shapes, jtu.rand_default, []),
    op_record("nanmin", 1, inexact_dtypes, all_shapes, jtu.rand_default, []),
    # Array method versions
    op_record("prod", 1, all_dtypes, all_shapes, jtu.rand_small_positive, [],
              use_method=True),
    op_record("sum", 1, all_dtypes, all_shapes, jtu.rand_default, [],
              tolerance={jnp.bfloat16: 2e-2}, use_method=True),
    op_record("max", 1, all_dtypes + custom_float_dtypes, all_shapes, jtu.rand_default, [],
              use_method=True),
    op_record("min", 1, all_dtypes + custom_float_dtypes, all_shapes, jtu.rand_default, [],
              use_method=True),
]

JAX_REDUCER_WHERE_NO_INITIAL_RECORDS = [
    op_record("all", 1, bool_dtypes, all_shapes, jtu.rand_some_zero, []),
    op_record("any", 1, bool_dtypes, all_shapes, jtu.rand_some_zero, []),
    op_record("mean", 1, all_dtypes, nonempty_shapes, jtu.rand_default, [],
              inexact=True),
    op_record("var", 1, all_dtypes, nonempty_shapes, jtu.rand_default, [],
              inexact=True, tolerance={jnp.float16: 3e-3}),
    op_record("std", 1, all_dtypes, nonempty_shapes, jtu.rand_default, [],
              inexact=True, tolerance={jnp.float16: 3e-3}),
    op_record("nanmean", 1, inexact_dtypes, nonempty_shapes, jtu.rand_default, [],
              inexact=True, tolerance={np.float16: 3e-3}),
    op_record("nanvar", 1, inexact_dtypes, nonempty_shapes, jtu.rand_default, [],
              inexact=True, tolerance={np.float16: 3e-3}),
    op_record("nanstd", 1, inexact_dtypes, nonempty_shapes, jtu.rand_default, [],
              inexact=True, tolerance={np.float16: 1e-3}),
    # Array method versions
    op_record("all", 1, bool_dtypes, all_shapes, jtu.rand_some_zero, [],
              use_method=True),
    op_record("any", 1, bool_dtypes, all_shapes, jtu.rand_some_zero, [],
              use_method=True),
    op_record("mean", 1, all_dtypes, nonempty_shapes, jtu.rand_default, [],
              inexact=True, use_method=True),
    op_record("var", 1, all_dtypes, nonempty_shapes, jtu.rand_default, [],
              inexact=True, use_method=True, tolerance={jnp.float16: 3e-3}),
    op_record("std", 1, all_dtypes, nonempty_shapes, jtu.rand_default, [],
              inexact=True, use_method=True, tolerance={jnp.float16: 3e-3}),
]

JAX_REDUCER_NO_DTYPE_RECORDS = [
    op_record("all", 1, all_dtypes, all_shapes, jtu.rand_some_zero, []),
    op_record("any", 1, all_dtypes, all_shapes, jtu.rand_some_zero, []),
    op_record("max", 1, all_dtypes, nonempty_shapes, jtu.rand_default, []),
    op_record("min", 1, all_dtypes, nonempty_shapes, jtu.rand_default, []),
    op_record("minmax", 1, all_dtypes, nonempty_shapes, jtu.rand_default, []),
    op_record("var", 1, all_dtypes, nonempty_shapes, jtu.rand_default, [],
              inexact=True, tolerance={jnp.bfloat16: 2e-2}),
    op_record("std", 1, all_dtypes, nonempty_shapes, jtu.rand_default, [],
              inexact=True),
    op_record("nanmax", 1, all_dtypes, nonempty_shapes, jtu.rand_some_nan, []),
    op_record("nanmin", 1, all_dtypes, nonempty_shapes, jtu.rand_some_nan, []),
    op_record("nanvar", 1, all_dtypes, nonempty_shapes, jtu.rand_some_nan,
              [], inexact=True),
    op_record("nanstd", 1, all_dtypes, nonempty_shapes, jtu.rand_some_nan,
              [], inexact=True),
    op_record("ptp", 1, number_dtypes, nonempty_shapes, jtu.rand_default, []),
    # Array method versions
    op_record("all", 1, all_dtypes, all_shapes, jtu.rand_some_zero, [],
              use_method=True),
    op_record("any", 1, all_dtypes, all_shapes, jtu.rand_some_zero, [],
              use_method=True),
    op_record("max", 1, all_dtypes, nonempty_shapes, jtu.rand_default, [],
              use_method=True),
    op_record("min", 1, all_dtypes, nonempty_shapes, jtu.rand_default, [],
              use_method=True),
    op_record("var", 1, all_dtypes, nonempty_shapes, jtu.rand_default, [],
              inexact=True, tolerance={jnp.bfloat16: 2e-2}, use_method=True),
    op_record("std", 1, all_dtypes, nonempty_shapes, jtu.rand_default, [],
              inexact=True, use_method=True),
    op_record("ptp", 1, number_dtypes, nonempty_shapes, jtu.rand_default, [],
              use_method=True),
]

JAX_REDUCER_PROMOTE_INT_RECORDS = [
    op_record("prod", 1, all_dtypes, all_shapes, jtu.rand_small_positive, []),
    op_record("sum", 1, all_dtypes, all_shapes, jtu.rand_default, []),
    # Array method versions
    op_record("prod", 1, all_dtypes, all_shapes, jtu.rand_small_positive, [],
              use_method=True),
    op_record("sum", 1, all_dtypes, all_shapes, jtu.rand_default, [],
              use_method=True),
]

def _reducer_output_dtype(name: str, input_dtype: np.dtype, promote_integers: bool = True) -> np.dtype:
  if name in ['sum', 'prod', 'nansum', 'nanprod']:
    if input_dtype == bool:
      input_dtype = dtypes.to_numeric_dtype(input_dtype)
    if promote_integers:
      if dtypes.issubdtype(input_dtype, np.integer):
        default_int = (
          dtypes.default_uint_dtype()
          if dtypes.issubdtype(input_dtype, np.unsignedinteger)
          else dtypes.default_int_dtype()
        )
        if np.iinfo(input_dtype).bits < np.iinfo(default_int).bits:
          return default_int
  return input_dtype


class JaxNumpyReducerTests(jtu.JaxTestCase):
  """Tests for LAX-backed Numpy reduction operations."""

  def _GetArgsMaker(self, rng, shapes, dtypes, np_arrays=True):
    def f():
      out = [rng(shape, dtype or jnp.float_)
             for shape, dtype in zip(shapes, dtypes)]
      if np_arrays:
        return out
      return [jnp.asarray(a) if isinstance(a, (np.ndarray, np.generic)) else a
              for a in out]
    return f

  @parameterized.parameters(itertools.chain.from_iterable(
    jtu.sample_product_testcases(
      [dict(name=rec.name, rng_factory=rec.rng_factory, inexact=rec.inexact,
            use_method=rec.use_method)],
      [dict(shape=shape, axis=axis, dtype=dtype)
        for shape in rec.shapes
        for dtype in rec.dtypes
        for axis in list(range(-len(shape), len(shape))) + [None]
        if jtu.is_valid_shape(shape, dtype)
      ],
      out_dtype=[out_dtype for out_dtype in [None] + rec.dtypes
                  if out_dtype not in unsigned_dtypes],
      keepdims=[False, True],
    )
    for rec in JAX_REDUCER_RECORDS
  ))
  def testReducer(self, name, rng_factory, shape, dtype, out_dtype,
                  axis, keepdims, inexact, use_method):
    np_op = get_np_op(name)
    jnp_op = get_jnp_op(name, use_method)
    rng = rng_factory(self.rng())
    @jtu.ignore_warning(category=np.exceptions.ComplexWarning)
    @jtu.ignore_warning(category=RuntimeWarning,
                        message="Mean of empty slice.*")
    @jtu.ignore_warning(category=RuntimeWarning,
                        message="overflow encountered.*")
    def np_fun(x):
      x = np.asarray(x)
      if inexact:
        x = x.astype(dtypes.to_inexact_dtype(x.dtype))
      x_cast = x if dtype != jnp.bfloat16 else x.astype(np.float32)
      t = out_dtype if out_dtype != jnp.bfloat16 else np.float32
      if t is None:
        t = _reducer_output_dtype(name, x_cast.dtype)
      return np_op(x_cast, axis, dtype=t, keepdims=keepdims)

    jnp_fun = lambda x: jnp_op(x, axis, dtype=out_dtype, keepdims=keepdims)
    jnp_fun = jtu.ignore_warning(category=np.exceptions.ComplexWarning)(jnp_fun)
    args_maker = lambda: [rng(shape, dtype)]
    tol_spec = {np.float16: 1e-2, np.int16: 2e-7, np.int32: 1E-3,
                np.uint32: 3e-7, np.float32: 1e-3, np.complex64: 1e-3,
                np.float64: 1e-5, np.complex128: 1e-5}
    tol = jtu.tolerance(dtype, tol_spec)
    if out_dtype in [np.float16, dtypes.bfloat16]:
      # For 16-bit out_type, NumPy will accumulate in float32, while JAX
      # accumulates in 16-bit, so we need a larger tolerance.
      tol = 1e-1
    else:
      tol = max(tol, jtu.tolerance(out_dtype, tol_spec)) if out_dtype else tol
    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker,
                            check_dtypes=jnp.bfloat16 not in (dtype, out_dtype),
                            tol=tol)
    self._CompileAndCheck(jnp_fun, args_maker, atol=tol,
                          rtol=tol)

  @parameterized.parameters(itertools.chain.from_iterable(
    jtu.sample_product_testcases(
      [dict(name=rec.name, rng_factory=rec.rng_factory, inexact=rec.inexact,
            tolerance=rec.tolerance, use_method=rec.use_method)],
      [dict(shape=shape, axis=axis, dtype=dtype)
        for shape in rec.shapes for dtype in rec.dtypes
        for axis in list(range(-len(shape), len(shape))) + [None]
        if jtu.is_valid_shape(shape, dtype)
      ],
      keepdims=[False, True],
    )
    for rec in JAX_REDUCER_NO_DTYPE_RECORDS
  ))
  def testReducerNoDtype(self, name, rng_factory, shape, dtype, axis,
                         keepdims, inexact, tolerance, use_method):
    np_op = get_np_op(name)
    jnp_op = get_jnp_op(name, use_method)
    rng = rng_factory(self.rng())
    is_bf16_nan_test = (dtype == jnp.bfloat16 and
                        rng_factory.__name__ == 'rand_some_nan')
    @jtu.ignore_warning(category=RuntimeWarning,
                        message="Degrees of freedom <= 0 for slice.*")
    @jtu.ignore_warning(category=RuntimeWarning,
                        message="All-NaN (slice|axis) encountered.*")
    def np_fun(x):
      x = np.asarray(x)
      if inexact:
        x = x.astype(dtypes.to_inexact_dtype(x.dtype))
      x_cast = x if not is_bf16_nan_test else x.astype(np.float32)
      res = np_op(x_cast, axis, keepdims=keepdims)
      res = res if not is_bf16_nan_test else _to_dtype(res, jnp.bfloat16)
      return res

    jnp_fun = lambda x: jnp_op(x, axis, keepdims=keepdims)
    args_maker = lambda: [rng(shape, dtype)]
    tol = jtu.join_tolerance({np.float16: 0.002},
                             tolerance or jtu.default_tolerance())
    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker, tol=tol)
    self._CompileAndCheck(jnp_fun, args_maker, rtol=tol, atol=tol)

  @jtu.sample_product(name=["any", "all"], dtype=complex_dtypes)
  def testAnyAllImaginary(self, name, dtype):
    # Values whose real part is zero are still truthy.
    x = np.array([[0, 0], [0, 1j], [1j, 1j]], dtype=dtype)
    np_fun = partial(getattr(np, name), axis=1)
    jnp_fun = partial(getattr(jnp, name), axis=1)
    args_maker = lambda: [x]
    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker)
    self._CompileAndCheck(jnp_fun, args_maker)

  @jtu.sample_product(rec = JAX_REDUCER_INITIAL_RECORDS)
  def testReducerBadInitial(self, rec):
    jnp_op = get_jnp_op(rec.name, rec.use_method)
    arr = jnp.ones((2, 3, 4))
    initial = jnp.zeros((1, 2, 3))
    msg = r"initial value must be a scalar. Got array of shape \(1, 2, 3\)"
    with self.assertRaisesRegex(ValueError, msg):
      jnp_op(arr, axis=-1, initial=initial)

  @parameterized.parameters(itertools.chain.from_iterable(
    jtu.sample_product_testcases(
      [dict(name=rec.name, rng_factory=rec.rng_factory, inexact=rec.inexact,
            use_method=rec.use_method)],
      [dict(shape=shape, axis=axis, dtype=dtype)
        for shape in rec.shapes for dtype in rec.dtypes
        for axis in list(range(-len(shape), len(shape))) + [None]
        if jtu.is_valid_shape(shape, dtype)
      ],
      initial=[0, 1],
      keepdims=[False, True],
    )
    for rec in JAX_REDUCER_INITIAL_RECORDS
  ))
  def testReducerInitial(self, name, rng_factory, shape, dtype, axis,
                         keepdims, initial, inexact, use_method):
    np_op = get_np_op(name)
    jnp_op = get_jnp_op(name, use_method)
    rng = rng_factory(self.rng())
    is_bf16_nan_test = dtype == jnp.bfloat16 and rng_factory.__name__ == 'rand_some_nan'
    @jtu.ignore_warning(category=RuntimeWarning,
                        message="Degrees of freedom <= 0 for slice.*")
    @jtu.ignore_warning(category=np.exceptions.ComplexWarning)
    def np_fun(x):
      x = np.asarray(x)
      if inexact:
        x = x.astype(dtypes.to_inexact_dtype(x.dtype))
      x_cast = x if not is_bf16_nan_test else x.astype(np.float32)
      res = np_op(x_cast, axis, keepdims=keepdims, initial=initial)
      res = res if not is_bf16_nan_test else _to_dtype(res, jnp.bfloat16)
      return _to_dtype(res, _reducer_output_dtype(name, x.dtype))

    jnp_fun = lambda x: jnp_op(x, axis, keepdims=keepdims, initial=initial)
    jnp_fun = jtu.ignore_warning(category=np.exceptions.ComplexWarning)(jnp_fun)
    args_maker = lambda: [rng(shape, dtype)]
    tol = {jnp.bfloat16: 3E-2, jnp.float16: 1E-2}
    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker, rtol=tol, atol=tol)
    self._CompileAndCheck(jnp_fun, args_maker)

  @parameterized.parameters(itertools.chain.from_iterable(
    jtu.sample_product_testcases(
      [dict(name=rec.name, rng_factory=rec.rng_factory, inexact=rec.inexact,
            use_method=rec.use_method)],
      [dict(shape=shape, axis=axis, dtype=dtype)
        for shape in rec.shapes for dtype in rec.dtypes
        for axis in list(range(-len(shape), len(shape))) + [None]
        if jtu.is_valid_shape(shape, dtype)
      ],
      initial=[0, 1],
      keepdims=[False, True],
      promote_integers=[False, True],
    )
    for rec in JAX_REDUCER_PROMOTE_INT_RECORDS
  ))
  def testReducerPromoteInt(self, name, rng_factory, shape, dtype, axis,
                            keepdims, initial, inexact, promote_integers,
                            use_method):
    np_op = get_np_op(name)
    jnp_op = get_jnp_op(name, use_method)
    rng = rng_factory(self.rng())
    is_bf16_nan_test = (dtype == jnp.bfloat16 and
                        rng_factory.__name__ == 'rand_some_nan')
    @jtu.ignore_warning(category=RuntimeWarning,
                        message="Degrees of freedom <= 0 for slice.*")
    @jtu.ignore_warning(category=np.exceptions.ComplexWarning)
    def np_fun(x):
      x = np.asarray(x)
      if inexact:
        x = x.astype(dtypes.to_inexact_dtype(x.dtype))
      x_cast = x if not is_bf16_nan_test else x.astype(np.float32)
      res = np_op(x_cast, axis, keepdims=keepdims, initial=initial)
      res = res if not is_bf16_nan_test else _to_dtype(res, jnp.bfloat16)
      return _to_dtype(res, _reducer_output_dtype(name, x.dtype, promote_integers))

    jnp_fun = lambda x: jnp_op(x, axis, keepdims=keepdims, initial=initial, promote_integers=promote_integers)
    jnp_fun = jtu.ignore_warning(category=np.exceptions.ComplexWarning)(jnp_fun)
    args_maker = lambda: [rng(shape, dtype)]
    tol = {jnp.bfloat16: 3E-2, jnp.float16: 5e-3}
    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker, rtol=tol)
    self._CompileAndCheck(jnp_fun, args_maker)

  @parameterized.parameters(itertools.chain.from_iterable(
    jtu.sample_product_testcases(
      [dict(name=rec.name, rng_factory=rec.rng_factory, inexact=rec.inexact,
            use_method=rec.use_method)],
      [dict(shape=shape, axis=axis)
        for shape in rec.shapes if np.prod(shape) == 0
        for axis in range(-len(shape), len(shape)) if shape[axis] >= 1
      ],
      dtype=rec.dtypes,
      keepdims=[False, True],
    )
    for rec in JAX_REDUCER_INITIAL_RECORDS
  ))
  def testReducerNoInitialZeroDims(self, name, rng_factory, shape, dtype, axis,
                                   keepdims, inexact, use_method):
    np_op = get_np_op(name)
    jnp_op = get_jnp_op(name, use_method)
    rng = rng_factory(self.rng())
    is_bf16_nan_test = dtype == jnp.bfloat16 and rng_factory.__name__ == 'rand_some_nan'
    @jtu.ignore_warning(category=RuntimeWarning,
                        message="Degrees of freedom <= 0 for slice.*")
    @jtu.ignore_warning(category=np.exceptions.ComplexWarning)
    def np_fun(x):
      x = np.asarray(x)
      if inexact:
        x = x.astype(dtypes.to_inexact_dtype(x.dtype))
      x_cast = x if not is_bf16_nan_test else x.astype(np.float32)
      res = np_op(x_cast, axis, keepdims=keepdims)
      res = res if not is_bf16_nan_test else _to_dtype(res, jnp.bfloat16)
      return _to_dtype(res, _reducer_output_dtype(name, x.dtype))

    jnp_fun = lambda x: jnp_op(x, axis, keepdims=keepdims)
    jnp_fun = jtu.ignore_warning(category=np.exceptions.ComplexWarning)(jnp_fun)
    args_maker = lambda: [rng(shape, dtype)]
    tol = {jnp.bfloat16: 3E-2}
    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker, rtol=tol)
    self._CompileAndCheck(jnp_fun, args_maker)

  @parameterized.parameters(itertools.chain.from_iterable(
    jtu.sample_product_testcases(
      [dict(name=rec.name, rng_factory=rec.rng_factory, inexact=rec.inexact,
            tol=rec.tolerance, use_method=rec.use_method)],
      [dict(shape=shape, axis=axis, dtype=dtype, whereshape=whereshape)
        for shape in rec.shapes for dtype in rec.dtypes
        for axis in list(range(-len(shape), len(shape))) + [None]
        if jtu.is_valid_shape(shape, dtype)
        for whereshape in _compatible_shapes(shape)
      ],
      initial=[0, 1],
      keepdims=[False, True],
    )
    for rec in JAX_REDUCER_INITIAL_RECORDS
  ))
  def testReducerWhere(self, name, rng_factory, shape, dtype, axis,
                       keepdims, initial, inexact, whereshape, tol, use_method):
    np_op = get_np_op(name)
    jnp_op = get_jnp_op(name, use_method)
    if (shape in [()] + scalar_shapes and
        dtype in [jnp.int16, jnp.uint16] and
        name in ["min", "max"]):
      self.skipTest("Known XLA failure; see https://github.com/jax-ml/jax/issues/4971.")
    rng = rng_factory(self.rng())
    is_bf16_nan_test = dtype == jnp.bfloat16 and rng_factory.__name__ == 'rand_some_nan'
    # Do not pass where via args_maker as that is incompatible with _promote_like_jnp.
    where = jtu.rand_bool(self.rng())(whereshape, np.bool_)
    @jtu.ignore_warning(category=RuntimeWarning,
                        message="Degrees of freedom <= 0 for slice.*")
    @jtu.ignore_warning(category=np.exceptions.ComplexWarning)
    def np_fun(x):
      x = np.asarray(x)
      if inexact:
        x = x.astype(dtypes.to_inexact_dtype(x.dtype))
      x_cast = x if not is_bf16_nan_test else x.astype(np.float32)
      res = np_op(x_cast, axis, keepdims=keepdims, initial=initial, where=where)
      res = res if not is_bf16_nan_test else _to_dtype(res, jnp.bfloat16)
      return _to_dtype(res, _reducer_output_dtype(name, x.dtype))

    jnp_fun = lambda x: jnp_op(x, axis, keepdims=keepdims, initial=initial, where=where)
    jnp_fun = jtu.ignore_warning(category=np.exceptions.ComplexWarning)(jnp_fun)
    args_maker = lambda: [rng(shape, dtype)]
    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker, atol=tol, rtol=tol)
    self._CompileAndCheck(jnp_fun, args_maker)

  @jtu.sample_product(rec=JAX_REDUCER_INITIAL_RECORDS)
  def testReducerWhereNonBooleanErrorInitial(self, rec):
    dtype = rec.dtypes[0]
    x = jnp.zeros((10,), dtype)
    where = jnp.ones(10, dtype=int)
    func = get_jnp_op(rec.name, rec.use_method)
    with self.assertRaisesRegex(
        ValueError, f"jnp.{rec.name}: where must be None or a boolean array"):
      func(x, where=where, initial=jnp.array(0, dtype=dtype))

  @jtu.sample_product(rec=JAX_REDUCER_WHERE_NO_INITIAL_RECORDS)
  def testReducerWhereNonBooleanErrorNoInitial(self, rec):
    dtype = rec.dtypes[0]
    x = jnp.zeros((10,), dtype)
    where = jnp.ones(10, dtype=int)
    func = get_jnp_op(rec.name, rec.use_method)
    with self.assertRaisesRegex(
        ValueError, f"jnp.{rec.name}: where must be None or a boolean array"):
      func(x, where=where)

  @parameterized.parameters(itertools.chain.from_iterable(
    jtu.sample_product_testcases(
      [dict(name=rec.name, rng_factory=rec.rng_factory, inexact=rec.inexact,
            tol=rec.tolerance, use_method=rec.use_method)],
      [dict(shape=shape, axis=axis, dtype=dtype, whereshape=whereshape)
        for shape in rec.shapes for dtype in rec.dtypes
        for whereshape in _compatible_shapes(shape)
        for axis in list(range(-len(shape), len(shape))) + [None]
        if jtu.is_valid_shape(shape, dtype)
      ],
      keepdims=[False, True],
    ) for rec in JAX_REDUCER_WHERE_NO_INITIAL_RECORDS
  ))
  def testReducerWhereNoInitial(self, name, rng_factory, shape, dtype, axis,
                                keepdims, inexact, whereshape, tol, use_method):
    np_op = get_np_op(name)
    jnp_op = get_jnp_op(name, use_method)
    rng = rng_factory(self.rng())
    is_bf16_nan_test = dtype == jnp.bfloat16
    # Do not pass where via args_maker as that is incompatible with _promote_like_jnp.
    where = jtu.rand_bool(self.rng())(whereshape, np.bool_)
    @jtu.ignore_warning(category=RuntimeWarning,
                        message="Degrees of freedom <= 0 for slice.*")
    @jtu.ignore_warning(category=RuntimeWarning,
                        message="Mean of empty slice.*")
    @jtu.ignore_warning(category=RuntimeWarning,
                        message="invalid value encountered.*")
    @jtu.ignore_warning(category=np.exceptions.ComplexWarning)
    def np_fun(x):
      x = np.asarray(x)
      if inexact:
        x = x.astype(dtypes.to_inexact_dtype(x.dtype))
      x_cast = x if not is_bf16_nan_test else x.astype(np.float32)
      res = np_op(x_cast, axis, keepdims=keepdims, where=where)
      res = res if not is_bf16_nan_test else _to_dtype(res, jnp.bfloat16)
      return res

    jnp_fun = lambda x: jnp_op(x, axis, keepdims=keepdims, where=where)
    jnp_fun = jtu.ignore_warning(category=np.exceptions.ComplexWarning)(jnp_fun)
    args_maker = lambda: [rng(shape, dtype)]
    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker, atol=tol, rtol=tol)
    self._CompileAndCheck(jnp_fun, args_maker)

  def testReductionOfOutOfBoundsAxis(self):  # Issue 888
    x = jnp.ones((3, 4))
    self.assertRaises(ValueError, lambda: jnp.sum(x, axis=2))

  def testReductionWithRepeatedAxisError(self):
    with self.assertRaisesRegex(ValueError, r"duplicate value in 'axis': \(0, 0\)"):
      jnp.sum(jnp.arange(3), (0, 0))

  @jtu.sample_product(
    [dict(shape=shape, dtype=dtype, axis=axis, weights_shape=weights_shape)
      for shape, dtype in _shape_and_dtypes(nonempty_shapes, number_dtypes)
      for axis in list(range(-len(shape), len(shape))) + [None] + [tuple(range(len(shape)))]
      # `weights_shape` is either `None`, same as the averaged axis, or same as
      # that of the input
      for weights_shape in ([None, shape] if axis is None or len(shape) == 1 or isinstance(axis, tuple)
                            else [None, (shape[axis],), shape])
    ],
    keepdims=[False, True],
    returned=[False, True],
  )
  def testAverage(self, shape, dtype, axis, weights_shape, returned, keepdims):
    rng = jtu.rand_default(self.rng())
    kwds = dict(returned=returned, keepdims=keepdims)
    if weights_shape is None:
      np_fun = lambda x: np.average(x, axis, **kwds)
      jnp_fun = lambda x: jnp.average(x, axis, **kwds)
      args_maker = lambda: [rng(shape, dtype)]
    else:
      np_fun = lambda x, weights: np.average(x, axis, weights, **kwds)
      jnp_fun = lambda x, weights: jnp.average(x, axis, weights, **kwds)
      args_maker = lambda: [rng(shape, dtype), rng(weights_shape, dtype)]
    np_fun = jtu.promote_like_jnp(np_fun, inexact=True)
    tol = {dtypes.bfloat16: 2e-1, np.float16: 1e-2, np.float32: 1e-5,
           np.float64: 1e-12, np.complex64: 1e-5}
    check_dtypes = shape is not jtu.PYTHON_SCALAR_SHAPE
    try:
      self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker,
                              check_dtypes=check_dtypes, tol=tol)
    except ZeroDivisionError:
      self.skipTest("don't support checking for ZeroDivisionError")
    self._CompileAndCheck(jnp_fun, args_maker, check_dtypes=check_dtypes,
                          rtol=tol, atol=tol)

  @parameterized.parameters(
      dict(shape=(2, 3, 4), axis=(1, 2)),
      dict(shape=(2, 3, 4), axis=(2, 0)),
      dict(shape=(2, 3, 4), axis=(0, 1, 2)),
      dict(shape=(2, 3, 4), axis=(2, 0, 1)),
      dict(shape=(2, 3, 4), axis=(2, 1, 0)),
      dict(shape=(2, 3, 4, 5), axis=(3, 0)),
      dict(shape=(2, 3, 4, 5), axis=(3, 0, 2, 1)),
  )
  def testAverageNDWeights(self, shape, axis):
    weights_shape = tuple(shape[ax] for ax in axis)
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(shape, np.float32), rng(weights_shape, np.float32)]
    np_fun = lambda x, weights: np.average(x, axis, weights)
    jnp_fun = lambda x, weights: jnp.average(x, axis, weights)
    tol = {dtypes.bfloat16: 2e-1, np.float16: 1e-2, np.float32: 1e-5,
           np.float64: 1e-12, np.complex64: 1e-5}
    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker, tol=tol)
    self._CompileAndCheck(jnp_fun, args_maker)

  @jtu.sample_product(
    test_fns=[(np.var, jnp.var), (np.std, jnp.std)],
    shape=[(5,), (10, 5)],
    dtype=all_dtypes,
    out_dtype=inexact_dtypes,
    axis=[None, 0, -1],
    ddof_correction=[(0, None), (1, None), (1, 0), (0, 0), (0, 1), (0, 2)],
    keepdims=[False, True],
  )
  def testStdOrVar(self, test_fns, shape, dtype, out_dtype, axis, ddof_correction, keepdims):
    np_fn, jnp_fn = test_fns
    ddof, correction = ddof_correction
    rng = jtu.rand_default(self.rng())
    args_maker = self._GetArgsMaker(rng, [shape], [dtype])
    @jtu.ignore_warning(category=RuntimeWarning,
                        message="Degrees of freedom <= 0 for slice.")
    @jtu.ignore_warning(category=np.exceptions.ComplexWarning)
    def np_fun(x):
      # setup ddof and correction kwargs excluding case when correction is not specified
      ddof_correction_kwargs = {"ddof": ddof}
      if correction is not None:
        ddof_correction_kwargs["correction"] = correction
      # Numpy fails with bfloat16 inputs
      out = np_fn(x.astype(np.float32 if dtype == dtypes.bfloat16 else dtype),
                   dtype=np.float32 if out_dtype == dtypes.bfloat16 else out_dtype,
                   axis=axis, keepdims=keepdims, **ddof_correction_kwargs)
      return out.astype(out_dtype)
    jnp_fun = partial(jnp_fn, dtype=out_dtype, axis=axis, ddof=ddof, correction=correction,
                      keepdims=keepdims)
    tol = jtu.tolerance(out_dtype, {np.float16: 1e-1, np.float32: 1e-3,
                                    np.float64: 1e-3, np.complex128: 1e-6})
    if (jnp.issubdtype(dtype, jnp.complexfloating) and
        not jnp.issubdtype(out_dtype, jnp.complexfloating)):
      self.assertRaises(ValueError, jnp_fun, *args_maker())
    elif (correction is not None and ddof != 0):
      self.assertRaises(ValueError, jnp_fun, *args_maker())
    else:
      self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker,
                              tol=tol)
      self._CompileAndCheck(jnp_fun, args_maker, rtol=tol,
                            atol=tol)

  @jtu.sample_product(
    jnp_fn=[jnp.var, jnp.std],
    size=[0, 1, 2]
  )
  def testStdOrVarLargeDdofReturnsNan(self, jnp_fn, size):
    # test for https://github.com/jax-ml/jax/issues/21330
    x = jnp.arange(size)
    self.assertTrue(np.isnan(jnp_fn(x, ddof=size)))
    self.assertTrue(np.isnan(jnp_fn(x, ddof=size + 1)))
    self.assertTrue(np.isnan(jnp_fn(x, ddof=size + 2)))

  @jtu.sample_product(
    test_fn=['nanvar', 'nanstd'],
    shape=[(5,), (10, 5)],
    dtype=all_dtypes,
    out_dtype=inexact_dtypes,
    axis=[None, 0, -1],
    ddof_correction=[(None, None), (0, None), (1, None), (2, None),
                     (None, 0), (None, 1), (None, 2), (0, 0), (1, 0)],
    keepdims=[False, True],
  )
  def testNanStdOrVar(self, test_fn, shape, dtype, out_dtype, axis, ddof_correction, keepdims):
    np_fn = getattr(np, test_fn)
    jnp_fn = getattr(jnp, test_fn)
    ddof, correction = ddof_correction
    rng = jtu.rand_some_nan(self.rng())
    args_maker = self._GetArgsMaker(rng, [shape], [dtype])
    @jtu.ignore_warning(category=RuntimeWarning,
                        message="Degrees of freedom <= 0 for slice.")
    @jtu.ignore_warning(category=np.exceptions.ComplexWarning)
    def np_fun(x):
      ddof_correction_kwargs = {}
      if ddof is not None:
        ddof_correction_kwargs["ddof"] = ddof
      if correction is not None:
        ddof_correction_kwargs["correction"] = correction
      # Numpy fails with bfloat16 inputs
      out = np_fn(x.astype(np.float32 if dtype == dtypes.bfloat16 else dtype),
                  dtype=np.float32 if out_dtype == dtypes.bfloat16 else out_dtype,
                  axis=axis, keepdims=keepdims, **ddof_correction_kwargs)
      return out.astype(out_dtype)
    jnp_fun = partial(jnp_fn, dtype=out_dtype, axis=axis, ddof=ddof, correction=correction,
                      keepdims=keepdims)
    tol = jtu.tolerance(out_dtype, {np.float16: 1e-1, np.float32: 1e-3,
                                    np.float64: 1e-3, np.complex64: 1e-3,
                                    np.complex128: 5e-4})
    if (jnp.issubdtype(dtype, jnp.complexfloating) and
        not jnp.issubdtype(out_dtype, jnp.complexfloating)):
      self.assertRaises(ValueError, lambda: jnp_fun(*args_maker()))
    elif ddof is not None and correction is not None:
      self.assertRaises(ValueError, lambda: jnp_fun(*args_maker()))
    else:
      self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker,
                              tol=tol)
      self._CompileAndCheck(jnp_fun, args_maker, rtol=tol,
                            atol=tol)

  def testNanStdGrad(self):
    # Regression test for https://github.com/jax-ml/jax/issues/8128
    x = jnp.arange(5.0).at[0].set(jnp.nan)
    y = jax.grad(jnp.nanvar)(x)
    self.assertAllClose(y, jnp.array([0.0, -0.75, -0.25, 0.25, 0.75]), check_dtypes=False)

    z = jax.grad(jnp.nanstd)(x)
    self.assertEqual(jnp.isnan(z).sum(), 0)

  @jtu.sample_product(
  [
    dict(shape=(5,), axis=None),
    dict(shape=(5,), axis=0),
    dict(shape=(5,), axis=-1),
    dict(shape=(10, 5), axis=None),
    dict(shape=(10, 5), axis=0),
    dict(shape=(10, 5), axis=1),
    dict(shape=(10, 5), axis=-1),
    dict(shape=(10, 5), axis=(0, 1)),
    dict(shape=(5, 4, 3), axis=(0, 2)),
    dict(shape=(5, 4, 3), axis=(1, -1)),
  ],
  jnp_fn_name=["var", "std", "nanvar", "nanstd"],
  dtype=inexact_dtypes + int_dtypes,
  ddof=[0, 1],
  keepdims=[False, True],
  )
  def testReducerWithMean(self, jnp_fn_name, shape, dtype, axis, ddof, keepdims):
    """Tests variance and standard deviation functions with a pre-supplied mean."""
    jnp_fn = getattr(jnp, jnp_fn_name)
    np_fn = getattr(np, jnp_fn_name)
    is_nan_test = "nan" in jnp_fn_name

    # Generate a random mean value. This should have NaNs if the test is for NaNs.
    input_rng = jtu.rand_some_nan(self.rng()) if is_nan_test else jtu.rand_default(self.rng())
    # Generate a random mean value. This should never have NaNs.
    mean_rng = jtu.rand_default(self.rng())
    mean_shape = np.mean(np.zeros(shape, dtype=dtype), axis=axis, keepdims=True).shape
    mean_dtype = dtypes.to_inexact_dtype(dtype)

    args_maker = lambda: [input_rng(shape, dtype), mean_rng(mean_shape, mean_dtype)]

    def jnp_wrapper(x, mean_val):
      return jnp_fn(x, axis=axis, ddof=ddof, keepdims=keepdims, mean=mean_val)

    @jtu.ignore_warning(category=RuntimeWarning, message="Degrees of freedom <= 0 for slice.")
    @jtu.ignore_warning(category=np.exceptions.ComplexWarning)
    def np_wrapper(x, mean_val):
      if dtype in int_dtypes:
        x = x.astype(dtypes.to_inexact_dtype(x.dtype))
      x_cast = x.astype(np.float32) if x.dtype == dtypes.bfloat16 else x
      mean_cast = mean_val.astype(np.float32) if mean_val.dtype == dtypes.bfloat16 else mean_val
      return np_fn(x_cast, axis=axis, ddof=ddof, keepdims=keepdims, mean=mean_cast)

    tol_spec = {np.float16: 1e-1, np.float32: 1e-3, np.float64: 1e-5, np.complex128: 1e-6,
                np.int8: 1e-4, np.int16: 1e-4, np.int32: 1e-4, np.int64: 1e-5}
    self._CheckAgainstNumpy(np_wrapper, jnp_wrapper, args_maker,
                            check_dtypes=dtype != jnp.bfloat16,
                            tol=tol_spec)
    self._CompileAndCheck(jnp_wrapper, args_maker, rtol=tol_spec, atol=tol_spec)

  @jtu.sample_product(
    [dict(shape=shape, dtype=dtype, y_dtype=y_dtype, rowvar=rowvar,
          y_shape=y_shape)
      for shape in [(5,), (10, 5), (5, 10)]
      for dtype in all_dtypes
      for y_dtype in [None, dtype]
      for rowvar in [True, False]
      for y_shape in _get_y_shapes(y_dtype, shape, rowvar)
    ],
    bias=[True, False],
    ddof=[None, 2, 3],
    fweights=[True, False],
    aweights=[True, False],
  )
  @jax.numpy_dtype_promotion('standard')  # This test explicitly exercises mixed type promotion
  @jax.default_matmul_precision('float32')
  def testCov(self, shape, dtype, y_shape, y_dtype, rowvar, ddof, bias, fweights, aweights):
    rng = jtu.rand_default(self.rng())
    wrng = jtu.rand_positive(self.rng())
    wdtype = np.real(dtype(0)).dtype
    wshape = shape[-1:] if rowvar or shape[0] == 1 else shape[:1]

    args_maker = lambda: [rng(shape, dtype),
                          rng(y_shape, y_dtype) if y_dtype else None,
                          wrng(wshape, int) if fweights else None,
                          wrng(wshape, wdtype) if aweights else None]
    kwargs = dict(rowvar=rowvar, ddof=ddof, bias=bias)
    np_fun = lambda m, y, f, a: np.cov(m, y, fweights=f, aweights=a, **kwargs)
    jnp_fun = lambda m, y, f, a: jnp.cov(m, y, fweights=f, aweights=a, **kwargs)
    tol = {jnp.bfloat16: 5E-2, np.float16: 1E-2, np.float32: 1e-5,
           np.float64: 1e-13, np.complex64: 1e-5, np.complex128: 1e-13}
    tol = jtu.join_tolerance(tol, jtu.tolerance(dtype))
    self._CheckAgainstNumpy(
        np_fun, jnp_fun, args_maker, check_dtypes=False, tol=tol)
    self._CompileAndCheck(jnp_fun, args_maker, atol=tol,
                          rtol=tol)

  @jtu.sample_product(
    shape=[(0,), (3, 0), (0, 5)],
    dtype=jtu.dtypes.floating,
    rowvar=[True, False],
  )
  @jax.numpy_dtype_promotion('standard')  # This test explicitly exercises mixed type promotion
  @jax.default_matmul_precision('float32')
  def testEmptyCov(self, shape, dtype, rowvar):
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(shape, dtype)]
    ignore_warning = jtu.ignore_warning(
      category=RuntimeWarning,
      message="(Mean of empty slice|[Ii]nvalid value|Degrees of freedom|divide by zero)")
    np_fun = ignore_warning(partial(np.cov, rowvar=rowvar))
    jnp_fun = partial(jnp.cov, rowvar=rowvar)
    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker, check_dtypes=False)
    self._CompileAndCheck(jnp_fun, args_maker)

  @jtu.sample_product(
      shape=[(1, 3), (3, 1)],
      rowvar=[True, False]
  )
  def testCovTransposeBehavior(self, shape, rowvar):
    # Tests compatibility with NumPy 2.2 API change:
    # https://github.com/numpy/numpy/pull/27661
    rng = jtu.rand_default(self.rng())
    args_maker = lambda: [rng(shape, np.float32)]
    np_fun = partial(np.cov, rowvar=rowvar, ddof=0)
    jnp_fun = partial(jnp.cov, rowvar=rowvar, ddof=0)
    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker, check_dtypes=False)
    self._CompileAndCheck(jnp_fun, args_maker)

  def testCovDtype(self):
    x = jnp.arange(5)
    result_bf16 = jnp.cov(x, dtype='bfloat16')
    self.assertEqual(result_bf16.dtype, np.dtype('bfloat16'))

    with self.assertRaisesRegex(ValueError, "cov: dtype must be a subclass of float or complex"):
      jnp.cov(x, dtype=int)


  @jtu.sample_product(
    [dict(op=op, q_rng=q_rng)
      for (op, q_rng) in (
        ("percentile", partial(jtu.rand_uniform, low=0., high=100.)),
        ("quantile", partial(jtu.rand_uniform, low=0., high=1.)),
        ("nanpercentile", partial(jtu.rand_uniform, low=0., high=100.)),
        ("nanquantile", partial(jtu.rand_uniform, low=0., high=1.)),
      )
    ],
    [dict(a_shape=a_shape, axis=axis)
      for a_shape, axis in (
        ((), None),
        ((), ()),
        ((7,), None),
        ((6, 7,), None),
        ((47, 7), 0),
        ((47, 7), ()),
        ((4, 101), 1),
        ((4, 47, 7), (1, 2)),
        ((4, 47, 7), (0, 2)),
        ((4, 47, 7), (1, 0, 2)),
      )
    ],
    a_dtype=default_dtypes,
    q_dtype=[np.float32],
    q_shape=scalar_shapes + [(1,), (4,)],
    keepdims=[False, True],
    method=['linear', 'lower', 'higher', 'nearest', 'midpoint'],
  )
  def testQuantile(self, op, q_rng, a_shape, a_dtype, q_shape, q_dtype,
                   axis, keepdims, method):
    a_rng = jtu.rand_some_nan(self.rng())
    q_rng = q_rng(self.rng())
    if "median" in op:
      args_maker = lambda: [a_rng(a_shape, a_dtype)]
    else:
      args_maker = lambda: [a_rng(a_shape, a_dtype), q_rng(q_shape, q_dtype)]

    @jtu.ignore_warning(category=RuntimeWarning,
                        message="All-NaN slice encountered")
    def np_fun(*args):
      args = [x if jnp.result_type(x) != jnp.bfloat16 else
              np.asarray(x, np.float32) for x in args]
      return getattr(np, op)(*args, axis=axis, keepdims=keepdims,
                             method=method)
    jnp_fun = partial(getattr(jnp, op), axis=axis, keepdims=keepdims,
                      method=method)

    # TODO(phawkins): we currently set dtype=False because we aren't as
    # aggressive about promoting to float64. It's not clear we want to mimic
    # Numpy here.
    tol_spec = {np.float16: 4e-2, np.float32: 2e-4, np.float64: 5e-6}
    tol = max(jtu.tolerance(a_dtype, tol_spec),
              jtu.tolerance(q_dtype, tol_spec))
    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker, check_dtypes=False,
                            tol=tol)
    self._CompileAndCheck(jnp_fun, args_maker, rtol=tol)

  @jtu.sample_product(
    op=["quantile", "nanquantile"],
    q=[0, 1, np.array([0, 1], dtype=np.int32), True],
  )
  def testQuantileIntegerQ(self, op, q):
    a = jnp.arange(20, dtype=jnp.float32).reshape(5, 4)
    with self.assertRaisesRegex(TypeError, "q to be a floating-point value"):
      getattr(jnp, op)(a, q, axis=0)

  @unittest.skipIf(not config.enable_x64.value, "test requires X64")
  @jtu.run_on_devices("cpu")  # test is for CPU float64 precision
  def testPercentilePrecision(self):
    # Regression test for https://github.com/jax-ml/jax/issues/8513
    x = jnp.float64([1, 2, 3, 4, 7, 10])
    self.assertEqual(jnp.percentile(x, 50), 3.5)

  @jtu.sample_product(
      op=["quantile", "nanquantile", "percentile", "nanpercentile"],
      q_dtype=[np.float16, dtypes.bfloat16],
  )
  def testQuantileNarrowQDtype(self, op, q_dtype):
    # Regression test for https://github.com/jax-ml/jax/issues/43554
    q_val = 50.0 if "percentile" in op else 0.5
    q = np.asarray(q_val, dtype=q_dtype)
    is_nan_op = "nan" in op

    values = [100000.0, 100001.0, np.nan] if is_nan_op else [100000.0, 100001.0]
    x_high = np.array(values, dtype=np.float32)
    jnp_fn = getattr(jnp, op)
    np_fn = getattr(np, op)
    np_ref = lambda a, q_: np_fn(a, float(q_)).astype(a.dtype)

    args_maker_high = lambda: [x_high, q]
    self._CheckAgainstNumpy(np_ref, jnp_fn, args_maker_high, check_dtypes=True)
    self._CompileAndCheck(jnp_fn, args_maker_high, check_dtypes=True)

    x_300 = np.arange(300, dtype=np.float32)
    if is_nan_op:
      x_300 = np.concatenate((x_300, np.array([np.nan], dtype=np.float32)))
    args_maker_300 = lambda: [x_300, q]
    self._CheckAgainstNumpy(np_ref, jnp_fn, args_maker_300, check_dtypes=True)

    # Also verify weighted inverted_cdf works when q has narrower dtype than a/weights.
    w_high = np.ones_like(x_high)
    jnp_w_fn = lambda a, q_, w: jnp_fn(a, q_, weights=w, method="inverted_cdf")
    np_w_fn = lambda a, q_, w: np_fn(
        a, float(q_), weights=w, method="inverted_cdf").astype(a.dtype)
    self._CheckAgainstNumpy(
        np_w_fn, jnp_w_fn, lambda: [x_high, q, w_high], check_dtypes=True)

  @unittest.skipIf(not config.enable_x64.value, "test requires X64")
  def testQuantileFloat64NarrowQ(self):
    # Regression test for https://github.com/jax-ml/jax/issues/43554
    x = jnp.array([1e10, 1e10 + 1.0], dtype=jnp.float64)
    out = jnp.quantile(x, jnp.array(0.5, dtype=jnp.float32))
    self.assertEqual(out.dtype, jnp.float64)
    self.assertEqual(out, 1e10 + 0.5)

  @jtu.sample_product(
    [dict(a_shape=a_shape, axis=axis)
      for a_shape, axis in (
        ((), None),
        ((), ()),
        ((7,), None),
        ((6, 7,), None),
        ((47, 7), 0),
        ((4, 101), 1),
      )
    ],
    a_dtype=default_dtypes,
    keepdims=[False, True],
    op=["median", "nanmedian"],
  )
  def testMedian(self, op, a_shape, a_dtype, axis, keepdims):
    if op == "median":
      a_rng = jtu.rand_default(self.rng())
    else:
      a_rng = jtu.rand_some_nan(self.rng())
    args_maker = lambda: [a_rng(a_shape, a_dtype)]
    @jtu.ignore_warning(category=RuntimeWarning,
                        message="All-NaN slice encountered")
    def np_fun(*args):
      args = [x if jnp.result_type(x) != jnp.bfloat16 else
              np.asarray(x, np.float32) for x in args]
      return getattr(np, op)(*args, axis=axis, keepdims=keepdims)
    jnp_fun = partial(getattr(jnp, op), axis=axis, keepdims=keepdims)
    # TODO(phawkins): we currently set dtype=False because we aren't as
    # aggressive about promoting to float64. It's not clear we want to mimic
    # Numpy here.
    tol_spec = {np.float32: 2e-4, np.float64: 5e-6}
    tol = jtu.tolerance(a_dtype, tol_spec)
    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker, check_dtypes=False,
                            tol=tol)
    self._CompileAndCheck(jnp_fun, args_maker, rtol=tol)

  def testMeanLargeArray(self):
    # https://github.com/jax-ml/jax/issues/15068
    raise unittest.SkipTest("test is slow, but it passes!")
    x = jnp.ones((16, 32, 1280, 4096), dtype='int8')
    self.assertEqual(1.0, jnp.mean(x))
    self.assertEqual(1.0, jnp.mean(x, where=True))

  def testMeanVeryLargeArray(self):
    # https://github.com/jax-ml/jax/pull/30769
    x = jax.ShapeDtypeStruct((1 << 32,), jnp.dtype('float32'))
    jax.eval_shape(jnp.mean, x)

  def testStdLargeArray(self):
    # https://github.com/jax-ml/jax/issues/15068
    raise unittest.SkipTest("test is slow, but it passes!")
    x = jnp.ones((16, 32, 1280, 4096), dtype='int8')
    self.assertEqual(0.0, jnp.std(x))
    self.assertEqual(0.0, jnp.std(x, where=True))

  @jtu.sample_product(
      dtype=[np.dtype(np.float16), np.dtype(dtypes.bfloat16)],
  )
  def test_f16_mean(self, dtype):
    x = np.full(100_000, 1E-5, dtype=dtype)
    expected = np.mean(x.astype('float64')).astype(dtype)
    actual = jnp.mean(x)
    self.assertAllClose(expected, actual, atol=0)

  @jtu.sample_product(
    [dict(shape=shape, axis=axis)
      for shape in all_shapes
      for axis in list(
        range(-len(shape), len(shape))
      ) + ([None] if len(shape) == 1 else [])],
    [dict(dtype=dtype, out_dtype=out_dtype)
     for dtype in (all_dtypes+[None])
     for out_dtype in (
       complex_dtypes if np.issubdtype(dtype, np.complexfloating)
       else all_dtypes
      )
    ],
    include_initial=[False, True],
  )
  @jtu.ignore_warning(category=np.exceptions.ComplexWarning)
  @jax.numpy_dtype_promotion('standard')  # This test explicitly exercises mixed type promotion
  def testCumulativeSum(self, shape, axis, dtype, out_dtype, include_initial):
    rng = jtu.rand_some_zero(self.rng())

    # We currently "cheat" to ensure we have JAX arrays, not NumPy arrays as
    # input because we rely on JAX-specific casting behavior
    def args_maker():
      x = jnp.array(rng(shape, dtype))
      if out_dtype in unsigned_dtypes:
        x = 10 * jnp.abs(x)
      return [x]
    kwargs = dict(axis=axis, dtype=out_dtype, include_initial=include_initial)

    np_fun = lambda x: np.cumulative_sum(x, **kwargs)
    jnp_fun = lambda x: jnp.cumulative_sum(x, **kwargs)
    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker,
                            rtol={jnp.bfloat16: 5e-2})
    self._CompileAndCheck(jnp_fun, args_maker)

  @jtu.sample_product(
      shape=filter(lambda x: len(x) != 1, all_shapes), dtype=all_dtypes,
      include_initial=[False, True])
  def testCumulativeSumErrors(self, shape, dtype, include_initial):
    rng = jtu.rand_some_zero(self.rng())
    x = rng(shape, dtype)
    rank = jnp.asarray(x).ndim
    if rank == 0:
      msg = r"The input must be non-scalar to take"
      with self.assertRaisesRegex(ValueError, msg):
        jnp.cumulative_sum(x, include_initial=include_initial)
    elif rank > 1:
      msg = r"The input array has rank \d*, however"
      with self.assertRaisesRegex(ValueError, msg):
        jnp.cumulative_sum(x, include_initial=include_initial)

  def testCumulativeSumBool(self):
    out = jnp.cumulative_sum(jnp.array([[0.1], [0.1], [0.0]]), axis=-1,
                             dtype=jnp.bool_)
    np.testing.assert_array_equal(np.array([[True], [True], [False]]), out)

  @jtu.sample_product(
      dtype = [bool, np.float32, np.int8, np.int32],
      out_dtype = [None, bool, np.float32, np.int8, np.int32],
  )
  def test_cumsum_boolean(self, dtype, out_dtype):
    # Regression test for https://github.com/jax-ml/jax/issues/37991
    args_maker = lambda: [np.array([-1, 0, 1], dtype=dtype)]
    def np_op(x):
      expected_dtype = out_dtype or (dtype if dtype != bool else int)
      return np.cumsum(x, dtype=out_dtype).astype(expected_dtype)
    jnp_op = partial(jnp.cumsum, dtype=out_dtype)
    self._CheckAgainstNumpy(np_op, jnp_op, args_maker, check_dtypes=True)
    self._CompileAndCheck(jnp_op, args_maker, check_dtypes=True)

  @jtu.sample_product(
    [dict(shape=shape, axis=axis)
      for shape in all_shapes
      for axis in list(
        range(-len(shape), len(shape))
      ) + ([None] if len(shape) == 1 else [])],
    [dict(dtype=dtype, out_dtype=out_dtype)
     for dtype in (all_dtypes+[None])
     for out_dtype in (
       complex_dtypes if np.issubdtype(dtype, np.complexfloating)
       else all_dtypes
      )
    ],
    include_initial=[False, True],
  )
  @jtu.ignore_warning(category=np.exceptions.ComplexWarning)
  @jax.numpy_dtype_promotion('standard')  # This test explicitly exercises mixed type promotion
  def testCumulativeProd(self, shape, axis, dtype, out_dtype, include_initial):
    if jtu.is_device_tpu_at_least(6):
      raise unittest.SkipTest("TODO(b/364258243): Test fails on TPU v6+")
    rng = jtu.rand_some_zero(self.rng())

    # We currently "cheat" to ensure we have JAX arrays, not NumPy arrays as
    # input because we rely on JAX-specific casting behavior
    def args_maker():
      x = jnp.array(rng(shape, dtype))
      if out_dtype in unsigned_dtypes:
        x = 10 * jnp.abs(x)
      return [x]
    kwargs = dict(axis=axis, dtype=out_dtype, include_initial=include_initial)

    np_fun = lambda x: np.cumulative_prod(x, **kwargs)
    jnp_fun = lambda x: jnp.cumulative_prod(x, **kwargs)
    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker)
    self._CompileAndCheck(jnp_fun, args_maker)

  @jtu.sample_product(
    op=['sum', 'prod'],
    dtype=['float16', 'bfloat16'],
  )
  def testReducerF16Casts(self, op, dtype):
    rng = jtu.rand_default(self.rng())
    x = jnp.asarray(rng((10,), dtype))

    func = getattr(jnp, op)
    reduce_p = getattr(jax.lax, f"reduce_{op}_p")
    conv_elem_p = jax.lax.convert_element_type_p

    # Without dtype specified, the reduction is sandwiched between two casts.
    jaxpr1 = jax.make_jaxpr(func)(x)
    self.assertEqual(
      [eqn.primitive for eqn in jaxpr1.eqns],
      [conv_elem_p, reduce_p, conv_elem_p])

    # With dtype specified, the reduction happens without a cast.
    jaxpr2 = jax.make_jaxpr(partial(func, dtype=dtype))(x)
    self.assertEqual([eqn.primitive for eqn in jaxpr2.eqns], [reduce_p])

  @jtu.sample_product(
    dtype=['float16', 'bfloat16'],
  )
  def testMeanF16Casts(self, dtype):
    rng = jtu.rand_default(self.rng())
    x = jnp.asarray(rng((10,), dtype))

    reduce_sum_p = jax.lax.reduce_sum_p
    div_p = jax.lax.div_p
    conv_elem_p = jax.lax.convert_element_type_p

    # Without dtype specified, the reduction is sandwiched between two casts.
    jaxpr1 = jax.make_jaxpr(jnp.mean)(x)
    self.assertEqual(
      [eqn.primitive for eqn in jaxpr1.eqns],
      [conv_elem_p, reduce_sum_p, div_p, conv_elem_p])

    # With dtype specified, the reduction happens without a cast.
    jaxpr2 = jax.make_jaxpr(partial(jnp.mean, dtype=dtype))(x)
    self.assertEqual(
      [eqn.primitive for eqn in jaxpr2.eqns],
      [reduce_sum_p, div_p])

  @jtu.sample_product(
    [dict(shape=shape, axis=axis)
      for shape, axis in (
        ((), None),
        ((), ()),
        *((s, ax) for s in [(10,), (4, 3, 5), (2, 3, 4, 5)] for ax in [0, -1, None]),
      )
    ],
    opname=["quantile", "nanquantile", "percentile", "nanpercentile"],
    dtype=jtu.dtypes.floating,
    keepdims=[False, True],
  )
  def testWeightedQuantile(self, opname, shape, axis, dtype, keepdims):
    if isinstance(axis, tuple) and jtu.numpy_version() < (2, 4, 0):
      self.skipTest("NumPy < 2.4 does not support tuple axis with weights.")
    if "nan" in opname:
      a_rng = jtu.rand_some_nan(self.rng())
    else:
      a_rng = jtu.rand_default(self.rng())
    w_rng = jtu.rand_positive(self.rng())
    is_percentile = "percentile" in opname
    q_limit = 100.0 if is_percentile else 1.0
    def args_maker():
      data = a_rng(shape, dtype)
      q = jnp.array([0.25, 0.5, 0.75], dtype=dtype) * (q_limit / 1.0)
      weights = w_rng(shape, dtype)
      return [data, q, weights]
    @jtu.ignore_warning(category=RuntimeWarning, message="All-NaN slice encountered")
    def np_fun(data, q, weights):
      if dtype == dtypes.bfloat16:
        data, q, weights = (x.astype(np.float32) for x in (data, q, weights))
      out = getattr(np, opname)(
          data, q, axis=axis, weights=weights,
          method='inverted_cdf', keepdims=keepdims
      )
      return out.astype(dtype) if dtype == dtypes.bfloat16 else out
    def jnp_fun(data, q, weights):
      return getattr(jnp, opname)(
          data, q, axis=axis, weights=weights,
          method='inverted_cdf', keepdims=keepdims
      )
    tol = {jnp.float16: 1e-2, dtypes.bfloat16: 1e-1, jnp.float32: 1e-5}
    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker, tol=tol)
    self._CompileAndCheck(jnp_fun, args_maker, tol=tol)

  @jtu.sample_product(
    opname=['quantile', 'nanquantile', 'percentile', 'nanpercentile'],
    case=[
      ((1., 10.), (0., 1.)),
      ((1., 2., 10.), (0., 0., 1.)),
      ((1., 2., 10.), (0., 1., 0.)),
      ((10., 1., 2.), (1., 0., 1.)),
    ],
    vector_q=[False, True],
  )
  def testWeightedQuantileZeroWeight(self, opname, case, vector_q):
    values, weights = (np.asarray(x, dtype=np.float32) for x in case)
    q = np.asarray([0., 0.5, 1.] if vector_q else 0., dtype=np.float32)
    if 'percentile' in opname:
      q = q * 100

    def args_maker():
      return [values, q, weights]

    def np_fun(data, q, weights):
      return getattr(np, opname)(
          data, q, weights=weights, method='inverted_cdf')

    def jnp_fun(data, q, weights):
      return getattr(jnp, opname)(
          data, q, weights=weights, method='inverted_cdf')

    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker)
    self._CompileAndCheck(jnp_fun, args_maker)

  @jtu.sample_product(
    [dict(shape=shape, axis=axis)
     for shape, axis in (
         ((0,), None),
         ((0,), 0),
         ((0, 4), 0),
         ((0, 4), None),
         ((3, 0), 1),
         ((3, 0), None),
         ((2, 0, 3), (0, 1)),
         ((2, 0, 3), (1, 2)),
     )],
    opname=["nanquantile", "nanpercentile"],
    keepdims=[False, True],
  )
  @jtu.ignore_warning(category=RuntimeWarning, message="Mean of empty slice")
  def testNanQuantileEmptyReduction(self, shape, axis, opname, keepdims):
    is_percentile = "percentile" in opname
    q = np.array(
      [25.0, 50.0, 75.0] if is_percentile else [0.25, 0.5, 0.75],
      dtype=np.float32,
    )
    args_maker = lambda: [np.empty(shape, dtype=np.float32)]
    np_fun = partial(
      getattr(np, opname), q=q, axis=axis, keepdims=keepdims)
    jnp_fun = partial(
      getattr(jnp, opname), q=q, axis=axis, keepdims=keepdims)

    self._CheckAgainstNumpy(
      np_fun, jnp_fun, args_maker, check_dtypes=False)
    self._CompileAndCheck(
      jnp_fun, args_maker, check_dtypes=False)

  def testMedianEmptyReductionRaises(self):
    x = np.empty((0,), dtype=np.float32)
    msg = "median reduction axis must be non-empty"
    with self.assertRaisesRegex(ValueError, msg):
      jnp.median(x)
    with self.assertRaisesRegex(ValueError, msg):
      jax.jit(jnp.median)(x)

  def testMedianEmptyArrayNonEmptyReductionAxis(self):
    # Array is empty, but the reduction axis itself is not.
    x = np.empty((0, 3), dtype=np.float32)
    np_fun = partial(np.median, axis=1)
    jnp_fun = partial(jnp.median, axis=1)
    args_maker = lambda: [x]
    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker, check_dtypes=False)
    self._CompileAndCheck(jnp_fun, args_maker, check_dtypes=False)

  @jtu.sample_product(
      initial=[(-5, -5), (15, 15), (-5, 15), (15, -5)]
  )
  def testMinmaxInitialTuple(self, initial):
    args_maker = lambda: [np.arange(10, dtype='int32')]
    np_fun = partial(_numpy_minmax, initial=initial)
    jnp_fun = partial(jnp.minmax, initial=initial)
    self._CheckAgainstNumpy(np_fun, jnp_fun, args_maker)
    self._CompileAndCheck(jnp_fun, args_maker)

  def testMinmaxSinglePass(self):
    x = jnp.arange(10)
    jaxpr = jax.make_jaxpr(jnp.minmax)(x)
    reduce_eqns = [eqn for eqn in jaxpr.eqns if eqn.primitive is jax.lax.reduce_p]
    self.assertLen(reduce_eqns, 1)

  def testTracedAxisErrorNamesFunction(self):
    # https://github.com/jax-ml/jax/issues/10493
    x = jnp.ones((3, 2))
    axis = jnp.array([0, 1, 0])
    with self.assertRaisesRegex(
        jax.errors.ConcretizationTypeError, r"axis argument to jnp\.sum\(\)"):
      jax.vmap(jnp.sum)(x, axis)


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
