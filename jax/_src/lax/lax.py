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

from __future__ import annotations

import builtins
from collections.abc import Callable, Sequence
import contextlib
import dataclasses
import enum
import functools
from functools import partial
import itertools
import math
import operator
from typing import Any, NamedTuple, Never, cast as type_cast, overload
import warnings

import numpy as np

from jax._src import ad_util
from jax._src import api
from jax._src import api_util
from jax._src import array
from jax._src import config
from jax._src import core
from jax._src import deprecations
from jax._src import dispatch
from jax._src import dtypes
from jax._src import effects
from jax._src import ffi
from jax._src import literals
from jax._src import pjit
from jax._src import pretty_printer as pp
from jax._src import reduction_order as reduction_order_lib
from jax._src import source_info_util
from jax._src import flattree as ft
from jax._src import tree_util
from jax._src import util
from jax._src import tpu_info
from jax._src import xla_bridge as xb
from jax._src.abstract_arrays import array_types
from jax._src.core import (Primitive, ShapedArray, abstract_token,
                           canonicalize_shape)
from jax._src.custom_derivatives import custom_jvp, SymbolicZero
from jax._src.errors import UnexpectedTracerError
from jax._src.hashable_array import HashableArray
from jax._src.interpreters import ad
from jax._src.interpreters import batching
from jax._src.interpreters import mlir
from jax._src.interpreters import partial_eval as pe
from jax._src.interpreters import remat
from jax._src.lax import slicing
from jax._src.lax import utils as lax_utils
from jax._src.layout import Layout
from jax._src.mesh import get_abstract_mesh, get_concrete_mesh, use_abstract_mesh
from jax._src.lax.utils import (
  input_dtype, dtype_to_string, standard_multi_result_abstract_eval,
  standard_primitive, standard_abstract_eval)
from jax._src.core import typeof, getu, getr, stage_p
from jax._src.lib.mlir import ir
from jax._src.lib.mlir.dialects import chlo
from jax._src.lib.mlir.dialects import hlo
from jax._src.sharding import Sharding
from jax._src.state.types import AbstractRef, WriteEffect
from jax._src.partition_spec import PartitionSpec as P, UnreducedKind
from jax._src.sharding_impls import (NamedSharding, canonicalize_sharding,
                                     flatten_spec, flatten_spec_no_none)
from jax._src.typing import (Array, ArrayLike, DimSize, DuckTypedArray, DType,
                             DTypeLike, Shape)
from jax._src.util import (cache, canonicalize_axis, safe_map, safe_zip,
                           split_list, weakref_lru_cache, foreach)

_max = builtins.max
_min = builtins.min
_reduce = functools.reduce

map, unsafe_map = safe_map, map
zip, unsafe_zip = safe_zip, zip

export = util.set_module("jax.lax")

def _clip_int_to_valid_range(val: DimSize, dtype, where: str) -> int:
  info = np.iinfo(dtype)
  val = core.concrete_dim_or_error(val, where)
  return core.max_dim(info.min, core.min_dim(val, info.max))

def _validate_shapes(shapes: Sequence[Shape]):
  def _check_static_shape(shape: Shape):
    checked = canonicalize_shape(shape)
    if not all(idx >= 0 for idx in checked):
      msg = f"Only non-negative indices are allowed when broadcasting" \
            f" static shapes, but got shape {shape!r}."
      raise TypeError(msg)

  assert shapes
  foreach(_check_static_shape, shapes)

def _try_broadcast_shapes(*shapes: tuple[int, ...], name: str) -> tuple[int, ...]:
  """
  Attempt to broadcast shapes, raising a TypeError if broadcasting fails.
  """
  if not shapes:
    raise TypeError(f"{name}: At least one shape is required.")
  ranks = {len(shape) for shape in shapes}
  if len(ranks) != 1:
    raise TypeError(f'{name}: arrays must have the same number of dimensions,'
                    f' got {ranks}')
  result_shape = []
  for ds in zip(*shapes):
    if all(core.same_referent(d, ds[0]) for d in ds[1:]):
      # if all axes are identical objects, the resulting size is the object
      result_shape.append(ds[0])
    else:
      # if all dims are equal (or 1), the result is the non-1 size
      non_1s = [d for d in ds if not core.definitely_equal(d, 1)]
      if not non_1s:
        result_shape.append(1)
      elif all(core.definitely_equal(non_1s[0], d) for d in non_1s[1:]):
        result_shape.append(non_1s[0])
      else:
        raise TypeError(f'{name} got incompatible shapes for broadcasting: '
                        f'{", ".join(map(str, map(tuple, shapes)))}.')
  return tuple(result_shape)

def asarray(x: ArrayLike) -> Array:
  """Lightweight conversion of ArrayLike input to Array output."""
  if isinstance(x, Array):
    return x
  elif isinstance(x, literals.TypedNdArray):
    return _convert_element_type(x, weak_type=x.weak_type)
  elif isinstance(x, (bool, np.ndarray, np.generic)):
    return _convert_element_type(x, weak_type=False)
  elif isinstance(x, (int, float, builtins.complex)):
    return _convert_element_type(dtypes.coerce_to_array(x), weak_type=True)
  else:
    raise TypeError(f"asarray: expected ArrayLike, got {x} of type {type(x)}.")

@overload
def broadcast_shapes(*shapes: tuple[int, ...]) -> tuple[int, ...]:
  ...

@overload
def broadcast_shapes(*shapes: tuple[int | core.Tracer, ...]
                     ) -> tuple[int | core.Tracer, ...]:
  ...

@export
def broadcast_shapes(*shapes):
  """Returns the shape that results from NumPy broadcasting of `shapes`.

  This follows the rules of `NumPy broadcasting`_.

  Args:
    shapes: one or more tuples of integers containing the shapes of arrays
      to be broadcast.

  Returns:
    A tuple of integers representing the broadcasted shape.

  Raises:
    ValueError: if shapes are not broadcast-compatible.

  See Also:
    - :func:`jax.numpy.broadcast_shapes`: similar API in the JAX NumPy namespace

  Examples:
    Some examples of broadcasting compatible shapes:

    >>> jnp.broadcast_shapes((1,), (4,))
    (4,)
    >>> jnp.broadcast_shapes((3, 1), (4,))
    (3, 4)
    >>> jnp.broadcast_shapes((3, 1), (1, 4), (5, 1, 1))
    (5, 3, 4)

    Error when attempting to broadcast incompatible shapes:

    >>> jnp.broadcast_shapes((3, 1), (4, 1))  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    ValueError: Incompatible shapes for broadcasting: shapes=[(3, 1), (4, 1)]

  .. _NumPy broadcasting: https://numpy.org/doc/stable/user/basics.broadcasting.html
  """
  # NOTE: We have both cached and uncached versions to handle Tracers in shapes.
  try:
    return _broadcast_shapes_cached(*shapes)
  except:
    return _broadcast_shapes_uncached(*shapes)

@cache()
def _broadcast_shapes_cached(*shapes: tuple[int, ...]) -> tuple[int, ...]:
  return _broadcast_shapes_uncached(*shapes)

def _broadcast_shapes_uncached(*shapes: tuple[int, ...]):
  _validate_shapes(shapes)
  fst, *rst = shapes
  if not rst: return fst

  # First check if we need only rank promotion (and not singleton-broadcasting).
  result_shape = _max(shapes, key=len)
  ndim = len(result_shape)
  if ndim == 0 or all(core.definitely_equal_shape(result_shape[ndim - len(s):], s) for s in shapes):
    return result_shape

  # Next try singleton-broadcasting, padding out ranks using singletons.
  rank_promoted_shapes = tuple((*((1,) * (ndim - len(shape))), *shape) for shape in shapes)
  try:
    return _try_broadcast_shapes(*rank_promoted_shapes, name='broadcast_shapes')
  except TypeError as err:
    # Raise ValueError here for backward compatibility.
    raise ValueError(f"Incompatible shapes for broadcasting: shapes={list(shapes)}") from err

def broadcast_shardings(*avals):
  fst, *rst = avals
  if not rst:
    return fst.sharding

  # First check if we need only rank promotion (and not singleton-broadcasting).
  res_aval = _max(avals, key=lambda a: a.ndim)
  ndim = res_aval.ndim
  if ndim == 0 or all(
      P(*res_aval.sharding.spec[ndim - a.ndim:]) == a.sharding.spec
      for a in avals):
    return res_aval.sharding

  # Next try singleton-broadcasting, padding out ranks using singletons.
  aval_list = []
  for a in avals:
    new_spec = P(*(None,) * (ndim - a.ndim) + a.sharding.spec)
    new_shape = (1,) * (ndim - a.ndim) + a.shape
    aval_list.append(a.update(shape=new_shape,
                              sharding=a.sharding.update(spec=new_spec)))
  return broadcasting_sharding_rule('broadcast_shardings', *aval_list)

def _identity(x, **_): return x


### traceables

@export
def neg(x: ArrayLike) -> Array:
  r"""Elementwise negation: :math:`-x`.

  This function lowers directly to the `stablehlo.negate`_ operation.

  Args:
    x: input array

  Returns:
    Array of same shape and dtype as ``x``, containing the element-wise negative.

  Notes:
    For unsigned integer inputs, this function returns ``2 ** nbits - x``, where
    ``nbits`` is the number of bits in the integer representation.

  .. _stablehlo.negate: https://openxla.org/stablehlo/spec#negate
  """
  return neg_p.bind(x)

@export
def sign(x: ArrayLike) -> Array:
  r"""Elementwise sign.

  This function lowers directly to the `stablehlo.sign`_ operation.

  Args:
    x: input array

  Returns:
    Array of same shape and dtype as ``x``, containing the sign
    of the value, as defined in Notes below.

  Notes:
    For floating-point inputs, returns

    .. math::

       \mathrm{sign}(x) = \begin{cases}
         -1 & x < 0\\
         -0 & x = -0\\
         \mathit{NaN} & x = \mathit{NaN}\\
         +0 & x = +0\\
         1 & x > 0
      \end{cases}

    For signed integer inputs, returns

    .. math::

       \mathrm{sign}(x) = \begin{cases}
         -1 & x < 0\\
         0 & x = 0\\
         1 & x > 0
       \end{cases}

    For complex inputs, returns the complex phase, i.e.
    :math:`\mathrm{sign}(x) = x / |x|`.

  .. _stablehlo.sign: https://openxla.org/stablehlo/spec#sign
  """
  return sign_p.bind(x)

@export
def nextafter(x1: ArrayLike, x2: ArrayLike) -> Array:
  """Returns the next representable value after ``x1`` in the direction of ``x2``.

  This function lowers directly to the ``chlo.next_after`` operation.

  Args:
    x1, x2: input arrays. Must have a matching floating-point dtypes. If neither is
      a scalar, must have the same number of dimensions and be broadcast-compatible.

  Returns:
    Array of the same dtype and broadcasted shape of the inputs, containing the
    next representable floating-point value after ``x1`` in the direction of
    ``x2``.

  Notes:
    In some environments flush-denormal-to-zero semantics is used.
    This means that, around zero, this function returns strictly non-zero
    values which appear as zero in any operations. Consider this example::

      >>> from jax import lax
      >>> lax.nextafter(0.0, 1.0)  # denormal numbers are representable
      Array(1.e-45, dtype=float32, weak_type=True)
      >>> lax.nextafter(0.0, 1.0) * 1  # but are flushed to zero
      Array(0., dtype=float32, weak_type=True)

    For the smallest usable (i.e. normal) float, use ``tiny`` of ``jnp.finfo``.
  """
  x1, x2 = core.auto_insert_reshard(x1, x2)
  return nextafter_p.bind(x1, x2)

@export
def floor(x: ArrayLike) -> Array:
  r"""Elementwise floor: :math:`\left\lfloor x \right\rfloor`.

  This function lowers directly to the `stablehlo.floor`_ operation.

  Args:
    x: input array. Must have floating-point type.

  Returns:
    Array of same shape and dtype as ``x``, containing values rounded
    to the next integer toward negative infinity.

  See also:
    - :func:`jax.lax.ceil`: round to the next integer toward positive infinity
    - :func:`jax.lax.round`: round to the nearest integer

  .. _stablehlo.floor: https://openxla.org/stablehlo/spec#floor
  """
  return floor_p.bind(x)

@export
def ceil(x: ArrayLike) -> Array:
  r"""Elementwise ceiling: :math:`\left\lceil x \right\rceil`.

  This function lowers directly to the `stablehlo.ceil`_ operation.

  Args:
    x: input array. Must have floating-point type.

  Returns:
    Array of same shape and dtype as ``x``, containing values rounded
    to the next integer toward positive infinity.

  See also:
    - :func:`jax.lax.floor`: round to the next integer toward negative infinity
    - :func:`jax.lax.round`: round to the nearest integer

  .. _stablehlo.ceil: https://openxla.org/stablehlo/spec#ceil
  """
  return ceil_p.bind(x)

class RoundingMethod(enum.IntEnum):
  """Rounding strategies for handling halfway values (e.g., 0.5) in
  :func:`jax.lax.round`.
  """

  AWAY_FROM_ZERO = 0
  """Rounds halfway values away from zero (e.g., 0.5 -> 1, -0.5 -> -1)."""

  TO_NEAREST_EVEN = 1
  """Rounds halfway values to the nearest even integer. This is also known
  as “banker’s rounding” (e.g., 0.5 -> 0, 1.5 -> 2).
  """

@export
def round(x: ArrayLike,
          rounding_method: RoundingMethod = RoundingMethod.AWAY_FROM_ZERO
          ) -> Array:
  r"""Elementwise round.

  Rounds values to the nearest integer. This function lowers directly to the
  `stablehlo.round`_ operation.

  Args:
    x: an array or scalar value to round. Must have floating-point type.
    rounding_method: the method to use when rounding halfway values
      (e.g., ``0.5``). See :class:`jax.lax.RoundingMethod` for possible values.

  Returns:
    An array of the same shape and dtype as ``x``, containing the elementwise
    rounding of ``x``.

  See also:
    - :func:`jax.lax.floor`: round to the next integer toward negative infinity
    - :func:`jax.lax.ceil`: round to the next integer toward positive infinity

  Examples:
    >>> import jax.numpy as jnp
    >>> from jax import lax
    >>> x = jnp.array([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    >>> jax.lax.round(x)  # defaults method is AWAY_FROM_ZERO
    Array([-2., -1., -1.,  0.,  1.,  1.,  2.], dtype=float32)
    >>> jax.lax.round(x, rounding_method=jax.lax.RoundingMethod.TO_NEAREST_EVEN)
    Array([-2., -1., -0.,  0.,  0.,  1.,  2.], dtype=float32)

  .. _stablehlo.round: https://openxla.org/stablehlo/spec#round
  """
  rounding_method = RoundingMethod(rounding_method)
  return round_p.bind(x, rounding_method=rounding_method)

@export
def is_finite(x: ArrayLike) -> Array:
  r"""Elementwise :math:`\mathrm{isfinite}`.

  This function lowers directly to the  `stablehlo.is_finite`_ operation.

  Args:
    x: input array. Must have floating-point type.

  Returns:
    Array of boolean dtype with the same shape as ``x``, containing ``False`` where
    ``x`` is :math:`\pm\infty` or :math:`\mathit{NaN}`, and ``True`` otherwise.

  See also:
    - :func:`jax.numpy.isinf`: return True where array is infinite.
    - :func:`jax.numpy.isnan`: return True where array is NaN.

  .. _stablehlo.is_finite: https://openxla.org/stablehlo/spec#is_finite
  """
  return is_finite_p.bind(x)

class Tolerance:
  """Specify the tolerances used for computing unary functions.

  Maximum two tolerances can be specified: (atol and rtol) or (atol and ulps).
  """

  def __init__(self, atol: float = 0.0, rtol: float = 0.0, ulps: int = 0):
    if atol < 0.0 or rtol < 0.0 or ulps < 0.0:
      raise ValueError('Tolerances must be non-negative.')
    if atol == 0.0 and rtol == 0.0 and ulps == 0:
      raise ValueError('At least one of atol, rtol, or ulps must be set.')

    self.atol = atol
    self.rtol = rtol
    self.ulps = ulps


class AccuracyMode(enum.Enum):
  HIGHEST = 1
  DEFAULT = 2

@export
def exp(x: ArrayLike, *, accuracy: Tolerance | AccuracyMode | None = None) -> Array:
  r"""Elementwise exponential: :math:`e^x`.

  This function lowers directly to the  `stablehlo.exponential`_ operation.

  Args:
    x: input array. Must have floating-point or complex type.
    accuracy: Optional `lax.Tolerance` or `lax.AccuracyMode` object that
      selects the implementation of the op based on the requested accuracy. If
      the implementation cannot satisfy the requested tolerance, the
      compiler will return an error. If mode is specified and there are no
      multiple implementations available, the default implementation will be
      used.

  Returns:
    Array of the same shape and dtype as ``x`` containing the element-wise
    exponential.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.lax.exp2`: elementwise base-2 exponentional: :math:`2^x`.
    - :func:`jax.lax.log`: elementwise natural logarithm: :math:`\mathrm{log}(x)`.

  .. _stablehlo.exponential: https://openxla.org/stablehlo/spec#exponential
  """
  return exp_p.bind(x, accuracy=accuracy)

@export
def exp2(x: ArrayLike, *, accuracy: Tolerance | AccuracyMode | None = None) -> Array:
  r"""Elementwise base-2 exponential: :math:`2^x`.

  This function is currently implemented in terms of the
  `stablehlo.exponential`_ and `stablehlo.multiply`_ operations. In the future,
  it may be implemented directly in terms of a ``stablehlo.exp2`` operation.

  Args:
    x: input array. Must have floating-point or complex type.
    accuracy: Optional `lax.Tolerance` or `lax.AccuracyMode` object that
      selects the implementation of the op based on the requested accuracy. If
      the implementation cannot satisfy the requested tolerance, the
      compiler will return an error. If mode is specified and there are no
      multiple implementations available, the default implementation will be
      used.

  Returns:
    Array of the same shape and dtype as ``x`` containing the element-wise
    base-2 exponential.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.lax.exp`: elementwise exponentional: :math:`e^x`.
    - :func:`jax.lax.log`: elementwise natural logarithm: :math:`\mathrm{log}(x)`.

  .. _stablehlo.exponential: https://openxla.org/stablehlo/spec#exponential
  .. _stablehlo.multiply: https://openxla.org/stablehlo/spec#multiply
  """
  return exp2_p.bind(x, accuracy=accuracy)

@export
def expm1(x: ArrayLike, *, accuracy: Tolerance | AccuracyMode | None = None) -> Array:
  r"""Elementwise :math:`e^{x} - 1`.

  This function lowers directly to the `stablehlo.exponential_minus_one`_
  operation. Compared to the naive expression ``lax.exp(x) - 1``, it is
  more accurate for ``x`` near zero.

  Args:
    x: input array. Must have floating-point or complex type.
    accuracy: Optional `lax.Tolerance` or `lax.AccuracyMode` object that
      selects the implementation of the op based on the requested accuracy. If
      the implementation cannot satisfy the requested tolerance, the
      compiler will return an error. If mode is specified and there are no
      multiple implementations available, the default implementation will be
      used.

  Returns:
    Array of the same shape and dtype as ``x`` containing the element-wise
    exponential minus 1.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.lax.exp`: elementwise exponentional: :math:`e^x`.
    - :func:`jax.lax.log1p`: elementwise :math:`\mathrm{log}(1 + x)`.

  .. _stablehlo.exponential_minus_one: https://openxla.org/stablehlo/spec#exponential_minus_one
  """
  return expm1_p.bind(x, accuracy=accuracy)

@export
def log(x: ArrayLike, *, accuracy: Tolerance | AccuracyMode | None = None) -> Array:
  r"""Elementwise natural logarithm: :math:`\mathrm{log}(x)`.

  This function lowers directly to the  `stablehlo.log`_ operation.

  Args:
    x: input array. Must have floating-point or complex type.
    accuracy: Optional `lax.Tolerance` or `lax.AccuracyMode` object that
      selects the implementation of the op based on the requested accuracy. If
      the implementation cannot satisfy the requested tolerance, the
      compiler will return an error. If mode is specified and there are no
      multiple implementations available, the default implementation will be
      used.

  Returns:
    Array of the same shape and dtype as ``x`` containing the element-wise
    natural logarithm.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.lax.exp`: elementwise exponentional: :math:`e^x`.

  .. _stablehlo.log: https://openxla.org/stablehlo/spec#log
  """
  return log_p.bind(x, accuracy=accuracy)

@export
def log2(x: ArrayLike, *, accuracy: Tolerance | AccuracyMode | None = None) -> Array:
  r"""Elementwise base-2 logarithm: :math:`\mathrm{log}_2(x)`.

  This function is currently implemented in terms of the `stablehlo.log`_
  and `stablehlo.multiply`_ operations. In the future, it may be implemented
  directly in terms of a ``stablehlo.log2`` operation.

  Args:
    x: input array. Must have floating-point or complex type.
    accuracy: Optional `lax.Tolerance` or `lax.AccuracyMode` object that
      selects the implementation of the op based on the requested accuracy. If
      the implementation cannot satisfy the requested tolerance, the
      compiler will return an error. If mode is specified and there are no
      multiple implementations available, the default implementation will be
      used.

  Returns:
    Array of the same shape and dtype as ``x`` containing the element-wise
    base-2 logarithm.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.lax.exp2`: elementwise base-2 exponential: :math:`2^x`.
    - :func:`jax.lax.log`: elementwise natural logarithm: :math:`\mathrm{log}(x)`.

  .. _stablehlo.log: https://openxla.org/stablehlo/spec#log
  .. _stablehlo.multiply: https://openxla.org/stablehlo/spec#multiply
  """
  return log2_p.bind(x, accuracy=accuracy)

@export
def log1p(x: ArrayLike, *, accuracy: Tolerance | AccuracyMode | None = None) -> Array:
  r"""Elementwise :math:`\mathrm{log}(1 + x)`.

  This function lowers directly to the  `stablehlo.log_plus_one`_ operation.
  Compared to the naive expression ``lax.log(1 + x)``, it is more accurate
  for ``x`` near zero.

  Args:
    x: input array. Must have floating-point or complex type.
    accuracy: Optional `lax.Tolerance` or `lax.AccuracyMode` object that
      selects the implementation of the op based on the requested accuracy. If
      the implementation cannot satisfy the requested tolerance, the
      compiler will return an error. If mode is specified and there are no
      multiple implementations available, the default implementation will be
      used.

  Returns:
    Array of the same shape and dtype as ``x`` containing the element-wise
    natural logarithm of ``x + 1``.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.lax.expm1`: elementwise :math:`e^x - 1`.
    - :func:`jax.lax.log`: elementwise natural logarithm :math:`\mathrm{log}(x)`.

  .. _stablehlo.log_plus_one: https://openxla.org/stablehlo/spec#log_plus_one
  """
  return log1p_p.bind(x, accuracy=accuracy)

@export
def tanh(x: ArrayLike, *, accuracy: Tolerance | AccuracyMode | None = None) -> Array:
  r"""Elementwise hyperbolic tangent: :math:`\mathrm{tanh}(x)`.

  This function lowers directly to the `stablehlo.tanh`_ operation.

  Args:
    x: input array. Must have floating-point or complex type.
    accuracy: Optional `lax.Tolerance` or `lax.AccuracyMode` object that
      selects the implementation of the op based on the requested accuracy. If
      the implementation cannot satisfy the requested tolerance, the
      compiler will return an error. If mode is specified and there are no
      multiple implementations available, the default implementation will be
      used.

  Returns:
    Array of the same shape and dtype as ``x`` containing the element-wise
    hyperbolic tangent.

  Note:
    By default, the gradient of ``tanh`` is computed from the forward
    output :math:`y = \mathrm{tanh}(x)` as :math:`(1 + y)(1 - y)`. In the
    region where :math:`\mathrm{tanh}(x)` rounds to :math:`\pm 1` in
    floating-point arithmetic (approximately :math:`|x| \ge 9` for ``float32``
    and :math:`|x| \ge 19` for ``float64``), the computed gradient evaluates
    to zero, even though the true derivative may still be a non-zero
    floating-point number. Passing ``accuracy=jax.lax.AccuracyMode.HIGHEST``
    computes the derivative directly from ``x`` as
    :math:`4 \, \mathrm{logistic}(2x) \, \mathrm{logistic}(-2x)`, preserving
    non-zero gradients in this region.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.lax.atanh`: elementwise inverse hyperbolic tangent.
    - :func:`jax.lax.cosh`: elementwise hyperbolic cosine.
    - :func:`jax.lax.sinh`: elementwise hyperbolic sine.

  .. _stablehlo.tanh: https://openxla.org/stablehlo/spec#tanh
  """
  return tanh_p.bind(x, accuracy=accuracy)

@export
def logistic(x: ArrayLike, *, accuracy: Tolerance | AccuracyMode | None = None) -> Array:
  r"""Elementwise logistic (sigmoid) function: :math:`\frac{1}{1 + e^{-x}}`.

  There is no HLO logistic/sigmoid primitive, so this lowers to a sequence
  of HLO arithmetic operations.

  Args:
    x: input array. Must have floating point or complex dtype.
    accuracy: Optional `lax.Tolerance` or `lax.AccuracyMode` object that
      selects the implementation of the op based on the requested accuracy. If
      the implementation cannot satisfy the requested tolerance, the
      compiler will return an error. If mode is specified and there are no
      multiple implementations available, the default implementation will be
      used.

  Returns:
    Array of the same shape and dtype as ``x`` containing the element-wise
    logistic/sigmoid function.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.nn.sigmoid`: an alternative API for this functionality.
  """
  return logistic_p.bind(x, accuracy=accuracy)

@export
def sin(x: ArrayLike, *, accuracy: Tolerance | AccuracyMode | None = None) -> Array:
  r"""Elementwise sine: :math:`\mathrm{sin}(x)`.

  For floating-point inputs, this function lowers directly to the
  `stablehlo.sine`_ operation. For complex inputs, it lowers to a
  sequence of HLO operations implementing the complex sine.

  Args:
    x: input array. Must have floating-point or complex type.
    accuracy: Optional `lax.Tolerance` or `lax.AccuracyMode` object that
      selects the implementation of the op based on the requested accuracy. If
      the implementation cannot satisfy the requested tolerance, the
      compiler will return an error. If mode is specified and there are no
      multiple implementations available, the default implementation will be
      used.

  Returns:
    Array of the same shape and dtype as ``x`` containing the element-wise
    sine.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.lax.cos`: elementwise cosine.
    - :func:`jax.lax.tan`: elementwise tangent.
    - :func:`jax.lax.asin`: elementwise arc sine.

  .. _stablehlo.sine: https://openxla.org/stablehlo/spec#sine
  """
  return sin_p.bind(x, accuracy=accuracy)

@export
def cos(x: ArrayLike, *, accuracy: Tolerance | AccuracyMode | None = None) -> Array:
  r"""Elementwise cosine: :math:`\mathrm{cos}(x)`.

  For floating-point inputs, this function lowers directly to the
  `stablehlo.cosine`_ operation. For complex inputs, it lowers to a
  sequence of HLO operations implementing the complex cosine.

  Args:
    x: input array. Must have floating-point or complex type.
    accuracy: Optional `lax.Tolerance` or `lax.AccuracyMode` object that
      selects the implementation of the op based on the requested accuracy. If
      the implementation cannot satisfy the requested tolerance, the
      compiler will return an error. If mode is specified and there are no
      multiple implementations available, the default implementation will be
      used.

  Returns:
    Array of the same shape and dtype as ``x`` containing the element-wise
    cosine.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.lax.sin`: elementwise sine.
    - :func:`jax.lax.tan`: elementwise tangent.
    - :func:`jax.lax.acos`: elementwise arc cosine.

  .. _stablehlo.cosine: https://openxla.org/stablehlo/spec#cosine
  """
  return cos_p.bind(x, accuracy=accuracy)

@export
def atan2(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise two-term arc tangent: :math:`\mathrm{atan}({x \over y})`.

  This function lowers directly to the `stablehlo.atan2`_ operation.

  Args:
    x, y: input arrays. Must have a matching floating-point or complex dtypes. If
      neither is a scalar, the two arrays must have the same number of dimensions
      and be broadcast-compatible.

  Returns:
    Array of the same shape and dtype as ``x`` and ``y`` containing the element-wise
    arc tangent of :math:`x \over y`, respecting the quadrant indicated by the sign
    of each input.

  See also:
    - :func:`jax.lax.tan`: elementwise tangent.
    - :func:`jax.lax.atan`: elementwise one-term arc tangent.

  .. _stablehlo.atan2: https://openxla.org/stablehlo/spec#atan2
  """
  x, y = core.auto_insert_reshard(x, y)
  return atan2_p.bind(x, y)

@export
def real(x: ArrayLike) -> Array:
  r"""Elementwise extract real part: :math:`\mathrm{Re}(x)`.

  This function lowers directly to the `stablehlo.real`_ operation.

  Args:
    x: input array. Must have complex dtype.

  Returns:
    Array of the same shape as ``x`` containing its real part. Will have dtype
    bfloat16 if ``x.dtype == bcomplex32``, float16 if ``x.dtype == complex32``,
    float32 if ``x.dtype == complex64``, or float64 if ``x.dtype == complex128``.

  See also:
    - :func:`jax.lax.complex`: elementwise construct complex number.
    - :func:`jax.lax.imag`: elementwise extract imaginary part.
    - :func:`jax.lax.conj`: elementwise complex conjugate.

  .. _stablehlo.real: https://openxla.org/stablehlo/spec#real
  """
  return real_p.bind(x)

@export
def imag(x: ArrayLike) -> Array:
  r"""Elementwise extract imaginary part: :math:`\mathrm{Im}(x)`.

  This function lowers directly to the `stablehlo.imag`_ operation.

  Args:
    x: input array. Must have complex dtype.

  Returns:
    Array of the same shape as ``x`` containing its imaginary part. Will have dtype
    bfloat16 if ``x.dtype == bcomplex32``, float16 if ``x.dtype == complex32``,
    float32 if ``x.dtype == complex64``, or float64 if ``x.dtype == complex128``.

  See also:
    - :func:`jax.lax.complex`: elementwise construct complex number.
    - :func:`jax.lax.real`: elementwise extract real part.
    - :func:`jax.lax.conj`: elementwise complex conjugate.

  .. _stablehlo.imag: https://openxla.org/stablehlo/spec#imag
  """
  return imag_p.bind(x)

@export
def complex(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise make complex number: :math:`x + jy`.

  This function lowers directly to the `stablehlo.complex`_ operation.

  Args:
    x, y: input arrays. Must have matching floating-point dtypes. If
      neither is a scalar, the two arrays must have the same number
      of dimensions and be broadcast-compatible.

  Returns:
    The complex array with the real part given by ``x``, and the imaginary
    part given by ``y``. For inputs of dtype bfloat16, float16, float32, or
    float64, the result will have dtype bcomplex32, complex32, complex64, or
    complex128 respectively.

  See also:
    - :func:`jax.lax.real`: elementwise extract real part.
    - :func:`jax.lax.imag`: elementwise extract imaginary part.
    - :func:`jax.lax.conj`: elementwise complex conjugate.

  .. _stablehlo.complex: https://openxla.org/stablehlo/spec#complex
  """
  x, y = core.auto_insert_reshard(x, y)
  return complex_p.bind(x, y)

@export
def conj(x: ArrayLike) -> Array:
  r"""Elementwise complex conjugate function: :math:`\overline{x}`.

  This function lowers to a combination of `stablehlo.real`_, `stablehlo.imag`_,
  and  `stablehlo.complex`_.

  Args:
    x: input array. Must have complex or floating-point dtype (``bfloat16``,
      ``float16``, ``float32``, ``float64``, ``bcomplex32``, ``complex32``,
      ``complex64``, or ``complex128``).

  Returns:
    Array of the same shape as ``x`` containing its complex conjugate. Real
    inputs are promoted to their corresponding complex dtype.

  See also:
    - :func:`jax.lax.complex`: elementwise construct complex number.
    - :func:`jax.lax.real`: elementwise extract real part.
    - :func:`jax.lax.imag`: elementwise extract imaginary part.
    - :func:`jax.lax.abs`: elementwise absolute value / complex magnitude.

  .. _stablehlo.real: https://openxla.org/stablehlo/spec#real
  .. _stablehlo.imag: https://openxla.org/stablehlo/spec#imag
  .. _stablehlo.complex: https://openxla.org/stablehlo/spec#complex
  """
  # TODO(mattjj): remove input_dtype, not needed anymore
  return conj_p.bind(x, input_dtype=_dtype(x))

@export
def abs(x: ArrayLike) -> Array:
  r"""Elementwise absolute value: :math:`|x|`.

  This function lowers directly to the `stablehlo.abs`_ operation.

  Args:
    x: Input array. Must have signed integer, floating, or complex dtype.

  Returns:
    An array of the same shape as ``x`` containing the elementwise absolute value.
    For complex valued input, :math:`a + ib`, ``abs(x)`` returns :math:`\sqrt{a^2+b^2}`.

  See also:
    - :func:`jax.numpy.abs`: a more flexible NumPy-style ``abs`` implementation.

  .. _stablehlo.abs: https://openxla.org/stablehlo/spec#abs
  """
  return abs_p.bind(x)

@export
def pow(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise power: :math:`x^y`.

  This function lowers directly to the `stablehlo.pow`_ operation, along with
  a `stablehlo.convert`_ when the argument dtypes do not match.

  Args:
    x: Input array giving the base value. Must have floating or complex type.
    y: Input array giving the exponent value. Must have integer, floating, or
      complex type. Its dtype will be cast to that of ``x.dtype`` if necessary.
      If neither ``x`` nor ``y`` is a scalar, then ``x`` and ``y`` must have
      the same number of dimensions and be broadcast-compatible.

  Returns:
    An array of the same dtype as ``x`` containing the elementwise power.

  See also:
    :func:`jax.lax.integer_pow`: Elementwise power where ``y`` is a static integer.

  .. _stablehlo.convert: https://openxla.org/stablehlo/spec#convert
  .. _stablehlo.pow: https://openxla.org/stablehlo/spec#pow
  """
  x, y = core.auto_insert_reshard(x, y)
  return pow_p.bind(x, y)

@export
def integer_pow(x: ArrayLike, y: int) -> Array:
  r"""Elementwise power: :math:`x^y`, where :math:`y` is a static integer.

  This will lower to a sequence of :math:`O[\log_2(y)]` repetitions of
  `stablehlo.multiply`_.

  Args:
    x: Input array giving the base value. Must have numerical dtype.
    y: Static scalar integer giving the exponent.

  Returns:
    An array of the same shape and dtype as ``x`` containing the elementwise power.

  See also:
    :func:`jax.lax.pow`: Elementwise power where ``y`` is an array.

  .. _stablehlo.multiply: https://openxla.org/stablehlo/spec#multiply
  """
  return integer_pow_p.bind(x, y=y)


@export
def sqrt(x: ArrayLike, *, accuracy: Tolerance | AccuracyMode | None = None) -> Array:
  r"""Elementwise square root: :math:`\sqrt{x}`.

  This function lowers directly to the `stablehlo.sqrt`_ operation.

  Args:
    x: Input array. Must have floating or complex dtype.
    accuracy: Optional `lax.Tolerance` or `lax.AccuracyMode` object that
      selects the implementation of the op based on the requested accuracy. If
      the implementation cannot satisfy the requested tolerance, the
      compiler will return an error. If mode is specified and there are no
      multiple implementations available, the default implementation will be
      used.

  Returns:
    An array of the same shape and dtype as ``x`` containing the square root.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    :func:`jax.lax.pow`: Elementwise power.
    :func:`jax.lax.cbrt`: Elementwise cube root.
    :func:`jax.lax.rsqrt`: Elementwise reciporical square root.

  .. _stablehlo.sqrt: https://openxla.org/stablehlo/spec#sqrt
  """
  return sqrt_p.bind(x, accuracy=accuracy)

@export
def rsqrt(x: ArrayLike, *, accuracy: Tolerance | AccuracyMode | None = None) -> Array:
  r"""Elementwise reciprocal square root:  :math:`1 \over \sqrt{x}`.

  This function lowers directly to the `stablehlo.rsqrt`_ operation.

  Args:
    x: Input array. Must have floating or complex dtype.
    accuracy: Optional `lax.Tolerance` or `lax.AccuracyMode` object that
      selects the implementation of the op based on the requested accuracy. If
      the implementation cannot satisfy the requested tolerance, the
      compiler will return an error. If mode is specified and there are no
      multiple implementations available, the default implementation will be
      used.

  Returns:
    An array of the same shape and dtype as ``x`` containing the
    reciporical square root.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    :func:`jax.lax.pow`: Elementwise power.
    :func:`jax.lax.sqrt`: Elementwise square root.
    :func:`jax.lax.cbrt`: Elementwise cube root.

  .. _stablehlo.rsqrt: https://openxla.org/stablehlo/spec#rsqrt
  """
  return rsqrt_p.bind(x, accuracy=accuracy)

@export
def cbrt(x: ArrayLike, *, accuracy: Tolerance | AccuracyMode | None = None) -> Array:
  r"""Elementwise cube root: :math:`\sqrt[3]{x}`.

  This function lowers directly to the `stablehlo.cbrt`_ operation.

  Args:
    x: Input array. Must have floating or complex dtype.
    accuracy: Optional `lax.Tolerance` or `lax.AccuracyMode` object that
      selects the implementation of the op based on the requested accuracy. If
      the implementation cannot satisfy the requested tolerance, the
      compiler will return an error. If mode is specified and there are no
      multiple implementations available, the default implementation will be
      used.

  Returns:
    An array of the same shape and dtype as ``x`` containing the cube root.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    :func:`jax.lax.pow`: Elementwise power.
    :func:`jax.lax.sqrt`: Elementwise square root.
    :func:`jax.lax.rsqrt`: Elementwise reciporical square root.

  .. _stablehlo.cbrt: https://openxla.org/stablehlo/spec#cbrt
  """
  return cbrt_p.bind(x, accuracy=accuracy)

@export
def bitwise_not(x: ArrayLike) -> Array:
  r"""Elementwise NOT: :math:`\neg x`.

  This function lowers directly to the `stablehlo.not`_ operation.

  Args:
    x: Input array. Must have boolean or integer dtype.

  Returns:
    An array of the same shape and dtype as ``x`` containing the bitwise
    inversion of each entry.

  See also:
    - :func:`jax.numpy.invert`: NumPy wrapper for this API, also accessible
      via the ``~x`` operator on JAX arrays.
    - :func:`jax.lax.bitwise_and`: Elementwise AND.
    - :func:`jax.lax.bitwise_or`: Elementwise OR.
    - :func:`jax.lax.bitwise_xor`: Elementwise exclusive OR.

  .. _stablehlo.not: https://openxla.org/stablehlo/spec#not
  """
  return not_p.bind(x)

@export
def bitwise_and(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise AND: :math:`x \wedge y`.

  This function lowers directly to the `stablehlo.and`_ operation.

  Args:
    x, y: Input arrays. Must have matching boolean or integer dtypes.
      If neither is a scalar, ``x`` and ``y`` must have the same number
      of dimensions and be broadcast compatible.

  Returns:
    An array of the same dtype as ``x`` and ``y`` containing the bitwise
    AND of each pair of broadcasted entries.

  See also:
    - :func:`jax.numpy.bitwise_and`: NumPy wrapper for this API, also accessible
      via the ``x & y`` operator on JAX arrays.
    - :func:`jax.lax.bitwise_not`: Elementwise NOT.
    - :func:`jax.lax.bitwise_or`: Elementwise OR.
    - :func:`jax.lax.bitwise_xor`: Elementwise exclusive OR.

  .. _stablehlo.and: https://openxla.org/stablehlo/spec#and
  """
  x, y = core.auto_insert_reshard(x, y)
  return and_p.bind(x, y)

@export
def bitwise_or(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise OR: :math:`x \vee y`.

  This function lowers directly to the `stablehlo.or`_ operation.

  Args:
    x, y: Input arrays. Must have matching boolean or integer dtypes.
      If neither is a scalar, ``x`` and ``y`` must have the same number
      of dimensions and be broadcast compatible.

  Returns:
    An array of the same dtype as ``x`` and ``y`` containing the bitwise
    OR of each pair of broadcasted entries.

  See also:
    - :func:`jax.numpy.invert`: NumPy wrapper for this API, also accessible
      via the ``x | y`` operator on JAX arrays.
    - :func:`jax.lax.bitwise_not`: Elementwise NOT.
    - :func:`jax.lax.bitwise_and`: Elementwise AND.
    - :func:`jax.lax.bitwise_xor`: Elementwise exclusive OR.

  .. _stablehlo.or: https://openxla.org/stablehlo/spec#or
  """
  x, y = core.auto_insert_reshard(x, y)
  return or_p.bind(x, y)

@export
def bitwise_xor(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise exclusive OR: :math:`x \oplus y`.

  This function lowers directly to the `stablehlo.xor`_ operation.

  Args:
    x, y: Input arrays. Must have matching boolean or integer dtypes.
      If neither is a scalar, ``x`` and ``y`` must have the same number
      of dimensions and be broadcast compatible.

  Returns:
    An array of the same dtype as ``x`` and ``y`` containing the bitwise
    XOR of each pair of broadcasted entries.

  See also:
    - :func:`jax.numpy.bitwise_xor`: NumPy wrapper for this API, also accessible
      via the ``x ^ y`` operator on JAX arrays.
    - :func:`jax.lax.bitwise_not`: Elementwise NOT.
    - :func:`jax.lax.bitwise_and`: Elementwise AND.
    - :func:`jax.lax.bitwise_or`: Elementwise OR.

  .. _stablehlo.xor: https://openxla.org/stablehlo/spec#xor
  """
  x, y = core.auto_insert_reshard(x, y)
  return xor_p.bind(x, y)

@export
def population_count(x: ArrayLike) -> Array:
  r"""Elementwise popcount, count the number of set bits in each element.

  This function lowers directly to the `stablehlo.popcnt`_ operation.

  Args:
    x: Input array. Must have integer dtype.

  Returns:
    An array of the same shape and dtype as ``x``, containing the number of
    set bits in the input.

  See also:
    - :func:`jax.lax.clz`: Elementwise count leading zeros.
    - :func:`jax.numpy.bitwise_count`: More flexible NumPy-style API for bit counts.

  .. _stablehlo.popcnt: https://openxla.org/stablehlo/spec#popcnt
  """
  return population_count_p.bind(x)

@export
def clz(x: ArrayLike) -> Array:
  r"""Elementwise count-leading-zeros.

  This function lowers directly to the `stablehlo.count_leading_zeros`_ operation.

  Args:
    x: Input array. Must have integer dtype.

  Returns:
    An array of the same shape and dtype as ``x``, containing the number of
    leading zeros in the input.

  See also:
    - :func:`jax.lax.population_count`: Count the number of set bits in each element.

  .. _stablehlo.count_leading_zeros: https://openxla.org/stablehlo/spec#count_leading_zeros
  """
  return clz_p.bind(x)

@export
def add(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise addition: :math:`x + y`.

  This function lowers directly to the `stablehlo.add`_ operation.

  Args:
    x, y: Input arrays. Must have matching numerical dtypes. If neither
      is a scalar, ``x`` and ``y`` must have the same number of dimensions
      and be broadcast compatible.

  Returns:
    An array of the same dtype as ``x`` and ``y`` containing the sum
    of each pair of broadcasted entries.

  See also:
    - :func:`jax.numpy.add`: NumPy-style addition supporting inputs
      with mixed dtypes and ranks.

  .. _stablehlo.add: https://openxla.org/stablehlo/spec#add
  """
  x, y = core.auto_insert_reshard(x, y)
  return add_p.bind(x, y)

@export
def sub(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise subtraction: :math:`x - y`.

  This function lowers directly to the `stablehlo.subtract`_ operation.

  Args:
    x, y: Input arrays. Must have matching numerical dtypes. If neither
      is a scalar, ``x`` and ``y`` must have the same number of dimensions
      and be broadcast compatible.

  Returns:
    An array of the same dtype as ``x`` and ``y`` containing the difference
    of each pair of broadcasted entries.

  See also:
    - :func:`jax.numpy.subtract`: NumPy-style subtraction supporting
      inputs with mixed dtypes and ranks.

  .. _stablehlo.subtract: https://openxla.org/stablehlo/spec#subtract
  """
  x, y = core.auto_insert_reshard(x, y)
  return sub_p.bind(x, y)

@export
def mul(x: ArrayLike, y: ArrayLike, *, out_dtype: DTypeLike | None = None
        ) -> Array:
  r"""Elementwise multiplication: :math:`x \times y`.

  This function lowers directly to the `stablehlo.multiply`_ operation.

  Args:
    x, y: Input arrays. Must have matching numerical dtypes. If neither
      is a scalar, ``x`` and ``y`` must have the same number of dimensions
      and be broadcast compatible.
    out_dtype: Optional. Either ``None`` (default), or a dtype. If
      it is a dtype, the output will be of the specified dtype. Typically, this
      is accomplished by casting the inputs to the specified dtype before the
      multiplication is performed, but on some backends this may be done via
      a custom kernel.

  Returns:
    An array of the same dtype as ``x`` and ``y`` containing the product
    of each pair of broadcasted entries.

  See also:
    - :func:`jax.numpy.multiply`: NumPy-style multiplication supporting
      inputs with mixed dtypes and ranks.

  .. _stablehlo.multiply: https://openxla.org/stablehlo/spec#multiply
  """
  x, y = core.auto_insert_reshard(x, y)
  return mul_p.bind(x, y, out_dtype=out_dtype)


@export
def mulhi(x: ArrayLike, y: ArrayLike, /) -> Array:
  r"""Elementwise multiply-high: high bits of :math:`x \times y`.

  For N-bit integer inputs, this function computes the upper N bits of
  the full 2N-bit product.

  Args:
    x, y: Input arrays. Must have an integer dtype. If neither is a
      scalar, ``x`` and ``y`` must have the same number of dimensions and be
      broadcast compatible.

  Returns:
    An array of the same dtype as ``x`` and ``y`` containing the most
    significant N bits of the 2N-bit product of each pair of broadcasted
    entries.
  """
  x, y = core.auto_insert_reshard(x, y)
  return mulhi_p.bind(x, y)


@export
def fma(a: ArrayLike, b: ArrayLike, c: ArrayLike) -> Array:
  r"""Elementwise fused multiply-add: :math:`a \times b + c`.

  Computes ``a * b + c`` with a single IEEE-754 rounding
  (``fusedMultiplyAdd(a, b, c)``), as if the intermediate product ``a * b`` and
  sum ``(a * b) + c`` were computed with unbounded range and precision and
  rounded once to the output dtype. This function lowers directly to the
  `stablehlo.fma`_ operation.

  Note that upcasting the inputs to a wider floating-point dtype, computing
  ``fma`` or ``a * b + c`` in that dtype, and rounding back to the target dtype
  is not equivalent to ``fma`` because of double rounding (and intermediate
  overflow or underflow when the wider type has the same exponent range, such
  as ``bfloat16`` and ``float32``). On targets without a native fused
  multiply-add instruction for the input dtype, ``fma`` is either emulated in
  software to guarantee single-rounded semantics (as on TPU for ``float32``,
  ``bfloat16``, and ``float16``, which may be significantly slower than
  :func:`jax.lax.fmuladd`) or rejected as unimplemented during compilation
  (such as ``float16`` and ``bfloat16`` on CPU, ``bfloat16`` on pre-Ampere CUDA
  GPUs, or sub-16-bit floating-point types).

  Args:
    a, b, c: Input arrays. Must have matching floating-point dtypes. Any
      non-scalar inputs must have the same number of dimensions and be
      broadcast compatible.

  Returns:
    An array of the same dtype and broadcasted shape as the inputs containing
    the single-rounded fused multiply-add result.

  See also:
    - :func:`jax.lax.fmuladd`: Elementwise multiply-add where fusion is
      optional.
    - :func:`jax.lax.mul`: Elementwise multiplication.
    - :func:`jax.lax.add`: Elementwise addition.

  .. _stablehlo.fma: https://openxla.org/stablehlo/spec#fma
  """
  a, b, c = core.auto_insert_reshard(a, b, c)
  return fma_p.bind(a, b, c)


@export
def fmuladd(a: ArrayLike, b: ArrayLike, c: ArrayLike) -> Array:
  r"""Elementwise multiply-add: :math:`a \times b + c`.

  For each element, computes ``a * b + c`` either as a single-rounded IEEE-754
  fused multiply-add (:func:`jax.lax.fma`) or as a two-rounded multiply
  followed by an add (``lax.add(lax.mul(a, b), c)``) in the input dtype. For
  floating-point dtypes narrower than ``float32`` (such as ``float16``,
  ``bfloat16``, or 8-bit and 4-bit floating-point types), the implementation
  may alternatively upcast ``a``, ``b``, and ``c`` to ``float32``, evaluate
  either ``fma`` or ``add(mul(a, b), c)`` in ``float32``, and round the result
  back to the input dtype.

  The choice is implementation-defined and typically uses a hardware FMA
  instruction when one is available for the target dtype and device, or in
  ``float32`` for narrower floating-point dtypes. On TPU, ``fmuladd`` lowers to
  ``lax.add(lax.mul(a, b), c)``. On CUDA and ROCm GPUs, it lowers to
  `stablehlo.fma`_ for ``float16``, ``float32``, and ``float64``, and upcasts
  other narrow floating-point dtypes to ``float32`` `stablehlo.fma`_. On CPU
  and other platforms, it lowers to `stablehlo.fma`_ for ``float32`` and
  ``float64``, and upcasts narrower floating-point dtypes to ``float32``
  `stablehlo.fma`_.

  Args:
    a, b, c: Input arrays. Must have matching floating-point dtypes. Any
      non-scalar inputs must have the same number of dimensions and be
      broadcast compatible.

  Returns:
    An array of the same dtype and broadcasted shape as the inputs containing
    the multiply-add result.

  See also:
    - :func:`jax.lax.fma`: Elementwise fused multiply-add with single IEEE-754
      rounding.
    - :func:`jax.lax.mul`: Elementwise multiplication.
    - :func:`jax.lax.add`: Elementwise addition.

  .. _stablehlo.fma: https://openxla.org/stablehlo/spec#fma
  """
  a, b, c = core.auto_insert_reshard(a, b, c)
  return fmuladd_p.bind(a, b, c)


@export
def div(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise division: :math:`x \over y`.

  This function lowers directly to the `stablehlo.divide`_ operation.

  Integer division overflow (division by zero or signed division of
  INT_SMIN with -1) produces an implementation defined value.

  Args:
    x, y: Input arrays. Must have matching numerical dtypes. If neither
      is a scalar, ``x`` and ``y`` must have the same number of dimensions
      and be broadcast compatible.

  Returns:
    An array of the same dtype as ``x`` and ``y`` containing the quotient
    of each pair of broadcasted entries. For integer inputs, any fractional
    part is discarded.

  See also:
    - :func:`jax.numpy.divide`: NumPy-style true division supporting
      inputs with mixed dtypes and ranks.
    - :func:`jax.numpy.floor_divide`: NumPy-style floor division supporting
      inputs with mixed dtypes and ranks.

  .. _stablehlo.divide: https://openxla.org/stablehlo/spec#divide
  """
  x, y = core.auto_insert_reshard(x, y)
  return div_p.bind(x, y)

@export
def rem(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise remainder: :math:`x \bmod y`.

  This function lowers directly to the `stablehlo.remainder`_ operation.
  The sign of the result is taken from the dividend, and the absolute value
  of the result is always less than the divisor's absolute value.

  Integer division overflow (remainder by zero or remainder of INT_SMIN with -1)
  produces an implementation defined value.

  Args:
    x, y: Input arrays. Must have matching int or float dtypes. If neither
      is a scalar, ``x`` and ``y`` must have the same number of dimensions
      and be broadcast compatible.

  Returns:
    An array of the same dtype as ``x`` and ``y`` containing the remainder.

  See also:
    - :func:`jax.numpy.remainder`: NumPy-style remainder with different
      sign semantics.

  .. _stablehlo.remainder: https://openxla.org/stablehlo/spec#remainder
  """
  x, y = core.auto_insert_reshard(x, y)
  return rem_p.bind(x, y)

@export
def max(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise maximum: :math:`\mathrm{max}(x, y)`.

  This function lowers directly to the `stablehlo.maximum`_ operation for
  non-complex inputs. For complex numbers, this uses a lexicographic
  comparison on the `(real, imaginary)` pairs.

  Args:
    x, y: Input arrays. Must have matching dtypes. If neither is a scalar,
      ``x`` and ``y`` must have the same rank and be broadcast compatible.

  Returns:
    An array of the same dtype as ``x`` and ``y`` containing the elementwise
    maximum.

  See also:
    - :func:`jax.numpy.maximum`: more flexibly NumPy-style maximum.
    - :func:`jax.lax.reduce_max`: maximum along an axis of an array.
    - :func:`jax.lax.min`: elementwise minimum.

  .. _stablehlo.maximum: https://openxla.org/stablehlo/spec#maximum
  """
  x, y = core.auto_insert_reshard(x, y)
  return max_p.bind(x, y)

@export
def min(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise minimum: :math:`\mathrm{min}(x, y)`

  This function lowers directly to the `stablehlo.minimum`_ operation for
  non-complex inputs. For complex numbers, this uses a lexicographic
  comparison on the `(real, imaginary)` pairs.

  Args:
    x, y: Input arrays. Must have matching dtypes. If neither is a scalar,
      ``x`` and ``y`` must have the same rank and be broadcast compatible.

  Returns:
    An array of the same dtype as ``x`` and ``y`` containing the elementwise
    minimum.

  See also:
    - :func:`jax.numpy.minimum`: more flexibly NumPy-style minimum.
    - :func:`jax.lax.reduce_min`: minimum along an axis of an array.
    - :func:`jax.lax.max`: elementwise maximum.

  .. _stablehlo.minimum: https://openxla.org/stablehlo/spec#minimum
  """
  x, y = core.auto_insert_reshard(x, y)
  return min_p.bind(x, y)

@export
def shift_left(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise left shift: :math:`x \ll y`.

  This function lowers directly to the `stablehlo.shift_left`_ operation.

  Args:
    x, y: Input arrays. Must have matching integer dtypes. If neither is a
      scalar, ``x`` and ``y`` must have the same number of dimensions and
      be broadcast compatible.

  Returns:
    An array of the same dtype as ``x`` and ``y`` containing the element-wise
    left shift of each pair of broadcasted entries.

  See also:
    - :func:`jax.numpy.left_shift`: NumPy wrapper for this API, also accessible
      via the ``x << y`` operator on JAX arrays.
    - :func:`jax.lax.shift_right_arithmetic`: Elementwise arithmetic right shift.
    - :func:`jax.lax.shift_right_logical`: Elementwise logical right shift.

  .. _stablehlo.shift_left: https://openxla.org/stablehlo/spec#shift_left
  """
  x, y = core.auto_insert_reshard(x, y)
  return shift_left_p.bind(x, y)

@export
def shift_right_arithmetic(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise arithmetic right shift: :math:`x \gg y`.

  This function lowers directly to the `stablehlo.shift_right_arithmetic`_ operation.

  Args:
    x, y: Input arrays. Must have matching integer dtypes. If neither is a
      scalar, ``x`` and ``y`` must have the same number of dimensions and
      be broadcast compatible.

  Returns:
    An array of the same dtype as ``x`` and ``y`` containing the element-wise
    arithmetic right shift of each pair of broadcasted entries.

  See also:
    - :func:`jax.numpy.right_shift`: NumPy wrapper for this API when applied to
      signed integers, also accessible via the ``x >> y`` operator on JAX arrays
      with signed integer dtype.
    - :func:`jax.lax.shift_left`: Elementwise left shift.
    - :func:`jax.lax.shift_right_logical`: Elementwise logical right shift.

  .. _stablehlo.shift_right_arithmetic: https://openxla.org/stablehlo/spec#shift_right_arithmetic
  """
  x, y = core.auto_insert_reshard(x, y)
  return shift_right_arithmetic_p.bind(x, y)

@export
def shift_right_logical(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise logical right shift: :math:`x \gg y`.

  This function lowers directly to the `stablehlo.shift_right_logical`_ operation.

  Args:
    x, y: Input arrays. Must have matching integer dtypes. If neither is a
      scalar, ``x`` and ``y`` must have the same number of dimensions and
      be broadcast compatible.

  Returns:
    An array of the same dtype as ``x`` and ``y`` containing the element-wise
    logical right shift of each pair of broadcasted entries.

  See also:
    - :func:`jax.numpy.right_shift`: NumPy wrapper for this API when applied to
      unsigned integers, also accessible via the ``x >> y`` operator on JAX arrays
      with unsigned integer dtype.
    - :func:`jax.lax.shift_left`: Elementwise left shift.
    - :func:`jax.lax.shift_right_arithmetic`: Elementwise arithmetic right shift.

  .. _stablehlo.shift_right_logical: https://openxla.org/stablehlo/spec#shift_right_logical
  """
  x, y = core.auto_insert_reshard(x, y)
  return shift_right_logical_p.bind(x, y)

@export
def eq(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise equals: :math:`x = y`.

  This function lowers directly to the `stablehlo.compare`_ operation
  with ``comparison_direction=EQ`` and ``compare_type`` set according
  to the input dtype.

  Args:
    x, y: Input arrays. Must have matching dtypes. If neither is a
      scalar, ``x`` and ``y`` must have the same number of dimensions and
      be broadcast compatible.

  Returns:
    A boolean array of shape ``lax.broadcast_shapes(x.shape, y.shape)``
    containing the elementwise equal comparison.

  See also:
    - :func:`jax.numpy.equal`: NumPy wrapper for this API, also accessible
      via the ``x == y`` operator on JAX arrays.
    - :func:`jax.lax.ne`: elementwise not-equal
    - :func:`jax.lax.ge`: elementwise greater-than-or-equal
    - :func:`jax.lax.gt`: elementwise greater-than
    - :func:`jax.lax.le`: elementwise less-than-or-equal
    - :func:`jax.lax.lt`: elementwise less-than

  .. _stablehlo.compare: https://openxla.org/stablehlo/spec#compare
  """
  x, y = core.auto_insert_reshard(x, y)
  return eq_p.bind(x, y)

@export
def ne(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise not-equals: :math:`x \neq y`.

  This function lowers directly to the `stablehlo.compare`_ operation
  with ``comparison_direction=NE`` and ``compare_type`` set according
  to the input dtype.

  Args:
    x, y: Input arrays. Must have matching dtypes. If neither is a
      scalar, ``x`` and ``y`` must have the same number of dimensions and
      be broadcast compatible.

  Returns:
    A boolean array of shape ``lax.broadcast_shapes(x.shape, y.shape)``
    containing the elementwise not-equal comparison.

  See also:
    - :func:`jax.numpy.not_equal`: NumPy wrapper for this API, also accessible
      via the ``x != y`` operator on JAX arrays.
    - :func:`jax.lax.eq`: elementwise equal
    - :func:`jax.lax.ge`: elementwise greater-than-or-equal
    - :func:`jax.lax.gt`: elementwise greater-than
    - :func:`jax.lax.le`: elementwise less-than-or-equal
    - :func:`jax.lax.lt`: elementwise less-than

  .. _stablehlo.compare: https://openxla.org/stablehlo/spec#compare
  """
  x, y = core.auto_insert_reshard(x, y)
  return ne_p.bind(x, y)

@export
def ge(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise greater-than-or-equals: :math:`x \geq y`.

  This function lowers directly to the `stablehlo.compare`_ operation
  with ``comparison_direction=GE`` and ``compare_type`` set according
  to the input dtype.

  Args:
    x, y: Input arrays. Must have matching non-complex dtypes. If neither is
      a scalar, ``x`` and ``y`` must have the same number of dimensions and
      be broadcast compatible.

  Returns:
    A boolean array of shape ``lax.broadcast_shapes(x.shape, y.shape)``
    containing the elementwise greater-than-or-equal comparison.

  See also:
    - :func:`jax.numpy.greater_equal`: NumPy wrapper for this API, also
      accessible via the ``x >= y`` operator on JAX arrays.
    - :func:`jax.lax.eq`: elementwise equal
    - :func:`jax.lax.ne`: elementwise not-equal
    - :func:`jax.lax.gt`: elementwise greater-than
    - :func:`jax.lax.le`: elementwise less-than-or-equal
    - :func:`jax.lax.lt`: elementwise less-than

  .. _stablehlo.compare: https://openxla.org/stablehlo/spec#compare
  """
  x, y = core.auto_insert_reshard(x, y)
  return ge_p.bind(x, y)

@export
def gt(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise greater-than: :math:`x > y`.

  This function lowers directly to the `stablehlo.compare`_ operation
  with ``comparison_direction=GT`` and ``compare_type`` set according
  to the input dtype.

  Args:
    x, y: Input arrays. Must have matching non-complex dtypes. If neither is
      a scalar, ``x`` and ``y`` must have the same number of dimensions and
      be broadcast compatible.

  Returns:
    A boolean array of shape ``lax.broadcast_shapes(x.shape, y.shape)``
    containing the elementwise greater-than comparison.

  See also:
    - :func:`jax.numpy.greater`: NumPy wrapper for this API, also accessible
      via the ``x > y`` operator on JAX arrays.
    - :func:`jax.lax.eq`: elementwise equal
    - :func:`jax.lax.ne`: elementwise not-equal
    - :func:`jax.lax.ge`: elementwise greater-than-or-equal
    - :func:`jax.lax.le`: elementwise less-than-or-equal
    - :func:`jax.lax.lt`: elementwise less-than

  .. _stablehlo.compare: https://openxla.org/stablehlo/spec#compare
  """
  x, y = core.auto_insert_reshard(x, y)
  return gt_p.bind(x, y)

@export
def le(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise less-than-or-equals: :math:`x \leq y`.

  This function lowers directly to the `stablehlo.compare`_ operation
  with ``comparison_direction=LE`` and ``compare_type`` set according
  to the input dtype.

  Args:
    x, y: Input arrays. Must have matching non-complex dtypes. If neither is
      a scalar, ``x`` and ``y`` must have the same number of dimensions and
      be broadcast compatible.

  Returns:
    A boolean array of shape ``lax.broadcast_shapes(x.shape, y.shape)``
    containing the elementwise less-than-or-equal comparison.

  See also:
    - :func:`jax.numpy.less_equal`: NumPy wrapper for this API, also
      accessible via the ``x <= y`` operator on JAX arrays.
    - :func:`jax.lax.eq`: elementwise equal
    - :func:`jax.lax.ne`: elementwise not-equal
    - :func:`jax.lax.ge`: elementwise greater-than-or-equal
    - :func:`jax.lax.gt`: elementwise greater-than
    - :func:`jax.lax.lt`: elementwise less-than

  .. _stablehlo.compare: https://openxla.org/stablehlo/spec#compare
  """
  x, y = core.auto_insert_reshard(x, y)
  return le_p.bind(x, y)

@export
def lt(x: ArrayLike, y: ArrayLike) -> Array:
  r"""Elementwise less-than: :math:`x < y`.

  This function lowers directly to the `stablehlo.compare`_ operation
  with ``comparison_direction=LT`` and ``compare_type`` set according
  to the input dtype.

  Args:
    x, y: Input arrays. Must have matching non-complex dtypes. If neither is
      a scalar, ``x`` and ``y`` must have the same number of dimensions and
      be broadcast compatible.

  Returns:
    A boolean array of shape ``lax.broadcast_shapes(x.shape, y.shape)``
    containing the elementwise less-than comparison.

  See also:
    - :func:`jax.numpy.less`: NumPy wrapper for this API, also accessible
      via the ``x < y`` operator on JAX arrays.
    - :func:`jax.lax.eq`: elementwise equal
    - :func:`jax.lax.ne`: elementwise not-equal
    - :func:`jax.lax.ge`: elementwise greater-than-or-equal
    - :func:`jax.lax.gt`: elementwise greater-than
    - :func:`jax.lax.le`: elementwise less-than-or-equal

  .. _stablehlo.compare: https://openxla.org/stablehlo/spec#compare
  """
  x, y = core.auto_insert_reshard(x, y)
  return lt_p.bind(x, y)

@export
def stage(x: ArrayLike, /) -> Array:
  """Lifts a value into a trace.

  This operation is logically the identity function that lifts a value, such
  as a Python scalar or numpy ndarray, into the active trace. If we are outside
  any active trace contexts, stage returns a JAX array.
  """
  return stage_p.bind(x)

@export
def convert_element_type(operand: ArrayLike,
                         new_dtype: DTypeLike | dtypes.ExtendedDType) -> Array:
  """Elementwise cast.

  This function lowers directly to the `stablehlo.convert`_ operation, which
  performs an elementwise conversion from one type to another, similar to a
  C++ ``static_cast``.

  Args:
    operand: an array or scalar value to be cast.
    new_dtype: a dtype-like object (e.g. a :class:`numpy.dtype`, a scalar type,
      or a valid dtype name) representing the target dtype.

  Returns:
    An array with the same shape as ``operand``, cast elementwise to ``new_dtype``.

  .. note::

     If ``new_dtype`` is a 64-bit type and `x64 mode`_ is not enabled,
     the appropriate 32-bit type will be used in its place.

     If the input is a JAX array and the input dtype and output dtype match, then
     the input array will be returned unmodified.

  See also:
    - :func:`jax.numpy.astype`: NumPy-style dtype casting API.
    - :meth:`jax.Array.astype`: dtype casting as an array method.
    - :func:`jax.lax.bitcast_convert_type`: cast bits directly to a new dtype.

  .. _stablehlo.convert: https://openxla.org/stablehlo/spec#convert
  .. _x64 mode: https://docs.jax.dev/en/latest/101/default_dtypes.html
  """
  new_dtype = dtypes.check_and_canonicalize_user_dtype(
      new_dtype, 'convert_element_type')
  return _convert_element_type(operand, new_dtype, weak_type=False)


def _clamp_and_cast_index(x: ArrayLike, dtype: DTypeLike) -> Array:
  """Casts `x` to `dtype`, clamping unsigned values that exceed `dtype`'s max."""
  x_dtype = dtypes.dtype(x)
  if (
      dtypes.issubdtype(x_dtype, np.unsignedinteger)
      and dtypes.iinfo(x_dtype).max > dtypes.iinfo(dtype).max
  ):
    max_val = dtypes.iinfo(dtype).max
    if isinstance(x, (int, np.integer)):
      x = _min(int(x), max_val)
    else:
      x = min(x, _const(x, max_val))
  return convert_element_type(x, dtype)

def _convert_element_type(
    operand: ArrayLike | literals.TypedNdArray,
    new_dtype: DType | None = None,
    weak_type: bool = False,
    sharding: Sharding | None = None,
    warn_on_complex_to_real_cast: bool = True):
  jax_array_method = getattr(operand, "__jax_array__", None)
  if jax_array_method is not None:
    operand = jax_array_method()

  old_dtype = dtypes.dtype(operand)

  if (isinstance(new_dtype, dtypes.ExtendedDType) or
      isinstance(old_dtype, dtypes.ExtendedDType)):
    if new_dtype == old_dtype:
      if sharding is None:
        return operand
      if (isinstance(operand, core.Tracer) and
          getattr(operand.aval, 'sharding', None) == sharding):
        return operand
    if sharding is not None or weak_type:
      raise NotImplementedError
    if (isinstance(new_dtype, dtypes.ExtendedDType) and
        isinstance(old_dtype, dtypes.ExtendedDType)):
      old_rep_dtype = core.physical_element_aval(old_dtype).dtype
      new_rep_dtype = core.physical_element_aval(new_dtype).dtype
      raise ValueError(
          "cannot directly convert between extended dtypes: from "
          f"{dtype_to_string(old_dtype)} to {dtype_to_string(new_dtype)}. "
          "Instead, convert to and from their representation dtypes, e.g.:\n"
          f"{dtype_to_string(old_dtype)} -> {dtype_to_string(old_rep_dtype)} "
          f"-> {dtype_to_string(new_rep_dtype)} -> {dtype_to_string(new_dtype)}")

    if isinstance(new_dtype, dtypes.ExtendedDType):
      return to_edtype_p.bind(operand, edtype=new_dtype)
    return from_edtype_p.bind(operand, dtype=np.dtype(new_dtype))

  old_weak_type = dtypes.is_weakly_typed(operand)
  if new_dtype is None:
    new_dtype = old_dtype
  else:
    assert isinstance(new_dtype, DType), new_dtype

  if sharding is not None and not isinstance(sharding, Sharding):
    raise ValueError(f'{sharding=} must be an instance of jax.sharding.Sharding')

  if (warn_on_complex_to_real_cast and
      dtypes.issubdtype(old_dtype, np.complexfloating) and
      not dtypes.issubdtype(new_dtype, np.complexfloating)):
    msg = "Casting complex values to real discards the imaginary part"
    warnings.warn(msg, np.exceptions.ComplexWarning, stacklevel=2)

  # Python has big integers, but convert_element_type(2 ** 100, np.float32) need
  # not be an error since the target dtype fits the value. Handle this case by
  # converting to a NumPy array before calling bind. Without this step, we'd
  # first canonicalize the input to a value of dtype int32 or int64, leading to
  # an overflow error.
  if type(operand) is int and new_dtype != dtypes.float0:
    arr = np.asarray(operand).astype(new_dtype)
    aval = core.ShapedArray(arr.shape, arr.dtype, weak_type=weak_type)
    operand = literals.TypedNdArray(arr, aval=aval)
  elif (isinstance(operand, np.ndarray) and operand.dtype != dtypes.float0 and
        new_dtype != dtypes.float0):
    arr = operand.astype(new_dtype, copy=False)
    aval = core.ShapedArray(arr.shape, arr.dtype, weak_type=weak_type)
    operand = literals.TypedNdArray(arr, aval=aval)

  if isinstance(operand, (bool, int, float, builtins.complex, np.generic)):
    if sharding is None:
      if old_dtype == new_dtype and old_weak_type == weak_type:
        return stage(operand)  # pyrefly: ignore[bad-argument-type]
      elif not weak_type and new_dtype != dtypes.float0 and not (
          # TODO(phawkins): remove this block so we raise on inf/nan to int
          # conversion. This code exists to avoid breaking users.
          isinstance(operand, (float, builtins.complex, np.inexact))
          and not np.isfinite(operand)
          and dtypes.issubdtype(new_dtype, np.integer)
      ):
        aval = core.ShapedArray((), new_dtype, weak_type=weak_type)
        # TODO(phawkins): remove the try-except block here, which would be
        # a breaking change to users in the presence of overflows.
        try:
          x = literals.TypedNdArray(np.asarray(operand, dtype=new_dtype),
                                    aval=aval)
          return stage(x)
        except OverflowError:
          pass
  elif isinstance(operand, Array):
    if (old_dtype == new_dtype and old_weak_type == weak_type and
        not (isinstance(operand, core.Tracer) and core.is_concrete(operand)) and
        (sharding is None or
          (sharding._is_concrete and getattr(operand, 'sharding', None) == sharding))):
      return operand

  return convert_element_type_p.bind(
      operand, new_dtype=new_dtype, weak_type=weak_type,
      sharding=sharding)

@export
def bitcast_convert_type(operand: ArrayLike, new_dtype: DTypeLike) -> Array:
  """Elementwise bitcast.

  This function lowers directly to the `stablehlo.bitcast_convert`_ operation.

  The output shape depends on the size of the input and output dtypes with
  the following logic::

    if new_dtype.itemsize == operand.dtype.itemsize:
      output_shape = operand.shape
    if new_dtype.itemsize < operand.dtype.itemsize:
      output_shape = (*operand.shape, operand.dtype.itemsize // new_dtype.itemsize)
    if new_dtype.itemsize > operand.dtype.itemsize:
      assert operand.shape[-1] * operand.dtype.itemsize == new_dtype.itemsize
      output_shape = operand.shape[:-1]

  Args:
    operand: an array or scalar value to be cast
    new_dtype: the new type. Should be a NumPy type.

  Returns:
    An array of shape `output_shape` (see above) and type `new_dtype`,
    constructed from the same bits as operand.

  See also:
    - :func:`jax.lax.convert_element_type`: value-preserving dtype conversion.
    - :func:`jax.Array.view`: NumPy-style API for bitcast type conversion.

  .. _stablehlo.bitcast_convert: https://openxla.org/stablehlo/spec#bitcast_convert
  """
  new_dtype = dtypes.check_and_canonicalize_user_dtype(
      new_dtype, 'bitcast_convert_type')
  return bitcast_convert_type_p.bind(operand, new_dtype=new_dtype)

def clamp(min: ArrayLike, x: ArrayLike, max: ArrayLike) -> Array:
  r"""Elementwise clamp.

  Returns :math:`\mathrm{clamp}(x) = \begin{cases}
  \mathit{min} & \text{if } x < \mathit{min},\\
  \mathit{max} & \text{if } x > \mathit{max},\\
  x & \text{otherwise}
  \end{cases}`.
  """
  min, x, max = core.auto_insert_reshard(min, x, max)
  return clamp_p.bind(min, x, max)


@weakref_lru_cache
def _trace_composite_to_jaxpr(fun: Callable,
                              in_tree: tree_util.PyTreeDef,
                              in_avals: Sequence[core.AbstractValue],
                              name: str,
                              debug_info: core.DebugInfo):

  def flat_fun(*flat_args):
    args = tree_util.tree_unflatten(in_tree, flat_args)
    return fun(*args)

  in_avals_flat_tree = ft.flatten_args(*in_avals)
  closed_jaxpr, out_avals = pe.trace_to_jaxpr(
      flat_fun, in_avals_flat_tree, debug_info
  )
  consts = closed_jaxpr.consts
  if any(isinstance(c, core.Tracer) for c in consts):
    raise UnexpectedTracerError(
        "Found a JAX Tracer as a constant in the decomposition for the "
        f"composite op '{name}'. This means that the decomposition function "
        "closes over a value that is involved in a JAX transformation. "
        "Any values that aren't explicitly known at compile time must be "
        "explicitly passed as arguments to the composite.")
  # Absorb consts into jaxpr invars.
  closed_jaxpr = pe.convert_constvars_jaxpr(closed_jaxpr)
  return closed_jaxpr, consts, out_avals.tree


def composite(
    decomposition: Callable,
    name: str,
    version: int = 0,
):
  """Composite with semantics defined by the decomposition function.

  A composite is a higher-order JAX function that encapsulates an operation made
  up (composed) of other JAX functions. The semantics of the op are implemented
  by the ``decomposition`` function. In other words, the defined composite
  function can be replaced with its decomposed implementation without changing
  the semantics of the encapsulated operation.

  The compiler can recognize specific composite operations by their ``name``,
  ``version``, ``kwargs``, and dtypes to emit more efficient code, potentially
  leveraging hardware-specific instructions or optimizations. If the compiler
  doesn't recognize the composite, it falls back to compiling the
  ``decomposition`` function.

  Consider a "tangent" composite operation. Its ``decomposition`` function could
  be implemented as ``sin(x) / cos(x)``. A hardware-aware compiler could
  recognize the "tangent" composite and emit a single ``tangent`` instruction
  instead of three separate instructions (``sin``, ``divide``, and ``cos``).
  For hardware without dedicated tangent support, it would fall back to
  compiling the decomposition.

  This is useful for preserving high-level abstractions that would otherwise be
  lost while lowering, which allows for easier pattern-matching in low-level IR.

  Args:
    decomposition: function that implements the semantics of the composite op.
    name: name of the encapsulated operation.
    version: optional int to indicate semantic changes to the composite.

  Returns:
    Callable: Returns a composite function. Note that positional arguments to
    this function should be interpreted as inputs and keyword arguments should
    be interpreted as attributes of the op. Any keyword arguments that are
    passed with ``None`` as a value will be omitted from the
    ``composite_attributes``.

  Examples:
    Tangent kernel:

    >>> def my_tangent_composite(x):
    ...   return lax.composite(
    ...     lambda x: lax.sin(x) / lax.cos(x), name="my.tangent"
    ...   )(x)
    >>>
    >>> pi = jnp.pi
    >>> x = jnp.array([0.0, pi / 4, 3 * pi / 4, pi])
    >>> with jnp.printoptions(precision=3, suppress=True):
    ...   print(my_tangent_composite(x))
    ...   print(lax.tan(x))
    [ 0.  1. -1.  0.]
    [ 0.  1. -1.  0.]

    The recommended way to create composites is via a decorator. Use ``/`` and
    ``*`` in the function signature to be explicit about positional and keyword
    arguments, respectively:

    >>> @partial(lax.composite, name="my.softmax")
    ... def my_softmax_composite(x, /, *, axis):
    ...   return jax.nn.softmax(x, axis)
  """
  @functools.wraps(decomposition)
  def _decorator(*args, **kwargs):
    debug_info = api_util.debug_info("composite", decomposition,
                                     args, {})
    flat_args, in_tree = tree_util.tree_flatten(args)
    in_avals = tuple(core.typeof(x) for x in flat_args)
    if any(isinstance(v, core.Tracer) for v in kwargs.values()):
      raise UnexpectedTracerError(
          "Found a JAX Tracer as an attribute in the decomposition for the "
          f"composite op '{name}'. This means that the decomposition function "
          "closes over a value that is involved in a JAX transformation. "
          "Any values that aren't explicitly known at compile time must be "
          "explicitly passed as arguments to the composite."
          "\n\nNote: If you are passing jax arrays as attributes, use numpy "
          "arrays instead.")
    closed_jaxpr, consts, out_tree = _trace_composite_to_jaxpr(
        partial(decomposition, **kwargs), in_tree, in_avals, name, debug_info
    )
    attributes = []
    for k, v in kwargs.items():
      leaves, treedef = tree_util.tree_flatten(v)
      leaves = tuple(
          HashableArray(v) if isinstance(v, np.ndarray) else v for v in leaves
      )
      attributes.append((k, leaves, treedef))
    flat_consts_and_args = core.auto_insert_reshard(*consts, *flat_args)
    out_flat = composite_p.bind(
        *flat_consts_and_args,
        name=name,
        attributes=tuple(attributes),
        version=version,
        call_jaxpr=closed_jaxpr,
    )
    return tree_util.tree_unflatten(out_tree, out_flat)

  return _decorator


def _composite_lowering(
    ctx: mlir.LoweringRuleContext,
    *args: Any,
    name: str,
    attributes: Sequence[tuple[str, tuple[Any, ...], tree_util.PyTreeDef]],
    version: int,
    call_jaxpr: core.Jaxpr,
):
  const_args_and_avals = (
      core.jaxpr_const_args(call_jaxpr)
      if ctx.module_context.lowering_parameters.hoist_constants_as_args
      else []
  )
  const_args, const_avals = util.unzip2(const_args_and_avals)
  const_arg_values = tuple(
      mlir.ir_constants(c, const_lowering=ctx.const_lowering, aval=aval)
      for c, aval in const_args_and_avals
  )
  in_avals = (*const_avals, *ctx.avals_in)
  func_op, _, _ = mlir.lower_called_computation(
      name,
      call_jaxpr,
      ctx.module_context,
      len(const_args),
      in_avals,
      ctx.avals_out,
      ctx.tokens_in,
  )

  composite_attrs = {}
  for k, leaves, treedef in attributes:
    v = treedef.unflatten(leaves)
    if v is not None:
      composite_attrs[k] = mlir.ir_attribute(v)
  symbol_name = func_op.name.value
  # lower_jaxpr_to_fun adds dim_var_values to the decomposition. The same
  # variables must be added to the composite.
  flat_args, _ = mlir.ir_tree_registry.flatten(
      (*ctx.dim_var_values, *const_arg_values, *args))
  return hlo.CompositeOp(
      func_op.type.results,
      flat_args,
      name=ir.StringAttr.get(name),
      decomposition=ir.FlatSymbolRefAttr.get(symbol_name),
      composite_attributes=ir.DictAttr.get(composite_attrs),
      version=mlir.i32_attr(version),
  ).results


def _composite_impl(*args, call_jaxpr, **_):
  return core.jaxpr_as_fun(call_jaxpr)(*args)


def _composite_abstract_eval(*args, call_jaxpr, **_):
  del args
  return call_jaxpr.out_avals


def composite_jvp(*args, **_):
  del args
  raise ValueError(
      "JVP rule for composite not implemented. You can use `jax.custom_jvp` to "
      "add support. See "
      "https://docs.jax.dev/en/latest/_autosummary/jax.custom_jvp.html"
  )


def composite_transpose(*args, **_):
  del args
  raise ValueError(
      "Transpose rule for composite not implemented. You can use"
      "`jax.custom_jvp` or `jax.custom_vjp` to add support. See "
      "https://docs.jax.dev/en/latest/_autosummary/jax.custom_jvp.html"
  )


composite_p = core.Primitive("composite")
composite_p.def_impl(_composite_impl)
composite_p.def_abstract_eval(_composite_abstract_eval)
composite_p.multiple_results = True
composite_p.to_lojax = partial(pe._eval_jaxpr_to_lojax, composite_p)
ad.primitive_jvps[composite_p] = composite_jvp
ad.primitive_transposes[composite_p] = composite_transpose
mlir.register_lowering(composite_p, _composite_lowering)


def concatenate(operands: Array | Sequence[ArrayLike], dimension: int) -> Array:
  """Concatenates a sequence of arrays along `dimension`.

  Wraps XLA's `Concatenate
  <https://www.openxla.org/xla/operation_semantics#concatenate>`_
  operator.

  Args:
    operands: a sequence of arrays to concatenate. The arrays must have equal
      shapes, except in the `dimension` axis.
    dimension: the dimension along which to concatenate the arrays.

  Returns:
    An array containing the concatenation.
  """
  if len(operands) == 0:
    raise ValueError("concatenate requires a non-empty sequences of arrays")
  if len(operands) == 1:
    op, = operands
    if isinstance(op, Array):
      return op
  operands = core.auto_insert_reshard(*operands)
  return concatenate_p.bind(*operands, dimension=dimension)


def split(operand: ArrayLike, sizes: Sequence[DimSize],
          axis: int = 0) -> Sequence[Array]:
  """Splits an array along ``axis``.

  Args:
    operand: an array to split
    sizes: the sizes of the split arrays. The sum of the sizes must be equal
      to the size of the ``axis`` dimension of ``operand``.
    axis: the axis along which to split the array.

  Returns:
    A sequence of ``len(sizes)`` arrays. If ``sizes`` is
    ``[s1, s2, ...]``, this function returns chunks of sizes ``s1``, ``s2``,
    taken along ``axis``.
  """
  operand = asarray(operand)
  sizes = tuple(sizes)
  axis = canonicalize_axis(axis, operand.ndim)
  if len(sizes) == 1:
    _split_shape_rule(core.typeof(operand), sizes=sizes, axis=axis)
    return [operand]
  return split_p.bind(operand, sizes=sizes, axis=axis)


def stack(operands: Sequence[ArrayLike], axis: int = 0) -> Array:
  """Joins a sequence of arrays along a new axis.

  Args:
    operands: a sequence of arrays to stack. All arrays must have the same shape.
    axis: the axis along which to stack the arrays.

  Returns:
    An array containing the stacked operands.

  Examples:
    >>> import jax.numpy as jnp
    >>> from jax import lax
    >>> x = jnp.array([1, 2])
    >>> y = jnp.array([3, 4])
    >>> lax.stack([x, y], axis=0)
    Array([[1, 2],
           [3, 4]], dtype=int32)
    >>> lax.stack([x, y], axis=1)
    Array([[1, 3],
           [2, 4]], dtype=int32)
  """
  arrays = [asarray(op) for op in operands]
  axis = canonicalize_axis(axis, arrays[0].ndim + 1)
  arrays = core.auto_insert_reshard(*arrays)
  return stack_p.bind(*arrays, axis=axis)

def unstack(x: ArrayLike, axis: int = 0) -> tuple[Array, ...]:
  """Unstacks an array along an axis.

  Args:
    x: the array to unstack.
    axis: the axis along which to unstack the array.

  Returns:
    A tuple of arrays, split along `axis`.

  Examples:
    >>> import jax.numpy as jnp
    >>> from jax import lax
    >>> x = jnp.array([[1, 2], [3, 4]])
    >>> lax.unstack(x, axis=0)
    (Array([1, 2], dtype=int32), Array([3, 4], dtype=int32))
    >>> lax.unstack(x, axis=1)
    (Array([1, 3], dtype=int32), Array([2, 4], dtype=int32))
  """
  arr = asarray(x)
  axis = canonicalize_axis(axis, arr.ndim)
  if not core.is_constant_dim(arr.shape[axis]):
    raise ValueError("unstack requires a constant size along the unstacked "
                     f"axis, got shape {arr.shape} and axis {axis}.")
  return tuple(unstack_p.bind(arr, axis=axis))


_precision_strings: dict[Any, Precision] = {}

class Precision(enum.Enum):
  """Precision enum for lax matrix multiply related functions.

  The device-dependent `precision` argument to JAX functions generally
  controls the tradeoff between speed and accuracy for array computations on
  accelerator backends, (i.e. TPU and GPU). Has no impact on CPU backends.
  This only has an effect on float32 computations, and does not affect the
  input/output datatypes. Members are:

  DEFAULT:
    Fastest mode, but least accurate. On TPU: performs float32 computations in
    bfloat16. On GPU: uses tensorfloat32 if available (e.g. on A100 and H100
    GPUs), otherwise standard float32 (e.g. on V100 GPUs). Aliases:
    ``'default'``, ``'fastest'``.
  HIGH:
    Slower but more accurate. On TPU: performs float32 computations in 3
    bfloat16 passes. On GPU: uses tensorfloat32 where available, otherwise
    float32. Aliases: ``'high'``..
  HIGHEST:
    Slowest but most accurate. On TPU: performs float32 computations in 6
    bfloat16. Aliases: ``'highest'``. On GPU: uses float32.
  """

  DEFAULT = 0
  HIGH = 1
  HIGHEST = 2

  @classmethod
  def _missing_(cls, value: object) -> Precision | None:
    return _precision_strings.get(value)

  def __repr__(self) -> str:
    return f'{self.__class__.__name__}.{self.name}'

  def __str__(self) -> str:
    return self.name


_precision_strings['highest'] = Precision.HIGHEST
_precision_strings['float32'] = Precision.HIGHEST
_precision_strings['high'] = Precision.HIGH
_precision_strings['bfloat16_3x'] = Precision.HIGH
_precision_strings['tensorfloat32'] = Precision.HIGH
_precision_strings['default'] = Precision.DEFAULT
_precision_strings['bfloat16'] = Precision.DEFAULT
_precision_strings['fastest'] = Precision.DEFAULT
_precision_strings[None] = Precision.DEFAULT


class DotAlgorithm(NamedTuple):
  """Specify the algorithm used for computing dot products.

  When used to specify the ``precision`` input to :func:`~jax.lax.dot`,
  :func:`~jax.lax.dot_general`, and other dot product functions, this data
  structure is used for controlling the properties of the algorithm used for
  computing the dot product. This API controls the precision used for the
  computation, and allows users to access hardware-specific accelerations.

  Support for these algorithms is platform dependent, and using an unsupported
  algorithm will raise a Python exception when the computation is compiled. The
  algorithms that are known to be supported on at least some platforms are
  listed in the :class:`~jax.lax.DotAlgorithmPreset` enum, and these are a
  good starting point for experimenting with this API.

  A "dot algorithm" is specified by the following parameters:

  * ``lhs_precision_type`` and ``rhs_precision_type``, the data types that the
    LHS and RHS of the operation are rounded to.
  * ``accumulation_type`` the data type used for accumulation.
  * ``lhs_component_count``, ``rhs_component_count``, and
    ``num_primitive_operations`` apply to algorithms that decompose the LHS
    and/or RHS into multiple components and execute multiple operations on
    those values, usually to emulate a higher precision. For algorithms with no
    decomposition, these values should be set to ``1``.
  * ``allow_imprecise_accumulation`` to specify if accumulation in lower
    precision is permitted for some steps (e.g.
    ``CUBLASLT_MATMUL_DESC_FAST_ACCUM``).

  The `StableHLO spec <https://openxla.org/stablehlo/spec#dot_general>`_ for
  the dot operation doesn't require that the precision types be the same as the
  storage types for the inputs or outputs, but some platforms may require that
  these types match. Furthermore, the return type of
  :func:`~jax.lax.dot_general` is always defined by the ``accumulation_type``
  parameter of the input algorithm, if specified.

  Examples:

    Accumulate two 16-bit floats using a 32-bit float accumulator:

    >>> algorithm = DotAlgorithm(
    ...     lhs_precision_type=np.float16,
    ...     rhs_precision_type=np.float16,
    ...     accumulation_type=np.float32,
    ... )
    >>> lhs = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=np.float16)
    >>> rhs = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=np.float16)
    >>> dot(lhs, rhs, precision=algorithm)  # doctest: +SKIP
    array([ 1.,  4.,  9., 16.], dtype=float16)

    Or, equivalently, using a preset:

    >>> algorithm = DotAlgorithmPreset.F16_F16_F32
    >>> dot(lhs, rhs, precision=algorithm)  # doctest: +SKIP
    array([ 1.,  4.,  9., 16.], dtype=float16)

    Presets can also be specified by name:

    >>> dot(lhs, rhs, precision="F16_F16_F32")  # doctest: +SKIP
    array([ 1.,  4.,  9., 16.], dtype=float16)

    The ``preferred_element_type`` parameter can be used to return the output
    without downcasting the accumulation type:

    >>> dot(lhs, rhs, precision="F16_F16_F32", preferred_element_type=np.float32)  # doctest: +SKIP
    array([ 1.,  4.,  9., 16.], dtype=float32)
  """

  lhs_precision_type: DTypeLike
  rhs_precision_type: DTypeLike
  accumulation_type: DTypeLike
  lhs_component_count: int = 1
  rhs_component_count: int = 1
  num_primitive_operations: int = 1
  allow_imprecise_accumulation: bool = False

  def _convert_to_hlo_attr(self, lhs_dtype: DTypeLike,
                           rhs_dtype: DTypeLike) -> hlo.DotAlgorithm:
    del lhs_dtype, rhs_dtype  # unused
    return hlo.DotAlgorithm.get(
        mlir.dtype_to_ir_type(dtypes.dtype(self.lhs_precision_type)),
        mlir.dtype_to_ir_type(dtypes.dtype(self.rhs_precision_type)),
        mlir.dtype_to_ir_type(dtypes.dtype(self.accumulation_type)),
        self.lhs_component_count,
        self.rhs_component_count,
        self.num_primitive_operations,
        self.allow_imprecise_accumulation,
    )


class DotAlgorithmPreset(enum.Enum):
  """An enum of known algorithms for computing dot products.

  This ``Enum`` provides a named set of :class:`~jax.lax.DotAlgorithm` objects
  that are known to be supported on at least platform. See the
  :class:`~jax.lax.DotAlgorithm` documentation for more details about the
  behavior of these algorithms.

  An algorithm can be selected from this list when calling :func:`~jax.lax.dot`,
  :func:`~jax.lax.dot_general`, or most other JAX dot product functions, by
  passing either a member of this ``Enum`` or it's name as a string using the
  ``precision`` argument.

  For example, users can specify the preset using this ``Enum`` directly:

  >>> lhs = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=np.float16)
  >>> rhs = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=np.float16)
  >>> algorithm = DotAlgorithmPreset.F16_F16_F32
  >>> dot(lhs, rhs, precision=algorithm)  # doctest: +SKIP
  array([ 1.,  4.,  9., 16.], dtype=float16)

  or, equivalently, they can be specified by name:

  >>> dot(lhs, rhs, precision="F16_F16_F32")  # doctest: +SKIP
  array([ 1.,  4.,  9., 16.], dtype=float16)

  The names of the presets are typically ``LHS_RHS_ACCUM`` where ``LHS`` and
  ``RHS`` are the element types of the ``lhs`` and ``rhs`` inputs
  respectively, and ``ACCUM`` is the element type of the accumulator. Some
  presets have an extra suffix, and the meaning of each of these is
  documented below. The supported presets are:
  """
  DEFAULT = enum.auto()
  """An algorithm will be selected based on input and output types."""

  ANY_F8_ANY_F8_F32 = enum.auto()
  """Accepts any float8 input types and accumulates into float32."""

  ANY_F8_ANY_F8_F32_FAST_ACCUM = enum.auto()
  """Like ``ANY_F8_ANY_F8_F32``, but using faster accumulation with the cost
  of lower accuracy.
  """

  ANY_F8_ANY_F8_ANY = enum.auto()
  """Like ``ANY_F8_ANY_F8_F32``, but the accumulation type is controlled by
  ``preferred_element_type``.
  """

  ANY_F8_ANY_F8_ANY_FAST_ACCUM = enum.auto()
  """Like ``ANY_F8_ANY_F8_F32_FAST_ACCUM``, but the accumulation type is
  controlled by ``preferred_element_type``.
  """

  F16_F16_F16 = enum.auto()
  F16_F16_F32 = enum.auto()
  BF16_BF16_BF16 = enum.auto()
  BF16_BF16_F32 = enum.auto()
  BF16_BF16_F32_X3 = enum.auto()
  """The ``_X3`` suffix indicates that the algorithm uses 3 operations to
  emulate higher precision.
  """

  BF16_BF16_F32_X6 = enum.auto()
  """Like ``BF16_BF16_F32_X3``, but using 6 operations instead of 3."""

  BF16_BF16_F32_X9 = enum.auto()
  """Like ``BF16_BF16_F32_X3``, but using 9 operations instead of 3."""

  F8E4M3FN_F8E4M3FN_F32_X3 = enum.auto()
  """Accepts ``bfloat16`` or ``float32`` inputs, scales operands to account for
  the narrower ``float8_e4m3fn`` exponent range, decomposes each into an initial
  ``float8_e4m3fn`` term and a residual term, and computes 3 ``float8_e4m3fn``
  dot products (dropping the residual by residual product) accumulated in
  ``float32``.
  """

  F8E4M3FN_F8E4M3FN_F32_X4 = enum.auto()
  """Like ``F8E4M3FN_F8E4M3FN_F32_X3``, but using all 4 ``float8_e4m3fn`` dot
  products, including the residual by residual product for higher accuracy,
  accumulated in ``float32``.
  """

  TF32_TF32_F32 = enum.auto()
  TF32_TF32_F32_X3 = enum.auto()
  """The ``_X3`` suffix indicates that the algorithm uses 3 operations to
  emulate higher precision.
  """

  F32_F32_F32 = enum.auto()
  F64_F64_F64 = enum.auto()

  def __repr__(self) -> str:
    return f'{self.__class__.__name__}.{self.name}'

  def __str__(self) -> str:
    return self.name

  @property
  def supported_lhs_types(self) -> tuple[DTypeLike, ...] | None:
    match self:
      case (
          DotAlgorithmPreset.DEFAULT
          | DotAlgorithmPreset.ANY_F8_ANY_F8_F32
          | DotAlgorithmPreset.ANY_F8_ANY_F8_F32_FAST_ACCUM
          | DotAlgorithmPreset.ANY_F8_ANY_F8_ANY
          | DotAlgorithmPreset.ANY_F8_ANY_F8_ANY_FAST_ACCUM
      ):
        return None
      case DotAlgorithmPreset.F16_F16_F16 | DotAlgorithmPreset.F16_F16_F32:
        return (np.float16,)
      case DotAlgorithmPreset.BF16_BF16_BF16 | DotAlgorithmPreset.BF16_BF16_F32:
        # These algorithms support either f32 or bf16 input storage types.
        # If either of those types are provided as input, we use the provided
        # type. If not, we explicitly cast to bfloat16.
        return (dtypes.bfloat16, np.float32)
      case (
          DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X3
          | DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X4
      ):
        # Preserve bfloat16 and float32 input storage types directly; cast other
        # input types to float32 to avoid intermediate bfloat16 truncation.
        return (np.float32, dtypes.bfloat16)
      case DotAlgorithmPreset.F64_F64_F64:
        return (np.float64,)
      case _:
        return (np.float32,)

  @property
  def supported_rhs_types(self) -> tuple[DTypeLike, ...] | None:
    return self.supported_lhs_types

  @property
  def accumulation_type(self) -> DTypeLike | None:
    match self:
      case (
          DotAlgorithmPreset.DEFAULT
          | DotAlgorithmPreset.ANY_F8_ANY_F8_ANY
          | DotAlgorithmPreset.ANY_F8_ANY_F8_ANY_FAST_ACCUM
      ):
        return None
      case DotAlgorithmPreset.F16_F16_F16:
        return np.float16
      case DotAlgorithmPreset.BF16_BF16_BF16:
        return dtypes.bfloat16
      case DotAlgorithmPreset.F64_F64_F64:
        return np.float64
      case _:
        return np.float32

  def supported_output_types(
      self, lhs_dtype: DTypeLike, rhs_dtype: DTypeLike
  ) -> tuple[DTypeLike, ...] | None:
    match self:
      case (
          DotAlgorithmPreset.ANY_F8_ANY_F8_F32
          | DotAlgorithmPreset.ANY_F8_ANY_F8_F32_FAST_ACCUM
      ):
        return (
            np.float32,
            np.float16,
            dtypes.bfloat16,
            dtypes.float8_e4m3fn,
            dtypes.float8_e5m2,
            dtypes.float8_e5m2fnuz,
            dtypes.float8_e4m3fnuz,
            dtypes.float8_e4m3b11fnuz,
        )
      case DotAlgorithmPreset.F16_F16_F32:
        # F16 output is only supported with F16 inputs.
        if dtypes.promote_types(lhs_dtype, rhs_dtype) == np.float16:
          return (np.float32, np.float16)
        else:
          return (np.float32,)
      case DotAlgorithmPreset.BF16_BF16_F32:
        # BF16 output is only supported with BF16 inputs.
        if dtypes.promote_types(lhs_dtype, rhs_dtype) == dtypes.bfloat16:
          return (np.float32, dtypes.bfloat16)
        else:
          return (np.float32,)
      case (
          DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X3
          | DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X4
      ):
        return (np.float32, dtypes.bfloat16)
      case _:
        accumulation_type = self.accumulation_type
        return None if accumulation_type is None else (accumulation_type,)

  def _convert_to_hlo_attr(self, lhs_dtype: DTypeLike,
                            rhs_dtype: DTypeLike) -> hlo.DotAlgorithm | None:
    f16 = ir.F16Type.get()
    f32 = ir.F32Type.get()
    f64 = ir.F64Type.get()
    bf16 = ir.BF16Type.get()
    tf32 = ir.FloatTF32Type.get()
    match self:
      case (
          DotAlgorithmPreset.ANY_F8_ANY_F8_F32
          | DotAlgorithmPreset.ANY_F8_ANY_F8_F32_FAST_ACCUM
          | DotAlgorithmPreset.ANY_F8_ANY_F8_ANY
          | DotAlgorithmPreset.ANY_F8_ANY_F8_ANY_FAST_ACCUM
      ):
        fp8_dtypes = [
            np.dtype(dtypes.float8_e4m3b11fnuz),
            np.dtype(dtypes.float8_e4m3fn),
            np.dtype(dtypes.float8_e4m3fnuz),
            np.dtype(dtypes.float8_e5m2),
            np.dtype(dtypes.float8_e5m2fnuz),
            np.dtype(dtypes.float8_e3m4),
            np.dtype(dtypes.float8_e4m3),
            np.dtype(dtypes.float8_e8m0fnu),
            np.dtype(dtypes.float8_e5m3fnu),
        ]
        if lhs_dtype not in fp8_dtypes or rhs_dtype not in fp8_dtypes:
          raise ValueError(
              f"The dot algorithm '{self}' requires both inputs to have float8 "
              f'dtypes. Got {lhs_dtype} and {rhs_dtype} instead.'
          )
        lhs = mlir.dtype_to_ir_type(dtypes.dtype(lhs_dtype))
        rhs = mlir.dtype_to_ir_type(dtypes.dtype(rhs_dtype))
        acc = ir.F32Type.get()
        return hlo.DotAlgorithm.get(
            lhs,
            rhs,
            acc,
            1,
            1,
            1,
            self == DotAlgorithmPreset.ANY_F8_ANY_F8_F32_FAST_ACCUM,
        )
      case DotAlgorithmPreset.F16_F16_F16:
        return hlo.DotAlgorithm.get(f16, f16, f16, 1, 1, 1, False)
      case DotAlgorithmPreset.F16_F16_F32:
        return hlo.DotAlgorithm.get(f16, f16, f32, 1, 1, 1, False)
      case DotAlgorithmPreset.BF16_BF16_BF16:
        return hlo.DotAlgorithm.get(bf16, bf16, bf16, 1, 1, 1, False)
      case DotAlgorithmPreset.BF16_BF16_F32:
        return hlo.DotAlgorithm.get(bf16, bf16, f32, 1, 1, 1, False)
      case DotAlgorithmPreset.BF16_BF16_F32_X3:
        return hlo.DotAlgorithm.get(bf16, bf16, f32, 1, 1, 3, False)
      case DotAlgorithmPreset.BF16_BF16_F32_X6:
        return hlo.DotAlgorithm.get(bf16, bf16, f32, 1, 1, 6, False)
      case DotAlgorithmPreset.BF16_BF16_F32_X9:
        return hlo.DotAlgorithm.get(bf16, bf16, f32, 1, 1, 9, False)
      case (
          DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X3
          | DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X4
      ):
        f8 = ir.Float8E4M3FNType.get()
        num_ops = (
            3 if self == DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X3 else 4
        )
        return hlo.DotAlgorithm.get(f8, f8, f32, 1, 1, num_ops, False)
      case DotAlgorithmPreset.TF32_TF32_F32:
        return hlo.DotAlgorithm.get(tf32, tf32, f32, 1, 1, 1, False)
      case DotAlgorithmPreset.TF32_TF32_F32_X3:
        return hlo.DotAlgorithm.get(tf32, tf32, f32, 1, 1, 3, False)
      case DotAlgorithmPreset.F32_F32_F32:
        return hlo.DotAlgorithm.get(f32, f32, f32, 1, 1, 1, False)
      case DotAlgorithmPreset.F64_F64_F64:
        return hlo.DotAlgorithm.get(f64, f64, f64, 1, 1, 1, False)
      case _:
        return None


PrecisionLike = (
    None
    | str
    | Precision
    | tuple[str, str]
    | tuple[Precision, Precision]
    | DotAlgorithm
    | DotAlgorithmPreset
)
CanonicalPrecision = (
    None
    | tuple[Precision, Precision]
    | DotAlgorithm
    | DotAlgorithmPreset
)


@tree_util.register_pytree_node_class
@dataclasses.dataclass(frozen=True)
class StructuredSparsity:
  """Structured ``n:m`` sparsity of one ``dot_general_ext`` operand.

  An operand has ``n:m`` structured sparsity along ``dimension`` when every
  group of ``m`` elements along that dimension holds at most ``n`` non zero
  elements. Only ``1:m`` sparsity (``n = 1``) is supported for now.

  The operand passed to :func:`~jax.lax.dot_general_ext` stores only the ``n``
  kept values of each group. ``indices`` has the same shape as the stored
  operand and holds the slot of each kept value within its group, in
  ``[0, m)``. For example, with ``1:4`` sparsity along the last axis::

           0    1    2    3        4    5    6    7    <- dense index
        +----+----+----+----+   +----+----+----+----+
        |  0 |  7 |  0 |  0 |   |  0 |  0 |  9 |  0 |    dense operand
        +----+----+----+----+   +----+----+----+----+
        |----- group 0 -----|   |----- group 1 -----|

           0    1                                        <- stored index
        +----+----+
        |  7 |  9 |    stored operand
        +----+----+
        |  1 |  2 |    indices: slot of each value within its group
        +----+----+

  Strided groups:
    With ``stride = 1``, a group is ``m`` adjacent elements. With
    ``stride > 1``, the ``m`` elements of a group are ``stride`` apart, so
    ``stride`` groups interleave in every ``m * stride`` elements. For
    example, ``1:4`` sparsity with ``stride = 2``, where group A takes the
    even positions and group B the odd ones::

        dense index:   0   1   2   3   4   5   6   7
        group, slot:  A0  B0  A1  B1  A2  B2  A3  B3
        dense:       [ 7,  0,  0,  0,  0,  9,  0,  0 ]
        stored:      [ 7,  9 ]
        indices:     [ 0,  2 ]    (slot 0 of A, slot 2 of B)

  Shapes:
    The stored operand and ``indices`` have the dense shape, with
    ``dense.shape[dimension] * n // m`` in place of ``dense.shape[dimension]``.
    For example, a dense ``(M, 8)`` operand with ``1:4`` sparsity along axis 1
    is passed as an ``(M, 2)`` operand with ``(M, 2)`` indices.

  Constraints:
    * ``n == 1`` and ``m > 1``.
    * ``stride >= 1``.
    * ``dimension`` is a contracting dimension of the operand.
    * ``indices.shape == operand.shape``.
    * ``operand.shape[dimension]`` is a multiple of ``stride``, so the dense
      size is a whole number of regions of ``m * stride`` elements.

  Attributes:
    indices: integer array shaped like the stored operand, holding the slot of
      each kept value within its group, in ``[0, m)``.
    n: number of kept elements per group. Must be 1.
    m: number of dense elements per group.
    stride: distance along ``dimension`` between consecutive elements of a
      group. 1 means adjacent elements.
    dimension: the contracting dimension of the operand that is stored
      compressed.
  """

  indices: ArrayLike
  n: int
  m: int
  stride: int = 1
  dimension: int = 0

  def __post_init__(self) -> None:
    if self.n != 1 or self.m <= 1 or self.stride < 1 or self.dimension < 0:
      raise ValueError(
          f'Invalid {self}: requires n == 1, m > 1 and stride >= 1.'
      )

  def tree_flatten(self):
    return (self.indices,), (self.n, self.m, self.stride, self.dimension)

  @classmethod
  def tree_unflatten(cls, aux_data, children):
    return cls(*children, *aux_data)

  def validate(
      self, name: str, shape: Sequence[int], contracting: Sequence[int]
  ) -> None:
    if self.indices is None:
      raise ValueError(f'{name}_sparsity given without {name}_indices.')
    indices_shape = getattr(self.indices, 'shape', None)
    if indices_shape is not None and tuple(indices_shape) != tuple(shape):
      raise ValueError(
          f'{name}_indices shape {indices_shape} must match {name} {shape}.'
      )
    if self.dimension not in contracting:
      raise ValueError(
          f'{name}_sparsity must compress a contracting dimension.'
      )
    if shape[self.dimension] % self.stride != 0:
      raise ValueError(
          f'{name} shape {shape} must be divisible by stride {self.stride}.'
      )

  def dense_aval(self, aval):
    shape = list(aval.shape)
    shape[self.dimension] = shape[self.dimension] * self.m // self.n
    return aval.update(shape=tuple(shape))

  def to_attr(self) -> str:
    return (
        f'<num_non_zero = {self.n}, block_size = {self.m}, '
        f'dimension = {self.dimension}, stride = {self.stride}, '
        f'idx = {self.indices}>'
    )


@tree_util.register_pytree_node_class
@dataclasses.dataclass(frozen=True)
class BlockScaling:
  """Block scaling of one ``dot_general_ext`` operand.

  Block scaling splits the contracting dimensions of an operand into blocks
  and gives each block one scale factor and, optionally, one zero point.
  Blocks span only contracting dimensions. Along every other dimension, each
  index has its own scale factor. :func:`~jax.lax.dot_general_ext` computes
  the ``dot_general`` of the dequantized operands.

  For ``lhs`` of shape ``(M, K)`` contracting ``K`` in blocks of ``bk``
  elements, ``lhs_scale`` has shape ``(M, K // bk)``, and element
  ``lhs[m, k]`` is dequantized to::

      (lhs[m, k] - lhs_zero_point[m, k // bk]) * lhs_scale[m, k // bk]

  The shape of ``lhs_scale`` sets the block size: ``bk = K //
  lhs_scale.shape[1]``. An operand without a zero point uses 0. ``rhs`` of
  shape ``(K, N)`` is dequantized the same way with its own
  ``BlockScaling``, using ``rhs_scale[k // ck, n]`` for blocks of ``ck``
  elements. ``bk`` and ``ck`` may differ. Without zero points, the result
  is::

      result[m, n] = sum_k ( lhs_scale[m, k // bk] * lhs[m, k]
                             * rhs_scale[k // ck, n] * rhs[k, n] )

  Operands of other ranks follow the same rule: each contracting dimension
  is divided by its block size, and every batch and non contracting
  dimension indexes the scale factors directly.

  Blocks:
    By default each block is one run of adjacent elements, as above.

    For example, MX formats scale every 32 elements along the contracting
    axis. ``lhs`` of shape ``(M, K)`` then has ``scale_factor`` of shape
    ``(M, K // 32)``, and ``rhs`` of shape ``(K, N)`` has ``scale_factor`` of
    shape ``(K // 32, N)``.

    The example below has ``K = 8`` and 2 scale factors along ``K`` for each
    operand, so each block holds 4 elements. It shows one row of ``lhs`` times
    one column of ``rhs``::

        lhs_scale[m, :]                                 rhs_scale[:, n]
        k // 4:   0    1                         k // 4
               +----+----+                              +----+
               | x0 | x1 |                            0 | y0 |
               +----+----+                            1 | y1 |
                                                        +----+

        lhs[m, :]                                       rhs[:, n]
        k:    0    1    2    3    4    5    6    7    k
          +----+----+----+----+----+----+----+----+     +----+
          | a0 | a1 | a2 | a3 | a4 | a5 | a6 | a7 |   0 | b0 | -+
          +----+----+----+----+----+----+----+----+   1 | b1 |  |  block 0
          |----- block 0 -----|----- block 1 -----|   2 | b2 |  |
                                                      3 | b3 | -+
                                                      4 | b4 | -+
                                                      5 | b5 |  |  block 1
                                                      6 | b6 |  |
                                                      7 | b7 | -+
                                                        +----+

        result[m, n] = x0 * y0 * (a0*b0 + a1*b1 + a2*b2 + a3*b3)
                     + x1 * y1 * (a4*b4 + a5*b5 + a6*b6 + a7*b7)

  Zero points:
    For asymmetric quantization, ``zero_point`` has the same shape as
    ``scale_factor``, and each element is offset by the zero point of its
    block before it is scaled. In the example above, with zero points
    ``[p0, p1]`` for the ``lhs`` row and ``[q0, q1]`` for the ``rhs``
    column::

        result[m, n] = x0 * y0 * ((a0-p0)*(b0-q0) + ... + (a3-p0)*(b3-q0))
                     + x1 * y1 * ((a4-p1)*(b4-q1) + ... + (a7-p1)*(b7-q1))

  Strided blocks:
    By default each block is one run of adjacent elements. Setting
    ``block_steps`` and ``block_stride`` splits each block into chunks
    instead: a chunk holds ``step`` adjacent elements, and consecutive chunks
    of a block start ``stride`` elements apart. The chunks of
    ``stride // step`` blocks then interleave within a superblock of
    ``(block_size // step) * stride`` elements, and the pattern repeats in
    every superblock. The formulas above still hold, except that ``k // bk``
    is replaced by the block of ``k`` shown in the ``block`` row below.

    The example below has ``K = 16``, 4 scale factors along ``K`` (block size
    4), ``block_steps=(2,)`` and ``block_stride=(4,)``. Each block is two
    chunks of 2 elements that start 4 apart, so blocks 0 and 1 interleave in
    the first superblock of 8 elements, and blocks 2 and 3 in the second.
    ``rhs[:, n]`` uses the same configuration and is drawn as a row::

        k:      0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15
              +---+---+---+---+---+---+---+---+---+---+---+---+---+---+---+---+
        lhs   |a0 |a1 |a2 |a3 |a4 |a5 |a6 |a7 |a8 |a9 |a10|a11|a12|a13|a14|a15|
              +---+---+---+---+---+---+---+---+---+---+---+---+---+---+---+---+
        rhs   |b0 |b1 |b2 |b3 |b4 |b5 |b6 |b7 |b8 |b9 |b10|b11|b12|b13|b14|b15|
              +---+---+---+---+---+---+---+---+---+---+---+---+---+---+---+---+
        block:  0   0   1   1   0   0   1   1   2   2   3   3   2   2   3   3
              |--------- superblock 0 --------|--------- superblock 1 --------|

        lhs_scale[m, :] = [x0, x1, x2, x3]
        rhs_scale[:, n] = [y0, y1, y2, y3]

        result[m, n] = x0 * y0 * (a0*b0 + a1*b1 + a4*b4 + a5*b5)
                     + x1 * y1 * (a2*b2 + a3*b3 + a6*b6 + a7*b7)
                     + x2 * y2 * (a8*b8 + a9*b9 + a12*b12 + a13*b13)
                     + x3 * y3 * (a10*b10 + a11*b11 + a14*b14 + a15*b15)

  Padded scales:
    ``block_sizes`` sets the block size of each contracting dimension
    explicitly, instead of deriving it from the shape of ``scale_factor``.
    Use it when ``scale_factor`` is padded, so its size need not divide the
    operand size. Scale factors past the last block are not used.

  Sparse operands:
    If an operand also has a :class:`~jax.lax.StructuredSparsity`, its blocks
    are defined on the stored (compressed) operand, and elements dropped by
    sparsity stay zero.

  Constraints:
    * ``scale_factor.ndim == operand.ndim``.
    * Along every batch and non contracting dimension ``i``,
      ``scale_factor.shape[i] == operand.shape[i]``.
    * Without ``block_sizes``, along every contracting dimension ``d``,
      ``operand.shape[d]`` is a multiple of ``scale_factor.shape[d]``.
    * With ``block_sizes``, along every contracting dimension ``d``,
      ``scale_factor.shape[d] * block_size >= operand.shape[d]``.
    * ``zero_point.shape == scale_factor.shape``.
    * ``block_stride``, ``block_steps`` and ``block_sizes`` each have one
      positive entry per contracting dimension.
    * ``block_stride`` and ``block_steps`` are given together.
    * For strided blocks, ``step`` divides the block size, ``stride`` is a
      multiple of ``step``, and the operand size is a multiple of the
      superblock size ``(block_size // step) * stride``.

  Attributes:
    scale_factor: array of scale factors, one per block, with the same rank as
      the operand. Its batch and non contracting dimensions match the operand's.
    zero_point: optional array of zero points, shaped like ``scale_factor``.
    block_stride: optional distance between the starts of consecutive chunks of
      a block, one entry per contracting dimension.
    block_steps: optional number of adjacent elements in a chunk, one entry per
      contracting dimension. Given together with ``block_stride``.
    block_sizes: optional block size, one entry per contracting dimension.
      Defaults to ``operand.shape[d] // scale_factor.shape[d]``.
  """

  scale_factor: ArrayLike
  zero_point: ArrayLike | None = None
  block_stride: Sequence[int] | None = None
  block_steps: Sequence[int] | None = None
  block_sizes: Sequence[int] | None = None

  def __post_init__(self) -> None:
    if self.block_stride is not None:
      object.__setattr__(self, 'block_stride', tuple(self.block_stride))
    if self.block_steps is not None:
      object.__setattr__(self, 'block_steps', tuple(self.block_steps))
    if self.block_sizes is not None:
      object.__setattr__(self, 'block_sizes', tuple(self.block_sizes))

  def tree_flatten(self):
    return (self.scale_factor, self.zero_point), (
        self.block_stride,
        self.block_steps,
        self.block_sizes,
    )

  @classmethod
  def tree_unflatten(cls, aux_data, children):
    return cls(*children, *aux_data)

  def validate(
      self, name: str, shape: Sequence[int], contracting: Sequence[int]
  ) -> None:
    if self.scale_factor is None:
      raise ValueError(f'{name}_scale_factor is required by block scaling.')
    scale_shape = getattr(self.scale_factor, 'shape', ())
    if len(scale_shape) != len(shape):
      raise ValueError(f'{name}_scale_factor must have rank {len(shape)}.')
    if self.zero_point is not None:
      zero_shape = getattr(self.zero_point, 'shape', ())
      if zero_shape != scale_shape:
        raise ValueError(f'{name}_zero_point must be shaped {scale_shape}.')
    explicit = (
        dict(zip(contracting, self.block_sizes))
        if self.block_sizes is not None
        and len(self.block_sizes) == len(contracting)
        else {}
    )
    # Blocks span only contracting dimensions.
    for i, (d, s) in enumerate(zip(shape, scale_shape)):
      if i not in contracting and s != d:
        raise ValueError(
            f'{name}_scale_factor shape {scale_shape} must match {name} shape'
            f' {shape} along non contracting dimension {i}.'
        )
    # Explicit block sizes allow padded scales, so they skip this check.
    if any(
        i in contracting and i not in explicit and (d % s if s else d)
        for i, (d, s) in enumerate(zip(shape, scale_shape))
    ):
      raise ValueError(
          f'{name} size {shape} must be divisible by scale size {scale_shape}.'
      )
    for label, values in (
        ('block_stride', self.block_stride),
        ('block_steps', self.block_steps),
        ('block_sizes', self.block_sizes),
    ):
      if values is None:
        continue
      if len(values) != len(contracting):
        raise ValueError(
            f'{name}_{label} length must match '
            f'{len(contracting)} contracting dims.'
        )
      if any(value <= 0 for value in values):
        raise ValueError(f'{name}_{label} {values} must be positive.')
    # Explicit block sizes may pad the scales but must cover the operand.
    for dim, block_size in explicit.items():
      if scale_shape[dim] * block_size < shape[dim]:
        raise ValueError(
            f'{name}_scale_factor size {scale_shape[dim]} times block size'
            f' {block_size} must cover {name} size {shape[dim]} along'
            f' dimension {dim}.'
        )
    if (self.block_stride is None) != (self.block_steps is None):
      raise ValueError(
          f'{name}_block_stride and {name}_block_steps must be given together.'
      )
    if self.block_stride is None or self.block_steps is None:
      return
    # Each block is split into chunks of `step` adjacent elements, and chunks
    # of `stride // step` blocks interleave within one superblock.
    for dim, stride, step in zip(
        contracting, self.block_stride, self.block_steps
    ):
      block_size = explicit.get(dim, shape[dim] // scale_shape[dim])
      if block_size % step != 0:
        raise ValueError(
            f'{name}_block_steps {self.block_steps} must divide '
            f'the block size {block_size} of dimension {dim}.'
        )
      if stride % step != 0:
        raise ValueError(
            f'{name}_block_stride {self.block_stride} must be a '
            f'multiple of {name}_block_steps {self.block_steps}.'
        )
      superblock = (block_size // step) * stride
      if shape[dim] % superblock != 0:
        raise ValueError(
            f'{name} dimension {dim} of size {shape[dim]} must be '
            f'a multiple of the superblock size {superblock}.'
        )

  def to_attr(self) -> str:
    parts = [f'scale_idx = {self.scale_factor}']
    if self.zero_point is not None:
      parts.append(f'zero_idx = {self.zero_point}')
    if self.block_stride is not None:
      parts.append(f'strides = [{", ".join(map(str, self.block_stride))}]')
    if self.block_steps is not None:
      parts.append(f'steps = [{", ".join(map(str, self.block_steps))}]')
    if self.block_sizes is not None:
      parts.append(f'block_sizes = [{", ".join(map(str, self.block_sizes))}]')
    return f'<{", ".join(parts)}>'


def _widen_block_sizes(scaling, shape, contracting):
  """Widens `block_sizes` to one entry per dimension, implied off contracting."""
  if scaling.block_sizes is None:
    return None
  explicit = dict(zip(contracting, scaling.block_sizes))
  scale_shape = np.shape(scaling.scale_factor)
  return tuple(
      explicit.get(i, d // s)
      for i, (d, s) in enumerate(zip(shape, scale_shape))
  )


def _dot_general_extensions(lhs, rhs, contracting, scalings, sparsities):
  """Validates `dot`'s block scaling and sparsity options.

  Returns the operand list followed by the scaling and sparsity configs, whose
  array fields are replaced by indices into the operand list.
  """
  operands = [lhs, rhs]
  scaling_configs, sparsity_configs = [], []
  for name, operand, dims, scaling, sparsity in zip(
      ('lhs', 'rhs'), (lhs, rhs), contracting, scalings, sparsities
  ):
    shape = np.shape(operand)
    # Widens a per contracting dimension tuple to one entry per dimension.
    widen = lambda vs: (
        tuple(dict(zip(dims, vs)).get(i, 0) for i in range(len(shape)))
        if vs
        else None
    )
    if scaling is not None:
      scaling.validate(name, shape, dims)
      operands.append(scaling.scale_factor)
      scale_idx, zero_idx = len(operands) - 1, None
      if scaling.zero_point is not None:
        operands.append(scaling.zero_point)
        zero_idx = len(operands) - 1
      scaling_configs.append((
          name,
          dataclasses.replace(
              scaling,
              scale_factor=scale_idx,
              zero_point=zero_idx,
              block_stride=widen(scaling.block_stride),
              block_steps=widen(scaling.block_steps),
              block_sizes=_widen_block_sizes(scaling, shape, dims),
          ),
      ))
    if sparsity is not None:
      sparsity.validate(name, shape, dims)
      sparsity_configs.append(
          (name, dataclasses.replace(sparsity, indices=len(operands)))
      )
      operands.append(sparsity.indices)
  return operands, tuple(scaling_configs), tuple(sparsity_configs)


DotDimensionNumbers = tuple[tuple[Sequence[int], Sequence[int]],
                            tuple[Sequence[int], Sequence[int]]]


def _reduction_order_kw(reduction_order: Any) -> dict[str, Any]:
  norm = reduction_order_lib.normalize_order(reduction_order)
  return {} if norm is None else {'reduction_order': norm}

# TODO(jakevdp): consider deprecating jax.lax.dot_general.
def dot_general(lhs: ArrayLike, rhs: ArrayLike,
                dimension_numbers: DotDimensionNumbers,
                precision: PrecisionLike = None,
                preferred_element_type: DTypeLike | None = None,
                *,
                out_sharding=None, reduction_order: Any = None) -> Array:
  """Alias of :func:`jax.lax.dot`.

  Prefer use of :func:`jax.lax.dot` directly, but note that it requires
  all arguments after ``lhs`` and ``rhs`` to be specified by keyword
  rather than position.
  """
  return dot(lhs, rhs, dimension_numbers=dimension_numbers, precision=precision,
             preferred_element_type=preferred_element_type, out_sharding=out_sharding, reduction_order=reduction_order)


def dot(lhs: ArrayLike, rhs: ArrayLike, *,
        dimension_numbers: DotDimensionNumbers | None = None,
        precision: PrecisionLike = None,
        preferred_element_type: DTypeLike | None = None,
        out_sharding=None, reduction_order: Any = None) -> Array:
  """General dot product/contraction operator.

  This operation lowers directly to the `stablehlo.dot_general`_ operation.

  The semantics of ``dot_general`` are complicated, but most users should not have to
  use it directly. Instead, you can use higher-level functions like :func:`jax.numpy.dot`,
  :func:`jax.numpy.matmul`, :func:`jax.numpy.tensordot`, :func:`jax.numpy.einsum`,
  and others which will construct appropriate calls to ``dot_general`` under the hood.
  If you really want to understand ``dot_general`` itself, we recommend reading XLA's
  DotGeneral_ operator documentation.

  Args:
    lhs: an array
    rhs: an array
    dimension_numbers: an optional tuple of tuples of sequences of ints of the form
      ``((lhs_contracting_dims, rhs_contracting_dims), (lhs_batch_dims,
      rhs_batch_dims))``. This may be left unspecified in the common case of
      un-batched matrix-matrix, matrix-vector, or vector-vector dot products, as
      determined by the shape of ``lhs`` and ``rhs``.
    precision: Optional. This parameter controls the numerics of the
      computation, and it can be one of the following:

      - ``None``, which means the default precision for the current backend,
      - a :class:`~jax.lax.Precision` enum value or a tuple of two
        :class:`~jax.lax.Precision` enums indicating precision of ``lhs``` and
        ``rhs``, or
      - a :class:`~jax.lax.DotAlgorithm` or a
        :class:`~jax.lax.DotAlgorithmPreset` indicating the algorithm that
        must be used to accumulate the dot product.

    preferred_element_type: Optional. This parameter controls the data type
      output by the dot product. By default, the output element type of this
      operation will match the ``lhs`` and ``rhs`` input element types under
      the usual type promotion rules. Setting ``preferred_element_type`` to a
      specific ``dtype`` will mean that the operation returns that element type.
      When ``precision`` is not a :class:`~jax.lax.DotAlgorithm` or
      :class:`~jax.lax.DotAlgorithmPreset`, ``preferred_element_type`` provides
      a hint to the compiler to accumulate the dot product using this data type.
    out_sharding: an optional sharding specification for the output. If not specified,
      it will be determined automatically by the compiler.

  Returns:
    An array whose first dimensions are the (shared) batch dimensions, followed
    by the ``lhs`` non-contracting/non-batch dimensions, and finally the ``rhs``
    non-contracting/non-batch dimensions.

  .. _stablehlo.dot_general: https://openxla.org/stablehlo/spec#dot_general
  .. _DotGeneral: https://www.openxla.org/xla/operation_semantics#dotgeneral
  """
  lhs_shape = np.shape(lhs)
  lhs_ndim = len(lhs_shape)

  rhs_shape = np.shape(rhs)
  rhs_ndim = len(rhs_shape)

  if dimension_numbers is None:
    if 1 <= lhs_ndim <= 2 and 1 <= rhs_ndim <= 2 and core.definitely_equal(lhs_shape[-1], rhs_shape[0]):
      dimension_numbers = (((lhs_ndim - 1,), (0,)), ((), ()))
    else:
      raise ValueError(
        "jax.lax.dot: dimension_numbers must be specified when not performing simple"
        " un-batched matrix-matrix, matrix-vector, or vector-vector products;"
        f" got {lhs_shape=} {rhs_shape=}")

  out_sharding = canonicalize_sharding(out_sharding, 'dot_general')
  (lhs_contract, rhs_contract), (lhs_batch, rhs_batch) = dimension_numbers
  cdims = (api_util._ensure_index_tuple(lhs_contract),
           api_util._ensure_index_tuple(rhs_contract))
  bdims = (api_util._ensure_index_tuple(lhs_batch),
           api_util._ensure_index_tuple(rhs_batch))
  preferred_element_type = (
      None if preferred_element_type is None else
      dtypes.check_and_canonicalize_user_dtype(preferred_element_type, 'dot'))
  lhs, rhs = core.auto_insert_reshard(lhs, rhs)
  return dot_general_p.bind(lhs, rhs,
                            dimension_numbers=(cdims, bdims),
                            precision=canonicalize_precision(precision),
                            preferred_element_type=preferred_element_type,
                            out_sharding=out_sharding, **_reduction_order_kw(reduction_order))


def dot_general_ext(
    lhs: ArrayLike,
    rhs: ArrayLike,
    dimension_numbers: DotDimensionNumbers,
    precision: PrecisionLike = None,
    preferred_element_type: DTypeLike | None = None,
    *,
    out_sharding=None,
    lhs_block_scaling: BlockScaling | None = None,
    rhs_block_scaling: BlockScaling | None = None,
    lhs_sparsity: StructuredSparsity | None = None,
    rhs_sparsity: StructuredSparsity | None = None,
) -> Array:
  """:func:`jax.lax.dot_general` with block scaling and structured sparsity.

  Computes the ``dot_general`` of ``lhs`` and ``rhs`` after each one is
  dequantized with its :class:`~jax.lax.BlockScaling` and then densified with
  its :class:`~jax.lax.StructuredSparsity`. It lowers to one
  `stablehlo.dot_general`_ that takes the scale factors, zero points and
  sparsity indices as extra operands. At least one of ``lhs_block_scaling``,
  ``rhs_block_scaling``, ``lhs_sparsity`` and ``rhs_sparsity`` must be given;
  use :func:`jax.lax.dot_general` otherwise.

  Args:
    lhs: an array, stored compressed if ``lhs_sparsity`` is given.
    rhs: an array, stored compressed if ``rhs_sparsity`` is given.
    dimension_numbers: as for :func:`jax.lax.dot_general`.
    precision: as for :func:`jax.lax.dot_general`.
    preferred_element_type: as for :func:`jax.lax.dot_general`.
    out_sharding: as for :func:`jax.lax.dot_general`.
    lhs_block_scaling: optional :class:`~jax.lax.BlockScaling` of ``lhs``.
    rhs_block_scaling: optional :class:`~jax.lax.BlockScaling` of ``rhs``.
    lhs_sparsity: optional :class:`~jax.lax.StructuredSparsity` of ``lhs``.
    rhs_sparsity: optional :class:`~jax.lax.StructuredSparsity` of ``rhs``.

  Returns:
    An array shaped like the result of :func:`jax.lax.dot_general` on the
    dense ``lhs`` and ``rhs``. Its dtype follows the rules of
    :func:`jax.lax.dot_general` and depends only on ``lhs``, ``rhs`` and
    ``preferred_element_type``, never on the scale factors or zero points.
    Pass ``preferred_element_type`` to accumulate low precision operands in a
    wider type.

  Each scale factor, zero point and sparsity index array must be sharded like
  its operand, and each shard must hold whole blocks or groups.
  Differentiation and batching are not supported.

  Examples:
    An MX style matmul of ``float8_e4m3fn`` operands, with one
    ``float8_e8m0fnu`` scale factor per 32 elements of ``K``:

    >>> M, K, N = 128, 1024, 256
    >>> lhs = jnp.ones((M, K), jnp.float8_e4m3fn)
    >>> rhs = jnp.ones((K, N), jnp.float8_e4m3fn)
    >>> lhs_scale = jnp.ones((M, K // 32), jnp.float8_e8m0fnu)
    >>> rhs_scale = jnp.ones((K // 32, N), jnp.float8_e8m0fnu)
    >>> def scaled_matmul(lhs, rhs, lhs_scale, rhs_scale):
    ...   return jax.lax.dot_general_ext(
    ...       lhs, rhs, (((1,), (0,)), ((), ())),
    ...       preferred_element_type=jnp.float32,
    ...       lhs_block_scaling=jax.lax.BlockScaling(lhs_scale),
    ...       rhs_block_scaling=jax.lax.BlockScaling(rhs_scale))
    >>> jax.eval_shape(scaled_matmul, lhs, rhs, lhs_scale, rhs_scale)
    ShapeDtypeStruct(shape=(128, 256), dtype=float32)

  .. _stablehlo.dot_general: https://openxla.org/stablehlo/spec#dot_general
  """
  out_sharding = canonicalize_sharding(out_sharding, 'dot_general_ext')
  (lhs_contract, rhs_contract), (lhs_batch, rhs_batch) = dimension_numbers
  cdims = (
      api_util._ensure_index_tuple(lhs_contract),
      api_util._ensure_index_tuple(rhs_contract),
  )
  bdims = (
      api_util._ensure_index_tuple(lhs_batch),
      api_util._ensure_index_tuple(rhs_batch),
  )
  preferred_element_type = (
      None
      if preferred_element_type is None
      else dtypes.check_and_canonicalize_user_dtype(
          preferred_element_type, 'dot_general_ext'
      )
  )
  operands, block_scaling_config, sparsity_config = _dot_general_extensions(
      lhs,
      rhs,
      cdims,
      (lhs_block_scaling, rhs_block_scaling),
      (lhs_sparsity, rhs_sparsity),
  )
  if not block_scaling_config and not sparsity_config:
    raise ValueError(
        'dot_general_ext requires block scaling or sparsity; use'
        ' jax.lax.dot_general for a plain dot.'
    )
  return dot_general_ext_p.bind(
      *core.auto_insert_reshard(*operands),
      dimension_numbers=(cdims, bdims),
      precision=canonicalize_precision(precision),
      preferred_element_type=preferred_element_type,
      out_sharding=out_sharding,
      block_scaling_config=block_scaling_config,
      sparsity_config=sparsity_config,
  )


def ragged_dot(
    lhs: Array,
    rhs: Array,
    group_sizes: Array,
    precision: PrecisionLike = None,
    preferred_element_type: DTypeLike | None = None,
    group_offset: Array | None = None,
    out_sharding: NamedSharding | P | None = None,
    *,
    reduction_order: Any = None,
) -> Array:
  """Ragged matrix multiplication.

  Args:
    lhs: (m, k) shaped array.
    rhs: (g, k, n) shaped array.
    group_sizes: (g,) shaped array with integer element type, where g denotes   number of groups. The ith element indicates the size of ith group.
    precision: Optional. Consistent with precision argument for :func:`jax.lax.dot`.
    preferred_element_type: Optional. Consistent with precision argument for :func:`jax.lax.dot`.
    group_offset: Optional. () shaped array that indicates the group in group_sizes to start computing from. If not specified, defaults to 0.

  Results:
    (m, n) shaped array with preferred_element_type element type.
  """
  return ragged_dot_general(
      lhs,
      rhs,
      group_sizes,
      ragged_dot_dimension_numbers=_BASIC_RAGGED_DOT_DIMENSION_NUMBERS,
      precision=canonicalize_precision(precision),
      preferred_element_type=preferred_element_type,
      group_offset=group_offset,
      out_sharding=out_sharding,
      reduction_order=reduction_order,
  )


@dataclasses.dataclass(frozen=True)
class RaggedDotDimensionNumbers():
  """Describes ragged, group, and dot dimensions for ragged dot general.

  Args:
    dot_dimension_numbers: a tuple of tuples of sequences of ints of the form
      `((lhs_contracting_dims, rhs_contracting_dims), (lhs_batch_dims,
      rhs_batch_dims))`.
    lhs_ragged_dimensions: a sequence of ints indicating the 'lhs' ragged
      dimensions.
    rhs_group_dimensions: a sequence of ints indicating the 'rhs' group
      dimensions.
  """
  dot_dimension_numbers: DotDimensionNumbers
  lhs_ragged_dimensions: Sequence[int]
  rhs_group_dimensions: Sequence[int]

  def __init__(
      self, dot_dimension_numbers, lhs_ragged_dimensions, rhs_group_dimensions
  ):
    super().__setattr__(
        'dot_dimension_numbers',
        tuple(tuple(map(tuple, t)) for t in dot_dimension_numbers),
    )
    super().__setattr__('lhs_ragged_dimensions', tuple(lhs_ragged_dimensions))
    super().__setattr__('rhs_group_dimensions', tuple(rhs_group_dimensions))


def _from_maybe_ragged(
    dot_dimension_numbers: RaggedDotDimensionNumbers | DotDimensionNumbers,
) -> DotDimensionNumbers:
  return (
      dot_dimension_numbers.dot_dimension_numbers
      if isinstance(dot_dimension_numbers, RaggedDotDimensionNumbers)
      else dot_dimension_numbers
  )


# RaggedDotDimensionNumbers that specify the simple case (i.e., lax.ragged_dot.)
_BASIC_RAGGED_DOT_DIMENSION_NUMBERS = RaggedDotDimensionNumbers(
    dot_dimension_numbers=(([1], [1]), ([], [])),
    lhs_ragged_dimensions=[0],
    rhs_group_dimensions=[0],
)


def ragged_dot_general(
    lhs: Array,
    rhs: Array,
    group_sizes: Array,
    ragged_dot_dimension_numbers: RaggedDotDimensionNumbers,
    precision: PrecisionLike = None,
    preferred_element_type: DTypeLike | None = None,
    group_offset: Array | None = None,
    out_sharding: NamedSharding | P | None = None,
    *,
    reduction_order: Any = None,
) -> Array:
  """Ragged matrix multiplication.

  Ragged dot takes three arrays---``lhs``, ``rhs``, and ``group_sizes``---and
  a ``ragged_dot_dimension_numbers`` argument. Like `dot_general`, ``lhs`` and
  ``rhs`` are allowed arbitrary batch and contracting dimensions. Additionally,
  ``lhs`` is required to have one ragged dimension, and ``rhs`` may have at
  most one group dimension.

  Let `g` be the number of groups in the lhs ragged dimension. Ragged dot has
  three modes, depending on the kind of the lhs ragged dimension:

  1. ``[b...,m...,k...], [g,b...,k...,n...], [b...,x...,g] -> [b...,m...,n...]``.
     Here the ragged dimension is a non-contracting dimension (``m``) of ``lhs``,
     and ``x...`` are the lhs non-contracting dims outer to the ragged dim.
  2. ``[b...,m...,k...], [b...,k...,n...], [b...,x...,g] -> [g,b...,m...,n...]``.
     Here the ragged dimension is a contracting dimension (``k``) of ``lhs`` and
     ``rhs``, and `x...` are the lhs contracting dims outer to the ragged dim.
  3. ``[b...,m...,k...], [b...,k...,n...], [x...,g] -> [b...,m...,n...]``.
     Here the ragged dimension is a batch dimension (``b``) of ``lhs`` and
     ``rhs``, and ``x...`` are the lhs batch dims outer to the ragged dim.

  If ``group_sizes`` is passed-in with shape ``[g]``, it is broadcasted according
  to the rules above.

  Args:
    lhs: an array
    rhs: an array
    group_sizes: an array with integer element type
    ragged_dot_dimension_numbers: a ``RaggedDotDimensionNumbers`` object to
      specify the dot dimension numbers, lhs ragged dimension, and rhs group
      dimension.
    precision: Optional. Consistent with precision argument for
      :func:`jax.lax.dot`.
    preferred_element_type: Optional. Consistent with precision argument for
      :func:`jax.lax.dot`.
    group_offset: Optional. () shaped array that indicates the group in
      group_sizes to start computing from. If not specified, defaults to 0.

  Results:
    An array whose shape is the same as that produced by `dot_general`, with an
    extra leading dimension of size `g` in the case where the lhs ragged
    dimension is a contracting dimension.
  """
  lhs, rhs, group_sizes = core.auto_insert_reshard(lhs, rhs, group_sizes)
  out_sharding = canonicalize_sharding(out_sharding, 'ragged_dot_general')
  if preferred_element_type is not None:
    preferred_element_type = dtypes.check_and_canonicalize_user_dtype(
        preferred_element_type, 'ragged_dot_general')
  return ragged_dot_general_p.bind(
      lhs,
      rhs,
      group_sizes,
      ragged_dot_dimension_numbers=ragged_dot_dimension_numbers,
      precision=canonicalize_precision(precision),
      preferred_element_type=preferred_element_type,
      group_offset=group_offset,
      out_sharding=out_sharding,
      **_reduction_order_kw(reduction_order),
  )


def broadcast_to(arr: ArrayLike, shape: Shape,
                 sharding: NamedSharding | None = None) -> Array:
  arr_aval = core.typeof(arr)
  arr_shape = arr_aval.shape
  if (core.definitely_equal_shape(arr_shape, shape) and
      (sharding is None or arr_aval.sharding == sharding)):
    return asarray(arr)
  elif len(shape) < len(arr_shape):
    raise ValueError(
        f"Cannot broadcast to shape with fewer dimensions: {arr_shape=} {shape=}")

  nlead = len(shape) - len(arr_shape)
  shape_tail = shape[nlead:]
  shape_compatible = all(core.definitely_equal_one_of_dim(arr_d, [1, shape_d])
                          for arr_d, shape_d in zip(arr_shape, shape_tail))
  if sharding is None:
    sharding_compatible = True
  else:
    spec_tail = sharding.spec._normalized_spec_for_aval(len(shape)).partitions[
        nlead:
    ]
    sharding_compatible = all(
        arr_s in [None, out_s]
        for arr_s, out_s in zip(arr_aval.sharding.spec.partitions, spec_tail)
    )
  if nlead < 0 or not shape_compatible or not sharding_compatible:
    exp_type = core.str_short_aval(
        shape, arr_aval.dtype, None if sharding is None else sharding.mesh,
        P(*[None] * len(shape)) if sharding is None else sharding.spec,
        core.ManualAxisType(), core.MemorySpace.Device)
    raise ValueError(
        f'Incompatible types for broadcasting: input type={arr_aval} and'
        f' requested type={exp_type}')
  return broadcast_in_dim(arr, shape, tuple(range(nlead, len(shape))),
                          out_sharding=sharding)


@export
def broadcast_like(arr: ArrayLike, like_arr: ArrayLike) -> Array:
  """Broadcasts an array to match the shape and sharding of another array.

  Args:
    arr: an array to be broadcasted.
    like_arr: an array whose shape and sharding should be matched.

  Returns:
    An array containing the broadcasted values of ``arr``.

  See also:
    - :func:`jax.lax.broadcast`: simpler interface to add new leading dimensions.
    - :func:`jax.lax.broadcast_in_dim`: general broadcasting at any dimension in the array.
    - :func:`jax.numpy.broadcast_to`: NumPy-style API for general broadcasting.

  Examples:
    >>> import jax.numpy as jnp
    >>> from jax import lax
    >>> arr = jnp.array([1, 2, 3])
    >>> like_arr = jnp.zeros((2, 3))
    >>> lax.broadcast_like(arr, like_arr)
    Array([[1, 2, 3],
           [1, 2, 3]], dtype=int32)
  """
  like_aval = core.typeof(like_arr)
  return broadcast_to(arr, shape=like_aval.shape, sharding=like_aval.sharding)


def broadcast(operand: ArrayLike, sizes: Sequence[int], *, out_sharding=None
              ) -> Array:
  """Broadcasts an array, adding new leading dimensions only.

  Args:
    operand: an array
    sizes: a sequence of integers, giving the sizes of new leading dimensions
      to add to the front of the array.

  Returns:
    The result array, of shape ``(*sizes, *operand.shape)`` containing broadcasted
    values of ``operand``.

  See also:
    - :func:`jax.lax.broadcast_in_dim`: general broadcasting at any dimension in the array.
    - :func:`jax.numpy.broadcast_to`: NumPy-style API for general broadcasting.

  Examples:
    >>> import jax.numpy as jnp
    >>> from jax import lax
    >>> arr = jnp.zeros((4, 5))
    >>> result = lax.broadcast(arr, (2, 3))
    >>> result.shape
    (2, 3, 4, 5)
  """
  if len(sizes) == 0 and out_sharding is None:
    return asarray(operand)
  dims = tuple(range(len(sizes), len(sizes) + np.ndim(operand)))
  return broadcast_in_dim(operand, tuple(sizes) + np.shape(operand), dims,
                          out_sharding=out_sharding)

def broadcast_in_dim(operand: ArrayLike, shape: Shape,
                     broadcast_dimensions: Sequence[int], *, out_sharding=None
                     ) -> Array:
  """General broadcasting operation.

  This function lowers directly to the `stablehlo.broadcast_in_dim`_ operation.

  Args:
    operand: an array
    shape: the shape of the target array
    broadcast_dimensions: to which dimension in the target shape each dimension
      of the operand shape corresponds to. That is, dimension i of the operand
      becomes dimension broadcast_dimensions[i] of the result.

  Returns:
    An array containing the result.

  See also:
    - :func:`jax.lax.broadcast`: simpler interface to add new leading dimensions.
    - :func:`jax.numpy.broadcast_to`: NumPy-style API for general broadcasting.

  Examples:
    Here is an example of implementing simple NumPy-style broadcasting:

    >>> import jax.numpy as jnp
    >>> from jax import lax
    >>> import numpy as np

    >>> arr = jnp.arange(3).reshape(3, 1)
    >>> target_shape = (2, 3, 4)
    >>> result = lax.broadcast_in_dim(arr, target_shape, broadcast_dimensions=(1, 2))
    >>> result.shape
    (2, 3, 4)

    The above is equivalent to :func:`jax.numpy.broadcast_to`:

    >>> result_jnp = jnp.broadcast_to(result, target_shape)
    >>> np.testing.assert_array_equal(result, result_jnp)

    However, :func:`broadcast_in_dim` is more general, allowing implicit transposes
    as part of the single broadcasting operation:

    >>> result = lax.broadcast_in_dim(arr, target_shape, broadcast_dimensions=(1, 0))
    >>> result.shape
    (2, 3, 4)

    This more general operation has no direct equivlant in the NumPy-style broadcasting
    API, but can be replicated by appropriately adding and transposing input dimensions:

    >>> result_jnp = jnp.broadcast_to(jnp.expand_dims(arr, 0).transpose(), target_shape)
    >>> np.testing.assert_array_equal(result, result_jnp)

  .. _stablehlo.broadcast_in_dim: https://openxla.org/stablehlo/spec#broadcast_in_dim
  """
  out_sharding = canonicalize_sharding(out_sharding, 'broadcast_in_dim')
  if (np.ndim(operand) == len(shape) and not len(broadcast_dimensions) and
      isinstance(operand, Array) and out_sharding is None):
    return operand
  operand_aval = typeof(operand)
  if (operand_aval.shape == shape and
      list(broadcast_dimensions) == list(range(operand_aval.ndim)) and
      out_sharding is not None and operand_aval.sharding != out_sharding):
    return pjit.reshard(operand, out_sharding)
  return broadcast_in_dim_p.bind(
      operand, shape=tuple(shape),
      broadcast_dimensions=tuple(broadcast_dimensions), sharding=out_sharding)

def broadcast_to_rank(x: ArrayLike, rank: int) -> Array:
  """Adds leading dimensions of ``1`` to give ``x`` rank ``rank``."""
  ndim = np.ndim(x)
  if ndim == rank:
    return asarray(x)
  return broadcast(x, (1,) * (rank - ndim))


def tile(operand: ArrayLike, reps: Sequence[int]) -> Array:
  """Tiles an array by repeating it along each dimension.

  Args:
    operand: an array to tile.
    reps: a sequence of integers representing the number of repeats for each
      dimension. Must have the same length as ``operand.ndim``.

  Returns:
    A tiled array with shape ``(operand.shape[0] * reps[0], ...,
    operand.shape[-1] * reps[-1])``.

  Examples:
    >>> x = jnp.array([[1, 2], [3, 4]])
    >>> lax.tile(x, (2, 3))
    Array([[1, 2, 1, 2, 1, 2],
           [3, 4, 3, 4, 3, 4],
           [1, 2, 1, 2, 1, 2],
           [3, 4, 3, 4, 3, 4]], dtype=int32)

    >>> y = jnp.array([1, 2, 3])
    >>> lax.tile(y, (2,))
    Array([1, 2, 3, 1, 2, 3], dtype=int32)

    >>> z = jnp.array([[1], [2]])
    >>> lax.tile(z, (1, 3))
    Array([[1, 1, 1],
           [2, 2, 2]], dtype=int32)
  """
  return tile_p.bind(operand, reps=tuple(reps))


def reshape(operand: ArrayLike, new_sizes: Shape,
            dimensions: Sequence[int] | None = None,
            *, out_sharding: NamedSharding | P | None = None) -> Array:
  """Wraps XLA's `Reshape
  <https://www.openxla.org/xla/operation_semantics#reshape>`_
  operator.

  For inserting/removing dimensions of size 1, prefer using ``lax.squeeze`` /
  ``lax.expand_dims``. These preserve information about axis identity that may
  be useful for advanced transformation rules.

  Args:
    operand: array to be reshaped.
    new_sizes: sequence of integers specifying the resulting shape. The size
      of the final array must match the size of the input.
    dimensions: optional sequence of integers specifying the permutation order of
      the input shape. If specified, the length must match ``operand.shape``.

  Returns:
    out: reshaped array.

  Examples:
    Simple reshaping from one to two dimensions:

    >>> x = jnp.arange(6)
    >>> y = reshape(x, (2, 3))
    >>> y
    Array([[0, 1, 2],
                 [3, 4, 5]], dtype=int32)

    Reshaping back to one dimension:

    >>> reshape(y, (6,))
    Array([0, 1, 2, 3, 4, 5], dtype=int32)

    Reshaping to one dimension with permutation of dimensions:

    >>> reshape(y, (6,), (1, 0))
    Array([0, 3, 1, 4, 2, 5], dtype=int32)
  """
  new_sizes = canonicalize_shape(new_sizes)
  new_sizes = tuple(new_sizes)
  same_shape = core.definitely_equal_shape(np.shape(operand), new_sizes)
  if dimensions is None:
    same_dims = True
    dims = None
  else:
    dims = api_util._ensure_index_tuple(dimensions)
    same_dims = tuple(dims) == tuple(range(np.ndim(operand)))
  out_sharding = canonicalize_sharding(out_sharding, 'reshape')
  same_sharding = (out_sharding is None or
                   typeof(operand).sharding == out_sharding)

  if (np.shape(operand) and same_shape and same_dims and same_sharding and
      isinstance(operand, Array)):
    return operand
  else:
    return reshape_p.bind(
      operand, new_sizes=new_sizes,
      dimensions=None if dims is None or same_dims else dims,
      sharding=out_sharding)

def pad(operand: ArrayLike, padding_value: ArrayLike,
        padding_config: Sequence[tuple[int, int, int]]) -> Array:
  """Applies low, high, and/or interior padding to an array.

  Wraps XLA's `Pad
  <https://www.openxla.org/xla/operation_semantics#pad>`_
  operator.

  Args:
    operand: an array to be padded.
    padding_value: the value to be inserted as padding. Must have the same dtype
      as ``operand``.
    padding_config: a sequence of ``(low, high, interior)`` tuples of integers,
      giving the amount of low, high, and interior (dilation) padding to insert
      in each dimension. Negative values for ``low`` and ``high`` are allowed
      and remove elements from the edges of the array.

  Returns:
    The ``operand`` array with padding value ``padding_value`` inserted in each
    dimension according to the ``padding_config``.

  Examples:
    >>> from jax import lax
    >>> import jax.numpy as jnp

    Pad a 1-dimensional array with zeros, We'll specify two zeros in front and
    three at the end:

    >>> x = jnp.array([1, 2, 3, 4])
    >>> lax.pad(x, 0, [(2, 3, 0)])
    Array([0, 0, 1, 2, 3, 4, 0, 0, 0], dtype=int32)

    Pad a 1-dimensional array with *interior* zeros; i.e. insert a single zero
    between each value:

    >>> lax.pad(x, 0, [(0, 0, 1)])
    Array([1, 0, 2, 0, 3, 0, 4], dtype=int32)

    Pad a 2-dimensional array with the value ``-1`` at front and end, with a pad
    size of 2 in each dimension:

    >>> x = jnp.array([[1, 2, 3],
    ...                [4, 5, 6]])
    >>> lax.pad(x, -1, [(2, 2, 0), (2, 2, 0)])
    Array([[-1, -1, -1, -1, -1, -1, -1],
           [-1, -1, -1, -1, -1, -1, -1],
           [-1, -1,  1,  2,  3, -1, -1],
           [-1, -1,  4,  5,  6, -1, -1],
           [-1, -1, -1, -1, -1, -1, -1],
           [-1, -1, -1, -1, -1, -1, -1]], dtype=int32)

    Use negative padding to remove elements from the edges of an array:

    >>> x = jnp.array([1, 2, 3, 4, 5], dtype=jnp.int32)
    >>> lax.pad(x, 0, [(-1, -2, 0)])
    Array([2, 3], dtype=int32)
  """
  operand, padding_value = core.auto_insert_reshard(operand, padding_value)
  return pad_p.bind(operand, padding_value, padding_config=tuple(padding_config))

def rev(operand: ArrayLike, dimensions: Sequence[int]) -> Array:
  """Wraps XLA's `Rev
  <https://www.openxla.org/xla/operation_semantics#rev_reverse>`_
  operator.
  """
  return rev_p.bind(operand, dimensions=tuple(dimensions))

def select(pred: ArrayLike, on_true: ArrayLike, on_false: ArrayLike) -> Array:
  """Selects between two branches based on a boolean predicate.

  Wraps XLA's `Select
  <https://www.openxla.org/xla/operation_semantics#select>`_
  operator.

  In general :func:`~jax.lax.select` leads to evaluation of both branches, although
  the compiler may elide computations if possible. For a similar function that
  usually evaluates only a single branch, see :func:`~jax.lax.cond`.

  Args:
    pred: boolean array
    on_true: array containing entries to return where ``pred`` is True. Must have
      the same shape as ``pred``, and the same shape and dtype as ``on_false``.
    on_false: array containing entries to return where ``pred`` is False. Must have
      the same shape as ``pred``, and the same shape and dtype as ``on_true``.

  Returns:
    result: array with same shape and dtype as ``on_true`` and ``on_false``.
  """
  # Caution! The select_n_p primitive has the *opposite* order of arguments to
  # select(). This is because it implements `select_n`.
  pred, on_false, on_true = core.auto_insert_reshard(
      pred, on_false, on_true)
  return select_n_p.bind(pred, on_false, on_true)

def select_n(which: ArrayLike, *cases: ArrayLike) -> Array:
  """Selects array values from multiple cases.

  Generalizes XLA's `Select
  <https://www.openxla.org/xla/operation_semantics#select>`_
  operator. Unlike XLA's version, the operator is variadic and can select
  from many cases using an integer `pred`.

  Args:
    which: determines which case should be returned. Must be an array containing
      either a boolean or integer values. May either be a scalar or have
      shape matching ``cases``. For each array element, the value of ``which``
      determines which of ``cases`` is taken. ``which`` must be in the range
      ``[0 .. len(cases))``; for values outside that range the behavior is
      implementation-defined.
    *cases: a non-empty list of array cases. All must have equal dtypes and
      equal shapes.
  Returns:
    An array with shape and dtype equal to the cases, whose values are chosen
    according to ``which``.
  """
  if len(cases) == 0:
    raise ValueError("select_n() must have at least one case")
  which_pvary, *cases_pvary = core.auto_insert_reshard(which, *cases)
  return select_n_p.bind(which_pvary, *cases_pvary)


def transpose(operand: ArrayLike,
              permutation: Sequence[int] | np.ndarray) -> Array:
  """Wraps XLA's `Transpose
  <https://www.openxla.org/xla/operation_semantics#transpose>`_
  operator.
  """
  permutation = tuple(operator.index(d) for d in permutation)
  if permutation == tuple(range(np.ndim(operand))) and isinstance(operand, Array):
    return operand
  else:
    return transpose_p.bind(operand, permutation=permutation)

def argmin(operand: ArrayLike, axis: int,
           index_dtype: DTypeLike) -> Array:
  """Computes the index of the minimum element along ``axis``."""
  index_dtype = dtypes.check_and_canonicalize_user_dtype(index_dtype, 'argmin')
  return argmin_p.bind(operand, axes=(axis,), index_dtype=index_dtype)

def argmax(operand: ArrayLike, axis: int,
           index_dtype: DTypeLike) -> Array:
  """Computes the index of the maximum element along ``axis``."""
  index_dtype = dtypes.check_and_canonicalize_user_dtype(index_dtype, 'argmax')
  return argmax_p.bind(operand, axes=(axis,), index_dtype=index_dtype)

def reduce(operands: Any,
           init_values: Any,
           computation: Callable[[Any, Any], Any],
           dimensions: Sequence[int],
           out_sharding: NamedSharding | P | None = None) -> Any:
  """Wraps XLA's `Reduce
  <https://www.openxla.org/xla/operation_semantics#reduce>`_
  operator.

  ``init_values`` and ``computation`` together must form a `monoid
  <https://en.wikipedia.org/wiki/Monoid>`_
  for correctness. That is ``init_values`` must be an identity of
  ``computation``, and ``computation`` must be associative. XLA may exploit both
  of these properties during code generation; if either is violated the result
  is undefined.

  ``init_values`` must consist of scalars.
  """
  flat_operands, operand_tree = tree_util.tree_flatten(operands)
  comp_debug = api_util.debug_info("reduce comp", computation,
                                   (init_values, init_values), {})
  flat_init_values, init_value_tree = tree_util.tree_flatten(init_values)
  if operand_tree != init_value_tree:
    raise ValueError('Operands must have the same tree structure as init_values:'
                     f' {operand_tree} vs. {init_value_tree}')
  if len(flat_operands) != len(flat_init_values):
    raise ValueError('Must have same total number of operands as init_values: '
                     f' {len(flat_operands)} vs. {len(flat_init_values)}')
  monoid_reducer = _get_monoid_reducer(computation, flat_init_values)
  if monoid_reducer:
    # monoid reducers bypass the weak_type_rule, so we set it explicitly.
    weak_type = (dtypes.is_weakly_typed(*flat_operands) and
                 dtypes.is_weakly_typed(*flat_init_values))
    if out_sharding is not None and monoid_reducer is not reduce_sum:
      raise NotImplementedError
    out_sharding_dict = ({'out_sharding': out_sharding}
                         if out_sharding is not None else {})
    out = monoid_reducer(*flat_operands, dimensions, **out_sharding_dict)
    return _convert_element_type(out, weak_type=weak_type)
  else:
    flat_init_avals = safe_map(core.typeof, flat_init_values)
    closed_jaxpr, out_tree = _variadic_reduction_jaxpr(
        computation, comp_debug, tuple(flat_init_avals), init_value_tree)
    flat_operands = core.auto_insert_reshard(*flat_operands)
    flat_init_values = core.auto_insert_reshard(*flat_init_values)
    out = reduce_p.bind(*flat_operands, *flat_init_values, computation=computation,
                        jaxpr=closed_jaxpr, dimensions=tuple(dimensions))
    return tree_util.tree_unflatten(out_tree, out)

@cache()
def _reduction_jaxpr(computation: Callable,
                     aval: core.AbstractValue):
  def comp(x, y):
    result = computation(x, y)
    if not core.valid_jaxtype(result):
      raise ValueError(
          f"Invalid return type from reduction function: {type(result)}\n"
          f"Reduction functions should only return an array.\n"
          f"Full return value: {result}")
    return (result,)
  dbg = api_util.debug_info('reduction_jaxpr', computation, (aval, aval), {})
  closed_jaxpr, _ = pe.trace_to_jaxpr(
      comp, ft.flatten_args(aval, aval), dbg
  )
  if any(isinstance(c, core.Tracer) for c in closed_jaxpr.consts):
    raise NotImplementedError(
        "Reduction computations can't close over Tracers. Please open an issue "
        "at https://github.com/jax-ml/jax.")
  return closed_jaxpr, tuple(closed_jaxpr.consts)

@cache()
def _variadic_reduction_jaxpr(computation: Callable[[Any, Any], Any],
                              debug_info: core.DebugInfo,
                              flat_avals,
                              aval_tree: tree_util.PyTreeDef):
  avals = tree_util.tree_unflatten(aval_tree, flat_avals)
  flat_in_avals, in_tree = tree_util.tree_flatten((avals, avals))
  def flat_computation(*flat_args):
    xs, ys = tree_util.tree_unflatten(in_tree, flat_args)
    return computation(xs, ys)

  in_avals_flat_tree = ft.flatten_args(*flat_in_avals)
  closed_jaxpr, out_avals = pe.trace_to_jaxpr(
      flat_computation, in_avals_flat_tree, debug_info
  )
  if any(isinstance(c, core.Tracer) for c in closed_jaxpr.consts):
    raise NotImplementedError(
        "Reduction computations can't close over Tracers. Please open an issue "
        "at https://github.com/jax-ml/jax.")
  return closed_jaxpr, out_avals.tree

def _get_monoid_reducer(monoid_op: Callable,
                        xs: Sequence[Array]) -> Callable | None:
  if len(xs) != 1:
    return None
  x, = xs
  aval = core.typeof(x)
  dtype = _dtype(x)
  if core.is_concrete(x) and aval.shape == ():
    val = core.to_concrete_value(x)
    # allow bitwise reductions for boolean and integer types
    _is_intlike = dtype == np.bool_ or dtypes.issubdtype(dtype, np.integer)
    if monoid_op is add:
      return reduce_sum if np.equal(val, 0) else None
    elif monoid_op is mul:
      return reduce_prod if np.equal(val, 1) else None
    elif monoid_op is bitwise_or and _is_intlike:
      return reduce_or if np.equal(val, _get_bitwise_or_identity(dtype)) else None
    elif monoid_op is bitwise_and and _is_intlike:
      return reduce_and if np.equal(val, _get_bitwise_and_identity(dtype)) else None
    elif monoid_op is bitwise_xor and _is_intlike:
      return reduce_xor if np.equal(val, _get_bitwise_or_identity(dtype)) else None
    elif monoid_op is max:
      return reduce_max if np.equal(val, _get_max_identity(dtype)) else None
    elif monoid_op is min:
      return reduce_min if np.equal(val, _get_min_identity(dtype)) else None
  return None

def _get_bitwise_and_identity(dtype: DTypeLike) -> literals.TypedNdArray:
  return literals.TypedNdArray(np.array(-1).astype(dtype))

def _get_bitwise_or_identity(dtype: DTypeLike) -> literals.TypedNdArray:
  return literals.TypedNdArray(np.array(0, dtype))

def _get_sum_identity(dtype: DTypeLike) -> literals.TypedNdArray:
  return literals.TypedNdArray(np.array(0, dtype))

def _get_prod_identity(dtype: DTypeLike) -> literals.TypedNdArray:
  return literals.TypedNdArray(np.array(1, dtype))

def _get_max_identity(dtype: DTypeLike) -> literals.TypedNdArray:
  if dtypes.issubdtype(dtype, np.inexact):
    return literals.TypedNdArray(
        np.array(
            -np.inf if dtypes.supports_inf(dtype) else dtypes.finfo(dtype).min,
            dtype=dtype,
        )
    )
  elif dtypes.issubdtype(dtype, np.integer):
    return literals.TypedNdArray(np.array(dtypes.iinfo(dtype).min, dtype))
  elif dtypes.issubdtype(dtype, np.bool_):
    return literals.TypedNdArray(np.array(False, np.bool_))
  else:
    raise ValueError(f"Unsupported dtype for max: {dtype}")

def _get_min_identity(dtype: DTypeLike) -> literals.TypedNdArray:
  if dtypes.issubdtype(dtype, np.inexact):
    return literals.TypedNdArray(
        np.array(
            np.inf if dtypes.supports_inf(dtype) else dtypes.finfo(dtype).max,
            dtype=dtype,
        )
    )
  elif dtypes.issubdtype(dtype, np.integer):
    return literals.TypedNdArray(np.array(dtypes.iinfo(dtype).max, dtype))
  elif dtypes.issubdtype(dtype, np.bool_):
    return literals.TypedNdArray(np.array(True, np.bool_))
  else:
    raise ValueError(f"Unsupported dtype for min: {dtype}")

def reduce_sum(operand: ArrayLike, axes: Sequence[int], *,
               out_sharding=None, reduction_order: Any = None) -> Array:
  """Compute the sum of elements over one or more array axes.

  Args:
    operand: array over which to sum. Must have numerical dtype.
    axes: sequence of zero or more unique integers specifying the axes over
      which to sum. Each entry must satisfy ``0 <= axis < operand.ndim``.

  Returns:
    An array of the same dtype as ``operand``, with shape corresponding
    to the dimensions of ``operand.shape`` with ``axes`` removed.

  Notes:
    Unlike :func:`jax.numpy.sum`, :func:`jax.lax.reduce_sum` does not upcast
    narrow-width types for accumulation, so sums of 8-bit or 16-bit types
    may be subject to rounding errors.

  See also:
    - :func:`jax.numpy.sum`: more flexible NumPy-style summation API, built
      around :func:`jax.lax.reduce_sum`.
    - Other low-level :mod:`jax.lax` reduction operators:
      :func:`jax.lax.reduce_prod`, :func:`jax.lax.reduce_max`, :func:`jax.lax.reduce_min`,
      :func:`jax.lax.reduce_and`, :func:`jax.lax.reduce_or`, :func:`jax.lax.reduce_xor`.
  """
  out_sharding = canonicalize_sharding(out_sharding, 'reduce_sum')
  return reduce_sum_p.bind(operand, axes=tuple(axes), out_sharding=out_sharding,
                           **_reduction_order_kw(reduction_order))

def reduce_prod(operand: ArrayLike, axes: Sequence[int]) -> Array:
  """Compute the product of elements over one or more array axes.

  Args:
    operand: array over which to sum. Must have numerical dtype.
    axes: sequence of zero or more unique integers specifying the axes over
      which to sum. Each entry must satisfy ``0 <= axis < operand.ndim``.

  Returns:
    An array of the same dtype as ``operand``, with shape corresponding
    to the dimensions of ``operand.shape`` with ``axes`` removed.

  Notes:
    Unlike :func:`jax.numpy.prod`, :func:`jax.lax.reduce_prod` does not upcast
    narrow-width types for accumulation, so products of 8-bit or 16-bit types
    may be subject to rounding errors.

  See also:
    - :func:`jax.numpy.prod`: more flexible NumPy-style product API, built
      around :func:`jax.lax.reduce_prod`.
    - Other low-level :mod:`jax.lax` reduction operators:
      :func:`jax.lax.reduce_sum`, :func:`jax.lax.reduce_max`, :func:`jax.lax.reduce_min`,
      :func:`jax.lax.reduce_and`, :func:`jax.lax.reduce_or`, :func:`jax.lax.reduce_xor`.
  """
  return reduce_prod_p.bind(operand, axes=tuple(axes))

def _gradient_convention_kw(gradient_convention: str) -> dict[str, Any]:
  if gradient_convention not in ('distribute', 'first'):
    raise ValueError(
        f"Invalid {gradient_convention=}; expected 'distribute' or 'first'.")
  # Omit default from primitive params to avoid breaking downstream lowering
  # rules (e.g. Pallas) and jaxpr/HLO tests that do not accept extra kwargs.
  return {} if gradient_convention == 'distribute' else {'gradient_convention': gradient_convention}

def reduce_max(operand: ArrayLike, axes: Sequence[int], *,
               out_sharding=None, reduction_order: Any = None,
               gradient_convention: str = 'distribute') -> Array:
  """Compute the maximum of elements over one or more array axes.

  Args:
    operand: array over which to compute maximum.
    axes: sequence of zero or more unique integers specifying the axes over
      which to reduce. Each entry must satisfy ``0 <= axis < operand.ndim``.
    out_sharding: optional sharding for the output array.
    reduction_order: optional reduction order specification.
    gradient_convention: string specifying how gradients are computed when
      multiple elements tie for the maximum value. Must be one of:

      - ``'distribute'`` (default): distribute the gradient equally among all
        tied maximum elements (each receiving ``1 / k`` of the incoming
        gradient for ``k`` ties).
      - ``'first'``: propagate the gradient only to the first maximum element
        in row-major order of ``operand`` along ``axes`` (independent of the
        order in which ``axes`` are listed; similar to :func:`jax.lax.argmax`).

  Returns:
    An array of the same dtype as ``operand``, with shape corresponding
    to the dimensions of ``operand.shape`` with ``axes`` removed.

  See also:
    - :func:`jax.numpy.max`: more flexible NumPy-style max-reduction API, built
      around :func:`jax.lax.reduce_max`.
    - Other low-level :mod:`jax.lax` reduction operators:
      :func:`jax.lax.reduce_sum`, :func:`jax.lax.reduce_prod`, :func:`jax.lax.reduce_min`,
      :func:`jax.lax.reduce_and`, :func:`jax.lax.reduce_or`, :func:`jax.lax.reduce_xor`.
  """
  out_sharding = canonicalize_sharding(out_sharding, 'reduce_max')
  return reduce_max_p.bind(operand, axes=tuple(axes), out_sharding=out_sharding,
                           **_reduction_order_kw(reduction_order),
                           **_gradient_convention_kw(gradient_convention))

def reduce_min(operand: ArrayLike, axes: Sequence[int], *,
               out_sharding=None,
               gradient_convention: str = 'distribute') -> Array:
  """Compute the minimum of elements over one or more array axes.

  Args:
    operand: array over which to compute minimum.
    axes: sequence of zero or more unique integers specifying the axes over
      which to reduce. Each entry must satisfy ``0 <= axis < operand.ndim``.
    out_sharding: optional sharding for the output array.
    gradient_convention: string specifying how gradients are computed when
      multiple elements tie for the minimum value. Must be one of:

      - ``'distribute'`` (default): distribute the gradient equally among all
        tied minimum elements (each receiving ``1 / k`` of the incoming
        gradient for ``k`` ties).
      - ``'first'``: propagate the gradient only to the first minimum element
        in row-major order of ``operand`` along ``axes`` (independent of the
        order in which ``axes`` are listed; similar to :func:`jax.lax.argmin`).

  Returns:
    An array of the same dtype as ``operand``, with shape corresponding
    to the dimensions of ``operand.shape`` with ``axes`` removed.

  See also:
    - :func:`jax.numpy.min`: more flexible NumPy-style min-reduction API, built
      around :func:`jax.lax.reduce_min`.
    - Other low-level :mod:`jax.lax` reduction operators:
      :func:`jax.lax.reduce_sum`, :func:`jax.lax.reduce_prod`, :func:`jax.lax.reduce_max`,
      :func:`jax.lax.reduce_and`, :func:`jax.lax.reduce_or`, :func:`jax.lax.reduce_xor`.
  """
  out_sharding = canonicalize_sharding(out_sharding, 'reduce_min')
  return reduce_min_p.bind(operand, axes=tuple(axes), out_sharding=out_sharding,
                           **_gradient_convention_kw(gradient_convention))

def reduce_or(operand: ArrayLike, axes: Sequence[int]) -> Array:
  """Compute the bitwise OR of elements over one or more array axes.

  Args:
    operand: array over which to compute the reduction. Must have boolean
      or integer dtype.
    axes: sequence of zero or more unique integers specifying the axes over
      which to reduce. Each entry must satisfy ``0 <= axis < operand.ndim``.

  Returns:
    An array of the same dtype as ``operand``, with shape corresponding
    to the dimensions of ``operand.shape`` with ``axes`` removed.

  See also:
    - :func:`jax.numpy.bitwise_or.reduce`: more flexible NumPy-style logical
      reduction API, built around :func:`jax.lax.reduce_or`.
    - Other low-level :mod:`jax.lax` reduction operators:
      :func:`jax.lax.reduce_sum`, :func:`jax.lax.reduce_prod`, :func:`jax.lax.reduce_max`,
      :func:`jax.lax.reduce_min`, :func:`jax.lax.reduce_and`, :func:`jax.lax.reduce_xor`.
  """
  return reduce_or_p.bind(operand, axes=tuple(axes))

def reduce_and(operand: ArrayLike, axes: Sequence[int]) -> Array:
  """Compute the bitwise AND of elements over one or more array axes.

  Args:
    operand: array over which to compute the reduction. Must have boolean
      or integer dtype.
    axes: sequence of zero or more unique integers specifying the axes over
      which to reduce. Each entry must satisfy ``0 <= axis < operand.ndim``.

  Returns:
    An array of the same dtype as ``operand``, with shape corresponding
    to the dimensions of ``operand.shape`` with ``axes`` removed.

  See also:
    - :func:`jax.numpy.bitwise_and.reduce`: more flexible NumPy-style logical
      reduction API, built around :func:`jax.lax.reduce_and`.
    - Other low-level :mod:`jax.lax` reduction operators:
      :func:`jax.lax.reduce_sum`, :func:`jax.lax.reduce_prod`, :func:`jax.lax.reduce_max`,
      :func:`jax.lax.reduce_min`, :func:`jax.lax.reduce_or`, :func:`jax.lax.reduce_xor`.
  """
  return reduce_and_p.bind(operand, axes=tuple(axes))

def reduce_xor(operand: ArrayLike, axes: Sequence[int]) -> Array:
  """Compute the bitwise XOR of elements over one or more array axes.

  Args:
    operand: array over which to compute the reduction. Must have boolean
      or integer dtype.
    axes: sequence of zero or more unique integers specifying the axes over
      which to reduce. Each entry must satisfy ``0 <= axis < operand.ndim``.

  Returns:
    An array of the same dtype as ``operand``, with shape corresponding
    to the dimensions of ``operand.shape`` with ``axes`` removed.

  See also:
    - :func:`jax.numpy.bitwise_xor.reduce`: more flexible NumPy-style logical
      reduction API, built around :func:`jax.lax.reduce_xor`.
    - Other low-level :mod:`jax.lax` reduction operators:
      :func:`jax.lax.reduce_sum`, :func:`jax.lax.reduce_prod`, :func:`jax.lax.reduce_max`,
      :func:`jax.lax.reduce_min`, :func:`jax.lax.reduce_and`, :func:`jax.lax.reduce_or`.
  """
  return reduce_xor_p.bind(operand, axes=tuple(axes))

@overload
def sort(operand: Array, dimension: int = -1,
         is_stable: bool = True, num_keys: int = 1) -> Array:
  ...

@overload
def sort(operand: Sequence[Array], dimension: int = -1,
         is_stable: bool = True, num_keys: int = 1) -> tuple[Array, ...]:
  ...

def sort(operand: Array | Sequence[Array], dimension: int = -1,
         is_stable: bool = True, num_keys: int = 1) -> Array | tuple[Array, ...]:
  """Wraps XLA's `Sort
  <https://www.openxla.org/xla/operation_semantics#sort>`_ operator.

  For floating point inputs, -0.0 and 0.0 are treated as equivalent, and NaN values
  are sorted to the end of the array. For complex inputs, the sort order is
  lexicographic over the real and imaginary parts, with the real part primary.

  Args:
    operand : Array or sequence of arrays
    dimension : integer dimension along which to sort. Default: -1.
    is_stable : boolean specifying whether to use a stable sort. Default: True.
    num_keys : number of operands to treat as sort keys. Default: 1.
      For num_keys > 1, the sort order will be determined lexicographically using
      the first `num_keys` arrays, with the first key being primary.
      The remaining operands will be returned with the same permutation.

  Returns:
    operand : sorted version of the input or inputs.
  """
  if isinstance(operand, Sequence):
    if len(operand) == 0:
      raise TypeError("Sort requires at least one operand")
    if not (1 <= num_keys <= len(operand)):
      raise ValueError(f"{num_keys=} must be between 1 and {len(operand)=}")
    dimension = canonicalize_axis(dimension, len(operand[0].shape))
    operand = core.auto_insert_reshard(*operand)
    return tuple(sort_p.bind(*operand, dimension=dimension,
                             is_stable=is_stable, num_keys=num_keys))
  else:
    if num_keys != 1:
      raise ValueError(f"{num_keys=} must equal 1 for a single operand.")
    dimension = canonicalize_axis(dimension, len(operand.shape))
    return sort_p.bind(operand, dimension=dimension, is_stable=is_stable,
                       num_keys=1)[0]

def sort_key_val(keys: Array, values: ArrayLike, dimension: int = -1,
                 is_stable: bool = True) -> tuple[Array, Array]:
  """Sorts ``keys`` along ``dimension`` and applies the same permutation to ``values``."""
  dimension = canonicalize_axis(dimension, len(keys.shape))
  keys, values = core.auto_insert_reshard(keys, values)
  k, v = sort_p.bind(keys, values, dimension=dimension, is_stable=is_stable, num_keys=1)
  return k, v

def top_k(
    operand: ArrayLike, k: int, *, axis: int = -1, is_stable: bool = True
) -> tuple[Array, Array]:
  """Returns top ``k`` values and their indices along the specified axis of ``operand``.

  Args:
    operand: N-dimensional array of non-complex type.
    k: integer specifying the number of top entries.
    axis: optional integer specifying the axis along which to compute the top
      ``k`` entries. Default is -1, indicating the last axis.
    is_stable: optional boolean specifying whether to preserve the relative
      order of equal elements. If True (default), equal elements preserve their
      relative order from the input; otherwise, their order is unspecified.

  Returns:
    A tuple ``(values, indices)`` where

    - ``values`` is an array containing the top k values along the specified
      axis.
    - ``indices`` is an array containing the indices corresponding to values.

  ``values[..., i, ...]`` is the ``i``-th largest entry in ``operand`` along the
  specified axis, and its index is ``indices[..., i, ...]``.

  See also:
    - :func:`jax.lax.approx_max_k`
    - :func:`jax.lax.approx_min_k`

  Examples:
    Find the largest three values, and their indices, within an array:

    >>> x = jnp.array([9., 3., 6., 4., 10.])
    >>> values, indices = jax.lax.top_k(x, 3)
    >>> values
    Array([10.,  9.,  6.], dtype=float32)
    >>> indices
    Array([4, 0, 2], dtype=int32)
  """
  k = core._canonicalize_dimension(k)
  if k < 0:
    raise ValueError(f"k argument to top_k must be nonnegative, got {k}")
  axis = canonicalize_axis(axis, np.ndim(operand))
  return top_k_p.bind(operand, k=k, axis=axis, is_stable=is_stable)


def full(shape: Shape, fill_value: ArrayLike, dtype: DTypeLike | None = None, *,
         sharding: Sharding | None = None) -> Array:
  """Returns an array of `shape` filled with `fill_value`.

  Args:
    shape: sequence of integers, describing the shape of the output array.
    fill_value: the value to fill the new array with.
    dtype: the type of the output array, or `None`. If not `None`, `fill_value`
      will be cast to `dtype`.
    sharding: an optional sharding specification for the resulting array,
      note, sharding will currently be ignored in jitted mode, this might change
      in the future.
  """
  shape = canonicalize_shape(shape)
  if np.shape(fill_value):
    msg = "full must be called with scalar fill_value, got fill_value.shape {}."
    raise TypeError(msg.format(np.shape(fill_value)))
  if dtype is None:
    weak_type = dtypes.is_weakly_typed(fill_value)
    fill_dtype = _dtype(fill_value)
  else:
    if isinstance(dtype, dtypes.ExtendedDType):
      return dtype._rules.full(shape, fill_value, dtype)
    weak_type = False
    fill_dtype = dtypes.check_and_canonicalize_user_dtype(dtype, "full")
  fill_value = _convert_element_type(fill_value, fill_dtype, weak_type)
  has_unreduced = (isinstance(sharding, NamedSharding) and
                   bool(sharding.spec.unreduced))
  if (sharding is not None and not has_unreduced and
      isinstance(fill_value, array.ArrayImpl) and sharding._is_concrete):
    broadcast_shape = sharding.shard_shape(shape)
    shard = broadcast(fill_value, broadcast_shape)
    shard = shard.addressable_data(0)
    return array.make_array_from_callback(
        shape, sharding, lambda _: shard, dtype=fill_dtype)

  if sharding is not None and (not sharding._is_concrete or has_unreduced):
    return broadcast(fill_value, shape, out_sharding=sharding)
  else:
    return broadcast(fill_value, shape)

def zeros_like_shaped_array(aval: ShapedArray) -> Array:
  assert isinstance(aval, ShapedArray)
  if dtypes.issubdtype(aval.dtype, dtypes.extended):
    scalar_zero = aval.dtype._rules.zero(aval.dtype)
  elif aval.dtype == dtypes.float0:
    scalar_zero = np.zeros((), dtype=aval.dtype)
  else:
    scalar_zero = _convert_element_type(0, aval.dtype, aval.weak_type)
  out = broadcast(scalar_zero, aval.shape, out_sharding=aval.sharding)
  out = core.pvary(out, tuple(aval.mat.varying))
  if aval.mat.reduced:
    from jax._src.lax import parallel as lax_parallel  # type: ignore
    out = lax_parallel.preduced(out, tuple(aval.mat.reduced))
  if aval.mat.unreduced:
    from jax._src.lax import parallel as lax_parallel  # type: ignore
    if aval.mat.unreduced_kind is not UnreducedKind.sum:
      raise ValueError(
          'zeros_like_shaped_array only supports UnreducedKind.sum, got'
          f' {aval.mat.unreduced_kind} on {aval}')
    u_axes = tuple(aval.mat.unreduced)
    out = lax_parallel.vary_unreduced_cast(core.pvary(out, u_axes), u_axes)
  # TODO(yashkatariya): Add `out_layout` to `broadcast`.
  if core.typeof(out).layout != aval.layout:
    out = pjit.relayout(out, aval.layout)
  return out
ad_util.aval_zeros_likers[ShapedArray] = zeros_like_shaped_array

def empty_like_shaped_array(aval):
  out = core.pvary(empty2(aval.dtype, memory_space=aval.memory_space),
                   tuple(aval.mat.varying))
  mesh = aval.sharding.mesh
  with contextlib.nullcontext() if mesh.empty else use_abstract_mesh(mesh):
    out = broadcast(out, aval.shape, out_sharding=aval.sharding)
  if core.typeof(out).layout != aval.layout:
    out = pjit.relayout(out, aval.layout)
  return out
ad_util.aval_empty_likers[ShapedArray] = empty_like_shaped_array

def iota(dtype: DTypeLike, size: int) -> Array:
  """Wraps XLA's `Iota
  <https://www.openxla.org/xla/operation_semantics#iota>`_
  operator.
  """
  return broadcasted_iota(dtype, (size,), 0)

def broadcasted_iota(dtype: DTypeLike, shape: Shape, dimension: int,
                     *, out_sharding=None) -> Array:
  """Convenience wrapper around ``iota``."""
  dtype = dtypes.check_and_canonicalize_user_dtype(dtype, "broadcasted_iota")
  shape = canonicalize_shape(shape)
  dimension = core.concrete_or_error(
      int, dimension, "dimension argument of lax.broadcasted_iota")
  out_sharding = canonicalize_sharding(out_sharding, 'broadcasted_iota')
  return iota_p.bind(dtype=dtype, shape=shape,
                     dimension=dimension, sharding=out_sharding)

def _eye(dtype: DTypeLike, shape: Shape, offset: DimSize = 0) -> Array:
  """Like numpy.eye, create a 2D array with ones on a diagonal."""
  offset = _clip_int_to_valid_range(offset, np.int32,
                                    "argument `offset` of jax.numpy.eye")
  dtype = dtypes.check_and_canonicalize_user_dtype(dtype, "eye")
  bool_eye = eq(add(broadcasted_iota(np.int32, shape, 0), np.int32(offset)),
                broadcasted_iota(np.int32, shape, 1))
  return convert_element_type_p.bind(bool_eye, new_dtype=dtype, weak_type=False,
                                     sharding=None)

def _delta(dtype: DTypeLike, shape: Shape, axes: Sequence[int]) -> Array:
  """This utility function exists for creating Kronecker delta arrays."""
  axes = map(int, axes)
  dtype = dtypes.check_and_canonicalize_user_dtype(dtype, "delta")
  base_shape = tuple(np.take(shape, axes))
  iotas = [broadcasted_iota(np.uint32, base_shape, i)
           for i in range(len(base_shape))]
  eyes = [eq(i1, i2) for i1, i2 in zip(iotas[:-1], iotas[1:])]
  result = convert_element_type_p.bind(
      _reduce(operator.and_, eyes), new_dtype=dtype, weak_type=False,
      sharding=None)
  return broadcast_in_dim(result, shape, axes)

def _tri(dtype: DTypeLike, shape: Shape, offset: DimSize) -> Array:
  """Like numpy.tri, create a 2D array with ones below a diagonal."""
  offset = asarray(core.dimension_as_value(offset))
  if not dtypes.issubdtype(offset.dtype, np.integer):
    raise TypeError(f"offset must be an integer, got {offset!r}")
  shape_dtype = lax_utils.int_dtype_for_shape(shape, signed=True)
  if (
      np.iinfo(offset.dtype).min < np.iinfo(shape_dtype).min
      or np.iinfo(offset.dtype).max > np.iinfo(shape_dtype).max
  ):
    shape_dtype = np.dtype(np.int64)
  dtype = dtypes.check_and_canonicalize_user_dtype(dtype, "tri")
  bool_tri = ge(add(broadcasted_iota(shape_dtype, shape, 0),
                    offset.astype(shape_dtype)),
                broadcasted_iota(shape_dtype, shape, 1))
  return convert_element_type_p.bind(bool_tri, new_dtype=dtype, weak_type=False,
                                     sharding=None)

def _stop_gradient(x):
  dtype = getattr(core.typeof(x), 'dtype', None)
  if (isinstance(dtype, dtypes.ExtendedDType) and
      not hasattr(dtype._rules, 'tangent_dtype')):
    return x
  elif isinstance(x, ad.JVPTracer):
    return _stop_gradient(x.primal)
  else:
    return ad_util.stop_gradient_p.bind(x)

def stop_gradient[T](x: T) -> T:
  """Stops gradient computation.

  Operationally ``stop_gradient`` is the identity function, that is, it returns
  argument `x` unchanged. However, ``stop_gradient`` prevents the flow of
  gradients during forward or reverse-mode automatic differentiation. If there
  are multiple nested gradient computations, ``stop_gradient`` stops gradients
  for all of them. For some discussion of where this is useful, refer to
  :ref:`jax-301-stopping-gradients`.

  Args:
    x: array or pytree of arrays

  Returns:
    input value is returned unchanged, but within autodiff will be treated as
    a constant.

  Examples:
    Consider a simple function that returns the square of the input value:

    >>> def f1(x):
    ...   return x ** 2
    >>> x = jnp.float32(3.0)
    >>> f1(x)
    Array(9.0, dtype=float32)
    >>> jax.grad(f1)(x)
    Array(6.0, dtype=float32)

    The same function with ``stop_gradient`` around ``x`` will be equivalent
    under normal evaluation, but return a zero gradient because ``x`` is
    effectively treated as a constant:

    >>> def f2(x):
    ...   return jax.lax.stop_gradient(x) ** 2
    >>> f2(x)
    Array(9.0, dtype=float32)
    >>> jax.grad(f2)(x)
    Array(0.0, dtype=float32)

    This is used in a number of places within the JAX codebase; for example
    :func:`jax.nn.softmax` internally normalizes the input by its maximum
    value, and this maximum value is wrapped in ``stop_gradient`` for
    efficiency. Refer to :ref:`jax-301-stopping-gradients` for more discussion of
    the applicability of ``stop_gradient``.
  """
  return tree_util.tree_map(_stop_gradient, x)

def reduce_precision(operand: float | ArrayLike,
                     exponent_bits: int,
                     mantissa_bits: int) -> Array:
  """Wraps XLA's `ReducePrecision
  <https://www.openxla.org/xla/operation_semantics#reduceprecision>`_
  operator.
  """
  exponent_bits = core.concrete_or_error(
    operator.index, exponent_bits, "exponent_bits argument of lax.reduce_precision")
  mantissa_bits = core.concrete_or_error(
    operator.index, mantissa_bits, "mantissa_bits argument of lax.reduce_precision")
  return reduce_precision_p.bind(operand, exponent_bits=exponent_bits,
                                 mantissa_bits=mantissa_bits)

def squeeze(array: ArrayLike, dimensions: Sequence[int]) -> Array:
  """Squeeze any number of size 1 dimensions from an array.

  Args:
    array: input array
    dimensions: sequence of integers specifying axes to remove. If any specified axis
      does not have a size of 1, an error is raised.

  Returns:
    Array with the specified size-1 dimensions removed.

  See Also:
    - :func:`jax.lax.expand_dims`: the inverse of ``squeeze``: add dimensions of size 1.
    - :func:`jax.numpy.squeeze`: equivalent numpy API.

  Examples:
    >>> x = jnp.array([[[0]], [[1]], [[2]]])
    >>> x.shape
    (3, 1, 1)

    Squeeze the specified size-1 dimensions:

    >>> jax.lax.squeeze(x, dimensions=(1, 2))
    Array([0, 1, 2], dtype=int32)
    >>> _.shape
    (3,)

    Attempting to squeeze a non-unit axis results in an error:

    >>> jax.lax.squeeze(x, dimensions=(0,)) # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
      ...
    ValueError: cannot select an axis to squeeze out which has size not equal to one, got shape=(3, 1, 1) and dimensions=(0,)
  """
  ndim = np.ndim(array)
  dimensions = tuple(sorted(canonicalize_axis(i, ndim) for i in dimensions))
  if not dimensions and isinstance(array, Array):
    return array
  return squeeze_p.bind(array, dimensions=dimensions)

def expand_dims(array: ArrayLike, dimensions: Sequence[int]) -> Array:
  """Insert any number of size 1 dimensions into an array."""
  if len(set(dimensions)) != len(dimensions):
    raise ValueError(f'repeated axis in lax.expand_dims: {dimensions}')
  ndim_out = np.ndim(array) + len(dimensions)
  dims = [canonicalize_axis(i, ndim_out) for i in dimensions]
  if len(set(dims)) != len(dims):  # check again after canonicalizing
    raise ValueError(f'repeated axis in lax.expand_dims: {dims}')
  dims_set = frozenset(dims)
  result_shape = list(np.shape(array))
  for i in sorted(dims_set):
    result_shape.insert(i, 1)
  broadcast_dims = [i for i in range(ndim_out) if i not in dims_set]
  return broadcast_in_dim(array, result_shape, broadcast_dims)


### convenience wrappers around traceables

def full_like(x: ArrayLike | DuckTypedArray,
              fill_value: ArrayLike, dtype: DTypeLike | None = None,
              shape: Shape | None = None, sharding: Sharding | None = None) -> Array:
  """Create a full array like np.full based on the example array `x`.

  Args:
    x: example array-like, used for shape and dtype information.
    fill_value: a scalar value to fill the entries of the output array.
    dtype: optional, a dtype parameter for the output ndarray.
    shape: optional, a shape parameter for the output ndarray.
    sharding: an optional sharding specification for the resulting array.
      If not specified, the output will have the same sharding as the input,
      with a few exceptions/limitations in particular:
      1. Sharding is not available during tracing, thus this will rely on jit.
      2. If x is weakly typed or uncommitted, will use default sharding.
      3. Shape is not None and is different from x.shape, default will be used.

  Returns:
    An ndarray with the same shape as `x` with its entries set equal to
    `fill_value`, similar to the output of np.full.
  """
  fill_shape = np.shape(x) if shape is None else canonicalize_shape(shape)  # pyrefly: ignore[no-matching-overload]
  weak_type = dtype is None and dtypes.is_weakly_typed(x)
  dtype_ = _dtype(dtype) if dtype is not None else _dtype(x)
  if isinstance(dtype_, dtypes.ExtendedDType):
    return dtype_._rules.full(fill_shape, fill_value, dtype_)

  if sharding is None and shape is None and isinstance(x, core.Tracer):
    sharding = getattr(x.aval, 'sharding', None)
  else:
    # If `x` has a sharding but no `_committed` attribute
    # (in case of ShapeDtypeStruct), default it to True.
    # Tracer has special logic in handling sharding and even though
    # hasattr(x, 'sharding') returns False, it is very slow.
    # This bypasses the check.
    x_sharding = (
        None if isinstance(x, core.Tracer) else getattr(x, 'sharding', None)
    )
    use_x_sharding = (
        sharding is None
        and x_sharding is not None
        and (x_sharding._is_concrete or not get_concrete_mesh().empty or
             (isinstance(x_sharding, NamedSharding) and x_sharding.mesh._any_axis_explicit))
        and getattr(x, '_committed', True)
        and not weak_type
        and (fill_shape == np.shape(x) or x_sharding.is_fully_replicated)  # pyrefly: ignore[no-matching-overload]
    )
    if use_x_sharding:
      sharding = x_sharding
  val = full(fill_shape, _convert_element_type(fill_value, dtype_, weak_type),
             sharding=sharding)
  val = _full_like_insert_pvary(val, x)
  return val

def _full_like_insert_pvary(val, x):
  if not config.auto_pcast.value:
    return val
  from jax._src.state.types import TransformedRef  # pyrefly: ignore[missing-import]
  if isinstance(x, TransformedRef):
    all_varying = frozenset.union(*[
        typeof(l).mat.varying for l in ft.flatten(x).vals
    ])
    return core.pvary(val, all_varying)
  else:
    val, _ = core.auto_insert_reshard(val, x)
    if not (isinstance(x, core.Tracer) and isinstance(x.aval, ShapedArray)):
      return val
    return _insert_reduced_unreduced(val, x.aval.mat)

def _insert_reduced_unreduced(val, x_mat):
  from jax._src.lax import parallel as lax_parallel  # type: ignore
  if r := tuple(x_mat.reduced - typeof(val).mat.reduced):
    val = lax_parallel.preduced(val, r)
  if u := tuple(x_mat.unreduced - typeof(val).mat.unreduced):
    # Keep the value on one device and 0 on the rest so the sum over `u` is it.
    val = select(lax_parallel.axis_index(u) == 0, val, full_like(val, 0))
    val = lax_parallel.vary_unreduced_cast(val, u)
  return val

def empty_like(x: ArrayLike | DuckTypedArray, *,
               dtype: DTypeLike | None = None,
               shape: Shape | None = None,
               out_sharding: Sharding | None = None) -> Array:
  """Create an empty array like np.empty based on the example array `x`.

  Args:
    x: example array-like, used for shape and dtype information.
    dtype: optional, a dtype parameter for the output ndarray.
    shape: optional, a shape parameter for the output ndarray.
    out_sharding: an optional sharding specification for the resulting array.

  Returns:
    An ndarray with the same shape as `x` with its entries uninitialized,
    similar to the output of np.empty.
  """
  fill_shape = np.shape(x) if shape is None else canonicalize_shape(shape)  # pyrefly: ignore[no-matching-overload]
  weak_type = dtype is None and dtypes.is_weakly_typed(x)
  dtype = _dtype(dtype) if dtype is not None else _dtype(x)

  if out_sharding is None and shape is None and isinstance(x, core.Tracer):
    out_sharding = getattr(x.aval, 'sharding', None)
  else:
    x_sharding = (
        None if isinstance(x, core.Tracer) else getattr(x, 'sharding', None)
    )
    use_x_sharding = (
        out_sharding is None
        and x_sharding is not None
        and (x_sharding._is_concrete or not get_concrete_mesh().empty or
             (isinstance(x_sharding, NamedSharding) and x_sharding.mesh._any_axis_explicit))
        and getattr(x, '_committed', True)
        and not weak_type
        and (fill_shape == np.shape(x) or x_sharding.is_fully_replicated)  # pyrefly: ignore[no-matching-overload]
    )
    if use_x_sharding:
      out_sharding = x_sharding

  if (out_sharding is not None and out_sharding._is_concrete):
    broadcast_shape = out_sharding.shard_shape(fill_shape)
    shard = empty(broadcast_shape, dtype)
    shard = shard.addressable_data(0)
    val = array.make_array_from_callback(
        fill_shape, out_sharding, lambda _: shard, dtype=dtype)
  else:
    val = empty(fill_shape, dtype, out_sharding=out_sharding)
  if weak_type:
    val = _convert_element_type(val, weak_type=True)
  return _full_like_insert_pvary(val, x)


def collapse(operand: Array, start_dimension: int,
             stop_dimension: int | None = None) -> Array:
  """Collapses dimensions of an array into a single dimension.

  For example, if ``operand`` is an array with shape ``[2, 3, 4]``,
  ``collapse(operand, 0, 2).shape == [6, 4]``. The elements of the collapsed
  dimension are laid out major-to-minor, i.e., with the lowest-numbered
  dimension as the slowest varying dimension.

  Args:
    operand: an input array.
    start_dimension: the start of the dimensions to collapse (inclusive).
    stop_dimension: the end of the dimensions to collapse (exclusive). Pass None
      to collapse all the dimensions after start.

  Returns:
    An array where dimensions ``[start_dimension, stop_dimension)`` have been
    collapsed (raveled) into a single dimension.
  """
  lo, hi, _ = slice(start_dimension, stop_dimension).indices(len(operand.shape))
  if hi < lo:
    raise ValueError(f"Invalid dimension range passed to collapse: {operand.shape}"
                     f"[{start_dimension}:{stop_dimension}]")
  size = math.prod(operand.shape[lo:hi])
  new_shape = operand.shape[:lo] + (size,) + operand.shape[hi:]
  return reshape(operand, new_shape)


def batch_matmul(lhs: Array, rhs: Array,
                 precision: PrecisionLike = None) -> Array:
  """Batch matrix multiplication."""
  if _min(lhs.ndim, rhs.ndim) < 2:
    raise ValueError('Arguments to batch_matmul must be at least 2D, got {}, {}'
                     .format(lhs.ndim, rhs.ndim))
  if lhs.ndim != rhs.ndim:
    raise ValueError('Arguments to batch_matmul must have same ndim, got {}, {}'
                     .format(lhs.ndim, rhs.ndim))
  lhs_contract = (lhs.ndim - 1,)
  rhs_contract = (rhs.ndim - 2,)
  batch = tuple(range(lhs.ndim - 2))
  return dot_general(lhs, rhs, ((lhs_contract, rhs_contract), (batch, batch)),
                     precision=precision)


# These functions also exist in the XLA client library, but we treat them
# as non-primitive to maintain a smaller set of autodiff primitives.

def square(x: ArrayLike) -> Array:
  r"""Elementwise square: :math:`x^2`.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  """
  return square_p.bind(x)

def one_minus_square(x: ArrayLike) -> Array:
  r"""Elementwise :math:`1 - x^2`.

  Evaluates :math:`(1 + x)(1 - x)` to preserve precision when :math:`|x|` is
  close to :math:`1`, while defining its primitive JVP rule directly as
  :math:`-2x` to avoid catastrophic cancellation when differentiating near
  :math:`x = 0`.
  """
  return one_minus_square_p.bind(x)

def polynomial(
    x: ArrayLike, coeffs: Sequence[ArrayLike], *, unroll: int | None = None
) -> Array:
  r"""Evaluates a polynomial using Horner's rule:

  .. math::

    P(x) = \sum_{k=0}^{N} a_k x^k = a_0 + x (a_1 + x (a_2 + \dots + x a_N))

  The coefficients ``coeffs = (a_0, a_1, ..., a_N)`` are ordered from lowest
  degree (:math:`a_0`, the constant term) to highest degree (:math:`a_N`, the
  coefficient of :math:`x^N`). For floating-point inputs, each Horner step is
  evaluated using :func:`jax.lax.fmuladd`.

  Derivatives with respect to ``x`` are computed as lower-degree
  polynomials (:math:`\sum_{k=1}^{N} k a_k x^{k-1}`), making first- and
  higher-order differentiation cheaper than differentiating an open-coded
  Horner loop.

  Args:
    x: Input array at which to evaluate the polynomial.
    coeffs: Sequence of polynomial coefficients ``(a_0, a_1, ..., a_N)`` from
      lowest to highest degree. Non-scalar coefficients must have the same rank
      as ``x`` (or broadcastable size-1 dimensions).
    unroll: Maximum number of terms to unroll directly in the lowered Horner
      recurrence before falling back to :func:`jax.lax.scan`. Defaults to ``None``
      (which uses an unroll threshold of 8).

  Returns:
    An array with the broadcast shape and dtype of ``x`` and ``coeffs``
    containing the evaluated polynomial.

  Examples:
    Evaluate :math:`1 + 5x + 2x^2` at :math:`x = 3.0`:

    >>> from jax import lax
    >>> lax.polynomial(3.0, [1.0, 5.0, 2.0])
    Array(34., dtype=float32, weak_type=True)
  """
  coeffs = tuple(coeffs)
  dtype = typeof(x).dtype
  c_args = [
      _const(x, c) if not isinstance(c, core.Tracer) and np.ndim(c) == 0 else convert_element_type(c, dtype)
      for c in coeffs
  ]
  if not c_args:
    return _zeros(x)
  if len(c_args) == 1:
    out_shape = broadcasting_shape_rule('polynomial', typeof(x), typeof(c_args[0]))
    out_sharding = broadcasting_sharding_rule('polynomial', typeof(x), typeof(c_args[0]))
    return _maybe_broadcast(out_shape, c_args[0], out_sharding)
  x, *c_args = core.auto_insert_reshard(x, *c_args)
  kwargs = {} if unroll is None else {'unroll': unroll}
  return polynomial_p.bind(x, *c_args, **kwargs)

def reciprocal(x: ArrayLike) -> Array:
  r"""Elementwise reciprocal: :math:`1 \over x`.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  """
  return integer_pow(x, -1)

@export
def tan(x: ArrayLike, *, accuracy: Tolerance | AccuracyMode | None = None) -> Array:
  r"""Elementwise tangent: :math:`\mathrm{tan}(x)`.

  This function lowers directly to the `stablehlo.tangent`_ operation.

  Args:
    x: input array. Must have floating-point or complex type.
    accuracy: Optional `lax.Tolerance` or `lax.AccuracyMode` object that
      selects the implementation of the op based on the requested accuracy. If
      the implementation cannot satisfy the requested tolerance, the
      compiler will return an error. If mode is specified and there are no
      multiple implementations available, the default implementation will be
      used.

  Returns:
    Array of the same shape and dtype as ``x`` containing the element-wise
    tangent.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.lax.cos`: elementwise cosine.
    - :func:`jax.lax.sin`: elementwise sine.
    - :func:`jax.lax.atan`: elementwise arc tangent.
    - :func:`jax.lax.atan2`: elementwise 2-term arc tangent.

  .. _stablehlo.tangent: https://openxla.org/stablehlo/spec#tangent
  """
  return tan_p.bind(x, accuracy=accuracy)

@export
def asin(x: ArrayLike) -> Array:
  r"""Elementwise arc sine: :math:`\mathrm{asin}(x)`.

  This function lowers directly to the ``chlo.asin`` operation.

  Args:
    x: input array. Must have floating-point or complex type.

  Returns:
    Array of the same shape and dtype as ``x`` containing the
    element-wise arc sine.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.lax.sin`: elementwise sine.
    - :func:`jax.lax.acos`: elementwise arc cosine.
    - :func:`jax.lax.atan`: elementwise arc tangent.
  """
  return asin_p.bind(x)

@export
def acos(x: ArrayLike) -> Array:
  r"""Elementwise arc cosine: :math:`\mathrm{acos}(x)`.

  This function lowers directly to the ``chlo.acos`` operation.

  Args:
    x: input array. Must have floating-point or complex type.

  Returns:
    Array of the same shape and dtype as ``x`` containing the
    element-wise arc cosine.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.lax.cos`: elementwise cosine.
    - :func:`jax.lax.asin`: elementwise arc sine.
    - :func:`jax.lax.atan`: elementwise arc tangent.
  """
  return acos_p.bind(x)

@export
def atan(x: ArrayLike) -> Array:
  r"""Elementwise arc tangent: :math:`\mathrm{atan}(x)`.

  This function lowers directly to the ``chlo.atan`` operation.

  Args:
    x: input array. Must have floating-point or complex type.

  Returns:
    Array of the same shape and dtype as ``x`` containing the
    element-wise arc tangent.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.lax.tan`: elementwise tangent.
    - :func:`jax.lax.acos`: elementwise arc cosine.
    - :func:`jax.lax.asin`: elementwise arc sine.
    - :func:`jax.lax.atan2`: elementwise 2-term arc tangent.
  """
  return atan_p.bind(x)

@export
def sinh(x: ArrayLike) -> Array:
  r"""Elementwise hyperbolic sine: :math:`\mathrm{sinh}(x)`.

  This function lowers directly to the ``chlo.sinh`` operation.

  Args:
    x: input array. Must have floating-point or complex type.

  Returns:
    Array of the same shape and dtype as ``x`` containing the element-wise
    hyperbolic sine.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.lax.asinh`: elementwise inverse hyperbolic sine.
    - :func:`jax.lax.cosh`: elementwise hyperbolic cosine.
    - :func:`jax.lax.tanh`: elementwise hyperbolic tangent.
  """
  return sinh_p.bind(x)

@export
def cosh(x: ArrayLike) -> Array:
  r"""Elementwise hyperbolic cosine: :math:`\mathrm{cosh}(x)`.

  This function lowers directly to the ``chlo.cosh`` operation.

  Args:
    x: input array. Must have floating-point or complex type.

  Returns:
    Array of the same shape and dtype as ``x`` containing the element-wise
    hyperbolic cosine.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.lax.acosh`: elementwise inverse hyperbolic cosine.
    - :func:`jax.lax.sinh`: elementwise hyperbolic sine.
    - :func:`jax.lax.tanh`: elementwise hyperbolic tangent.
  """
  return cosh_p.bind(x)

@export
def asinh(x: ArrayLike) -> Array:
  r"""Elementwise inverse hyperbolic sine: :math:`\mathrm{asinh}(x)`.

  This function lowers directly to the ``chlo.asinh`` operation.

  Args:
    x: input array. Must have floating-point or complex type.

  Returns:
    Array of the same shape and dtype as ``x`` containing the element-wise
    inverse hyperbolic sine.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.lax.acosh`: elementwise inverse hyperbolic cosine.
    - :func:`jax.lax.atanh`: elementwise inverse hyperbolic tangent.
    - :func:`jax.lax.sinh`: elementwise hyperbolic sine.
  """
  return asinh_p.bind(x)

@export
def acosh(x: ArrayLike) -> Array:
  r"""Elementwise inverse hyperbolic cosine: :math:`\mathrm{acosh}(x)`.

  This function lowers directly to the ``chlo.acosh`` operation.

  Args:
    x: input array. Must have floating-point or complex type.

  Returns:
    Array of the same shape and dtype as ``x`` containing the element-wise
    inverse hyperbolic cosine.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.lax.asinh`: elementwise inverse hyperbolic sine.
    - :func:`jax.lax.atanh`: elementwise inverse hyperbolic tangent.
    - :func:`jax.lax.cosh`: elementwise hyperbolic cosine.
  """
  return acosh_p.bind(x)

@export
def atanh(x: ArrayLike) -> Array:
  r"""Elementwise inverse hyperbolic tangent: :math:`\mathrm{atanh}(x)`.

  This function lowers directly to the ``chlo.atanh`` operation.

  Args:
    x: input array. Must have floating-point or complex type.

  Returns:
    Array of the same shape and dtype as ``x`` containing the element-wise
    inverse hyperbolic tangent.

  Numerical Precision:
    For accuracy bounds, see :ref:`numerical-accuracy`.

  See also:
    - :func:`jax.lax.acosh`: elementwise inverse hyperbolic cosine.
    - :func:`jax.lax.asinh`: elementwise inverse hyperbolic sine.
    - :func:`jax.lax.tanh`: elementwise hyperbolic tangent.
  """
  return atanh_p.bind(x)


# Add some methods to ShapedArray that rely on lax primitives

ShapedArray.broadcast = core.aval_method(broadcast)
ShapedArray.transpose = core.aval_method(transpose)  # clobbered by lax_numpy
ShapedArray.reshape = core.aval_method(reshape)      # clobbered by lax_numpy

def _iter(tracer):
  if tracer.ndim == 0:
    raise TypeError("iteration over a 0-d array")  # same as numpy error
  else:
    return unstack(tracer)
ShapedArray._iter = staticmethod(_iter)  # pyrefly: ignore[bad-assignment]

def _add_arrays(x, y):
  if (isinstance(a := core.typeof(x), ShapedArray) and
      dtypes.issubdtype(a.dtype, dtypes.extended)):
    return a.dtype._rules.add(dtype, x, y)
  return add(x, y)

for t in itertools.chain(
    dtypes.python_scalar_types, array_types, [array.ArrayImpl],
    literals.typed_scalar_types):
  ad_util.raw_jaxval_adders[t] = _add_arrays


### primitives


_fixed_dtype = \
    lambda dtype: lambda *args, **kwargs: np.dtype(dtype)
def _complex_basetype(dtype, **kwargs):
  if dtypes.issubdtype(dtype, np.complexfloating):
    return dtypes.finfo(dtype).dtype
  return np.dtype(dtype)

_strip_weak_type = lambda *args, **_: False


def unop_dtype_rule(result_dtype, accepted_dtypes, name, aval,
                    supports_narrow_ints=True, **kwargs):
  if aval.dtype == dtypes.float0:
    raise TypeError(
        f"Called {name} with a float0 array. "
        "float0s do not support any operations by design, because they "
        "are not compatible with non-trivial vector spaces. No implicit dtype "
        "conversion is done. You can use np.zeros_like(arr, dtype=np.float) "
        "to cast a float0 array to a regular zeros array. \n"
        "If you didn't expect to get a float0 you might have accidentally "
        "taken a gradient with respect to an integer argument.")
  if not any(dtypes.issubdtype(aval.dtype, t) for t in accepted_dtypes):
    msg = '{} does not accept dtype {}. Accepted dtypes are subtypes of {}.'
    typename = dtype_to_string(aval.dtype)
    accepted_typenames = (t.__name__ for t in accepted_dtypes)
    raise TypeError(msg.format(name, typename, ', '.join(accepted_typenames)))
  if (not supports_narrow_ints) and aval.dtype in [dtypes.uint2, dtypes.int2, dtypes.uint4, dtypes.int4]:
    raise TypeError(f'{name} does not accept dtype {dtype_to_string(aval.dtype)}.'
                    ' Support for narrow-width integers is platform-dependent'
                    ' and limited to a few specific operations, e.g. basic'
                    ' arithmetic and type casting.')
  return result_dtype(aval.dtype, **kwargs)

def default_unop_reduced_rule(aval):
  return getr(aval)


def unop_ur_rule(name, aval, **kwargs):
  reduced = default_unop_reduced_rule(aval)
  if getu(aval)[0]:
    raise core.ShardingTypeError(
        f'{name} is a non-linear operation and cannot accept input that is'
        f' unreduced. Got {aval}')
  return frozenset(), reduced, None

def unop_layout_rule(out_aval, aval, **kwargs):
  return aval.layout

_unop_collective_rule = (
    lambda in_avals, out_avals, **params: core.PartitioningRule())

def unop(result_dtype, accepted_dtypes, name, supports_narrow_ints=True,
         ur_rule=None):
  dtype_rule = partial(unop_dtype_rule, result_dtype, accepted_dtypes, name,
                       supports_narrow_ints=supports_narrow_ints)
  prim = standard_primitive(
      _attrgetter('shape'), dtype_rule, name,
      sharding_rule=_attrgetter('sharding'),
      vma_rule=lambda x, **kwargs: x.mat.varying,
      ur_rule=partial(unop_ur_rule, name) if ur_rule is None else ur_rule,
      layout_rule=unop_layout_rule)
  batching.defvectorized(prim)
  core.collective_rules[prim] = _unop_collective_rule
  return prim

standard_unop = partial(unop, _identity)

_attrgetter = lambda name: lambda x, **kwargs: getattr(x, name)


def naryop_dtype_rule(result_dtype, accepted_dtypes, name, *avals,
                      require_same=True, allow_extended_dtype=False, **kwargs):
  assert len(avals) == len(accepted_dtypes), (avals, accepted_dtypes)
  for i, aval in enumerate(avals):
    if allow_extended_dtype and isinstance(aval.dtype, dtypes.ExtendedDType):
      continue
    types = accepted_dtypes[i]
    if not any(dtypes.issubdtype(aval.dtype, t) for t in types):
      if aval.dtype == dtypes.float0:
        raise TypeError(
            f"Called {name} with a float0 at position {i}. "
            "float0s do not support any operations by design, because they "
            "are not compatible with non-trivial vector spaces. No implicit dtype "
            "conversion is done. You can use np.zeros_like(arr, dtype=np.float) "
            "to cast a float0 array to a regular zeros array. \n"
            "If you didn't expect to get a float0 you might have accidentally "
            "taken a gradient with respect to an integer argument.")
      else:
        msg = ('{} does not accept dtype {} at position {}. '
               'Accepted dtypes at position {} are subtypes of {}.')
        typename = dtype_to_string(aval.dtype)
        typenames = ', '.join(t.__name__ for t in types)
        raise TypeError(msg.format(name, typename, i, i, typenames))
  if require_same and kwargs.get('out_dtype') is None:
    check_same_dtypes(name, *avals)
  return result_dtype(*avals, **kwargs)


def broadcasting_shape_rule(name, *avals, **kwargs):
  if not isinstance(name, str):
    raise RuntimeError(
      "First argument of broadcasting_shape_rule should be a name."
      f" Got {name}")
  shapes = [aval.shape for aval in avals if aval.shape]
  if not shapes:
    return ()
  return _try_broadcast_shapes(*shapes, name=name)


def broadcasting_sharding_rule(name, *avals, **kwargs):
  if not isinstance(name, str):
    raise RuntimeError(
      "First argument of broadcasting_sharding_rule should be a name."
      f" Got {name}")
  mesh = None
  for a in avals:
    if a.sharding is not None and not a.sharding.mesh.empty:
      if mesh is not None and mesh != a.sharding.mesh:
        raise core.ShardingTypeError(
            f'Mesh for all inputs should be equal. Got one mesh: {mesh} and'
            f' another mesh: {a.sharding.mesh}')
      mesh = a.sharding.mesh
  mesh = get_abstract_mesh() if mesh is None else mesh

  shapes = [aval.shape for aval in avals if aval.shape]
  if not shapes:
    return NamedSharding(mesh, P())
  if len({len(shape) for shape in shapes}) != 1:
    msg = '{}: arrays must have same number of dimensions, got {}.'
    raise TypeError(msg.format(name, ', '.join(map(str, map(tuple, shapes)))))

  specs = [a.sharding.spec.partitions for a in avals if a.shape]

  result_specs = [None] * len(shapes[0])
  for i, (ss, ds) in enumerate(zip(zip(*specs), zip(*shapes))):
    if all(ss[0] == s for s in ss[1:]):
      # if all dimension shardings are same, the resulting dimension sharding is
      # the same.
      result_specs[i] = ss[0]
    else:
      non_trivial_s = [s for s, d in zip(ss, ds)
                       if not (core.definitely_equal(d, 1) and s is None)]
      if not non_trivial_s:
        result_specs[i] = None
      elif all(non_trivial_s[0] == s for s in non_trivial_s[1:]):
        result_specs[i] = non_trivial_s[0]
      else:
        for s in ss:
          if result_specs[i] is None and s is not None:
            result_specs[i] = s
          elif (result_specs[i] is not None and s is not None and
                result_specs[i] != s):
            raise core.ShardingTypeError(
                f'{name} got incompatible shardings for broadcasting: '
                f'{", ".join(map(str, map(tuple, specs)))}.')
  return NamedSharding(mesh, P(*result_specs))

def replicated_axes(aval, mesh):
  spec = aval.sharding.spec
  flat_spec = frozenset(flatten_spec_no_none(spec))
  return frozenset(mesh.axis_names) - (
      flat_spec | spec.unreduced | spec.reduced | aval.mat.varying |
      aval.mat.unreduced | aval.mat.reduced)

def default_nary_reduced_rule(*avals, **params):
  cur_mesh = get_abstract_mesh()
  reduced_spec = {r for a in avals if (r := core.getr(a))}
  if len(reduced_spec) > 1:
    raise core.ShardingTypeError(
        'All inputs should be reduced across the same mesh axes. Got specs:'
        f' {reduced_spec}')
  reduced_s, = reduced_spec if reduced_spec else (frozenset(),)
  if reduced_s:
    for a in avals:
      if replicated_axes(a, cur_mesh) & reduced_s:
        raise core.ShardingTypeError(
            'Inputs cannot be replicated on the same axes that another input'
            f' is reduced on. Got input type: {a} and reduced spec: {reduced_s}')
      if (frozenset(flatten_spec(a.sharding.spec)) | a.mat.varying) & reduced_s:
        raise core.ShardingTypeError(
            'Inputs cannot be sharded/varying on the same axes that another'
            ' input is reduced on. Reshard the input which is reduced to be'
            ' sharded on the mesh axes it is reduced on via'
            f' `jax.sharding.reshard(inp, jax.P(...))`. Got input type: {a} and'
            f' reduced spec: {reduced_s}')
  return reduced_s

def nary_ur_rule(name, *avals, **params):
  reduced = default_nary_reduced_rule(*avals, **params)
  if any(getu(a)[0] for a in avals):
    raise core.ShardingTypeError(
        f'{name} is a non-linear operation and cannot accept inputs that are'
        f' unreduced. Got {avals}')
  return frozenset(), reduced, None


def broadcasting_layout_rule(name, out_aval, *avals, **kwargs):
  prev_aval = None
  for a in avals:
    if not a.ndim:
      continue
    if prev_aval is not None and prev_aval.layout != a.layout:
      raise ValueError(
          f'layout of all inputs passed to `{name}` must be the same. Got one'
          f' operand with layout: {prev_aval.layout} and another operand with'
          f' layout: {a.layout}')
    prev_aval = a
  if prev_aval is None:
    raise NotImplementedError
  return prev_aval.layout


def _naryop_collective_rule(in_avals, out_avals, **params):
  from jax._src.lax import parallel

  out_aval, *rest = out_avals
  out_partitions = out_aval.sharding.spec.partitions
  assert all(o.sharding.spec.partitions == out_partitions for o in rest)

  if all(not a.ndim or a.sharding.spec.partitions == out_partitions
         for a in in_avals):
    return core.PartitioningRule()

  for a in in_avals:
    if a.ndim and any(s not in (out_s, None) for s, out_s in
                      zip(a.sharding.spec.partitions, out_partitions)):
      raise NotImplementedError

  mesh = get_abstract_mesh()

  def _slice_to_shard(x_shard, global_in_aval):
    if (not global_in_aval.ndim or
        global_in_aval.sharding.spec.partitions == out_partitions):
      return x_shard

    starts, sizes, needs_slice = [], [], False
    for d, in_s, out_s in safe_zip(
        x_shard.shape, global_in_aval.sharding.spec.partitions, out_partitions):
      if in_s == out_s or d == 1:
        starts.append(np.int32(0))
        sizes.append(d)
      else:
        out_axes_d = out_s if isinstance(out_s, tuple) else (out_s,)
        local_d = d // math.prod(mesh.shape[a] for a in out_axes_d)
        shard_idx = parallel.axis_index(out_s)
        starts.append(shard_idx * local_d)
        sizes.append(local_d)
        needs_slice = True
    if needs_slice:
      x_shard = slicing.dynamic_slice(
          x_shard, starts, sizes, allow_negative_indices=False)
    return x_shard

  def in_collective(*xs):
    return tuple(_slice_to_shard(x, a) for x, a in safe_zip(xs, in_avals))

  return core.PartitioningRule(in_collective=in_collective)


def naryop(result_dtype, accepted_dtypes, name, allow_extended_dtype=False,
           require_same_dtypes=True, ur_rule=None):
  dtype_rule = partial(naryop_dtype_rule, result_dtype, accepted_dtypes, name,
                       allow_extended_dtype=allow_extended_dtype,
                       require_same=require_same_dtypes)
  shape_rule = partial(broadcasting_shape_rule, name)
  sharding_rule = partial(broadcasting_sharding_rule, name)
  layout_rule = partial(broadcasting_layout_rule, name)
  prim = standard_primitive(
      shape_rule, dtype_rule, name, sharding_rule=sharding_rule,
      vma_rule=partial(core.standard_vma_rule, name),
      ur_rule=partial(nary_ur_rule, name) if ur_rule is None else ur_rule,
      layout_rule=layout_rule)
  batching.defbroadcasting(prim)
  core.collective_rules[prim] = _naryop_collective_rule
  return prim
standard_naryop = partial(naryop, input_dtype)


# Like autograd.numpy.numpy_vjps.unbroadcast, this utility handles transposition
# involving linear primitives with implicit broadcasting.
def _unbroadcast(aval, x):
  if not isinstance(aval, ShapedArray):
    raise TypeError(
        'transpose with implicit broadcasting of unshaped values. Got'
        f' {type(aval)}')
  x_shape = np.shape(x)
  if (core.definitely_equal_shape(aval.shape, x_shape) and
      aval.sharding == typeof(x).sharding):
    return x
  assert not aval.shape or len(x_shape) == len(aval.shape)
  if not aval.shape:
    return reduce_sum(x, list(range(len(x_shape))))
  else:
    dims = [i for i, (a, b) in enumerate(zip(x_shape, aval.shape))
            if not core.definitely_equal(a, b)]
    if config.enable_checks.value:
      assert all(aval.shape[i] == 1 for i in dims)
    x = reduce_sum(x, dims) if dims else x
    return reshape(x, aval.shape, out_sharding=aval.sharding)

def _maybe_broadcast(target_shape, x, target_sharding):
  x_shape = np.shape(x)
  x_sharding = typeof(x).sharding
  if (core.definitely_equal_shape(x_shape, target_shape) and
      x_sharding == target_sharding):
    return x
  elif not x_shape:
    return broadcast_in_dim(x, target_shape, (), out_sharding=target_sharding)
  else:
    dims = [i for i, (a, b) in enumerate(zip(x_shape, target_shape))
            if core.definitely_equal(a, b)]
    squeeze_shape = [x_shape[i] for i in dims]
    return broadcast_in_dim(reshape(x, squeeze_shape), target_shape, dims,
                            out_sharding=target_sharding)

def _nary_lower_hlo(
    op: Callable, ctx, *args: ir.Value, accuracy=None, **params
) -> Sequence[ir.Value]:
  """Lowers an elementwise operator to its MLIR equivalent.
  """
  out_dtype = params.pop('out_dtype', None)
  del params
  avals_in, (aval_out,) = ctx.avals_in, ctx.avals_out
  args = tuple(mlir.multi_broadcast_in_dim(ctx, args, avals_in, aval_out.shape,
                                           aval_out.sharding))

  if out_dtype is not None:
    ir_type = mlir.aval_to_ir_type(ctx.module_context, aval_out)
    args = tuple(hlo.convert(ir_type, a) for a in args)

  out = op(*args)
  if accuracy:
    out = op(*args, result_accuracy=accuracy_attr(accuracy))
  return [mlir.lower_with_explicit_types(ctx, out, aval_out)]

def _unary_with_accuracy_pp_rule(eqn, context, settings):
  params = dict(eqn.params)
  if 'accuracy' in params and params['accuracy'] is None:
    del params['accuracy']
  return core._pp_eqn(eqn.replace(params=params), context, settings)

_float = {np.floating}
_complex = {np.complexfloating}
_complex_elem_types = {np.float16, dtypes.bfloat16, np.float32, np.float64}
_int = {np.integer}
_bool = {np.bool_}
_signedint = {np.signedinteger}

_num = _int | _float | _complex
_any = _int | _float | _complex | _bool
_bool_or_int = _int | _bool
_ordered = _int | _float | _bool

def _neg_ur_rule(aval, **kwargs):
  out_u, _ = getu(aval)
  return out_u, getr(aval), UnreducedKind.sum if out_u else None

neg_p = unop(_identity, _num, 'neg', ur_rule=_neg_ur_rule)
ad.deflinear2(neg_p, lambda t, operand: [neg(t)])
mlir.register_lowering(neg_p, partial(_nary_lower_hlo, hlo.negate))
lax_utils.register_unreduced_lojax(neg_p)

sign_p = standard_unop(_num, 'sign')

def _sign_jvp_rule(g, ans, x):
  if not _iscomplex(x):
    # sign is piecewise constant on the real line, so its derivative is zero
    # (we also take it to be zero at the discontinuity at x == 0).
    return ad_util.p2tz(ans)
  # For complex inputs, sign(x) = x / |x| is not holomorphic. For x != 0,
  # sign(x) = exp(i * theta) with theta = angle(x), so its differential is
  #   d sign(x) = i * sign(x) * dtheta, where
  #   dtheta = Im(dx / x) = Im(conj(sign(x)) * dx) / |x|.
  # This is equivalent to the Wirtinger form
  #   d sign(x) = (dx - sign(x)**2 * conj(dx)) / (2 * |x|),
  # but does not rely on |sign(x)| == 1 (which holds only approximately in
  # floating point) to cancel the component of dx parallel to x.
  # sign is not differentiable at x == 0; there sign(x) == 0, so this evaluates
  # to a zero tangent, matching the real case.
  dtheta = div(imag(mul(conj(ans), g)), _replace_zero(abs(x)))
  return mul(ans, complex(_zeros(dtheta), dtheta))

ad.defjvp2(sign_p, _sign_jvp_rule)

def _sign_lower_hlo(ctx, x):
  x_aval, = ctx.avals_in
  if dtypes.issubdtype(x_aval.dtype, np.unsignedinteger):
    return [hlo.select(
        mlir.compare_hlo(x, mlir.full_like_aval(ctx, 0, x_aval), 'EQ',
                         'UNSIGNED'),
        mlir.full_like_aval(ctx, 0, x_aval),
        mlir.full_like_aval(ctx, 1, x_aval))]
  return [hlo.sign(x)]

mlir.register_lowering(sign_p, _sign_lower_hlo)

nextafter_p = standard_naryop([_float, _float], 'nextafter')
mlir.register_lowering(nextafter_p, partial(_nary_lower_hlo, chlo.next_after))
ad.defjvp(
    nextafter_p,
    lambda xdot, x, y: _maybe_broadcast(
        broadcast_shapes(np.shape(x), np.shape(y)), xdot,
        broadcast_shardings(typeof(x), typeof(y))),
    None)

floor_p = standard_unop(_float, 'floor')
ad.defjvp_zero(floor_p)
mlir.register_lowering(floor_p, partial(_nary_lower_hlo, hlo.floor))

ceil_p = standard_unop(_float, 'ceil')
ad.defjvp_zero(ceil_p)
mlir.register_lowering(ceil_p, partial(_nary_lower_hlo, hlo.ceil))

round_p = standard_unop(_float, 'round')
ad.defjvp_zero(round_p)

def _round_lower(ctx, x, *, rounding_method):
  if rounding_method is RoundingMethod.AWAY_FROM_ZERO:
    return [hlo.round_nearest_afz(x)]
  else:
    assert rounding_method is RoundingMethod.TO_NEAREST_EVEN
    return [hlo.round_nearest_even(x)]
mlir.register_lowering(round_p, _round_lower)

is_finite_p = unop(_fixed_dtype(np.bool_), _float, 'is_finite')
ad.defjvp_zero(is_finite_p)
mlir.register_lowering(is_finite_p, partial(_nary_lower_hlo, hlo.is_finite))

exp_p = standard_unop(_float | _complex, 'exp')
ad.defjvp2(exp_p, lambda g, ans, x, **kwargs: mul(g, ans))
mlir.register_lowering(exp_p, partial(_nary_lower_hlo, hlo.exponential))
core.pp_eqn_rules[exp_p] = _unary_with_accuracy_pp_rule

exp2_p = standard_unop(_float | _complex, 'exp2')
ad.defjvp2(
    exp2_p, lambda g, ans, x, **kwargs: mul(log(_const(x, 2)), mul(g, ans))
)

def _exp2_lower(ctx, x, accuracy):
  if ctx.is_forward_compat():
    x_aval, = ctx.avals_in
    log2 = mlir.ir_constant(np.array(np.log(2), x_aval.dtype))
    log2 = mlir.broadcast_in_dim(ctx, log2, x_aval, broadcast_dimensions=())
    return [
        hlo.exponential(
            hlo.multiply(log2, x), result_accuracy=accuracy_attr(accuracy)
        )
    ]
  return _nary_lower_hlo(hlo.exp2, ctx, x, accuracy=accuracy)  # pyrefly: ignore[missing-attribute]

mlir.register_lowering(exp2_p, _exp2_lower)
core.pp_eqn_rules[exp2_p] = _unary_with_accuracy_pp_rule

log_p = standard_unop(_float | _complex, 'log')
ad.defjvp(log_p, lambda g, x, **kwargs: div(g, x))
mlir.register_lowering(log_p, partial(_nary_lower_hlo, hlo.log))
core.pp_eqn_rules[log_p] = _unary_with_accuracy_pp_rule

log2_p = standard_unop(_float | _complex, 'log2')
ad.defjvp(log2_p, lambda g, x, **kwargs: div(g, mul(x, log(_const(x, 2)))))

def _log2_lower(ctx, x, accuracy):
  if ctx.is_forward_compat():
    x_aval, = ctx.avals_in
    log_x = hlo.log(x, result_accuracy=accuracy_attr(accuracy))
    if dtypes.issubdtype(x_aval.dtype, np.complexfloating):
      re = hlo.real(log_x)
      im = hlo.imag(log_x)
      real_dtype = _real_dtype(x_aval.dtype)
      one_over_ln2 = mlir.ir_constant(np.array(1.4426950408889634, real_dtype))
      one_over_ln2 = mlir.broadcast_in_dim(
          ctx, one_over_ln2, core.ShapedArray(x_aval.shape, real_dtype), broadcast_dimensions=()
      )
      return [hlo.complex(hlo.multiply(re, one_over_ln2), hlo.multiply(im, one_over_ln2))]
    else:
      one_over_ln2 = mlir.ir_constant(np.array(1.4426950408889634, x_aval.dtype))
      one_over_ln2 = mlir.broadcast_in_dim(ctx, one_over_ln2, x_aval, broadcast_dimensions=())
      return [hlo.multiply(log_x, one_over_ln2)]
  return _nary_lower_hlo(hlo.log2, ctx, x, accuracy=accuracy)  # pyrefly: ignore[missing-attribute]

mlir.register_lowering(log2_p, _log2_lower)
core.pp_eqn_rules[log2_p] = _unary_with_accuracy_pp_rule

expm1_p = standard_unop(_float | _complex, 'expm1')
ad.defjvp2(
    expm1_p,
    lambda g, ans, x, accuracy: mul(g, exp(x, accuracy=accuracy)),
)
mlir.register_lowering(expm1_p,
                       partial(_nary_lower_hlo, hlo.exponential_minus_one))
core.pp_eqn_rules[expm1_p] = _unary_with_accuracy_pp_rule

log1p_p = standard_unop(_float | _complex, 'log1p')
ad.defjvp(log1p_p, lambda g, x, **kwargs: div(g, add(x, _one(x))))
mlir.register_lowering(log1p_p, partial(_nary_lower_hlo, hlo.log_plus_one))
core.pp_eqn_rules[log1p_p] = _unary_with_accuracy_pp_rule

@custom_jvp
def _tanh_sech2(x: Array) -> tuple[Array, Array]:
  """Returns `(tanh(x), sech^2(x))` with a closed JVP.

  Evaluating `sech^2(x)` as `(2 * exp(-|x|) / (1 + exp(-2 * |x|)))^2` avoids
  losing accuracy in `1 - tanh(x)^2` for large `|x|` and avoids premature
  overflow or underflow when `2 * |x|` is out of range. Using a custom JVP
  with `t' = s` and `s' = -2 * t * s` avoids subtracting nearly equal terms
  in higher derivatives near `x = 0` and for large `|x|`.
  """
  x = asarray(x)
  t = tanh(x, accuracy=AccuracyMode.HIGHEST)
  if _iscomplex(x):
    neg_x = select(ge(real(x), _const(real(x), 0)), neg(x), x)
  else:
    neg_x = neg(abs(x))
  e = exp(neg_x, accuracy=AccuracyMode.HIGHEST)
  sech = div(mul(_const(x, 2), e), add(_const(x, 1), square(e)))
  return t, square(sech)


@_tanh_sech2.defjvp
def _tanh_sech2_jvp(primals, tangents):
  (x,), (x_dot,) = primals, tangents
  t, s = _tanh_sech2(x)
  s_dot = mul(s, x_dot)
  return (t, s), (s_dot, mul(mul(_const(t, -2), t), s_dot))


tanh_p = standard_unop(_float | _complex, 'tanh')


def _tanh_jvp_rule(g, ans, x, accuracy):
  if accuracy is AccuracyMode.HIGHEST:
    if config.jax_tanh_sech_jvp.value:
      return mul(g, _tanh_sech2(x)[1])
    return mul(
        g,
        mul(
            _const(x, 4),
            mul(
                logistic(mul(_const(x, 2), x), accuracy=accuracy),
                logistic(mul(_const(x, -2), x), accuracy=accuracy),
            ),
        ),
    )
  return mul(g, one_minus_square(ans))


ad.defjvp2(tanh_p, _tanh_jvp_rule)
mlir.register_lowering(tanh_p, partial(_nary_lower_hlo, hlo.tanh))
core.pp_eqn_rules[tanh_p] = _unary_with_accuracy_pp_rule

logistic_p = standard_unop(_float | _complex, 'logistic')


def _logistic_jvp_rule(g, ans, x, accuracy):
  if accuracy is AccuracyMode.HIGHEST:
    if config.jax_tanh_sech_jvp.value:
      return mul(
          g, mul(_const(x, 0.25), _tanh_sech2(mul(_const(x, 0.5), x))[1])
      )
    return mul(g, mul(ans, logistic(neg(x))))
  return mul(g, mul(ans, sub(_one(ans), ans)))


ad.defjvp2(logistic_p, _logistic_jvp_rule)
core.pp_eqn_rules[logistic_p] = _unary_with_accuracy_pp_rule

def logistic_impl(x, accuracy, *, preserve_subnormals=False):
  one = full_like(x, 1)
  if (
      preserve_subnormals
      or x.dtype == np.float16
      or (
          accuracy is AccuracyMode.HIGHEST
          and config.jax_accurate_logistic.value
      )
  ) and dtypes.issubdtype(x.dtype, np.floating):
    # For x < 0, 1 / (1 + exp(-x)) loses accuracy when adding 1 to exp(-x)
    # and overflows exp(-x) to inf (yielding 0) well before subnormal
    # logistic(x) underflows. Computing e = exp(-|x|) keeps the exponent
    # non-positive so exp never overflows.
    e = exp(-abs(x), accuracy=accuracy)
    return select(x >= _const(x, 0), one, e) / (one + e)
  return one / (one + exp(-x))
mlir.register_lowering(logistic_p,
                       mlir.lower_fun(logistic_impl, multiple_results=False))
# Unlike CPU and TPU, GPU preserves subnormals by default.
mlir.register_lowering(
    logistic_p,
    mlir.lower_fun(
        partial(logistic_impl, preserve_subnormals=True), multiple_results=False
    ),
    platform='gpu',
)

def _logistic_tpu_lowering(ctx, x, *, accuracy):
  old_impl = lambda: mlir.lower_fun(logistic_impl, multiple_results=False
                                    )(ctx, x, accuracy=accuracy)
  new_impl = lambda: _nary_lower_hlo(hlo.logistic, ctx, x, accuracy=accuracy)
  c_val = config.use_hlo_logistic_lowering.value
  if tpu_info.is_tpu_device():
    if c_val:
      return new_impl()
    elif c_val is None:
      if tpu_info.get_tpu_info().generation >= 8:
        return new_impl()
      else:
        return old_impl()
    else:
      return old_impl()
  else:
    return old_impl()
mlir.register_lowering(logistic_p, _logistic_tpu_lowering, platform='tpu')

def _sin_complex(x):
  # use expm1 instead of exp to avoid cancellation when abs(x) is small
  # relies on the quality of real-valued expm1, sin, cos
  # sin(x) = complex(sin(real(x)) * cosh(imag(x)), cos(real(x)) * sinh(imag(x)))
  # 2 * sinh(x) = exp(x) - 1 - (exp(-x) - 1) = expm1(x) - expm1(-x)
  # 2 * cosh(x) = exp(x) - 1 + (exp(-x) - 1) + 2 = expm1(x) + expm1(-x) + 2
  a, b = real(x), imag(x)
  a_is_zero = eq(a, _const(a, 0))
  two = _const(a, 2)
  sn, cs = sin(a), cos(a)
  e1m, e2m = expm1(b), expm1(neg(b))
  snh, csh = div(sub(e1m, e2m), two), div(add(add(e1m, e2m), two), two)
  re, im = mul(sn, csh), mul(cs, snh)
  # avoid nan value when real(x) is zero and abs(x) is so large that abs(expm1(x)) is inf
  return select(a_is_zero, complex(_const(a, 0), im), complex(re, im))

def _sin_lowering(ctx, x, accuracy):
  if dtypes.issubdtype(ctx.avals_in[0].dtype, np.complexfloating):
    sine = mlir.lower_fun(_sin_complex, multiple_results=False)
    return sine(ctx, x)
  return _nary_lower_hlo(hlo.sine, ctx, x, accuracy=accuracy)


def _sin_lin(_is_vjp, nzs, x, accuracy):
  nz, = nzs
  return (sin_p.bind(x, accuracy=accuracy), nz, cos(x), None,
          lambda cos_x, _, t: mul(t, cos_x))

sin_p = standard_unop(_float | _complex, 'sin')
ad.defjvp(sin_p, lambda g, x, accuracy: mul(g, cos(x, accuracy=accuracy)))
ad.primitive_linearizations[sin_p] = _sin_lin
mlir.register_lowering(sin_p, _sin_lowering)
core.pp_eqn_rules[sin_p] = _unary_with_accuracy_pp_rule

def _cos_complex(x):
  # cos(x) = complex(cos(real(x)) * cosh(imag(x)), -sin(real(x)) * sinh(imag(x)))
  # see also _sin_complex
  a, b = real(x), imag(x)
  a_is_zero = eq(a, _const(a, 0))
  two = _const(a, 2)
  sn, cs = sin(a), cos(a)
  e1m, e2m = expm1(b), expm1(neg(b))
  snh, csh = div(sub(e1m, e2m), two), div(add(add(e1m, e2m), two), two)
  re, im = mul(cs, csh), mul(neg(sn), snh)
  return select(a_is_zero, complex(re, _const(a, 0)), complex(re, im))

def _cos_lowering(ctx, x, accuracy):
  if dtypes.issubdtype(ctx.avals_in[0].dtype, np.complexfloating):
    cosine = mlir.lower_fun(_cos_complex, multiple_results=False)
    return cosine(ctx, x)
  return _nary_lower_hlo(hlo.cosine, ctx, x, accuracy=accuracy)

cos_p = standard_unop(_float | _complex, 'cos')
ad.defjvp(
    cos_p, lambda g, x, accuracy: neg(mul(g, sin(x, accuracy=accuracy)))
)
mlir.register_lowering(cos_p, _cos_lowering)
core.pp_eqn_rules[cos_p] = _unary_with_accuracy_pp_rule

tan_p = standard_unop(_float | _complex, 'tan')
ad.defjvp2(tan_p, lambda g, ans, x, **kwargs: mul(g, add(_const(x, 1), square(ans))))
mlir.register_lowering(tan_p, partial(_nary_lower_hlo, hlo.tan))
core.pp_eqn_rules[tan_p] = _unary_with_accuracy_pp_rule

asin_p = standard_unop(_float | _complex, 'asin')
ad.defjvp(asin_p, lambda g, x: mul(g, rsqrt(one_minus_square(x))))


def _asin_lowering(ctx, x, **params):
  if not ctx.is_forward_compat() or dtypes.issubdtype(
      ctx.avals_in[0].dtype, np.complexfloating
  ):
    return _nary_lower_hlo(chlo.asin, ctx, x, **params)
  def _asin_real(x):
    one = _const(x, 1)
    return atan2(x, sqrt(mul(sub(one, x), add(one, x))))
  return mlir.lower_fun(_asin_real, multiple_results=False)(ctx, x, **params)

mlir.register_lowering(asin_p, _asin_lowering)
mlir.register_lowering(
    asin_p, partial(_nary_lower_hlo, chlo.asin), platform='gpu'
)

acos_p = standard_unop(_float | _complex, 'acos')
ad.defjvp(acos_p, lambda g, x: mul(g, neg(rsqrt(one_minus_square(x)))))
mlir.register_lowering(acos_p, partial(_nary_lower_hlo, chlo.acos))

atan_p = standard_unop(_float | _complex, 'atan')
ad.defjvp(atan_p, lambda g, x: div(g, add(_const(x, 1), square(x))))
mlir.register_lowering(atan_p, partial(_nary_lower_hlo, chlo.atan))

atan2_p = standard_naryop([_float | _complex, _float | _complex], 'atan2')


def _atan2_jvp(primals, tangents):
  # lax.atan2(x, y) computes theta = atan(x / y), which has derivative:
  #   dtheta = d(x / y) / (1 + (x / y)^2) = (y * dx - x * dy) / (x^2 + y^2).
  # For real inputs, x^2 + y^2 can overflow or underflow. Using
  # (r, u1, u2) = hypot(x, y) = (sqrt(x^2 + y^2), x / r, y / r) factors out r:
  #   dtheta = ((y / r) * dx - (x / r) * dy) / r = (u2 * dx - u1 * dy) / r,
  # avoiding x^2 + y^2 overflow/underflow and keeping higher-order derivatives
  # closed through _hypot_jvp (where dtheta is the same polar angle rate with
  # (x1, x2) = (y, x)).
  x, y = primals
  dx, dy = tangents
  out = atan2(x, y)
  if _iscomplex(x):
    # TODO(phawkins): Avoid overflow/underflow in x^2 + y^2 for complex inputs
    # too (real hypot uses abs, which does not apply to complex atan2).
    d = add(square(x), square(y))
    tx = dx if type(dx) is ad_util.Zero else mul(dx, div(y, d))
    ty = dy if type(dy) is ad_util.Zero else mul(dy, neg(div(x, d)))
    t = ad.add_tangents(tx, ty)
    return out, ad_util.p2tz(out) if type(t) is ad_util.Zero else t
  r, u1, u2 = hypot(x, y)
  num = ad.add_tangents(
      dx if type(dx) is ad_util.Zero else mul(u2, dx),
      dy if type(dy) is ad_util.Zero else neg(mul(u1, dy)),
  )
  return out, ad_util.p2tz(out) if type(num) is ad_util.Zero else div(num, r)


ad.primitive_jvps[atan2_p] = _atan2_jvp
mlir.register_lowering(atan2_p, partial(_nary_lower_hlo, hlo.atan2))

sinh_p = standard_unop(_float | _complex, 'sinh')
ad.defjvp(sinh_p, lambda g, x: mul(g, cosh(x)))
mlir.register_lowering(sinh_p, partial(_nary_lower_hlo, chlo.sinh))

cosh_p = standard_unop(_float | _complex, 'cosh')
ad.defjvp(cosh_p, lambda g, x: mul(g, sinh(x)))
mlir.register_lowering(cosh_p, partial(_nary_lower_hlo, chlo.cosh))

def _asinh_jvp(g, x):
  # Computes g * rsqrt(x**2 + 1) while avoiding overflow, catastrophic
  # cancellation, and branch-cut sign errors:
  # 1. Scaling: We scale by s = clamp(1, |x|*inv_t, max_scale) with
  #    inv_t = 2**-(maxexp//2 - 2). For |x| <= 1/inv_t, s = 1 exactly
  #    (introducing no rounding error). For larger finite |x|, x/s <= 1/inv_t
  #    so (x/s)**2 never overflows. Clamping to finite max_scale ensures
  #    inv_scale = 1/s > 0 when |x| = inf, avoiding inf * 0 = NaN.
  # 2. Complex domain: Evaluating Re(z_s**2 + inv_scale**2) as
  #    rx_s**2 + one_minus_square(ix_s) avoids catastrophic cancellation near
  #    the branch points z = +-i, while evaluating Im as 2 * rx_s * ix_s avoids
  #    adding +0.0, preserving IEEE 754 signed zeros (-0.0) along the branch
  #    cuts.
  inv_t = 2.0 ** -(dtypes.finfo(x.dtype).maxexp // 2 - 2)
  max_scale = 2.0 ** (dtypes.finfo(x.dtype).maxexp // 2 + 2)
  if _iscomplex(x):
    rx, ix = real(x), imag(x)
    max_abs = max(abs(rx), abs(ix))
    scale = stop_gradient(
        clamp(
            _one(rx),
            mul(max_abs, _const(rx, inv_t)),
            _const(rx, max_scale)
        )
    )
    inv_scale = reciprocal(scale)
    rx_s = mul(rx, inv_scale)
    ix_s = mul(ix, inv_scale)
    re_w = add(square(rx_s), one_minus_square(ix_s))
    im_w = mul(_const(rx_s, 2), mul(rx_s, ix_s))
    r = rsqrt(complex(re_w, im_w))
    deriv = select(
        eq(max_abs, _const(rx, np.inf)),
        _zeros(x),
        complex(mul(real(r), inv_scale), mul(imag(r), inv_scale)),
    )
  else:
    scale = stop_gradient(
        clamp(_one(x), mul(abs(x), _const(x, inv_t)), _const(x, max_scale))
    )
    inv_scale = reciprocal(scale)
    x_scaled = mul(x, inv_scale)
    deriv = mul(inv_scale, rsqrt(add(square(x_scaled), square(inv_scale))))
  return mul(g, deriv)

asinh_p = standard_unop(_float | _complex, 'asinh')
ad.defjvp(asinh_p, _asinh_jvp)
mlir.register_lowering(asinh_p, partial(_nary_lower_hlo, chlo.asinh))

acosh_p = standard_unop(_float | _complex, 'acosh')
ad.defjvp(
    acosh_p,
    lambda g, x: mul(g, mul(rsqrt(sub(x, _one(x))), rsqrt(add(x, _one(x))))),
)
mlir.register_lowering(acosh_p, partial(_nary_lower_hlo, chlo.acosh))

atanh_p = standard_unop(_float | _complex, 'atanh')
ad.defjvp(atanh_p, lambda g, x: div(g, one_minus_square(x)))
mlir.register_lowering(atanh_p, partial(_nary_lower_hlo, chlo.atanh))

real_p = unop(_complex_basetype, _complex, 'real')
ad.deflinear2(real_p, lambda t, _: [complex(t, np.zeros((), _dtype(t)))])
mlir.register_lowering(real_p, partial(_nary_lower_hlo, hlo.real))

imag_p = unop(_complex_basetype, _complex, 'imag')
ad.deflinear2(imag_p, lambda t, _: [complex(np.zeros((), _dtype(t)), neg(t))])
mlir.register_lowering(imag_p, partial(_nary_lower_hlo, hlo.imag))


def _complex_transpose_rule(t, x, y):
  assert ad.is_undefined_primal(x) or ad.is_undefined_primal(y)
  if ad.is_undefined_primal(x) and ad.is_undefined_primal(y):
    if type(t) is ad_util.Zero:
      return [ad_util.Zero(x.aval), ad_util.Zero(y.aval)]
    else:
      return [_unbroadcast(x.aval, real(t)), _unbroadcast(y.aval, imag(neg(t)))]
  elif ad.is_undefined_primal(x):
    if type(t) is ad_util.Zero:
      return [ad_util.Zero(x.aval), None]
    else:
      return [_unbroadcast(x.aval, real(t)), None]
  else:
    if type(t) is ad_util.Zero:
      return [None, ad_util.Zero(y.aval)]
    else:
      return [None, _unbroadcast(y.aval, imag(neg(t)))]

_REAL_TO_COMPLEX_DTYPE: dict[type, np.dtype] = {
    dtypes.bfloat16: dtypes._bcomplex32_dtype,
    np.float16: dtypes._complex32_dtype,
    np.float32: np.dtype(np.complex64),
    np.float64: np.dtype(np.complex128),
}

def _complex_dtype(dtype, *args, **kwargs):
  dtype = np.dtype(getattr(dtype, 'dtype', dtype))
  if dtypes.issubdtype(dtype, np.complexfloating):
    return dtype
  return _REAL_TO_COMPLEX_DTYPE[dtype.type]
complex_p = naryop(_complex_dtype, [_complex_elem_types, _complex_elem_types],
                  'complex')
ad.deflinear2(complex_p, _complex_transpose_rule)
mlir.register_lowering(complex_p, partial(_nary_lower_hlo, hlo.complex))

conj_p = unop(_complex_dtype, _complex_elem_types | _complex, 'conj')

def _conj_impl(x, **kw):
  if dtypes.issubdtype(x.dtype, np.complexfloating):
    return complex(real(x), -imag(x))
  else:
    return complex(x, _zeros(x))

mlir.register_lowering(conj_p,
                       mlir.lower_fun(_conj_impl, multiple_results=False))


def _conj_transpose_rule(t, x, *, input_dtype):
  assert ad.is_undefined_primal(x)
  if type(t) is ad_util.Zero:
    return [ad_util.Zero(x.aval)]
  elif dtypes.issubdtype(input_dtype, np.complexfloating):
    return [conj(t)]
  else:
    return [real(t)]

ad.primitive_jvps[conj_p] = partial(ad.linear_jvp, conj_p)
ad.primitive_transposes[conj_p] = _conj_transpose_rule

@custom_jvp
def hypot(x1: Array, x2: Array) -> tuple[Array, Array, Array]:
  """Returns (r, x1 / r, x2 / r) where r = hypot(x1, x2)."""
  # Rescale by a power of two so that (x1 * scale)^2 + (x2 * scale)^2 cannot
  # overflow or underflow. This avoids the traditional x1 * sqrt(1 + (x2/x1)^2)
  # formulation, which has larger rounding error from the division and fails on
  # TPU for |x1| > 2^126 where 1/x1 underflows and flushes to zero.
  a1, a2 = abs(x1), abs(x2)
  m = max(a1, a2)
  finfo = dtypes.finfo(x1.dtype)
  # e_hi is the largest exponent where 2 * m**2 cannot overflow.
  # k is large enough that (x * 2**k)**2 does not underflow even when x is the
  # smallest subnormal (2**(minexp - nmant)). Scaling down by 2**-k for
  # m >= 2**e_hi and up by 2**k for m <= 2**(e_hi - k) keeps y1**2 + y2**2
  # from overflowing or underflowing in all regimes.
  k = (finfo.nmant - finfo.minexp + 1) // 2
  e_hi = (finfo.maxexp - 1) // 2
  # Use m (which has the broadcast shape of x1 and x2) for constants and
  # full_like, since callers like _atan2_jvp may pass broadcast-compatible
  # inputs of different shapes and select requires matching shapes.
  hi = m >= _const(m, 2.0**e_hi)
  lo = m <= _const(m, 2.0 ** (e_hi - k))
  s_down, s_up, one = (
      full_like(m, 2.0**-k), full_like(m, 2.0**k), full_like(m, 1.0)
  )
  inv_scale = select(hi, s_up, select(lo, s_down, one))
  scale = select(hi, s_down, select(lo, s_up, one))
  y1, y2 = x1 * scale, x2 * scale
  r_scaled = sqrt(square(y1) + square(y2))
  r = r_scaled * inv_scale
  # The unit vector (x1 / r, x2 / r) is computed from the scaled values, so it
  # stays accurate when r is near the top of the floating-point range (where
  # 1 / r is subnormal and flushed on TPU) or overflows to inf.
  u1, u2 = y1 / r_scaled, y2 / r_scaled
  if dtypes.supports_inf(x1.dtype):
    inf = full_like(m, np.inf)
    inf1, inf2 = a1 == inf, a2 == inf
    # IEEE 754 defines hypot(±inf, y) = hypot(x, ±inf) = +inf even when the
    # other argument is NaN, whereas y1^2 + y2^2 evaluates to NaN in that case.
    r = select(inf1 | inf2, inf, r)
    # If one input is ±inf and the other is finite, r_scaled is inf, so
    # dividing y_i by r_scaled evaluates inf / inf = NaN along the infinite
    # axis even though x_i / r approaches ±1 (while the finite axis already
    # gives finite / inf = ±0). Replace that NaN with sign(y_i) so derivatives
    # of hypot, abs, and atan2 give ±1 and 0 instead of NaN. Checking
    # `a_j < inf` leaves u1 and u2 as NaN when the other input is ±inf or NaN,
    # where the direction (x1 / r, x2 / r) is undefined.
    u1 = select(inf1 & (a2 < inf), sign(y1), u1)
    u2 = select(inf2 & (a1 < inf), sign(y2), u2)
  return r, u1, u2


@hypot.defjvp
def _hypot_jvp(primals, tangents):
  # Write (x1, x2) in polar coordinates as (r cos theta, r sin theta), where
  # u1 = cos theta and u2 = sin theta satisfy u1^2 + u2^2 = 1.
  # Differentiating u1 and u2 gives:
  #   du1 = -sin theta * dtheta = -u2 * dtheta
  #   du2 =  cos theta * dtheta =  u1 * dtheta
  # Differentiating x1 = r * u1 and x2 = r * u2 by the product rule gives:
  #   dx1 = u1 * dr + r * du1 = u1 * dr - u2 * r * dtheta
  #   dx2 = u2 * dr + r * du2 = u2 * dr + u1 * r * dtheta
  # Taking linear combinations cancels the +-u1 * u2 cross terms:
  #   u1 * dx1 + u2 * dx2 = (u1^2 + u2^2) * dr         = dr
  #   u1 * dx2 - u2 * dx1 = (u1^2 + u2^2) * r * dtheta = r * dtheta
  # Expressing (dr, du1, du2) in terms of (r, u1, u2) and dtheta avoids
  # 1 - u_i^2 cancellation when one operand dominates and keeps higher-order
  # derivatives closed without differentiating hypot's power-of-two rescaling.
  x1, x2 = primals
  dx1, dx2 = tangents
  r, u1, u2 = hypot(x1, x2)
  dr = add(mul(u1, dx1), mul(u2, dx2))
  dtheta = div(sub(mul(u1, dx2), mul(u2, dx1)), r)
  return (r, u1, u2), (dr, neg(mul(u2, dtheta)), mul(u1, dtheta))


def _abs_lowering(ctx, x):
  if dtypes.issubdtype(ctx.avals_in[0].dtype, np.complexfloating):
    return mlir.lower_fun(
        lambda x: hypot(real(x), imag(x))[0], multiple_results=False
    )(ctx, x)
  return _nary_lower_hlo(hlo.abs, ctx, x)


abs_p = unop(_complex_basetype, _signedint | _float | _complex, 'abs',
             supports_narrow_ints=False)
mlir.register_lowering(abs_p, _abs_lowering)

def _abs_jvp(primals, tangents):
  (x,) = primals
  (g,) = tangents
  if _iscomplex(x):
    # For complex x = a + bj, |x| = hypot(a, b) and d|x| = (a/r)*da + (b/r)*db.
    # Compute both |x| and its derivative from a single hypot(a, b) call rather
    # than dividing x by |x|: when a and b are large finite numbers whose
    # magnitude r overflows to inf, x / r collapses to 0 whereas hypot's
    # rescaled (u1, u2) = (a/r, b/r) stays finite and accurate; when one part is
    # ±inf and the other is finite, hypot gives ±1 and 0 instead of
    # inf / inf = NaN; and second and higher derivatives go through _hypot_jvp
    # without overflowing r^2 or losing accuracy when one part dominates.
    r, u1, u2 = hypot(real(x), imag(x))
    # At 0 + 0j, hypot gives u1 = u2 = 0 / 0 = NaN; zero them out to keep JAX's
    # convention that the derivative of complex abs at zero is zero.
    z = r == _zero(r)
    u1 = select(z, _zeros(u1), u1)
    u2 = select(z, _zeros(u2), u2)
    return r, add(mul(u1, real(g)), mul(u2, imag(g)))
  else:
    return abs(x), select(ge(x, _zero(x)), g, neg(g))
ad.primitive_jvps[abs_p] = _abs_jvp

sqrt_p = standard_unop(_float | _complex, 'sqrt')
ad.defjvp2(sqrt_p, lambda g, ans, x, **kwargs: mul(g, div(_const(x, 0.5), ans)))
mlir.register_lowering(sqrt_p, partial(_nary_lower_hlo, hlo.sqrt))
core.pp_eqn_rules[sqrt_p] = _unary_with_accuracy_pp_rule

rsqrt_p = standard_unop(_float | _complex, 'rsqrt')
ad.defjvp2(
    rsqrt_p,
    lambda g, ans, x, **kwargs: mul(g, div(mul(_const(x, -0.5), ans), x)),
)
mlir.register_lowering(rsqrt_p, partial(_nary_lower_hlo, hlo.rsqrt))
core.pp_eqn_rules[rsqrt_p] = _unary_with_accuracy_pp_rule

cbrt_p = standard_unop(_float, 'cbrt')
ad.defjvp2(
    cbrt_p,
    lambda g, ans, x, **kwargs: mul(
        g, mul(_const(x, 1 / 3), integer_pow(ans, -2))
    ),
)
mlir.register_lowering(cbrt_p, partial(_nary_lower_hlo, hlo.cbrt))
core.pp_eqn_rules[cbrt_p] = _unary_with_accuracy_pp_rule

square_p = standard_unop(_int | _float | _complex, 'square')

def _square_lower_hlo(ctx, x):
  if dtypes.issubdtype(ctx.avals_in[0].dtype, np.integer):
    return [hlo.multiply(x, x)]
  return [chlo.square(x)]

ad.defjvp2(square_p, lambda g, ans, x: mul(g, mul(_const(x, 2), x)))
mlir.register_lowering(square_p, _square_lower_hlo)

# one_minus_square_p computes 1 - x^2.
#
# Purpose:
# 1. Accuracy when |x| is close to 1 (evaluating 1 - x^2):
#    Evaluates (1 + x) * (1 - x) rather than 1 - x^2. When |x| is close to 1,
#    squaring x first produces a value near 1.0 whose lower significant bits
#    are rounded away before subtracting from 1.0, losing up to half of all
#    significant bits on hardware without vector FMA (such as TPU). Subtracting
#    1 - x first cancels the leading bits before multiplication, preserving
#    full floating-point precision across all hardware.
#
# 2. Accuracy when x is close to 0 (differentiating 1 - x^2):
#    If (1 + x) * (1 - x) were expressed directly using standard mul/add/sub
#    primitives, differentiating it via the product rule would produce
#    (1 - x) - (1 + x). For tiny |x| < machine epsilon (e.g., x = 1e-300 in
#    float64), both 1 - x and 1 + x round to 1.0, causing catastrophic
#    cancellation to 0.0 instead of -2x. Defining one_minus_square_p as a
#    primitive with JVP rule d/dx (1 - x^2) = -2x avoids this cancellation
#    when differentiating.
one_minus_square_p = standard_unop(_int | _float | _complex, 'one_minus_square')
ad.defjvp(one_minus_square_p, lambda g, x: mul(g, mul(_const(x, -2), x)))
mlir.register_lowering(
    one_minus_square_p,
    mlir.lower_fun(
        lambda x: mul(add(_one(x), x), sub(_one(x), x)),
        multiple_results=False,
    ),
)

def _polynomial_dtype_rule(*avals, **kwargs):
  return naryop_dtype_rule(input_dtype, [_num] * len(avals), 'polynomial', *avals, **kwargs)

polynomial_p = standard_primitive(
    partial(broadcasting_shape_rule, 'polynomial'),
    _polynomial_dtype_rule,
    'polynomial',
    sharding_rule=partial(broadcasting_sharding_rule, 'polynomial'),
    vma_rule=partial(core.standard_vma_rule, 'polynomial'),
    ur_rule=partial(nary_ur_rule, 'polynomial'),
)
batching.defbroadcasting(polynomial_p)

def _polynomial_jvp(primals, tangents, *, unroll=None):
  x, *coeffs = primals
  dot_x, *dot_coeffs = tangents
  kwargs = {} if unroll is None else {'unroll': unroll}
  y = polynomial_p.bind(x, *coeffs, **kwargs)
  y_aval = core.typeof(y)
  dot_y: Any = ad.Zero(y_aval.to_tangent_aval())

  if not isinstance(dot_x, ad.Zero):
    deriv_coeffs = [mul(_const(c, k), c) for k, c in enumerate(coeffs[1:], 1)]
    dy_dx = polynomial(x, deriv_coeffs, unroll=unroll)
    dot_y = mul(dot_x, dy_dx)

  if any(not isinstance(dc, ad.Zero) for dc in dot_coeffs):
    concrete_dot_coeffs = [
        _zeros(c) if isinstance(dc, ad.Zero) else dc
        for c, dc in zip(coeffs, dot_coeffs)
    ]
    dy_dc = polynomial(x, concrete_dot_coeffs, unroll=unroll)
    dot_y = dy_dc if isinstance(dot_y, ad.Zero) else add(dot_y, dy_dc)

  if not isinstance(dot_y, ad.Zero):
    dot_y = _maybe_broadcast(y_aval.shape, dot_y, y_aval.sharding)

  return y, dot_y

ad.primitive_jvps[polynomial_p] = _polynomial_jvp

def _polynomial_transpose(ct, x, *coeffs, unroll=None):
  del unroll
  assert not ad.is_undefined_primal(x)
  if isinstance(ct, ad.Zero):
    return [None] + [
        ad.Zero(c.aval) if ad.is_undefined_primal(c) else None
        for c in coeffs
    ]
  ct_bars = []
  xk_ct = ct
  for k, c in enumerate(coeffs):
    ct_bars.append(_unbroadcast(c.aval, xk_ct) if ad.is_undefined_primal(c) else None)
    if k + 1 < len(coeffs):
      xk_ct = mul(xk_ct, x)
  return [None] + ct_bars

ad.primitive_transposes[polynomial_p] = _polynomial_transpose

def polynomial_lower(x, *coeffs, unroll=None):
  unroll_threshold = 8 if unroll is None else unroll
  use_fmuladd = dtypes.issubdtype(typeof(x).dtype, np.floating)
  step = (
      (lambda acc, c: fmuladd(acc, x, c))
      if use_fmuladd
      else (lambda acc, c: add(mul(acc, x), c))
  )
  if len(coeffs) <= unroll_threshold:
    acc = coeffs[-1]
    for c in reversed(coeffs[:-1]):
      acc = step(acc, c)
    return acc
  from jax._src.lax import control_flow  # pytype: disable=import-error
  out_shape = broadcasting_shape_rule('polynomial', *(typeof(a) for a in (x, *coeffs)))
  out_sharding = broadcasting_sharding_rule('polynomial', *(typeof(a) for a in (x, *coeffs)))
  coeff_shape = broadcasting_shape_rule('polynomial', *(typeof(c) for c in coeffs))
  coeff_sharding = broadcasting_sharding_rule('polynomial', *(typeof(c) for c in coeffs))
  b_coeffs = [_maybe_broadcast(coeff_shape, c, coeff_sharding) for c in reversed(coeffs)]
  y, _ = control_flow.scan(
      lambda acc, c: (step(acc, c), None),
      full_like(x, 0, shape=out_shape, sharding=out_sharding),
      stack(b_coeffs, axis=0),
      unroll=unroll_threshold,
  )
  return y

mlir.register_lowering(
    polynomial_p,
    mlir.lower_fun(polynomial_lower, multiple_results=False))
core.collective_rules[polynomial_p] = _naryop_collective_rule

def _pow_dtype_rule(x, y):
  if (dtypes.issubdtype(x.dtype, np.inexact) and
      dtypes.issubdtype(y.dtype, np.integer)):
    return x.dtype
  if x.dtype == y.dtype:
    return x.dtype
  raise TypeError("the first argument to pow must have an inexact dtype (float "
                  "or complex), and the second argument must have an inexact or"
                  " integer dtype, and two inexact dtypes must match, but got "
                  f"{x.dtype} and {y.dtype} respectively.")
pow_p = naryop(_pow_dtype_rule, [_float | _complex, _int | _float | _complex],
               'pow', require_same_dtypes=False)

def _pow_jvp_lhs(g, ans, x, y):
  y_dtype = dtypes.dtype(y)
  result_dtype = dtypes.result_type(x, y)
  if result_dtype == bool:
    result_dtype = 'int32'
  x = convert_element_type(x, result_dtype)
  y = convert_element_type(y, result_dtype)
  if dtypes.issubdtype(y_dtype, np.integer):
    if x.shape != y.shape:
      shape = broadcast_shapes(x.shape, y.shape)
      sharding = broadcast_shardings(typeof(x), typeof(y))
      x = _maybe_broadcast(shape, x, sharding)
      y = _maybe_broadcast(shape, y, sharding)
    jac = select(eq(y, _const(y, 0)), _zeros(y),
                 mul(_replace_zero(y), pow(x, sub(y, _ones(y)))))
  else:
    jac = mul(y, pow(x, sub(y, _ones(y))))
  return mul(g, jac)

def _pow_jvp_rhs(g, ans, x, y):
  y_dtype = dtypes.dtype(y)
  assert dtypes.issubdtype(y_dtype, np.inexact)
  return convert_element_type(mul(g, mul(log(_replace_zero(x)), ans)), y_dtype)
ad.defjvp2(pow_p, _pow_jvp_lhs, _pow_jvp_rhs)

def _pow_lower(ctx, x, y):
  x_aval, y_aval = ctx.avals_in
  if x_aval.dtype != y_aval.dtype:
    out_aval, = ctx.avals_out
    y_aval = y_aval.update(dtype=out_aval.dtype)
    y = hlo.convert(mlir.aval_to_ir_type(ctx.module_context, y_aval), y)
    ctx = ctx.replace(avals_in=[x_aval, y_aval])
  return _nary_lower_hlo(hlo.power, ctx, x, y)
mlir.register_lowering(pow_p, _pow_lower)

def _integer_pow_dtype_rule(x, *, y):
  dtype = unop_dtype_rule(_identity, _int | _float | _complex, 'integer_pow', x)
  if y < 0 and dtypes.issubdtype(dtype, np.integer):
    raise TypeError("Integers cannot be raised to negative powers, got "
                    f"integer_pow({x}, {y})")
  return dtype

def _integer_pow_jvp(g, x, *, y):
  if y == 0:
    return _zeros(g)
  if y == 1:
    return g
  if y == 2:
    return mul(g, mul(_const(x, y), x))
  return mul(g, mul(_const(x, y), integer_pow(x, y - 1)))

def _integer_pow_layout_rule(out_aval, x, *, y):
  return x.layout

integer_pow_p = standard_primitive(
  _attrgetter('shape'), _integer_pow_dtype_rule, 'integer_pow',
  sharding_rule=_attrgetter('sharding'), vma_rule=lambda x, **_: x.mat.varying,
  layout_rule=_integer_pow_layout_rule)
batching.defvectorized(integer_pow_p)
ad.defjvp(integer_pow_p, _integer_pow_jvp)

def _integer_pow(x, *, y):
  # This should be kept in sync with the jax2tf translation rule.
  if y == 0:
    return full_like(x, 1)
  is_reciprocal = y < 0
  if is_reciprocal:
    y = -y
  acc: Array | None = None
  while y > 0:
    if y & 1:
      acc = x if acc is None else mul(acc, x)
    y >>= 1
    if y > 0:
      # We don't call square because it calls integer_pow.
      x = mul(x, x)
  assert acc is not None
  return div(full_like(acc, 1), acc) if is_reciprocal else acc


def _integer_pow_lowering(ctx, x, *, y):
  # These cases are subsumed by the general case, but it's faster to emit these
  # common cases directly.
  if y == 1:
    out = x
  elif y == 2:
    out = hlo.multiply(x, x)
  elif y == 3:
    out = hlo.multiply(hlo.multiply(x, x), x)
  elif y == -1:
    out = hlo.divide(mlir.full_like_aval(ctx, 1, ctx.avals_in[0]), x)
  else:
    lowering = mlir.lower_fun(_integer_pow, multiple_results=False)
    out, = lowering(ctx, x, y=y)
  aval_out, = ctx.avals_out
  return [mlir.lower_with_explicit_types(ctx, out, aval_out)]

mlir.register_lowering(
    integer_pow_p, _integer_pow_lowering)
core.collective_rules[integer_pow_p] = _unop_collective_rule

_replace_zero = lambda x: select(eq(x, _const(x, 0)), _ones(x), x)

not_p = standard_unop(_bool_or_int, 'not')
ad.defjvp_zero(not_p)
mlir.register_lowering(not_p, partial(_nary_lower_hlo, hlo.not_))

and_p = standard_naryop([_bool_or_int, _bool_or_int], 'and')
ad.defjvp_zero(and_p)
mlir.register_lowering(and_p, partial(_nary_lower_hlo, hlo.and_))

or_p = standard_naryop([_bool_or_int, _bool_or_int], 'or')
ad.defjvp_zero(or_p)
mlir.register_lowering(or_p, partial(_nary_lower_hlo, hlo.or_))

xor_p = standard_naryop([_bool_or_int, _bool_or_int], 'xor')
ad.defjvp_zero(xor_p)
mlir.register_lowering(xor_p, partial(_nary_lower_hlo, hlo.xor))

population_count_p = standard_unop(_int, 'population_count')
mlir.register_lowering(population_count_p, partial(_nary_lower_hlo, hlo.popcnt))

clz_p = standard_unop(_int, 'clz')
mlir.register_lowering(clz_p, partial(_nary_lower_hlo, hlo.count_leading_zeros))

def _add_jvp(primals, tangents):
  x, y = primals
  xdot, ydot = tangents
  primal_out = add(x, y)
  if type(xdot) is type(ydot) is ad_util.Zero:
    return primal_out, ad_util.p2tz(primal_out)
  if type(xdot) is ad_util.Zero:
    return (primal_out, _maybe_broadcast(primal_out.shape, ydot,
                                         typeof(primal_out).sharding))
  elif type(ydot) is ad_util.Zero:
    return (primal_out, _maybe_broadcast(primal_out.shape, xdot,
                                         typeof(primal_out).sharding))
  else:
    return primal_out, add(xdot, ydot)

def _add_transpose(t, x, y):
  # Morally the following assertion is true, but because we instantiate zeros in
  # some places (e.g. in custom_jvp) it may not always hold. For example, see
  # api_test.py's CustomJVPTest.test_jaxpr_zeros.
  # assert ad.is_undefined_primal(x) and ad.is_undefined_primal(y)
  x_aval = x.aval if ad.is_undefined_primal(x) else core.typeof(x).to_ct_aval()
  y_aval = y.aval if ad.is_undefined_primal(y) else core.typeof(y).to_ct_aval()
  if type(t) is ad_util.Zero:
    return [ad_util.Zero(x_aval), ad_util.Zero(y_aval)]
  else:
    return [_unbroadcast(x_aval, t), _unbroadcast(y_aval, t)]

def _add_ur_rule(name, u_kind, x, y):
  out_reduced = default_nary_reduced_rule(x, y)
  (x_ur, _), (y_ur, _) = getu(x, u_kind), getu(y, u_kind)
  if x_ur and y_ur:
    if x_ur != y_ur:
      raise core.ShardingTypeError(
          f'lhs and rhs to `{name}` must be unreduced along the same mesh axes.'
          f' Got lhs={x_ur}, rhs={y_ur}')
    out_unreduced = x_ur
  elif x_ur or y_ur:
    if x_ur and not y_ur:
      lhs_str, rhs_str = 'lhs', 'rhs'
    else:
      assert not x_ur and y_ur
      lhs_str, rhs_str = 'rhs', 'lhs'
    raise core.ShardingTypeError(
        f'{lhs_str} is unreduced while {rhs_str} is not. `{name}` operation does'
        ' not allow this because there will be implicit communication. Please'
        f' reduce {lhs_str} via `reshard` before calling `{name}`.')
  else:
    out_unreduced = frozenset()
  kind = u_kind if out_unreduced else None
  return out_unreduced, out_reduced, kind

add_p: Primitive = naryop(input_dtype, [_num, _num], 'add',
                          ur_rule=partial(_add_ur_rule, 'add', UnreducedKind.sum))
ad.primitive_jvps[add_p] = _add_jvp
ad.primitive_transposes[add_p] = _add_transpose
mlir.register_lowering(add_p, partial(_nary_lower_hlo, hlo.add))
lax_utils.register_unreduced_lojax(add_p)

def _sub_jvp(primals, tangents):
  x, y = primals
  xdot, ydot = tangents
  primal_out = sub(x, y)
  if type(xdot) is type(ydot) is ad_util.Zero:
    return primal_out, ad_util.p2tz(primal_out)
  if type(xdot) is ad_util.Zero:
    return (primal_out, _maybe_broadcast(primal_out.shape, neg(ydot),
                                         typeof(primal_out).sharding))
  elif type(ydot) is ad_util.Zero:
    return (primal_out, _maybe_broadcast(primal_out.shape, xdot,
                                         typeof(primal_out).sharding))
  else:
    return primal_out, sub(xdot, ydot)

def _sub_transpose(t, x, y):
  # Morally the following assertion is true, but see the comment in add_p's
  # transpose rule.
  # assert ad.is_undefined_primal(x) and ad.is_undefined_primal(y)
  x_aval = x.aval if ad.is_undefined_primal(x) else core.typeof(x).to_ct_aval()
  y_aval = y.aval if ad.is_undefined_primal(y) else core.typeof(y).to_ct_aval()
  if type(t) is ad_util.Zero:
    return [ad_util.Zero(x_aval), ad_util.Zero(y_aval)]
  else:
    return [_unbroadcast(x_aval, t), _unbroadcast(y_aval, neg(t))]

sub_p = standard_naryop([_num, _num], 'sub',
                        ur_rule=partial(_add_ur_rule, 'sub', UnreducedKind.sum))
ad.primitive_jvps[sub_p] = _sub_jvp
ad.primitive_transposes[sub_p] = _sub_transpose
mlir.register_lowering(sub_p, partial(_nary_lower_hlo, hlo.subtract))
lax_utils.register_unreduced_lojax(sub_p)

def _mul_ur_rule(x, y, *, out_dtype=None):
  del out_dtype  # unused
  out_reduced = default_nary_reduced_rule(x, y)
  (x_ur, _), (y_ur, _) = getu(x), getu(y)
  if x_ur and y_ur:
    raise core.ShardingTypeError(
          'lhs and rhs to `mul` cannot be unreduced since mul is bilinear. '
          f'Got lhs={x_ur}, rhs={y_ur}')
  elif x_ur and not y_ur:
    if x_ur != getr(y):
      raise core.ShardingTypeError(
          'RHS should be reduced along the same axes LHS is unreduced on. Got'
          f' lhs={x} and rhs={y}')
    out_unreduced = x_ur
  elif not x_ur and y_ur:
    if getr(x) != y_ur:
      raise core.ShardingTypeError(
          'LHS should be reduced along the same axes RHS is unreduced on. Got'
          f' lhs={x} and rhs={y}')
    out_unreduced = y_ur
  else:
    assert not x_ur and not y_ur
    out_unreduced = frozenset()
  if out_unreduced:
    assert out_reduced == out_unreduced
    out_reduced = frozenset()  # if both are equal, set difference is empty.
  kind = UnreducedKind.sum if out_unreduced else None
  return out_unreduced, out_reduced, kind


def _binary_with_out_dtype_pp_rule(eqn, context, settings):
  params = dict(eqn.params)
  if params['out_dtype'] is None:
    del params['out_dtype']  # don't show trivial case
  return core._pp_eqn(eqn.replace(params=params), context, settings)


mul_p = standard_naryop([_num, _num], 'mul', ur_rule=_mul_ur_rule)
ad.defjvp(mul_p,
          lambda xdot, x, y, **kwargs: mul(xdot, y, **kwargs),
          lambda ydot, x, y, **kwargs: mul(x, ydot, **kwargs))
def _mul_transpose_left(ct, x, y, *, out_dtype):
  g = mul(ct, y, out_dtype=None if out_dtype is None else x.aval.dtype)
  return _unbroadcast(x.aval, g)
def _mul_transpose_right(ct, x, y, *, out_dtype):
  g = mul(x, ct, out_dtype=None if out_dtype is None else y.aval.dtype)
  return _unbroadcast(y.aval, g)
ad.defbilinear(mul_p, _mul_transpose_left, _mul_transpose_right)
mlir.register_lowering(mul_p, partial(_nary_lower_hlo, hlo.multiply))
core.pp_eqn_rules[mul_p] = _binary_with_out_dtype_pp_rule
lax_utils.register_unreduced_lojax(mul_p)


def _mulhi_u64_hlo(ctx, lhs, rhs, u64_aval):
  c32 = mlir.full_like_aval(ctx, np.uint64(32), u64_aval)
  mask_lo = mlir.full_like_aval(ctx, np.uint64(0xFFFFFFFF), u64_aval)
  a_hi = hlo.shift_right_logical(lhs, c32)
  b_hi = hlo.shift_right_logical(rhs, c32)
  a_lo = hlo.and_(lhs, mask_lo)
  b_lo = hlo.and_(rhs, mask_lo)
  p0 = hlo.multiply(a_lo, b_lo)
  p1 = hlo.multiply(a_lo, b_hi)
  p2 = hlo.multiply(a_hi, b_lo)
  p3 = hlo.multiply(a_hi, b_hi)
  mid1 = hlo.add(p1, hlo.shift_right_logical(p0, c32))
  mid2 = hlo.add(p2, hlo.and_(mid1, mask_lo))
  return hlo.add(
      hlo.add(p3, hlo.shift_right_logical(mid1, c32)),
      hlo.shift_right_logical(mid2, c32),
  )


def _mulhi_lower(ctx, x, y):
  if not ctx.is_forward_compat():
    return _nary_lower_hlo(chlo.mulhi, ctx, x, y)
  aval_out, = ctx.avals_out
  dtype = aval_out.dtype
  nbits = dtypes.iinfo(dtype).bits
  is_signed = dtypes.issubdtype(dtype, np.signedinteger)
  out_type = mlir.aval_to_ir_type(ctx.module_context, aval_out)
  if nbits < 64:
    widen_bits = _max(nbits * 2, 8)
    widen_dtype = np.dtype(f"{'i' if is_signed else 'u'}{widen_bits // 8}")
    widen_aval = core.ShapedArray(aval_out.shape, widen_dtype)
    widen_type = mlir.aval_to_ir_type(ctx.module_context, widen_aval)
    shift_op = (
        hlo.shift_right_arithmetic if is_signed else hlo.shift_right_logical
    )

    def _mulhi_narrow(lhs, rhs):
      shift = mlir.full_like_aval(ctx, nbits, widen_aval)
      prod = hlo.multiply(
          hlo.convert(widen_type, lhs), hlo.convert(widen_type, rhs)
      )
      return hlo.convert(out_type, shift_op(prod, shift))

    return _nary_lower_hlo(_mulhi_narrow, ctx, x, y)

  u64_aval = core.ShapedArray(aval_out.shape, np.dtype(np.uint64))
  u64_type = mlir.aval_to_ir_type(ctx.module_context, u64_aval)
  if not is_signed:
    return _nary_lower_hlo(
        lambda a, b: _mulhi_u64_hlo(ctx, a, b, u64_aval), ctx, x, y
    )

  s64_aval = core.ShapedArray(aval_out.shape, np.dtype(np.int64))

  def _mulhi_s64(lhs, rhs):
    zero_s64 = mlir.full_like_aval(ctx, np.int64(0), s64_aval)
    zero_u64 = mlir.full_like_aval(ctx, np.uint64(0), u64_aval)
    u_lhs = hlo.convert(u64_type, lhs)
    u_rhs = hlo.convert(u64_type, rhs)
    hi = _mulhi_u64_hlo(ctx, u_lhs, u_rhs, u64_aval)
    hi = hlo.subtract(
        hi,
        hlo.select(mlir.compare_hlo(lhs, zero_s64, 'LT'), u_rhs, zero_u64),
    )
    hi = hlo.subtract(
        hi,
        hlo.select(mlir.compare_hlo(rhs, zero_s64, 'LT'), u_lhs, zero_u64),
    )
    return hlo.convert(out_type, hi)

  return _nary_lower_hlo(_mulhi_s64, ctx, x, y)


mulhi_p = naryop(input_dtype, [{np.integer}, {np.integer}], 'mulhi')
dispatch.simple_impl(mulhi_p)
ad.defjvp_zero(mulhi_p)
mlir.register_lowering(mulhi_p, _mulhi_lower)


def _fma_jvp(prim, primals, tangents):
  a, b, c = primals
  adot, bdot, cdot = tangents
  primal_out = prim.bind(a, b, c)
  op = fma if prim is fma_p else fmuladd
  acc = cdot
  if type(bdot) is not ad_util.Zero:
    acc = mul(a, bdot) if type(acc) is ad_util.Zero else op(a, bdot, acc)
  if type(adot) is not ad_util.Zero:
    acc = mul(adot, b) if type(acc) is ad_util.Zero else op(adot, b, acc)
  if type(acc) is ad_util.Zero:
    return primal_out, ad_util.p2tz(primal_out)
  return primal_out, _maybe_broadcast(
      primal_out.shape, acc, typeof(primal_out).sharding)


def _fma_transpose(ct, a, b, c):
  assert not (ad.is_undefined_primal(a) and ad.is_undefined_primal(b))
  if type(ct) is ad_util.Zero:
    return [
        ad_util.Zero(x.aval) if ad.is_undefined_primal(x) else None
        for x in (a, b, c)
    ]
  ct_a = _unbroadcast(a.aval, mul(ct, b)) if ad.is_undefined_primal(a) else None
  ct_b = _unbroadcast(b.aval, mul(a, ct)) if ad.is_undefined_primal(b) else None
  ct_c = _unbroadcast(c.aval, ct) if ad.is_undefined_primal(c) else None
  return [ct_a, ct_b, ct_c]


def _fma_lower(ctx, a, b, c):
  return _nary_lower_hlo(hlo.fma, ctx, a, b, c)


fma_p = standard_naryop([_float, _float, _float], 'fma')
ad.primitive_jvps[fma_p] = partial(_fma_jvp, fma_p)
ad.primitive_transposes[fma_p] = _fma_transpose
mlir.register_lowering(fma_p, _fma_lower)


def _muladd_hlo(x, y, z):
  return hlo.add(hlo.multiply(x, y), z)


def _fmuladd_lower(ctx, a, b, c, *, native_dtypes):
  if ctx.is_forward_compat():
    return _nary_lower_hlo(_muladd_hlo, ctx, a, b, c)
  aval_out, = ctx.avals_out
  if aval_out.dtype in native_dtypes:
    return _nary_lower_hlo(hlo.fma, ctx, a, b, c)
  f32_type = mlir.aval_to_ir_type(
      ctx.module_context, aval_out.update(dtype=np.dtype(np.float32))
  )
  out_type = mlir.aval_to_ir_type(ctx.module_context, aval_out)
  return _nary_lower_hlo(
      lambda x, y, z: hlo.convert(
          out_type,
          hlo.fma(
              hlo.convert(f32_type, x),
              hlo.convert(f32_type, y),
              hlo.convert(f32_type, z),
          ),
      ),
      ctx,
      a,
      b,
      c,
  )


fmuladd_p = standard_naryop([_float, _float, _float], 'fmuladd')
ad.primitive_jvps[fmuladd_p] = partial(_fma_jvp, fmuladd_p)
ad.primitive_transposes[fmuladd_p] = _fma_transpose
mlir.register_lowering(
    fmuladd_p,
    partial(
        _fmuladd_lower,
        native_dtypes=(np.dtype(np.float32), np.dtype(np.float64)),
    ),
)
for _gpu_platform in ('cuda', 'rocm'):
  mlir.register_lowering(
      fmuladd_p,
      partial(
          _fmuladd_lower,
          native_dtypes=(
              np.dtype(np.float16),
              np.dtype(np.float32),
              np.dtype(np.float64),
          ),
      ),
      platform=_gpu_platform,
  )
mlir.register_lowering(
    fmuladd_p,
    partial(_nary_lower_hlo, _muladd_hlo),
    platform='tpu',
)


def _div_transpose_rule(cotangent, x, y):
  assert ad.is_undefined_primal(x)
  if ad.is_undefined_primal(y):
    raise RuntimeError("nonlinear div can't be transposed")
  if type(cotangent) is ad_util.Zero:
    return [ad_util.Zero(x.aval), None]
  else:
    return [_unbroadcast(x.aval, div(cotangent, y)), None]

def _div_ur_rule(x, y):
  out_reduced = default_nary_reduced_rule(x, y)
  (x_ur, _), (y_ur, _) = getu(x), getu(y)
  if y_ur:
    raise ValueError(
        f'The denominator cannot be unreduced passed to `div`. Got {y=}')
  if x_ur and x_ur != getr(y):
    raise ValueError(
        'Denominator should be reduced along the same axes numerator is'
        f' unreduced on. Got {x=}, {y=}')
  out_unreduced = x_ur
  if out_unreduced:
    assert out_reduced == out_unreduced, (out_reduced, out_unreduced)
    out_reduced = frozenset()  # if both are equal, set difference is empty.
  kind = UnreducedKind.sum if out_unreduced else None
  return out_unreduced, out_reduced, kind

def _div_jvp(primals, tangents):
  # Writing d(x / y) = (dx - q * dy) / y with q = x / y shares a single tangent
  # division across dx and dy (in both JVP and VJP) and avoids squaring y, which
  # would overflow for |y| > sqrt(maxfloat) or underflow for |y| < sqrt(min).
  x, y = primals
  xdot, ydot = tangents
  q = div(x, y)
  if type(xdot) is type(ydot) is ad_util.Zero:
    return q, ad_util.p2tz(q)
  if type(ydot) is ad_util.Zero:
    return q, div(xdot, y)
  if type(xdot) is ad_util.Zero:
    # Divide at y.shape before broadcasting with q (and after reducing in VJP).
    return q, mul(q, neg(div(ydot, y)))
  return q, div(sub(xdot, mul(q, ydot)), y)

div_p = standard_naryop([_num, _num], 'div', ur_rule=_div_ur_rule)
ad.primitive_jvps[div_p] = _div_jvp
ad.primitive_transposes[div_p] = _div_transpose_rule
mlir.register_lowering(div_p, partial(_nary_lower_hlo, hlo.divide))
lax_utils.register_unreduced_lojax(div_p)

rem_p = standard_naryop([_int | _float, _int | _float], 'rem')
ad.defjvp(
    rem_p,
    lambda g, x, y: _maybe_broadcast(
        broadcast_shapes(np.shape(x), np.shape(y)), g,
        broadcast_shardings(typeof(x), typeof(y))),
    lambda g, x, y: mul(neg(g), mul(sign(div(x, y)), floor(abs(div(x, y))))))
mlir.register_lowering(rem_p, partial(_nary_lower_hlo, hlo.remainder))

max_p: core.Primitive = standard_naryop(
    [_any, _any], 'max', ur_rule=partial(_add_ur_rule, 'max', UnreducedKind.max))
ad.defjvp(max_p,
          lambda g, x, y: mul(g, _balanced_cmp(x, y)),
          lambda g, x, y: mul(g, _balanced_cmp(y, x)))
mlir.register_lowering(max_p, partial(_nary_lower_hlo, mlir.max_hlo))
lax_utils.register_unreduced_lojax(max_p)

min_p: core.Primitive = standard_naryop(
    [_any, _any], 'min', ur_rule=partial(_add_ur_rule, 'min', UnreducedKind.min))
ad.defjvp(min_p,
          lambda g, x, y: mul(g, _balanced_cmp(y, x)),
          lambda g, x, y: mul(g, _balanced_cmp(x, y)))
mlir.register_lowering(min_p, partial(_nary_lower_hlo, mlir.min_hlo))
lax_utils.register_unreduced_lojax(min_p)

shift_left_p = standard_naryop([_int, _int], 'shift_left')
ad.defjvp_zero(shift_left_p)
mlir.register_lowering(shift_left_p, partial(_nary_lower_hlo, hlo.shift_left))

shift_right_arithmetic_p = standard_naryop([_int, _int], 'shift_right_arithmetic')
ad.defjvp_zero(shift_right_arithmetic_p)
mlir.register_lowering(shift_right_arithmetic_p,
                       partial(_nary_lower_hlo, hlo.shift_right_arithmetic))

shift_right_logical_p = standard_naryop([_int, _int], 'shift_right_logical')
ad.defjvp_zero(shift_right_logical_p)
mlir.register_lowering(shift_right_logical_p,
                       partial(_nary_lower_hlo, hlo.shift_right_logical))

def _opaque_comparison_hlo(direction, reduction_op, identity, ctx,
                           avals_in, aval_out, x, y):
  aval_x, aval_y = avals_in
  base_aval_x = core.physical_aval(aval_x)
  base_aval_y = core.physical_aval(aval_y)
  base_aval_out = core.ShapedArray(base_aval_x.shape, aval_out.dtype)  # pyrefly: ignore[missing-attribute]
  reduce_axes = tuple(range(aval_out.ndim, base_aval_out.ndim))
  res, = mlir.delegate_lowering(
      ctx, partial(_compare_lower_hlo, direction, False),
      x, y, avals_in=[base_aval_x, base_aval_y], avals_out=[base_aval_out])
  return mlir.delegate_lowering(
      ctx, partial(_unary_reduce_lower, reduction_op, identity,
                   axes=reduce_axes),
      res, avals_in=[base_aval_out], avals_out=[aval_out])

_opaque_eq_hlo = partial(
    _opaque_comparison_hlo, 'EQ', hlo.AndOp, _get_bitwise_and_identity)
_opaque_ne_hlo = partial(
    _opaque_comparison_hlo, 'NE', hlo.OrOp, _get_bitwise_or_identity)

def _compare_lower_hlo_opaque(direction: str, ctx, avals_in, aval_out, x, y):
  broadcast_avals_in = tuple(
      core.ShapedArray(aval_out.shape, aval.dtype) for aval in avals_in)
  if direction == 'EQ':
    return _opaque_eq_hlo(ctx, broadcast_avals_in, aval_out, x, y)
  elif direction == 'NE':
    return _opaque_ne_hlo(ctx, broadcast_avals_in, aval_out, x, y)
  else:
    raise NotImplementedError(
        f"HLO comparison {direction} for extended dtype {avals_in[0].dtype}")


def _compare_lower_hlo(direction: str, total_order: bool, ctx, x, y):
  avals_in, (aval_out,) = ctx.avals_in, ctx.avals_out
  x_dtype = avals_in[0].dtype
  x, y = mlir.multi_broadcast_in_dim(ctx, (x, y), avals_in, aval_out.shape,
                                     aval_out.sharding)
  if dtypes.issubdtype(x_dtype, dtypes.extended):
    assert not total_order
    return _compare_lower_hlo_opaque(direction, ctx, avals_in, aval_out, x, y)
  if dtypes.issubdtype(x_dtype, np.inexact):
    compare_type = "TOTALORDER" if total_order else "FLOAT"
  elif dtypes.issubdtype(x_dtype, np.signedinteger):
    compare_type = "SIGNED"
  else:
    compare_type = "UNSIGNED"
  return [mlir.compare_hlo(x, y, direction, compare_type)]

eq_p = naryop(_fixed_dtype(np.bool_), [_any, _any], 'eq', allow_extended_dtype=True)
ad.defjvp_zero(eq_p)
mlir.register_lowering(eq_p, partial(_compare_lower_hlo, "EQ", False))

ne_p = naryop(_fixed_dtype(np.bool_), [_any, _any], 'ne', allow_extended_dtype=True)
ad.defjvp_zero(ne_p)
mlir.register_lowering(ne_p, partial(_compare_lower_hlo, "NE", False))

ge_p = naryop(_fixed_dtype(np.bool_), [_ordered, _ordered], 'ge')
ad.defjvp_zero(ge_p)
mlir.register_lowering(ge_p, partial(_compare_lower_hlo, "GE", False))

gt_p = naryop(_fixed_dtype(np.bool_), [_ordered, _ordered], 'gt')
ad.defjvp_zero(gt_p)
mlir.register_lowering(gt_p, partial(_compare_lower_hlo, "GT", False))

le_p = naryop(_fixed_dtype(np.bool_), [_ordered, _ordered], 'le')
ad.defjvp_zero(le_p)
mlir.register_lowering(le_p, partial(_compare_lower_hlo, "LE", False))

lt_p = naryop(_fixed_dtype(np.bool_), [_ordered, _ordered], 'lt')
ad.defjvp_zero(lt_p)
mlir.register_lowering(lt_p, partial(_compare_lower_hlo, "LT", False))

eq_to_p = naryop(_fixed_dtype(np.bool_), [_any, _any], 'eq_to')
ad.defjvp_zero(eq_to_p)
mlir.register_lowering(eq_to_p, partial(_compare_lower_hlo, "EQ", True))

le_to_p = naryop(_fixed_dtype(np.bool_), [_ordered, _ordered], 'le_to')
ad.defjvp_zero(le_to_p)
mlir.register_lowering(le_to_p, partial(_compare_lower_hlo, "LE", True))

lt_to_p = naryop(_fixed_dtype(np.bool_), [_ordered, _ordered], 'lt_to')
ad.defjvp_zero(lt_to_p)
mlir.register_lowering(lt_to_p, partial(_compare_lower_hlo, "LT", True))


def _convert_element_type_shape_rule(operand, *, new_dtype, weak_type,
                                     sharding):
  return operand.shape

def _convert_element_type_sharding_rule(operand, *, new_dtype, weak_type,
                                        sharding):
  if sharding is None:
    return operand.sharding
  if sharding._is_concrete:
    if isinstance(sharding, NamedSharding):
      out_s = NamedSharding(sharding.mesh.abstract_mesh, sharding.spec)
    else:
      out_s = core.get_cur_mesh_sharding()
  else:
    out_s = sharding
  if isinstance(out_s, NamedSharding):
    lax_utils._check_no_collectives_dim_change(
        'convert_element_type',
        operand.sharding.spec.partitions, out_s.spec.partitions)
  return out_s

def _convert_element_type_unreduced_rule(operand, sharding):
  op_u, op_kind = getu(operand, None)
  if sharding is not None:
    if not isinstance(sharding, NamedSharding):
      return op_u, op_kind
    if (sharding.mesh.explicit_axes and
        sharding.mesh.are_all_axes_explicit_or_manual):
      assert not operand.mat.unreduced
      if operand.sharding.spec.unreduced:
        if operand.sharding.spec.unreduced != sharding.spec.unreduced:
          raise ValueError(
              'sharding passed to convert_element_type must be unreduced over'
              f' the same mesh axes as operand. Got sharding: {sharding.spec}'
              f' and operand type: {operand.str_short(True)}')
        if operand.sharding.spec.unreduced_kind != sharding.spec.unreduced_kind:
          raise ValueError(
              'sharding passed to convert_element_type must have the same'
              f' unreduced_kind as operand. Got sharding: {sharding.spec}'
              f' and operand type: {operand.str_short(True)}')
      elif (sharding.spec.unreduced and
            sharding.spec.unreduced_kind is not UnreducedKind.sum):
        raise ValueError(
            '`sharding` passed to `convert_element_type` can only contain'
            f' unreduced of kind `sum` when operand is not unreduced.'
            f' Got sharding={sharding}')
      return sharding.spec.unreduced, sharding.spec.unreduced_kind
  return op_u, op_kind

def _convert_element_type_reduced_rule(operand, sharding):
  if (sharding is not None and isinstance(sharding, NamedSharding) and
      sharding.mesh.explicit_axes and
      sharding.mesh.are_all_axes_explicit_or_manual):
    assert not operand.mat.reduced
    return sharding.spec.reduced
  return getr(operand)

def _convert_element_type_ur_rule(operand, *, new_dtype, weak_type, sharding):
  out_unreduced, kind = _convert_element_type_unreduced_rule(operand, sharding)
  out_reduced = _convert_element_type_reduced_rule(operand, sharding)
  return out_unreduced, out_reduced, kind

def _convert_element_type_dtype_rule(operand, *, new_dtype, weak_type,
                                     sharding):
  return new_dtype

def _convert_element_type_weak_type_rule(operand, *, new_dtype, weak_type,
                                         sharding):
  return weak_type

def _convert_element_type_layout_rule(out_aval, operand, *, new_dtype, weak_type,
                                      sharding):
  if not operand.ndim:
    return operand.layout
  if operand.layout.tiling:
    raise NotImplementedError()
  return operand.layout

def _convert_element_type_transpose_rule(ct, operand, *, new_dtype, weak_type,
                                         sharding):
  assert ad.is_undefined_primal(operand)
  old_dtype = operand.aval.dtype
  old_weak_type = dtypes.is_weakly_typed(operand)
  if type(ct) is ad_util.Zero:
    return [ad_util.Zero(operand.aval)]
  elif core.primal_dtype_to_tangent_dtype(old_dtype) == dtypes.float0:
    return [ad_util.Zero(operand.aval.update(dtype=dtypes.float0, weak_type=False))]
  else:
    out = convert_element_type_p.bind(
        ct, new_dtype=old_dtype, weak_type=old_weak_type,
        sharding=operand.aval.sharding)
    return [out]

def _convert_element_type_jvp_rule(tangent, primal_result, operand, *,
                                   new_dtype, weak_type, sharding):
  new_tangent_dtype = core.primal_dtype_to_tangent_dtype(new_dtype)
  if new_tangent_dtype == dtypes.float0:
    return ad_util.p2tz(primal_result)
  else:
    return convert_element_type_p.bind(tangent, new_dtype=new_tangent_dtype,
                                       weak_type=weak_type, sharding=sharding)

_foldable_types = {
    literals.TypedNdArray,
    np.ndarray,
    *dtypes.python_scalar_types,
    *literals.typed_scalar_types,
}

def _convert_elt_type_folding_rule(consts, params, out_avals):
  # We constant-fold convert_element_types applied to constants if those
  # constants are Python builtin numeric types or numpy.ndarrays (so as not
  # to perform any device operations when constant-folding) and if the output
  # type can be faithfully represented by a Python builtin numeric type or
  # numpy.ndarray. If those conditions are met, we output a numpy.ndarray
  # constant if the output type is not weak, and if the output type is weak then
  # we output a Python builtin numeric type.
  # TODO(mattjj): allow constant-folding CPU-backed JAX arrays
  c, = consts
  out_aval, = out_avals
  new_dtype = params['new_dtype']
  if (type(c) in _foldable_types and isinstance(out_aval, ShapedArray)
      and not out_aval.shape
      and not dtypes.issubdtype(new_dtype, dtypes.extended)):
    out = np.asarray(c)
    if (dtypes.issubdtype(out.dtype, np.complexfloating) and
        not dtypes.issubdtype(new_dtype, np.complexfloating)):
      out = out.real
    out = out.astype(new_dtype)
    return [literals.TypedNdArray(out, aval=out_aval)]
  return None

def _convert_elt_type_fwd_rule(eqn):
  t, = eqn.invars
  aval = t.aval
  if (aval.dtype == eqn.params['new_dtype'] and
      aval.weak_type == eqn.params['weak_type'] and
      not dtypes.issubdtype(aval.dtype, dtypes.extended) and
      (eqn.params['sharding'] is None or eqn.params['sharding'] == aval.sharding)):
    return [0], None
  else:
    return [None], eqn

def _convert_elt_type_pp_rule(eqn, context, settings):
  params = dict(eqn.params)
  params.pop('sharding', None)  # implied by let binder type
  return core._pp_eqn(eqn.replace(params=params), context, settings)

convert_element_type_p = standard_primitive(
    _convert_element_type_shape_rule, _convert_element_type_dtype_rule,
    'convert_element_type', weak_type_rule=_convert_element_type_weak_type_rule,
    sharding_rule=_convert_element_type_sharding_rule,
    vma_rule=partial(core.standard_vma_rule, 'convert_element_type'),
    ur_rule=_convert_element_type_ur_rule,
    layout_rule=_convert_element_type_layout_rule)

# TODO(dougalm): I'm overriding bind_with_trace here because that's the closest thing to
# the old "custom bind" but it might not be the best way to do this.
def _convert_element_type_bind_with_trace(trace, args, avals, params):
  sharding = params['sharding']
  operand = core.Primitive.bind_with_trace(convert_element_type_p, trace, args,
                                           avals, params)
  if sharding is not None and sharding._is_concrete:
    with core.set_current_trace(trace):
      operand = pjit.with_sharding_constraint(operand, sharding)
  return operand
convert_element_type_p.def_bind_with_trace(_convert_element_type_bind_with_trace)

convert_element_type_p.def_impl(partial(dispatch.apply_primitive, convert_element_type_p))
ad.defjvp2(convert_element_type_p, _convert_element_type_jvp_rule)
ad.primitive_transposes[convert_element_type_p] = _convert_element_type_transpose_rule

def _convert_element_type_batching_rule(
    axis_data, batched_args, batch_dims, *, new_dtype, weak_type, sharding):
  operand, = batched_args
  operand_bdim, = batch_dims
  if operand_bdim is not None:
    if sharding is not None:
      sharding = batching.get_sharding_for_vmap(axis_data, sharding, operand_bdim)
    new_params = dict(new_dtype=new_dtype, weak_type=weak_type, sharding=sharding)
    return convert_element_type_p.bind(operand, **new_params), operand_bdim
  else:
    out = convert_element_type_p.bind(operand, new_dtype=new_dtype,
                                      weak_type=weak_type, sharding=sharding)
    return out, None
batching.fancy_primitive_batchers[convert_element_type_p] = _convert_element_type_batching_rule

pe.const_fold_rules[convert_element_type_p] = _convert_elt_type_folding_rule
pe.forwarding_rules[convert_element_type_p] = _convert_elt_type_fwd_rule
core.pp_eqn_rules[convert_element_type_p] = _convert_elt_type_pp_rule

def _real_dtype(dtype): return dtypes.finfo(dtype).dtype

def _convert_element_type_lower(ctx, operand, *, new_dtype, weak_type,
                                sharding):
  aval_in, = ctx.avals_in
  aval_out, = ctx.avals_out
  if (dtypes.issubdtype(aval_in.dtype, np.complexfloating) and
      not dtypes.issubdtype(new_dtype, np.complexfloating)):
    operand = hlo.real(operand)
    aval_in = aval_in.update(dtype=_real_dtype(aval_in.dtype))
  out = mlir.convert_hlo(ctx, operand, aval_in, aval_out)
  return [mlir.lower_with_explicit_types(ctx, out, aval_out)]

def _convert_element_type_collective_rule(in_avals, out_avals, **params):
  # TODO(rdyro): Support `convert_element_type` with a resharding `sharding`.
  (in_aval,), (out_aval,) = in_avals, out_avals
  if in_aval.sharding != out_aval.sharding:
    raise NotImplementedError
  return core.PartitioningRule(per_shard_params={'sharding': None})

mlir.register_lowering(
    convert_element_type_p, _convert_element_type_lower)
core.collective_rules[convert_element_type_p] = (
    _convert_element_type_collective_rule)
lax_utils.register_unreduced_lojax(convert_element_type_p, 'sharding')


stage_p.def_abstract_eval(
    partial(standard_abstract_eval, stage_p,
            lambda x: x.shape,
            lambda x: x.dtype,
            lambda aval: aval.weak_type,
            lambda x: x.sharding,
            lambda x: x.mat.varying,
            lambda x: (getu(x)[0], getr(x)),
            None))

def _stage_impl(x):
  # eval() must return Arrays, but the value being staged might be, e.g., a
  # literal constant.
  if not isinstance(x, core.Array):
    return dispatch.apply_primitive(stage_p, x)
  return x

stage_p.def_impl(_stage_impl)
batching.defvectorized(stage_p)
ad.deflinear2(stage_p, lambda ct, _: [ct])
mlir.register_lowering(stage_p, lambda ctx, operand: [operand])
core.noop_partition_primitives.add(stage_p)
pe.const_fold_rules[stage_p] = lambda consts, params, out_avals: consts

def _stage_bind_with_trace(trace, args, avals, params):
  return trace.stage_value(args[0])

stage_p.def_bind_with_trace(_stage_bind_with_trace)


def _to_edtype_abstract_eval(x, *, edtype):
  assert (isinstance(edtype, dtypes.ExtendedDType) and
          not isinstance(x.dtype, dtypes.ExtendedDType))
  # For backward compatibility, if the edtype rules have a `convert_to` method,
  # use that rather than looking for an `allow_conversion: bool` attribute.
  if not isinstance(x, ShapedArray):
    raise TypeError("can only convert to an extended dtype on an array type,"
                    f"but got {type(x)}")
  if convert_to := getattr(edtype._rules, 'convert_to', None):
    allow_conversion = convert_to(x.dtype, edtype)
  else:
    allow_conversion = edtype._rules.allow_conversion
  if not allow_conversion:
    raise ValueError(
        f"Cannot convert_element_type from {dtype_to_string(x.dtype)} "
        f"to {dtype_to_string(edtype)}")
  rep_aval = core.physical_element_aval(edtype)
  assert tuple(rep_aval.sharding.spec) == (None,) * rep_aval.ndim
  if x.dtype != rep_aval.dtype:
    raise ValueError(
        "can only convert to extended dtype from its representation dtype, "
        f"but tried to convert from {dtype_to_string(x.dtype)} to "
        f"{dtype_to_string(edtype)} which doesn't match the representation type "
        f"{dtype_to_string(rep_aval.dtype)}.")
  if x.ndim < rep_aval.ndim:
    raise ValueError(
        "can only convert to extended dtype from an array of its "
        f"representation type, but the extended dtype {dtype_to_string(edtype)}"
        f" has a representation shape {rep_aval.shape} (rank {rep_aval.ndim}) "
        f"while the given representation array has shape {x.shape} (rank "
        f"{x.ndim} < {rep_aval.ndim}).")
  n = x.ndim - rep_aval.ndim
  shape_prefix, shape_suffix = x.shape[:n], x.shape[n:]
  if shape_suffix != rep_aval.shape:
    raise ValueError(
        "can only convert to extended dtype from an array of its "
        f"representation type, but the extended dtype {dtype_to_string(edtype)}"
        f" has a representation shape {rep_aval.shape} while the given "
        f"representation array has shape {x.shape}, so the shape suffix "
        f"does not match: given {shape_suffix} but required {rep_aval.shape}.")
  if isinstance(x, ShapedArray):
    spec_prefix, spec_suffix = x.sharding.spec[:n], x.sharding.spec[n:]
    if tuple(spec_suffix) != (None,) * len(spec_suffix):
      raise ValueError(
          "can only convert to extended dtype from an array with trailing "
          "axes that are not explicitly sharded, but tried to convert from "
          f"{x.str_short(short_dtypes=True)} to an extended dtype with element "
          f"shape {rep_aval.shape}")
    out_aval = x.update(shape=shape_prefix, dtype=edtype,
                        sharding=x.sharding.update(spec=spec_prefix))
    out_layout = lax_utils.call_layout_rule(
        to_edtype_p, None, [x], [out_aval], edtype=edtype)
    return out_aval.update(layout=out_layout)
  else:
    assert False  # unreachable, see isinstance check above

to_edtype_p = Primitive('to_edtype')
to_edtype_p.def_impl(partial(dispatch.apply_primitive, to_edtype_p))
to_edtype_p.def_abstract_eval(_to_edtype_abstract_eval)
ad.defjvp(to_edtype_p,
          lambda t, x, edtype:
          convert_element_type(t, core.primal_dtype_to_tangent_dtype(edtype)))
ad.primitive_transposes[to_edtype_p] = \
    lambda ct, x, edtype: [from_edtype_p.bind(ct, dtype=x.aval.dtype)]
batching.defvectorized(to_edtype_p)
mlir.register_lowering(
    to_edtype_p, lambda _, x, **__: [x])
core.collective_rules[to_edtype_p] = (
    lambda *_, **__: core.PartitioningRule())


def _from_edtype_abstract_eval(x, *, dtype):
  assert (isinstance(x.dtype, dtypes.ExtendedDType) and
          not isinstance(dtype, dtypes.ExtendedDType))
  if not isinstance(x, ShapedArray):
    raise TypeError("can only convert from an extended dtype on an array type,"
                    f"but got {type(x)}")
  if convert_from := getattr(x.dtype._rules, 'convert_from', None):
    allow_conversion = convert_from(x.dtype, dtype)
  else:
    allow_conversion = x.dtype._rules.allow_conversion
  if not allow_conversion:
    raise ValueError(
        f"Cannot convert_element_type from {dtype_to_string(x.dtype)} "
        f"to {dtype_to_string(dtype)}")
  rep_aval = core.physical_element_aval(x.dtype)
  assert tuple(rep_aval.sharding.spec) == (None,) * rep_aval.ndim
  if rep_aval.dtype != dtype:
    raise ValueError(
        "can only convert from extended dtype to its representation dtype, "
        f"but tried to convert from {dtype_to_string(x.dtype)} to "
        f"{dtype_to_string(dtype)} which doesn't match the representation type "
        f"{dtype_to_string(rep_aval.dtype)}.")
  if isinstance(x, ShapedArray):
    out_aval = x.update(shape=(*x.shape, *rep_aval.shape), dtype=dtype)
    out_layout = lax_utils.call_layout_rule(
        from_edtype_p, None, [x], [out_aval], dtype=dtype)
    return out_aval.update(layout=out_layout)
  else:
    assert False  # unreachable, see isinstance check above

from_edtype_p = Primitive('from_edtype')
from_edtype_p.def_impl(partial(dispatch.apply_primitive, from_edtype_p))
from_edtype_p.def_abstract_eval(_from_edtype_abstract_eval)
ad.defjvp(from_edtype_p,
          lambda t, x, dtype:
          convert_element_type(t, core.primal_dtype_to_tangent_dtype(dtype)))
ad.primitive_transposes[from_edtype_p] = \
    lambda ct, x, dtype: [to_edtype_p.bind(ct, edtype=x.dtype)]
batching.defvectorized(from_edtype_p)
mlir.register_lowering(
    from_edtype_p, lambda _, x, **__: [x])
core.collective_rules[from_edtype_p] = (
    lambda *_, **__: core.PartitioningRule())


def _bitcast_convert_type_shape_rule(operand, *, new_dtype):
  old_dtype = operand.dtype

  old_nbits = dtypes.itemsize_bits(old_dtype)
  new_nbits = dtypes.itemsize_bits(new_dtype)

  if old_nbits == new_nbits:
    return operand.shape
  elif old_nbits > new_nbits:
    return (*operand.shape, old_nbits // new_nbits)
  else:
    dim_size = operand.shape[-1] if operand.shape else 1
    if dim_size * old_nbits != new_nbits:
      raise ValueError(
        f"Attempting to convert array of shape {operand.shape} "
        f"from {old_dtype} of size {old_nbits} bits "
        f"to {new_dtype} of size {new_nbits}, bits "
        f"but {dim_size} * {old_nbits} != {new_nbits}")
    return operand.shape[:-1]

def _bitcast_convert_type_sharding_rule(operand, *, new_dtype):
  old_dtype = operand.dtype

  old_nbits = dtypes.itemsize_bits(old_dtype)
  new_nbits = dtypes.itemsize_bits(new_dtype)

  if old_nbits == new_nbits:
    return operand.sharding
  elif old_nbits > new_nbits:
    return operand.sharding.update(spec=(*operand.sharding.spec, None))
  else:
    return operand.sharding.update(spec=operand.sharding.spec[:-1])

def _bitcast_convert_type_dtype_rule(operand, *, new_dtype):
  old_dtype = operand.dtype
  if (dtypes.issubdtype(old_dtype, np.bool_) or
      dtypes.issubdtype(old_dtype, np.complexfloating) or
      dtypes.issubdtype(new_dtype, np.bool_) or
      dtypes.issubdtype(new_dtype, np.complexfloating)):
    if old_dtype != new_dtype:
      raise TypeError("lax.bitcast_convert_type does not support bool or complex values "
                      "unless the operand and destination types match. "
                      f"Got operand dtype={old_dtype}, {new_dtype=}. "
                      "Consider using the arr.view() method instead.")
  return new_dtype

bitcast_convert_type_p = standard_primitive(
    _bitcast_convert_type_shape_rule, _bitcast_convert_type_dtype_rule,
    'bitcast_convert_type', weak_type_rule=_strip_weak_type,
    sharding_rule=_bitcast_convert_type_sharding_rule,
    vma_rule=partial(core.standard_vma_rule, 'bitcast_convert_type'))
ad.defjvp_zero(bitcast_convert_type_p)
batching.defvectorized(bitcast_convert_type_p)

def _bitcast_convert_type_lower(ctx, operand, *, new_dtype):
  aval_out, = ctx.avals_out
  out_type = mlir.aval_to_ir_type(ctx.module_context, aval_out)
  out = hlo.bitcast_convert(out_type, operand)
  return [mlir.lower_with_sharding_in_types(ctx, out, aval_out)]

def _bitcast_convert_type_collective_rule(in_avals, out_avals, *, new_dtype):
  del out_avals
  in_aval, = in_avals
  # Widening consumes the trailing dim, which requires an all-gather if sharded.
  if (dtypes.itemsize_bits(in_aval.dtype) < dtypes.itemsize_bits(new_dtype) and
      in_aval.sharding.spec.partitions[-1] is not None):
    raise NotImplementedError
  return core.PartitioningRule()

mlir.register_lowering(
    bitcast_convert_type_p, _bitcast_convert_type_lower)
core.collective_rules[bitcast_convert_type_p] = (
    _bitcast_convert_type_collective_rule)


def _validate_preferred_element_type(input_dtype, preferred_element_type):
  if (dtypes.issubdtype(input_dtype, np.integer) and
      dtypes.issubdtype(preferred_element_type, np.floating)):
    # Special-case integer->float multiply. This is allowed, and also allows
    # different signedness between input and output.
    pass
  else:
    allowed_types = (np.integer, np.floating, np.complexfloating)
    if any(dtypes.issubdtype(input_dtype, t) and not
           dtypes.issubdtype(preferred_element_type, t) for t in allowed_types):
      raise TypeError("Input type is incompatible with "
                      "`preferred_element_type`. The compatible combinations "
                      "of (input_type, preferred_element_type) are "
                      "(integral, integral), (integral, floating), "
                      "(floating, floating), (complex, complex.")
    if (dtypes.issubdtype(input_dtype, np.signedinteger) and
        not dtypes.issubdtype(preferred_element_type, np.signedinteger)):
      raise TypeError("`preferred_element_type` must have the same signedness "
                      "as the original type.")
  input_bitwidth = np.dtype(input_dtype).itemsize
  preferred_bitwidth = np.dtype(preferred_element_type).itemsize
  if preferred_bitwidth < input_bitwidth:
    raise TypeError("`preferred_element_type` must not be narrower than the "
                    "original type.")


def _dot_general_shape_rule(lhs, rhs, *, dimension_numbers, precision,
                            preferred_element_type: DTypeLike | None,
                            out_sharding, reduction_order=None):
  if out_sharding is not None and not isinstance(out_sharding, NamedSharding):
    raise NotImplementedError
  (lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch) = _from_maybe_ragged(dimension_numbers)
  if not all(np.all(np.greater_equal(d, 0)) and np.all(np.less(d, lhs.ndim))
             for d in (lhs_contracting, lhs_batch)):
    msg = ("dot_general requires lhs dimension numbers to be nonnegative and "
           "less than the number of axes of the lhs value, got "
           f"lhs_batch of {lhs_batch} and lhs_contracting of {lhs_contracting} "
           f"for lhs of rank {lhs.ndim}")
    raise TypeError(msg)
  if not all(np.all(np.greater_equal(d, 0)) and np.all(np.less(d, rhs.ndim))
             for d in (rhs_contracting, rhs_batch)):
    msg = ("dot_general requires rhs dimension numbers to be nonnegative and "
           "less than the number of axes of the rhs value, got "
           f"rhs_batch of {rhs_batch} and rhs_contracting of {rhs_contracting} "
           f"for rhs of rank {rhs.ndim}")
    raise TypeError(msg)
  if len(lhs_batch) != len(rhs_batch):
    msg = ("dot_general requires equal numbers of lhs_batch and rhs_batch "
           "dimensions, got lhs_batch {} and rhs_batch {}.")
    raise TypeError(msg.format(lhs_batch, rhs_batch))
  lhs_contracting_set, lhs_batch_set = set(lhs_contracting), set(lhs_batch)
  rhs_contracting_set, rhs_batch_set = set(rhs_contracting), set(rhs_batch)
  if len(lhs_batch_set) != len(lhs_batch):
    msg = ("dot_general requires lhs batch dimensions to be distinct, got "
           f"lhs_batch {lhs_batch}.")
    raise TypeError(msg)
  if len(rhs_batch_set) != len(rhs_batch):
    msg = ("dot_general requires rhs batch dimensions to be distinct, got "
           f"rhs_batch {rhs_batch}.")
    raise TypeError(msg)
  if len(lhs_contracting_set) != len(lhs_contracting):
    msg = ("dot_general requires lhs contracting dimensions to be distinct, "
           f"got lhs_contracting {lhs_contracting}.")
    raise TypeError(msg)
  if len(rhs_contracting_set) != len(rhs_contracting):
    msg = ("dot_general requires rhs contracting dimensions to be distinct, "
           f"got rhs_contracting {rhs_contracting}.")
    raise TypeError(msg)
  if lhs_contracting_set & lhs_batch_set:
    msg = ("dot_general requires lhs batch dimensions to be disjoint from "
           "contracting dimensions, got lhs_batch {} and lhs_contracting {}.")
    raise TypeError(msg.format(lhs_batch, lhs_contracting))
  if rhs_contracting_set & rhs_batch_set:
    msg = ("dot_general requires rhs batch dimensions to be disjoint from "
           "contracting dimensions, got rhs_batch {} and rhs_contracting {}.")
    raise TypeError(msg.format(rhs_batch, rhs_contracting))
  lhs_batch_shape = tuple(lhs.shape[i] for i in lhs_batch)
  rhs_batch_shape = tuple(rhs.shape[i] for i in rhs_batch)
  if not core.definitely_equal_shape(lhs_batch_shape, rhs_batch_shape):
    msg = ("dot_general requires lhs batch dimensions and rhs batch dimensions "
           "to have the same shape, got {} and {}.")
    raise TypeError(msg.format(lhs_batch_shape, rhs_batch_shape))
  lhs_contracting_shape = tuple(lhs.shape[i] for i in lhs_contracting)
  rhs_contracting_shape = tuple(rhs.shape[i] for i in rhs_contracting)
  if not core.definitely_equal_shape(lhs_contracting_shape, rhs_contracting_shape):
    msg = ("dot_general requires contracting dimensions to have the same "
           "shape, got {} and {}.")
    raise TypeError(msg.format(lhs_contracting_shape, rhs_contracting_shape))

  return _dot_general_shape_computation(lhs.shape, rhs.shape, dimension_numbers)

def _dot_general_shape_computation(lhs_shape, rhs_shape, dimension_numbers):
  (lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch) = _from_maybe_ragged(dimension_numbers)
  batch_shape = tuple(lhs_shape[i] for i in lhs_batch)
  lhs_contract_or_batch = tuple(sorted(tuple(lhs_contracting) + tuple(lhs_batch)))
  lhs_tensored_shape = tuple_delete(lhs_shape, lhs_contract_or_batch)
  rhs_group = ()
  if isinstance(dimension_numbers, RaggedDotDimensionNumbers):
    rhs_group = tuple(dimension_numbers.rhs_group_dimensions)
  rhs_contract_or_batch_or_group = tuple(
      sorted(tuple(rhs_contracting) + tuple(rhs_batch) + rhs_group)
  )
  rhs_tensored_shape = tuple_delete(rhs_shape, rhs_contract_or_batch_or_group)
  return batch_shape + lhs_tensored_shape + rhs_tensored_shape

def _dot_general_sharding_rule(lhs, rhs, *, dimension_numbers, precision,
                               preferred_element_type: DTypeLike | None,
                               out_sharding, reduction_order=None):
  if (not lhs.sharding.mesh.empty and not rhs.sharding.mesh.empty and
      lhs.sharding.mesh != rhs.sharding.mesh):
    raise core.ShardingTypeError(
        'Mesh of both lhs and rhs should match. Got lhs:'
        f' {lhs.sharding.mesh} and rhs: {rhs.sharding.mesh}')

  (lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch) = dimension_numbers
  lhs_contracting_spec = tuple(lhs.sharding.spec.partitions[i]
                               for i in lhs_contracting)
  rhs_contracting_spec = tuple(rhs.sharding.spec.partitions[i]
                               for i in rhs_contracting)
  del reduction_order
  if out_sharding is not None:
    assert isinstance(out_sharding, NamedSharding)
    if forbidden_axes := config.no_collectives.value:
      lhs_out_parts = _dot_general_sharding_computation(
          lhs.sharding.spec, rhs.sharding.spec, dimension_numbers)
      rhs_out_parts = _dot_general_sharding_computation(
          lhs.sharding.spec, rhs.sharding.spec, dimension_numbers,
          use_rhs_batch=True)
      contract_axes = set(flatten_spec_no_none(
          lhs_contracting_spec + rhs_contracting_spec))
      for r in forbidden_axes:
        if r in contract_axes and r not in out_sharding.spec.unreduced:
          raise core.ForbiddenCollectiveError(
              f"Collective across axis '{r}' is forbidden by `no_collectives`,"
              f" but `dot_general` contracts over axis '{r}' without marking"
              " it unreduced in the output."
          )
      lax_utils._check_no_collectives_dim_change(
          'dot_general', lhs_out_parts, out_sharding.spec.partitions)
      lax_utils._check_no_collectives_dim_change(
          'dot_general', rhs_out_parts, out_sharding.spec.partitions)
    return out_sharding

  lhs_batch_spec = tuple(lhs.sharding.spec.partitions[i] for i in lhs_batch)
  rhs_batch_spec = tuple(rhs.sharding.spec.partitions[i] for i in rhs_batch)

  for l, r in zip(lhs_batch_spec, rhs_batch_spec):
    if l != r:
      raise core.ShardingTypeError(
          "dot_general requires lhs batch dimensions and rhs batch dimensions "
          f"to have the same sharding, got {lhs_batch_spec} and "
          f"{rhs_batch_spec}.")
  for l, r in zip(lhs_contracting_spec, rhs_contracting_spec):
    if l is not None and r is not None:
      raise core.ShardingTypeError(
          'Contracting dimensions are sharded and it is ambiguous how the'
          ' output should be sharded. Please specify the output sharding via'
          ' the `out_sharding` parameter.'
          f' Got {lhs_contracting_spec=} and {rhs_contracting_spec=}')

  if lhs.sharding.mesh.empty and not rhs.sharding.mesh.empty:
    mesh = rhs.sharding.mesh
  else:
    mesh = lhs.sharding.mesh
  out_parts = _dot_general_sharding_computation(
      lhs.sharding.spec, rhs.sharding.spec, dimension_numbers)
  return NamedSharding(mesh, P(*out_parts))

def _dot_general_sharding_computation(
    lhs_spec, rhs_spec, dimension_numbers, use_rhs_batch: bool = False):
  (lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch) = dimension_numbers
  batch_spec = (tuple(rhs_spec.partitions[i] for i in rhs_batch)
                if use_rhs_batch else
                tuple(lhs_spec.partitions[i] for i in lhs_batch))
  lhs_contract_or_batch = tuple(sorted(tuple(lhs_contracting) + tuple(lhs_batch)))
  lhs_tensored_spec = tuple_delete(lhs_spec.partitions, lhs_contract_or_batch)
  rhs_contract_or_batch = tuple(sorted(tuple(rhs_contracting) + tuple(rhs_batch)))
  rhs_tensored_spec = tuple_delete(rhs_spec.partitions, rhs_contract_or_batch)
  return batch_spec + lhs_tensored_spec + rhs_tensored_spec


def _dot_general_unreduced_rule(lhs, rhs, dimension_numbers, out_sharding):
  if getu(lhs)[0] or getu(rhs)[0]:
    raise core.ShardingTypeError(
        f'lhs or rhs passed to dot_general cannot be unreduced. Got {lhs=} and'
        f' {rhs=}')
  if out_sharding is not None and out_sharding.spec.unreduced:  # Explicit mode
    (lhs_contracting, rhs_contracting), _ = dimension_numbers
    lhs_contracting_spec = tuple(lhs.sharding.spec.partitions[i]
                                 for i in lhs_contracting)
    rhs_contracting_spec = tuple(rhs.sharding.spec.partitions[i]
                                 for i in rhs_contracting)
    if lhs_contracting_spec != rhs_contracting_spec:
      raise core.ShardingTypeError(
          'lhs and rhs contracting dims should be sharded identically when'
          ' out_sharding provided to dot_general mentions unreduced_axes.'
          f' Got {lhs_contracting_spec=}, {rhs_contracting_spec=}')
    flat_spec = flatten_spec_no_none(lhs_contracting_spec)
    if out_sharding.spec.unreduced != frozenset(flat_spec):
      raise core.ShardingTypeError(
          "out_sharding's unreduced axes should be equal to the contracting"
          f' specs. Got unreduced axes={out_sharding.spec.unreduced} and'
          f' contracting spec={lhs_contracting_spec}')
    out_u, out_k = out_sharding.spec.unreduced, out_sharding.spec.unreduced_kind
    if out_k is not None and out_k is not UnreducedKind.sum:
      raise ValueError(
          '`out_sharding` passed to `dot_general` can only contain'
          f' unreduced of kind `sum`. Got {out_sharding=}')
    return out_u, out_k
  return frozenset(), None

def _dot_general_ur_rule(lhs, rhs, *, dimension_numbers, out_sharding, **kwargs):
  out_unreduced, kind = _dot_general_unreduced_rule(lhs, rhs, dimension_numbers,
                                                    out_sharding)
  # TODO(yashkatariya): Propagate reduced and make checks like nary_reduced_rule
  return out_unreduced, frozenset(), kind

def tuple_delete(tup, idx):
  idx_ = set(idx)
  return tuple(tup[i] for i in range(len(tup)) if i not in idx_)


def _dot_general_dtype_rule(lhs, rhs, *, dimension_numbers, precision,
                            preferred_element_type: DTypeLike | None,
                            out_sharding, name: str = 'lax.dot_general',
                            reduction_order=None):
  if out_sharding is not None and not isinstance(out_sharding, NamedSharding):
    raise NotImplementedError
  del dimension_numbers, reduction_order  # unused
  # We're mostly matching XLA's logic here, namely in shape_inference.cc and
  # primitive_util.h's HigherPrecisionType, e.g.
  # https://github.com/openxla/xla/blob/ea3a841768d0dcf192e5820c9b25c34c73f2226a/xla/primitive_util.h#L329
  def type_properties(dt):
    c = _real_dtype(dt) if dtypes.issubdtype(dt, np.complexfloating) else dt
    return (dtypes.issubdtype(dt, np.complexfloating),
            dtypes.finfo(c).maxexp if dtypes.issubdtype(c, np.floating) else -1,
            dtypes.finfo(c).nmant  if dtypes.issubdtype(c, np.floating) else -1,
            _bit_width(c),
            not dtypes.issubdtype(c, np.unsignedinteger))
  lhs_prop, rhs_prop = type_properties(lhs.dtype), type_properties(rhs.dtype)
  if lhs_prop > rhs_prop:
    result_dtype = lhs.dtype
  elif rhs_prop > lhs_prop:
    result_dtype = rhs.dtype
  else:
    if lhs.dtype != rhs.dtype:
      raise TypeError(f'{name} argument type error: {lhs.dtype}, {rhs.dtype}')
    result_dtype = lhs.dtype
  has_algorithm = isinstance(precision, (DotAlgorithm, DotAlgorithmPreset))
  return _maybe_upcast(result_dtype, preferred_element_type,
                       check_bit_width=not has_algorithm)

def _bit_width(d):
  if dtypes.issubdtype(d, np.inexact): return dtypes.finfo(d).bits
  elif dtypes.issubdtype(d, np.integer): return dtypes.iinfo(d).bits
  elif d == np.dtype('bool'): return 1
  else: assert False, d  # should be unreachable, open an issue!

# TODO(jakevdp): Deduplicate with `_validate_preferred_element_type` once the
# `jax-lax-dot-general-preferred-element-type` deprecation period is over.
def _validate_dot_preferred_element_type(result_dtype, preferred_element_type):
  if (dtypes.issubdtype(result_dtype, np.signedinteger) and
      dtypes.issubdtype(preferred_element_type, np.unsignedinteger)):
    deprecations.warn(
        'jax-lax-dot-general-preferred-element-type',
        "Signed input type is incompatible with unsigned "
        f"`preferred_element_type`, got ({result_dtype}, "
        f"{preferred_element_type}).",
        stacklevel=2,
        error_class=TypeError,
    )
    return
  if ((dtypes.issubdtype(result_dtype, np.integer) and
       not (dtypes.issubdtype(preferred_element_type, np.integer) or
            dtypes.issubdtype(preferred_element_type, np.floating))) or
      (dtypes.issubdtype(result_dtype, np.floating) and
       not dtypes.issubdtype(preferred_element_type, np.floating)) or
      (dtypes.issubdtype(result_dtype, np.complexfloating) and
       not dtypes.issubdtype(preferred_element_type, np.complexfloating))):
    deprecations.warn(
        'jax-lax-dot-general-preferred-element-type',
        "Input type is incompatible with `preferred_element_type`. The "
        "compatible combinations of (input_type, preferred_element_type) are "
        "(integral, integral), (integral, floating), (floating, floating), "
        f"(complex, complex), got ({result_dtype}, {preferred_element_type}).",
        stacklevel=2,
        error_class=TypeError,
    )

def _maybe_upcast(result_dtype, preferred_element_type, check_bit_width):
  # replicates the logic in shape_inference.cc's MaybeUpcast
  if (preferred_element_type is None or
      result_dtype == preferred_element_type):
    return result_dtype
  if (check_bit_width and not dtypes.issubdtype(result_dtype, np.floating) and
      _bit_width(preferred_element_type) < _bit_width(result_dtype)):
    raise TypeError("`preferred_element_type` must not be narrower than the "
                    "original type, got preferred_element_type of "
                    f"{preferred_element_type} for result type of "
                    f"{result_dtype}.")
  _validate_dot_preferred_element_type(result_dtype, preferred_element_type)
  return preferred_element_type

def _dot_general_transpose_lhs(g, x, y, *, dimension_numbers, precision,
                               preferred_element_type: DTypeLike | None,
                               out_sharding, swap_ans=False, reduction_order=None):
  (x_contract, y_contract), (x_batch, y_batch) = dimension_numbers
  x_ndim = x.aval.ndim
  x_kept = remaining(range(x_ndim), x_contract, x_batch)
  y_kept = remaining(range(np.ndim(y)), y_contract, y_batch)
  if swap_ans:
    ans_batch, ans_y, _ = ranges_like(x_batch, y_kept, x_kept)
  else:
    ans_batch, _, ans_y = ranges_like(x_batch, x_kept, y_kept)
  dims = ((ans_y, y_kept), (ans_batch, y_batch))
  x_contract_sorted_by_y = list(np.take(x_contract, np.argsort(y_contract)))
  unsorted_axes = list(x_batch) + x_kept + x_contract_sorted_by_y
  out_axes = np.argsort(unsorted_axes)
  xs = x.aval.sharding
  inverse_spec = tuple(xs.spec.partitions[o] for o in unsorted_axes)
  ds = xs.update(spec=xs.spec.update(partitions=inverse_spec))
  if ds.mesh.empty:
    ds = core.get_cur_mesh_sharding(P(*[None] * x.aval.ndim))
  dot_general_out = dot_general(g, y, dims, precision=precision,
                                preferred_element_type=preferred_element_type,
                                out_sharding=ds)
  x_bar = transpose(dot_general_out, tuple(out_axes))
  if x_bar.dtype != x.aval.dtype:
    x_bar = _convert_element_type(x_bar, x.aval.dtype, x.aval.weak_type,
                                  warn_on_complex_to_real_cast=False)
  return x_bar

def _dot_general_transpose_rhs(g, x, y, *, dimension_numbers, precision,
                               preferred_element_type: DTypeLike | None,
                               out_sharding, reduction_order=None):
  (x_contract, y_contract), (x_batch, y_batch) = dimension_numbers
  swapped_dimension_numbers = ((y_contract, x_contract), (y_batch, x_batch))
  return _dot_general_transpose_lhs(
    g, y, x, dimension_numbers=swapped_dimension_numbers,
    precision=_swap_precision(precision),
    preferred_element_type=preferred_element_type, out_sharding=out_sharding,
    swap_ans=True)


def _dot_batch_rule(
    unpack_args,
    unpack_dims,
    invoke_prim,
    axis_data,
    batched_args,
    batch_dims,
    *,
    dimension_numbers,
    out_sharding,
    precision,
    preferred_element_type: DTypeLike | None,
    reduction_order=None, **_,
):
  lhs, rhs = unpack_args(batched_args)
  lbd, rbd = unpack_dims(batch_dims)
  if lbd is None and rbd is None:
    out = invoke_prim(lhs, rhs, dimension_numbers, precision=precision,
                      preferred_element_type=preferred_element_type,
                      out_sharding=out_sharding,
                      **_reduction_order_kw(reduction_order))
    return out, None
  new_dimension_numbers, result_stack_dim = _dot_general_batch_dim_nums(
      (np.ndim(lhs), np.ndim(rhs)), (lbd, rbd),
      dimension_numbers)

  lhs_shape = np.shape(lhs)
  rhs_shape = np.shape(rhs)
  result_shape = _dot_general_shape_computation(lhs_shape, rhs_shape, new_dimension_numbers)
  result_batch_dim = canonicalize_axis(result_stack_dim, len(result_shape))

  if out_sharding is not None:
    out_sharding = batching.get_sharding_for_vmap(
        axis_data, out_sharding, result_batch_dim)
  shifted = reduction_order_lib.shift_order_for_vmap(
      reduction_order, result_batch_dim, len(result_shape) - 1)

  batched_out = invoke_prim(
      lhs,
      rhs,
      new_dimension_numbers,
      precision=precision,
      preferred_element_type=preferred_element_type,
      out_sharding=out_sharding, **_reduction_order_kw(shifted),
  )
  return batched_out, result_batch_dim


def _dot_general_batch_dim_nums(ndims, batch_dims, dimension_numbers):
  # There are three kinds of dimensions in a dot_general:
  # - contraction dimensions appear in lhs and rhs but not the result
  # - batch dimensions appear in lhs, rhs, and result
  # - tensor product dimensions appear in the result and one of lhs or rhs
  # The dimensions of the result are ordered as
  # - Batch dimensions
  #   - Q: In what order?  The order of appearance in lhs, rhs, or
  #     dimension_numbers?
  # - Tensor dimensions from the LHS
  # - Tensor dimensions from the RHS
  lhs_ndim, rhs_ndim = ndims
  # lbd and rbd are "batch" dimensions in the sense of dimensions being
  # vmapped, not to be confused with "batch" dimensions in the sense of
  # explicitly present dimensions that this dot_general is zipping together.
  lbd, rbd = batch_dims
  assert lbd is not None or rbd is not None
  (lhs_contract, rhs_contract), (lhs_batch, rhs_batch) = _from_maybe_ragged(dimension_numbers)

  is_ragged_dot = isinstance(dimension_numbers, RaggedDotDimensionNumbers)
  def bump_dims(dims, b):
    return tuple(np.add(dims, np.greater_equal(dims, b)))

  if type(lbd) is type(rbd) is int:
    # The vmapped dimensions become an additional batch dimension in the
    # batched dot_general, which we arbitrarily put first.
    lhs_batch = (lbd,) + bump_dims(lhs_batch, lbd)
    rhs_batch = (rbd,) + bump_dims(rhs_batch, rbd)
    lhs_contract = bump_dims(lhs_contract, lbd)
    rhs_contract = bump_dims(rhs_contract, rbd)
    result_batch_dim = 0
  elif (type(lbd) is int and rbd is None):
    # The left vmapped dimension becomes an additional tensor dimension in the
    # batched dot_general.
    lhs_tensor = [d for d in range(lhs_ndim)
                  if d not in lhs_batch and d not in lhs_contract]
    result_batch_dim = len(lhs_batch) + int(sum(np.less(lhs_tensor, lbd)))
    lhs_batch = bump_dims(lhs_batch, lbd)
    lhs_contract = bump_dims(lhs_contract, lbd)
  elif (type(rbd) is int and lbd is None):
    # The right vmapped dimension becomes an additional tensor dimension in the
    # batched dot_general.
    rhs_tensor = list(
        remaining(
            range(rhs_ndim),
            rhs_batch,
            rhs_contract,
            dimension_numbers.rhs_group_dimensions if is_ragged_dot else [],
        )
    )
    result_batch_dim = (lhs_ndim - len(lhs_contract) +
                        int(sum(np.less(rhs_tensor, rbd))))
    rhs_batch = bump_dims(rhs_batch, rbd)
    rhs_contract = bump_dims(rhs_contract, rbd)
  else:
    # We wouldn't be here if we didn't have at least one vmapped dimension.
    assert False

  new_dimension_numbers = ((lhs_contract, rhs_contract), (lhs_batch, rhs_batch))
  if is_ragged_dot:
    new_dimension_numbers = RaggedDotDimensionNumbers(
        dot_dimension_numbers=new_dimension_numbers,
        lhs_ragged_dimensions=bump_dims(
            dimension_numbers.lhs_ragged_dimensions, lbd
        ),
        rhs_group_dimensions=bump_dims(
            dimension_numbers.rhs_group_dimensions, rbd
        ),
    )
  return new_dimension_numbers, result_batch_dim

def _dot_general_pp_rule(eqn, context, settings) -> pp.Doc:
  # * suppress printing precision or preferred_element_type when None.
  # * print dimension_numbers as list-of-lists to be shorter.
  printed_params = {k: v for k, v in eqn.params.items() if v is not None}
  (lhs_cont, rhs_cont), (lhs_batch, rhs_batch) = eqn.params['dimension_numbers']
  printed_params['dimension_numbers'] = (
      (list(lhs_cont), list(rhs_cont)), (list(lhs_batch), list(rhs_batch)))
  printed_params.pop('out_sharding', None)  # implied by the let binder type
  return core._pp_eqn(eqn.replace(params=printed_params), context, settings)


def _dot_general_layout_rule(out_aval, lhs, rhs, *, dimension_numbers, **kwargs):
  (lhs_contract, rhs_contract), (lhs_batch, rhs_batch) = dimension_numbers
  lhs_m2m = lhs.layout.major_to_minor
  rhs_m2m = rhs.layout.major_to_minor

  num_batch = len(lhs_batch)
  if set(lhs_m2m[:num_batch]) != set(lhs_batch):
    raise ValueError(
        f'dot_general requires lhs batch dims {lhs_batch} to be most major in'
        f' lhs layout, got {lhs.layout}')
  if set(rhs_m2m[:num_batch]) != set(rhs_batch):
    raise ValueError(
        f'dot_general requires rhs batch dims {rhs_batch} to be most major in'
        f' rhs layout, got {rhs.layout}')

  lhs_batch_order = tuple(lhs_batch.index(d) for d in lhs_m2m[:num_batch])
  rhs_batch_order = tuple(rhs_batch.index(d) for d in rhs_m2m[:num_batch])
  if lhs_batch_order != rhs_batch_order:
    raise ValueError(
        'dot_general requires lhs and rhs batch dimensions to have the same'
        f' relative layout order, got {lhs.layout} and {rhs.layout}')

  lhs_cont_order = tuple(lhs_contract.index(d)
                         for d in lhs_m2m if d in lhs_contract)
  rhs_cont_order = tuple(rhs_contract.index(d)
                         for d in rhs_m2m if d in rhs_contract)
  if lhs_cont_order != rhs_cont_order:
    raise ValueError(
        'dot_general requires lhs and rhs contracting dimensions to have the'
        f' same relative layout order, got {lhs.layout} and {rhs.layout}')

  lhs_tensor = [d for d in range(lhs.ndim)
                if d not in lhs_contract and d not in lhs_batch]
  rhs_tensor = [d for d in range(rhs.ndim)
                if d not in rhs_contract and d not in rhs_batch]

  if lhs_tensor and lhs_contract:
    if not (len({lhs_m2m[-2], lhs_m2m[-1]} & set(lhs_tensor)) == 1 and
            len({lhs_m2m[-2], lhs_m2m[-1]} & set(lhs_contract)) == 1):
      raise ValueError(
          'dot_general requires the 2 minor-most dims of lhs to be one'
          f' non-contracting and one contracting dim, got {lhs.layout}')
  if rhs_tensor and rhs_contract:
    if not (len({rhs_m2m[-2], rhs_m2m[-1]} & set(rhs_tensor)) == 1 and
            len({rhs_m2m[-2], rhs_m2m[-1]} & set(rhs_contract)) == 1):
      raise ValueError(
          'dot_general requires the 2 minor-most dims of rhs to be one'
          f' non-contracting and one contracting dim, got {rhs.layout}')

  lhs_tensor_to_out = {d: num_batch + i for i, d in enumerate(lhs_tensor)}
  rhs_tensor_to_out = {d: num_batch + len(lhs_tensor) + i
                       for i, d in enumerate(rhs_tensor)}

  out_batch_m2m = lhs_batch_order
  out_lhs_tensor_m2m = tuple(lhs_tensor_to_out[d] for d in lhs_m2m
                             if d in lhs_tensor_to_out)
  out_rhs_tensor_m2m = tuple(rhs_tensor_to_out[d] for d in rhs_m2m
                             if d in rhs_tensor_to_out)

  out_m2m = (out_batch_m2m + out_lhs_tensor_m2m[:-1] + out_rhs_tensor_m2m[:-1]
             + out_lhs_tensor_m2m[-1:] + out_rhs_tensor_m2m[-1:])
  tiling = lhs.layout.tiling if lhs.layout.tiling == rhs.layout.tiling else None
  sub_byte = (lhs.layout.sub_byte_element_size_in_bits
              if lhs.layout.sub_byte_element_size_in_bits == rhs.layout.sub_byte_element_size_in_bits
              else 0)
  return Layout(out_m2m, tiling=tiling, sub_byte_element_size_in_bits=sub_byte)


dot_general_p = standard_primitive(
    _dot_general_shape_rule,
    _dot_general_dtype_rule,
    'dot_general',
    sharding_rule=_dot_general_sharding_rule,
    vma_rule=partial(core.standard_vma_rule, 'dot_general'),
    ur_rule=_dot_general_ur_rule,
    layout_rule=_dot_general_layout_rule,
)


def _dot_general_is_high(*avals, out_sharding=None, **__):
  return out_sharding is not None and bool(out_sharding.spec.unreduced)
dot_general_p.is_high = _dot_general_is_high  # type: ignore[method-assign]


def _dot_general_to_lojax(lhs, rhs, *, dimension_numbers, precision,
                          preferred_element_type, out_sharding,
                          reduction_order=None):
  from jax._src import shard_map  # pyrefly: ignore[missing-import]
  assert out_sharding.spec.unreduced
  lhs_aval, rhs_aval = core.typeof(lhs), core.typeof(rhs)
  out_aval, _ = dot_general_p.abstract_eval(
      lhs_aval, rhs_aval, dimension_numbers=dimension_numbers,
      precision=precision, preferred_element_type=preferred_element_type,
      out_sharding=out_sharding)
  lo_lhs, = lhs_aval.lower_val(lhs)
  lo_rhs, = rhs_aval.lower_val(rhs)

  u_axes = core.order_wrt_mesh(
      out_aval.sharding.mesh, out_aval.sharding.spec.unreduced)
  out_specs = P(*u_axes, *(None,) * out_aval.ndim)

  def _local_dot(l, r):
    out = dot(
        l, r, dimension_numbers=dimension_numbers, precision=precision,
        preferred_element_type=preferred_element_type,
        out_sharding=P(*out_sharding.spec.partitions),
        reduction_order=reduction_order)
    return expand_dims(out, tuple(range(len(u_axes))))

  lo_out = shard_map.shard_map(
      _local_dot, out_specs=out_specs, mesh=out_aval.sharding.mesh,
      axis_names=frozenset(u_axes))(lo_lhs, lo_rhs)
  return out_aval.raise_val(lo_out)
dot_general_p.to_lojax = _dot_general_to_lojax  # type: ignore[method-assign]


def _dot_general_remat(trace, lhs, rhs, **params):
  from jax._src.ad_checkpoint import primal_left_tangent_right
  dot = partial(dot_general_p.bind, **params)
  out = dot(lhs, rhs)
  if trace.policy is None:
    return out, (), lambda _, lhs, rhs: dot(lhs, rhs)  # full remat
  case = pe.ensure_enum(
      trace.policy(dot_general_p, typeof(lhs), typeof(rhs), **params))
  if isinstance(case, pe.SaveableType):
    out = remat.reduce_precision(out)
    return out, out, lambda out, lhs, rhs: primal_left_tangent_right(out, dot(lhs, rhs))
  if isinstance(case, pe.Offloadable):
    out = remat.reduce_precision(out)
    from jax._src.api import device_put
    out_host = device_put(out, core.mem_kind_to_space(case.dst),
                          may_alias=False)
    src_space = core.mem_kind_to_space(case.src)
    def rem(out_host, lhs, rhs):
      out_dev = device_put(out_host, src_space, may_alias=False)
      return primal_left_tangent_right(out_dev, dot(lhs, rhs))
    return out, out_host, rem
  return out, (), lambda _, lhs, rhs: dot(lhs, rhs)  # full remat
remat.rules[dot_general_p] = _dot_general_remat

def _dot_general_batch_unpack_args(batch_args):
  lhs, rhs = batch_args
  return (lhs, rhs)


def _dot_general_batch_unpack_dims(batch_dims):
  lbd, rbd = batch_dims
  return (lbd, rbd)


ad.defbilinear(dot_general_p,
               _dot_general_transpose_lhs, _dot_general_transpose_rhs)
_dot_general_batch_rule = functools.partial(
    _dot_batch_rule, _dot_general_batch_unpack_args,
    _dot_general_batch_unpack_dims, dot_general)
batching.fancy_primitive_batchers[dot_general_p] = _dot_general_batch_rule
core.pp_eqn_rules[dot_general_p] = _dot_general_pp_rule


def _full_precision(precision: Precision) -> tuple[Precision, Precision]:
  if precision is None or isinstance(precision, (DotAlgorithm, DotAlgorithmPreset)):
    return (Precision.DEFAULT, Precision.DEFAULT)
  elif not isinstance(precision, tuple):
    return (precision, precision)
  else:
    return precision


def precision_attr(precision: Precision) -> ir.ArrayAttr:
  return ir.ArrayAttr.get(
      [hlo.PrecisionAttr.get(str(p)) for p in _full_precision(precision)]
  )


def chlo_precision_attr(precision: Precision) -> ir.ArrayAttr:
  return ir.ArrayAttr.get(
      [chlo.PrecisionAttr.get(str(p)) for p in _full_precision(precision)]
  )


def dot_algorithm_attr(precision: CanonicalPrecision, lhs_dtype: DTypeLike,
                       rhs_dtype: DTypeLike) -> hlo.DotAlgorithm | None:
  if not isinstance(precision, (DotAlgorithm, DotAlgorithmPreset)):
    return None
  return precision._convert_to_hlo_attr(lhs_dtype, rhs_dtype)


def get_algorithm_compute_types(
    algorithm: DotAlgorithm | DotAlgorithmPreset,
    lhs_dtype: DTypeLike,
    rhs_dtype: DTypeLike,
    out_dtype: DTypeLike,
) -> tuple[DTypeLike, DTypeLike, DTypeLike]:
  if isinstance(algorithm, DotAlgorithm):
    return (
        algorithm.lhs_precision_type,
        algorithm.rhs_precision_type,
        algorithm.accumulation_type,
    )

  def maybe_convert_dtype(input_dtype: DTypeLike, target_dtypes: Sequence[DTypeLike] | None) -> DTypeLike:
    if target_dtypes is None:
      return input_dtype
    if np.dtype(input_dtype) in target_dtypes:
      return input_dtype
    return target_dtypes[0]

  lhs_dtype = maybe_convert_dtype(lhs_dtype, algorithm.supported_lhs_types)
  rhs_dtype = maybe_convert_dtype(rhs_dtype, algorithm.supported_rhs_types)
  out_type = maybe_convert_dtype(
      out_dtype, algorithm.supported_output_types(lhs_dtype, rhs_dtype)
  )
  return lhs_dtype, rhs_dtype, out_type


def accuracy_attr(accuracy) -> hlo.ResultAccuracyAttr | None:
  if accuracy is None:
    return None
  elif isinstance(accuracy, AccuracyMode):
    return hlo.ResultAccuracyAttr.get(0.0, 0.0, int(0), accuracy.name)
  elif isinstance(accuracy, Tolerance):
    return hlo.ResultAccuracyAttr.get(
        atol=accuracy.atol,
        rtol=accuracy.rtol,
        ulps=accuracy.ulps,
        mode='TOLERANCE',
    )
  raise NotImplementedError(f"Accuracy {accuracy} not supported")

def _handle_dot_precision(ctx, lhs, rhs, precision, platform):
  def _is_fp8_mixed_precision_matmul(_lhs_dtypes, _rhs_dtypes):
    fp8_dtypes = [dtypes.float8_e4m3fn, dtypes.float8_e5m2,
                  dtypes.float8_e5m2fnuz, dtypes.float8_e4m3fnuz,
                  dtypes.float8_e3m4, dtypes.float8_e4m3,
                  dtypes.float8_e8m0fnu, dtypes.float8_e5m3fnu]
    return _lhs_dtypes in fp8_dtypes and _rhs_dtypes in fp8_dtypes

  # The *_ lets us reuse this for ragged_dot_general, which has group_sizes.
  lhs_aval, rhs_aval, *_ = ctx.avals_in
  lhs_dtype, rhs_dtype = lhs_aval.dtype, rhs_aval.dtype
  aval_out, = ctx.avals_out
  accumulation_aval = aval_out
  algorithm_kwarg = {}
  if isinstance(precision, (DotAlgorithm, DotAlgorithmPreset)):
    # The CPU backend silently ignores the algorithm spec, so we check here to
    # make sure that the selected algorithm is supported. We could be a little
    # bit more liberal here (any algorithm where the input and output types
    # match and all the other parameters have default values should work), but
    # it's probably sufficient to just check the presets here.
    if platform == "cpu" and precision not in {
        DotAlgorithmPreset.DEFAULT, DotAlgorithmPreset.F16_F16_F16,
        DotAlgorithmPreset.F16_F16_F32,
        DotAlgorithmPreset.F32_F32_F32, DotAlgorithmPreset.F64_F64_F64,
        DotAlgorithmPreset.BF16_BF16_F32, DotAlgorithmPreset.BF16_BF16_F32_X3,
        DotAlgorithmPreset.BF16_BF16_F32_X6,
    }:
      raise ValueError(
          f"The precision '{precision}' is not supported by dot_general on CPU")

    # If an explicit algorithm was specified, we always cast the input types to
    # the correct types.
    def maybe_convert_dtype(operand, operand_aval, target_dtype):
      if target_dtype is None or operand_aval.dtype == target_dtype:
        return operand
      aval = core.ShapedArray(operand_aval.shape, target_dtype)
      return mlir.convert_hlo(ctx, operand, operand_aval, aval)

    lhs_dtype, rhs_dtype, accumulation_dtype = get_algorithm_compute_types(
        precision, lhs_dtype, rhs_dtype, aval_out.dtype)
    if platform == "cpu":
      accumulation_dtype = precision.accumulation_type
    lhs = maybe_convert_dtype(lhs, lhs_aval, lhs_dtype)
    rhs = maybe_convert_dtype(rhs, rhs_aval, rhs_dtype)
    if accumulation_dtype is not None:
      accumulation_aval = core.ShapedArray(aval_out.shape, accumulation_dtype)

    if precision != DotAlgorithmPreset.DEFAULT:
      algorithm_kwarg = {
          "algorithm": dot_algorithm_attr(precision, lhs_dtype, rhs_dtype)
      }
  else:
    # TODO(b/...): JAX's dot_general primitive accepts the same input dtype
    # combinations that are accepted in XLA's shape_inference.cc (the canonical
    # reference for the HLO type system), but actually different XLA platforms
    # fail on codegen for different accepted cases. To handle those cases, we
    # insert ConvertOps on the input, in a platform-dependent way.
    if lhs_dtype != rhs_dtype:
      if platform == "tpu":
        handled = lambda dt: (dtypes.issubdtype(dt, np.floating) or
                              dtypes.issubdtype(dt, np.integer))
        if not (handled(lhs_dtype) and handled(rhs_dtype)):
          lhs = mlir.convert_hlo(ctx, lhs, lhs_aval,
                                 core.ShapedArray(lhs_aval.shape, aval_out.dtype))
          rhs = mlir.convert_hlo(ctx, rhs, rhs_aval,
                                 core.ShapedArray(rhs_aval.shape, aval_out.dtype))
      else:  # cpu and gpu
        # Do not convert mixed fp8 types to output type.
        if not _is_fp8_mixed_precision_matmul(lhs_dtype, rhs_dtype):
          lhs = mlir.convert_hlo(ctx, lhs, lhs_aval,
                                 core.ShapedArray(lhs_aval.shape, aval_out.dtype))
          rhs = mlir.convert_hlo(ctx, rhs, rhs_aval,
                                 core.ShapedArray(rhs_aval.shape, aval_out.dtype))
  return lhs, rhs, accumulation_aval, algorithm_kwarg


def _dot_general_lower(ctx, lhs, rhs, *, dimension_numbers,
                       precision, preferred_element_type: np.dtype | None,
                       out_sharding, reduction_order=None, platform: str = "default"):
  reduction_order_lib.check_xla_lowering('dot_general', reduction_order)
  del preferred_element_type  # Implied by the output aval
  lhs, rhs, accumulation_aval, algorithm_kwarg = _handle_dot_precision(
      ctx, lhs, rhs, precision, platform
  )
  (lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch) = dimension_numbers
  if not lhs_contracting and precision in {
      DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X3,
      DotAlgorithmPreset.F8E4M3FN_F8E4M3FN_F32_X4,
  }:
    # Outer products have no contracting reduction axis to decompose.
    algorithm_kwarg = {}
  dot_dnums = hlo.DotDimensionNumbers.get(
      lhs_batching_dimensions=list(lhs_batch),
      rhs_batching_dimensions=list(rhs_batch),
      lhs_contracting_dimensions=list(lhs_contracting),
      rhs_contracting_dimensions=list(rhs_contracting))
  acc_type = mlir.aval_to_ir_type(ctx.module_context, accumulation_aval)
  result = hlo.dot_general(
      acc_type,
      lhs,
      rhs,
      dot_dnums,
      precision_config=precision_attr(precision),
      **algorithm_kwarg,
  )
  aval_out, = ctx.avals_out
  result = mlir.lower_with_explicit_types(ctx, result, aval_out)
  if accumulation_aval.dtype != aval_out.dtype:
    result = mlir.convert_hlo(ctx, result, accumulation_aval, aval_out)
  return [result]


def _dot_general_collective_rule(
    in_avals, out_avals, *, dimension_numbers, **params
):
  del params
  (lhs_aval, rhs_aval), (out_aval,) = in_avals, out_avals
  lhs_spec, rhs_spec = lhs_aval.sharding.spec, rhs_aval.sharding.spec
  (lhs_c, rhs_c), _ = dimension_numbers
  if any(lhs_spec.partitions[i] is not None for i in lhs_c) or any(
      rhs_spec.partitions[i] is not None for i in rhs_c
  ):
    raise NotImplementedError
  try:
    expected_out = _dot_general_sharding_rule(
        lhs_aval,
        rhs_aval,
        dimension_numbers=dimension_numbers,
        precision=None,
        preferred_element_type=None,
        out_sharding=None,
    )
  except (core.ShardingTypeError, lax_utils.DuplicateSpecError):
    raise NotImplementedError from None
  if out_aval.sharding.spec.partitions != expected_out.spec.partitions:
    raise NotImplementedError
  return core.PartitioningRule(per_shard_params={'out_sharding': None})


mlir.register_lowering(
    dot_general_p,
    _dot_general_lower)
core.collective_rules[dot_general_p] = _dot_general_collective_rule

for platform in ["cpu", "tpu"]:
  mlir.register_lowering(dot_general_p,
                         partial(_dot_general_lower, platform=platform),
                         platform=platform)


def _dot_general_ext_dense_avals(lhs, rhs, sparsity_config):
  """Returns `lhs` and `rhs` with sparse operands at their dense shape."""
  for side, sparsity in sparsity_config:
    if side == 'lhs':
      lhs = sparsity.dense_aval(lhs)
    else:
      rhs = sparsity.dense_aval(rhs)
  return lhs, rhs


def _dot_general_ext_shape_rule(
    lhs, rhs, *extra, block_scaling_config, sparsity_config, **params
):
  del extra, block_scaling_config
  lhs, rhs = _dot_general_ext_dense_avals(lhs, rhs, sparsity_config)
  return _dot_general_shape_rule(lhs, rhs, **params)


def _dot_general_ext_dtype_rule(
    lhs, rhs, *extra, block_scaling_config, sparsity_config, **params
):
  # Same contract as `dot_general`: scale factors and zero points never change
  # the result dtype.
  del extra, block_scaling_config, sparsity_config
  return _dot_general_dtype_rule(lhs, rhs, **params)


def _dot_general_ext_weak_type_rule(lhs, rhs, *extra, **params):
  return lhs.weak_type and rhs.weak_type


def _check_extension_sharding(name, operand, extra, unit_of):
  """Checks that `extra` is sharded consistently with its `operand`.

  `unit_of(dim)` is the smallest number of `operand` elements along `dim` that
  maps to whole elements of `extra`. Each shard must hold whole units, so that
  each shard of `extra` describes exactly the elements of its shard of
  `operand`.
  """
  mesh = operand.sharding.mesh
  for dim, (op_axes, ex_axes) in enumerate(
      zip(operand.sharding.spec.partitions, extra.sharding.spec.partitions)
  ):
    if extra.shape[dim] == 1 and operand.shape[dim] != 1:
      # A size 1 dimension is broadcast over the whole operand dimension.
      if ex_axes is not None:
        raise core.ShardingTypeError(
            f'dot_general_ext requires {name} to be replicated along its size 1'
            f' dimension {dim}, got {extra.sharding.spec}.'
        )
      continue
    if op_axes != ex_axes:
      raise core.ShardingTypeError(
          f'dot_general_ext requires {name} to be sharded like its operand'
          f' along dimension {dim}, got {extra.sharding.spec} for an operand'
          f' sharded as {operand.sharding.spec}.'
      )
    if op_axes is None:
      continue
    shards = math.prod(
        mesh.shape[a]
        for a in (op_axes if isinstance(op_axes, tuple) else (op_axes,))
    )
    unit = unit_of(dim)
    if (operand.shape[dim] // shards) % unit:
      raise core.ShardingTypeError(
          f'dot_general_ext requires each shard of dimension {dim} to hold'
          f' whole units of {unit} elements for {name}, but the dimension of'
          f' size {operand.shape[dim]} is split into {shards} shards.'
      )


def _block_size(operand, scale, scaling, dim):
  """The explicit block size of `dim`, else the one implied by the shapes."""
  if scaling.block_sizes:
    return scaling.block_sizes[dim]
  # An empty dimension has no blocks; 1 avoids dividing by zero.
  return operand.shape[dim] // scale.shape[dim] if scale.shape[dim] else 1


def _block_scaling_unit(operand, scale, scaling, dim):
  """One block, or one superblock of `block // step * stride` if strided."""
  block = _block_size(operand, scale, scaling, dim)
  stride = scaling.block_stride[dim] if scaling.block_stride else 0
  if not stride:
    return block
  return block // scaling.block_steps[dim] * stride


def _dot_general_ext_sharding_rule(
    lhs, rhs, *extra, block_scaling_config, sparsity_config, **params
):
  operands, sides = (lhs, rhs, *extra), {'lhs': lhs, 'rhs': rhs}
  for side, scaling in block_scaling_config:
    operand, scale = sides[side], operands[scaling.scale_factor]
    # Each shard of the scale must describe exactly its shard of the operand,
    # which fails if the scale covers more elements than the operand (padding).
    for dim, axes in enumerate(operand.sharding.spec.partitions):
      block = _block_size(operand, scale, scaling, dim)
      if axes is not None and scale.shape[dim] * block != operand.shape[dim]:
        raise core.ShardingTypeError(
            f'dot_general_ext cannot shard dimension {dim} of {side}, whose'
            f' {side} scale_factor of size {scale.shape[dim]} with block size'
            f' {block} does not cover exactly the operand size'
            f' {operand.shape[dim]}.'
        )
    unit_of = partial(_block_scaling_unit, operand, scale, scaling)
    _check_extension_sharding(f'{side} scale_factor', operand, scale, unit_of)
    if scaling.zero_point is not None:
      _check_extension_sharding(
          f'{side} zero_point', operand, operands[scaling.zero_point], unit_of
      )
  for side, sparsity in sparsity_config:
    # `stride` groups interleave, so a shard of the compressed operand must
    # hold `n * stride` elements along the sparse dimension.
    group = sparsity.n * sparsity.stride
    _check_extension_sharding(
        f'{side} sparsity indices',
        sides[side],
        operands[sparsity.indices],
        lambda dim, d=sparsity.dimension: group if dim == d else 1,
    )
  # The extra operands add no output dimensions, so the output sharding is
  # that of a plain `dot_general` of `lhs` and `rhs`.
  return _dot_general_sharding_rule(lhs, rhs, **params)


def _dot_general_ext_ur_rule(
    lhs, rhs, *extra, block_scaling_config, sparsity_config, **params
):
  if any(getu(a)[0] for a in extra):
    raise core.ShardingTypeError(
        'Scale factors, zero points and sparsity indices passed to'
        ' dot_general_ext cannot be unreduced.'
    )
  # Unlike `dot_general_p`, `dot_general_ext_p` has no `is_high` / `to_lojax`
  # rules, so it cannot lower an unreduced output.
  out_sharding = params['out_sharding']
  if out_sharding is not None and out_sharding.spec.unreduced:
    raise core.ShardingTypeError(
        'dot_general_ext does not support unreduced axes in out_sharding, got'
        f' {out_sharding.spec}.'
    )
  return _dot_general_ur_rule(lhs, rhs, **params)


dot_general_ext_p = standard_primitive(
    _dot_general_ext_shape_rule,
    _dot_general_ext_dtype_rule,
    'dot_general_ext',
    weak_type_rule=_dot_general_ext_weak_type_rule,
    sharding_rule=_dot_general_ext_sharding_rule,
    vma_rule=partial(core.standard_vma_rule, 'dot_general_ext'),
    ur_rule=_dot_general_ext_ur_rule,
)


def _dot_general_ext_pp_rule(eqn, context, settings) -> pp.Doc:
  # Hide whichever of the two configs is empty.
  params = {
      k: v
      for k, v in eqn.params.items()
      if v or k not in ('block_scaling_config', 'sparsity_config')
  }
  return _dot_general_pp_rule(eqn.replace(params=params), context, settings)


core.pp_eqn_rules[dot_general_ext_p] = _dot_general_ext_pp_rule


# `ext_operands`, `block_scaling_config` and `sparsity_config` on
# `stablehlo.dot_general` require StableHLO >= 1.26.0.
_STABLEHLO_DOT_GENERAL_EXT_MIN_VERSION = '1.26.0'


def _stablehlo_has_dot_general_ext(ctx: mlir.LoweringRuleContext) -> bool:
  """Whether the consumer of this lowering understands the extensions.

  Forward compatible and proxy lowerings are downgraded to an older default
  StableHLO version, and a backend plugin may be older than this jaxlib, so
  the local StableHLO version alone is not enough.
  """
  if ctx.is_forward_compat():
    return False
  backend = ctx.module_context.get_backend(optional=True)
  if backend is not None:
    plugin_version = xb.backend_stablehlo_version(backend)
    if plugin_version is not None:
      return (
          hlo.get_smaller_version(
              '.'.join(map(str, plugin_version)),
              _STABLEHLO_DOT_GENERAL_EXT_MIN_VERSION,
          )
          == _STABLEHLO_DOT_GENERAL_EXT_MIN_VERSION
      )
  return (
      hlo.get_smaller_version(
          hlo.get_current_version(), _STABLEHLO_DOT_GENERAL_EXT_MIN_VERSION
      )
      == _STABLEHLO_DOT_GENERAL_EXT_MIN_VERSION
  )


def _dot_general_ext_lower(
    ctx,
    lhs,
    rhs,
    *extra,
    dimension_numbers,
    precision,
    preferred_element_type,
    out_sharding,
    block_scaling_config,
    sparsity_config,
    platform: str = 'default',
):
  del preferred_element_type, out_sharding  # Implied by the output aval
  if not _stablehlo_has_dot_general_ext(ctx):
    raise NotImplementedError(
        'dot_general_ext requires StableHLO >='
        f' {_STABLEHLO_DOT_GENERAL_EXT_MIN_VERSION} in jaxlib and the backend,'
        ' and does not support forward compatible lowering.'
    )
  lhs, rhs, accumulation_aval, kwargs = _handle_dot_precision(
      ctx, lhs, rhs, precision, platform
  )
  kwargs['ext_operands'] = list(extra)
  for name, configs in (
      ('block_scaling_config', block_scaling_config),
      ('sparsity_config', sparsity_config),
  ):
    if configs:
      entries = ', '.join(f'{side} = {c.to_attr()}' for side, c in configs)
      kwargs[name] = ir.Attribute.parse(f'#stablehlo.{name}<{entries}>')
  (lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch) = dimension_numbers
  dot_dnums = hlo.DotDimensionNumbers.get(
      lhs_batching_dimensions=list(lhs_batch),
      rhs_batching_dimensions=list(rhs_batch),
      lhs_contracting_dimensions=list(lhs_contracting),
      rhs_contracting_dimensions=list(rhs_contracting),
  )
  acc_type = mlir.aval_to_ir_type(ctx.module_context, accumulation_aval)
  result = hlo.dot_general(
      acc_type,
      lhs,
      rhs,
      dot_dnums,
      precision_config=precision_attr(precision),
      **kwargs,
  )
  (aval_out,) = ctx.avals_out
  result = mlir.lower_with_explicit_types(ctx, result, aval_out)
  if accumulation_aval.dtype != aval_out.dtype:
    result = mlir.convert_hlo(ctx, result, accumulation_aval, aval_out)
  return [result]


mlir.register_lowering(dot_general_ext_p, _dot_general_ext_lower)
for platform in ['cpu', 'tpu']:
  mlir.register_lowering(
      dot_general_ext_p,
      partial(_dot_general_ext_lower, platform=platform),
      platform=platform,
  )


class RaggedDotMode(enum.Enum):
  RAGGED_NONCONTRACTING = 1  # [b,m,k], [g,b,k,n], [b,g] -> [b,m,n]
  RAGGED_CONTRACTING = 2  #    [b,m,k], [b,k,n],   [b,g] -> [g,b,m,n]
  RAGGED_BATCH = 3  #          [b,m,k], [b,k,n],   [g]   -> [b,m,n]


def _ragged_dot_mode_and_dim(
    lhs_rank: int, ragged_dot_dimension_numbers: RaggedDotDimensionNumbers
) -> tuple[RaggedDotMode, int]:
  assert len(ragged_dot_dimension_numbers.lhs_ragged_dimensions) == 1
  lhs_ragged_dim = ragged_dot_dimension_numbers.lhs_ragged_dimensions[0]
  (lhs_contracting, _), (lhs_batch, _) = ragged_dot_dimension_numbers.dot_dimension_numbers
  lhs_noncontracting = remaining(range(lhs_rank), lhs_contracting, lhs_batch)
  if lhs_ragged_dim in lhs_noncontracting:
    mode = RaggedDotMode.RAGGED_NONCONTRACTING
  elif lhs_ragged_dim in lhs_contracting:
    mode = RaggedDotMode.RAGGED_CONTRACTING
  elif lhs_ragged_dim in lhs_batch:
    mode = RaggedDotMode.RAGGED_BATCH
  else:
    raise TypeError(
        f'lhs_ragged_dim {lhs_ragged_dim} not found in '
        f'lhs_noncontracting {lhs_noncontracting}, '
        f'lhs_contracting {lhs_contracting}, or '
        f'lhs_batch {lhs_batch}.'
    )
  return mode, lhs_ragged_dim


def _ragged_dot_mode(
    lhs_rank: int, ragged_dot_dimension_numbers: RaggedDotDimensionNumbers
) -> RaggedDotMode:
  return _ragged_dot_mode_and_dim(lhs_rank, ragged_dot_dimension_numbers)[0]


def _is_ragged_contracting(
    lhs_rank: int, ragged_dot_dimension_numbers: RaggedDotDimensionNumbers
) -> bool:
  return (
      _ragged_dot_mode(lhs_rank, ragged_dot_dimension_numbers)
      == RaggedDotMode.RAGGED_CONTRACTING
  )


def _ragged_dot_prefix_dims(mode, rank, ragged_dim, batch, contract):
  batch, contract = map(list, (batch, contract))
  noncontract = remaining(range(rank), contract, batch)
  match mode:
    case RaggedDotMode.RAGGED_NONCONTRACTING:
      return batch + noncontract[: noncontract.index(ragged_dim)]
    case RaggedDotMode.RAGGED_CONTRACTING:
      return batch + contract[: contract.index(ragged_dim)]
    case RaggedDotMode.RAGGED_BATCH:
      return batch[: batch.index(ragged_dim)]


def _ragged_dot_general_shape_rule(
    lhs,
    rhs,
    group_sizes,
    *,
    ragged_dot_dimension_numbers,
    precision,
    preferred_element_type: DTypeLike | None,
    group_offset,
    out_sharding,
    reduction_order=None,
):
  del reduction_order
  def _check_in_range(dim, rank, dim_name, arg_name):
    if dim < 0 or dim >= rank:
      raise TypeError(
          f'ragged_dot_general requires {dim_name} numbers to be nonnegative '
          f'and less than the number of axes of the {arg_name} value, '
          f'got {dim} for {arg_name} of rank {rank}.'
      )

  # Validate the lhs ragged dimension, and find out which mode we're in.
  if len(ragged_dot_dimension_numbers.lhs_ragged_dimensions) != 1:
    raise TypeError(
        'ragged_dot_general expects exactly one lhs ragged dimension.'
    )
  lhs_ragged_dim = ragged_dot_dimension_numbers.lhs_ragged_dimensions[0]
  _check_in_range(lhs_ragged_dim, lhs.ndim, 'lhs ragged dimension', 'lhs')
  mode = _ragged_dot_mode(lhs.ndim, ragged_dot_dimension_numbers)

  (lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch) = (
      ragged_dot_dimension_numbers.dot_dimension_numbers
  )

  # Validate the shape of group_sizes, if it is something other than [g].
  if group_sizes.ndim == 0:
    raise TypeError('expected rank of group_sizes to be >=1.')
  if group_sizes.ndim != 1:
    # Construct the expected shape [b...,x...,g] of group_sizes.
    prefix_dims = _ragged_dot_prefix_dims(
        mode, lhs.ndim, lhs_ragged_dim, lhs_batch, lhs_contracting
    )
    expected_gs_shape = tuple(lhs.shape[i] for i in prefix_dims)
    expected_gs_shape += (group_sizes.shape[-1],)
    # TODO(pravnar): Permit other broadcastable shapes.
    if not core.definitely_equal_shape(group_sizes.shape, expected_gs_shape):
      raise TypeError(
          'expected group_sizes to have shape '
          f'{expected_gs_shape}, got {group_sizes.shape}.'
      )
  num_groups = group_sizes.shape[-1]
  if (mode in (RaggedDotMode.RAGGED_CONTRACTING,
               RaggedDotMode.RAGGED_NONCONTRACTING)
      and core.is_symbolic_dim(num_groups)):
    raise TypeError(
        'ragged_dot_general requires the group count (last dimension of '
        'group_sizes) to be static in Mode 1 (non-contracting) and Mode 2 '
        '(contracting).'
    )

  # Validate properties of the rhs group dimension(s).
  rhs_group_dims = ragged_dot_dimension_numbers.rhs_group_dimensions
  match mode:
    case RaggedDotMode.RAGGED_CONTRACTING | RaggedDotMode.RAGGED_BATCH:
      if len(rhs_group_dims) != 0:
        raise TypeError(
            'ragged_dot_general requires zero group dimensions in the rhs '
            'when lhs ragged dimension is contracting or batch.'
        )
    case RaggedDotMode.RAGGED_NONCONTRACTING:
      if len(rhs_group_dims) != 1:
        raise TypeError(
            'ragged_dot_general requires exactly one rhs group dimension '
            'when lhs ragged dimension is noncontracting.'
        )
      rhs_group_dim = rhs_group_dims[0]
      _check_in_range(rhs_group_dim, rhs.ndim, 'rhs group dimension', 'rhs')
      if rhs_group_dim in rhs_batch or rhs_group_dim in rhs_contracting:
        raise TypeError(
            'ragged_dot_general requires rhs group dimension numbers to be '
            'distinct from contracting and batch dimensions.'
        )
      if rhs.shape[rhs_group_dim] != num_groups:
        raise TypeError(
            'expected rhs group dimension size to be '
            f'{num_groups}, got {rhs.shape[rhs_group_dim]}.'
        )

  out_shape = _dot_general_shape_rule(
      lhs,
      rhs,
      dimension_numbers=ragged_dot_dimension_numbers,
      precision=precision,
      preferred_element_type=preferred_element_type,
      out_sharding=None,
  )
  if mode == RaggedDotMode.RAGGED_CONTRACTING:
    out_shape = (num_groups,) + out_shape
  return out_shape


def _ragged_dot_general_dtype_rule(
    lhs: Array,
    rhs: Array,
    group_sizes: Array,
    *,
    ragged_dot_dimension_numbers: RaggedDotDimensionNumbers,
    precision,
    preferred_element_type: DTypeLike | None,
    group_offset,
    out_sharding,
    reduction_order=None,
) -> np.dtype:
  del reduction_order
  if not dtypes.issubdtype(group_sizes.dtype, np.integer):
    raise TypeError(
        'ragged_dot_general requires that '
        'group_sizes.dtype is subtype of np.integer.'
    )
  # defer the output dtype to dot_general, which is part of the _ragged_dot_general_impl.
  return _dot_general_dtype_rule(
      lhs,
      rhs,
      dimension_numbers=ragged_dot_dimension_numbers.dot_dimension_numbers,
      precision=precision,
      preferred_element_type=preferred_element_type,
      out_sharding=None,
      name='lax.ragged_dot_general',
  )


def _ragged_dot_general_transpose_rule(
    ct,
    x,
    y,
    group_sizes,
    *,
    ragged_dot_dimension_numbers,
    precision,
    preferred_element_type: DTypeLike | None,
    group_offset: Array | None,
    out_sharding: NamedSharding | P | None = None,
    reduction_order=None,
):
  if group_offset is not None:
    raise NotImplementedError('Unimplemented group_offset support.')

  (x_contract, y_contract), (x_batch, y_batch) = ragged_dot_dimension_numbers.dot_dimension_numbers
  x_ndim = x.aval.ndim if ad.is_undefined_primal(x) else np.ndim(x)
  y_ndim = y.aval.ndim if ad.is_undefined_primal(y) else np.ndim(y)
  x_kept = remaining(range(x_ndim), x_contract, x_batch)
  y_group = ragged_dot_dimension_numbers.rhs_group_dimensions
  y_kept = remaining(range(y_ndim), y_contract, y_batch, y_group)
  mode, lhs_ragged_dim = _ragged_dot_mode_and_dim(
      x_ndim, ragged_dot_dimension_numbers
  )

  unimplemented = lambda fn_name, ragged_dot_mode: NotImplementedError(
      f'Unimplemented {fn_name} for ragged dot general in mode '
      f'{ragged_dot_mode.name}.'
  )

  def grad_x_dims():
    match mode:
      case RaggedDotMode.RAGGED_NONCONTRACTING:
        ans_batch, _, ans_y = ranges_like(x_batch, x_kept, y_kept)
        dims = RaggedDotDimensionNumbers(
            dot_dimension_numbers=((ans_y, y_kept), (ans_batch, y_batch)),
            lhs_ragged_dimensions=[
                len(x_batch) + x_kept.index(lhs_ragged_dim)
            ],
            rhs_group_dimensions=y_group,
        )
        x_contract_sorted_by_y = list(
            np.take(x_contract, np.argsort(y_contract))
        )
        unsorted_axes = list(x_batch) + x_kept + x_contract_sorted_by_y
      case RaggedDotMode.RAGGED_CONTRACTING | RaggedDotMode.RAGGED_BATCH | _:
        raise unimplemented('grad_x_dims', mode)
    return dims, unsorted_axes

  def grad_y_dims():
    match mode:
      case RaggedDotMode.RAGGED_NONCONTRACTING:
        ans_batch, ans_x, _ = ranges_like(x_batch, x_kept, y_kept)
        dims = RaggedDotDimensionNumbers(
            dot_dimension_numbers=((x_kept, ans_x), (x_batch, ans_batch)),
            lhs_ragged_dimensions=[lhs_ragged_dim],
            rhs_group_dimensions=[],
        )
        y_contract_sorted_by_x = list(
            np.take(y_contract, np.argsort(x_contract))
        )
        unsorted_axes = (
            list(y_group) + list(y_batch) + y_contract_sorted_by_x + y_kept
        )
      case RaggedDotMode.RAGGED_CONTRACTING | RaggedDotMode.RAGGED_BATCH | _:
        raise unimplemented('grad_y_dims', mode)
    return dims, unsorted_axes

  def _ragged_dot_grad(lhs, rhs, dims_fn, aval):
    dims, unsorted_axes = dims_fn()
    ragged_dot_general_out = ragged_dot_general(
          lhs, rhs, group_sizes, dims, precision=precision,
          preferred_element_type=preferred_element_type,
          group_offset=group_offset, out_sharding=aval.sharding)
    result = transpose(ragged_dot_general_out, tuple(np.argsort(unsorted_axes)))
    if result.dtype != aval.dtype:
      result = _convert_element_type(result, aval.dtype, aval.weak_type)
    return result

  x_bar = (
      None
      if ad.is_undefined_primal(y)
      else _ragged_dot_grad(ct, y, grad_x_dims, x.aval)
  )
  y_bar = (
      None
      if ad.is_undefined_primal(x)
      else _ragged_dot_grad(x, ct, grad_y_dims, y.aval)
  )
  return x_bar, y_bar, None


def _ragged_dot_general_batch_rule(
    axis_data,
    batched_args,
    batch_dims,
    *,
    ragged_dot_dimension_numbers,
    precision,
    preferred_element_type: DTypeLike | None,
    group_offset,
    out_sharding,
    reduction_order=None,
):
  if not all(dim == 0 for dim in batch_dims):
    raise NotImplementedError('ragged_dot vmap over any dim but 0 - NYI')
  lhs, rhs, gs = batched_args
  invoke = lambda l, r, d, **kw: ragged_dot_general(l, r, gs, d, **kw)
  batched_out, result_batch_dim = _dot_batch_rule(
      lambda xs: xs, lambda ds: ds, invoke, axis_data, (lhs, rhs), (0, 0),
      dimension_numbers=ragged_dot_dimension_numbers,
      precision=precision,
      preferred_element_type=preferred_element_type,
      out_sharding=None,
      reduction_order=reduction_order,
  )
  if _is_ragged_contracting(lhs.ndim - 1, ragged_dot_dimension_numbers):
    result_batch_dim += 1
  return batched_out, result_batch_dim


def _ragged_dot_general_sharding_rule(
    lhs, rhs, group_sizes, *, ragged_dot_dimension_numbers, precision,
    preferred_element_type: DTypeLike | None, group_offset, out_sharding,
    reduction_order=None):
  mesh_set = {x.sharding.mesh for x in [lhs, rhs, group_sizes]
              if not x.sharding.mesh.empty}
  if len(mesh_set) > 1:
    raise core.ShardingTypeError(
      'All argument meshes must be the same or unspecified, but got'
      f' lhs mesh = {lhs.sharding.mesh}, rhs mesh = {rhs.sharding.mesh},'
      f' group_sizes mesh = {group_sizes.sharding.mesh}')
  del reduction_order

  if not mesh_set:
    if out_sharding is not None:
      return out_sharding
    return core.get_cur_mesh_sharding()

  if out_sharding is None:
    raise NotImplementedError(
      "Explicit sharding inference for ragged_dot_general is not currently"
      " implemented. Please specify out_sharding.")
  return out_sharding


ragged_dot_general_p = standard_primitive(
    _ragged_dot_general_shape_rule,
    _ragged_dot_general_dtype_rule,
    'ragged_dot_general',
    vma_rule=partial(core.standard_vma_rule, 'ragged_dot'),
    sharding_rule=_ragged_dot_general_sharding_rule,
)

ad.defjvp(
    ragged_dot_general_p,
    lambda g, x, y, gs, **kw: ragged_dot_general_p.bind(g, y, gs, **kw),
    lambda g, x, y, gs, **kw: ragged_dot_general_p.bind(x, g, gs, **kw), None)
ad.primitive_transposes[ragged_dot_general_p] = _ragged_dot_general_transpose_rule
batching.fancy_primitive_batchers[ragged_dot_general_p] = _ragged_dot_general_batch_rule


def _ragged_dot_general_impl(
    lhs: Array,
    rhs: Array,
    group_sizes: Array,
    ragged_dot_dimension_numbers: RaggedDotDimensionNumbers,
    precision: PrecisionLike = None,
    preferred_element_type: DTypeLike | None = None,
    group_offset: Array | None = None,
    out_sharding: NamedSharding | P | None = None,
    ) -> Array:
  if group_offset is not None:
    raise NotImplementedError("Unimplemented group_offset support.")

  def ragged_to_dense(x: Array, gs: Array, *, dim: int):
    from jax._src.lax import control_flow  # avoid circular imports
    assert gs.ndim == 1
    shape = gs.shape + x.shape
    x = broadcast_in_dim(x, shape, list(range(1, len(shape))))
    iota = broadcasted_iota(gs.dtype, shape, dim+1)
    group_ends = control_flow.cumsum(gs)
    group_starts = group_ends - gs
    group_ends = broadcast_in_dim(group_ends, shape, (0,))
    group_starts = broadcast_in_dim(group_starts, shape, (0,))
    mask = bitwise_and(group_starts <= iota, iota < group_ends)
    x = select(mask, x, _zeros(x))
    return x

  def batched_ragged_to_dense(dim, *x_in_axes: int):
    if not x_in_axes:
      return partial(ragged_to_dense, dim=dim)
    x_axis, *rest = x_in_axes
    decr = lambda d: d - 1 if d >= x_axis else d
    return api.vmap(
        batched_ragged_to_dense(decr(dim), *[decr(ax) for ax in rest]),
        in_axes=(x_axis, 0),
    )

  incr = lambda dims: [d + 1 for d in dims]

  # Expand the ragged `dim` of `x`, given its batching `axes`.
  # The group axis from `gs` becomes the outermost axis of the result.
  # Some examples:
  #   x: [m,k]      , gs: [g]       ==> expand(x, 0, gs): [g,m,k]
  #   x: [b1,m,b2,k], gs: [b1,b2,g] ==> expand(x, 1, gs, 0, 2): [g,b1,m,b2,k]
  def expand(x, dim, gs, *axes):
    expanded = batched_ragged_to_dense(dim, *axes)(x, gs)
    unsorted_dims = incr(axes) + [0] + incr(remaining(range(x.ndim), axes))
    return transpose(expanded, np.argsort(unsorted_dims))

  mode, lhs_ragged_dim = _ragged_dot_mode_and_dim(
      lhs.ndim, ragged_dot_dimension_numbers
  )
  (l_contract, r_contract), (l_batch, r_batch) = (
      ragged_dot_dimension_numbers.dot_dimension_numbers
  )
  l_prefix = _ragged_dot_prefix_dims(
      mode, lhs.ndim, lhs_ragged_dim, l_batch, l_contract
  )

  _dot_general = partial(
      dot_general,
      precision=precision,
      preferred_element_type=preferred_element_type,
  )
  # TODO(pravnar): Permit other broadcastable shapes.
  if group_sizes.ndim == 1:
    group_sizes = broadcast(group_sizes, [lhs.shape[i] for i in l_prefix])

  match mode:
    case RaggedDotMode.RAGGED_NONCONTRACTING:
      rhs_group_dims = ragged_dot_dimension_numbers.rhs_group_dimensions
      assert len(rhs_group_dims) == 1
      # The dense expansion used to zero `lhs` outside each group and then
      # contract over the group axis, so every row picked up a `0 * rhs[g]`
      # term from every other group `g`. When `rhs[g]` holds an `inf` that
      # term is `nan`, corrupting rows that have nothing to do with group
      # `g` (and rows in no group at all). Instead, dot the unmasked `lhs`
      # against every group's `rhs` in a single batched dot, then pick each
      # row's own group's result. Selection (rather than multiplication)
      # keeps an `inf` in another group from leaking into a row's result,
      # and rows in no group sum to zero. This mirrors
      # `jax._src.lax_reference.ragged_dot`.
      from jax._src.lax import control_flow  # avoid circular imports

      num_groups = group_sizes.shape[-1]
      prefix_shape = list(group_sizes.shape[:-1])
      # Accumulate boundary counts in an index dtype that can represent
      # both `num_groups` and the ragged extent, independently of
      # `group_sizes.dtype`, so a narrow integer `group_sizes` cannot wrap
      # the count (e.g. uint8 with 256 groups). Use `int_dtype_for_shape`,
      # not a Python `max`, so a symbolic ragged extent (e.g. under
      # `jax.export`) never needs a dimension comparison.
      idx_dtype = lax_utils.int_dtype_for_shape(
          (num_groups, lhs.shape[lhs_ragged_dim]), signed=True)
      group_sizes = convert_element_type(group_sizes, idx_dtype)
      # The group containing row `m` is the number of group boundaries at
      # or before `m`; rows in no group count all `num_groups` boundaries.
      group_ends = control_flow.cumsum(group_sizes, axis=len(prefix_shape))
      row_iota = broadcasted_iota(
          idx_dtype, prefix_shape + [lhs.shape[lhs_ragged_dim]],
          len(prefix_shape))
      ends_b = broadcast_in_dim(
          group_ends,
          prefix_shape + [lhs.shape[lhs_ragged_dim], num_groups],
          list(range(len(prefix_shape))) + [len(prefix_shape) + 1])
      rows_b = broadcast_in_dim(
          row_iota,
          prefix_shape + [lhs.shape[lhs_ragged_dim], num_groups],
          list(range(len(prefix_shape) + 1)))
      # The group containing each row; rows in no group count all
      # `num_groups` boundaries, which matches no `g` in the loop below,
      # so those rows select no term and sum to zero.
      group_idx = reduce_sum(
          convert_element_type(le(ends_b, rows_b), idx_dtype),
          (len(prefix_shape) + 1,))

      lhs_batched = broadcast_in_dim(
          lhs, [num_groups] + list(lhs.shape), list(range(1, lhs.ndim + 1)))
      out_batched = _dot_general(
          lhs_batched,
          rhs,
          dimension_numbers=(
              (incr(l_contract), list(r_contract)),
              ([0] + incr(l_batch), [rhs_group_dims[0]] + list(r_batch)),
          ),
          out_sharding=None,
      )
      out_shape = list(out_batched.shape[1:])
      group_idx_b = broadcast_in_dim(
          group_idx, out_shape, list(range(len(l_prefix) + 1)))
      result = full(out_shape, 0, out_batched.dtype)
      for g in range(num_groups):
        out_g = slicing.dynamic_index_in_dim(
            out_batched, g, axis=0, keepdims=False)
        # Update by selection, not addition: the group masks are disjoint,
        # and `add` does not accept boolean outputs.
        result = select(
            eq(group_idx_b, _const(group_idx_b, g)), out_g, result)
      if out_sharding is not None:
        result = pjit.with_sharding_constraint(result, out_sharding)
      return result
    case RaggedDotMode.RAGGED_CONTRACTING:
      rhs_ragged_dim = r_contract[l_contract.index(lhs_ragged_dim)]
      r_prefix = _ragged_dot_prefix_dims(
        mode, rhs.ndim, rhs_ragged_dim, r_batch, r_contract
      )
      return _dot_general(
          expand(lhs, lhs_ragged_dim, group_sizes, *l_prefix),
          expand(rhs, rhs_ragged_dim, group_sizes, *r_prefix),
          dimension_numbers=(
              (incr(l_contract), incr(r_contract)),
              ([0] + incr(l_batch), [0] + incr(r_batch)),
          ),
          out_sharding=out_sharding,
      )
    case RaggedDotMode.RAGGED_BATCH:
      return _dot_general(
          lhs,
          rhs,
          dimension_numbers=ragged_dot_dimension_numbers.dot_dimension_numbers,
          out_sharding=out_sharding,
      )


def _ragged_dot_general_lower(
    ctx,
    lhs,
    rhs,
    group_sizes,
    *,
    ragged_dot_dimension_numbers,
    precision,
    preferred_element_type: np.dtype | None,
    group_offset: Array | None = None,
    out_sharding=None,
    reduction_order=None,
    platform: str = 'default',
):
  if group_offset is not None:
    raise NotImplementedError('Unimplemented group_offset support.')
  reduction_order_lib.check_xla_lowering('ragged_dot', reduction_order)

  if (platform == 'default' or
      not config.jax_ragged_dot_use_ragged_dot_instruction.value):
    return mlir.lower_fun(_ragged_dot_general_impl, multiple_results=False)(
        ctx, lhs, rhs, group_sizes,
        ragged_dot_dimension_numbers=ragged_dot_dimension_numbers,
        precision=precision,
        preferred_element_type=preferred_element_type,
        group_offset=group_offset,
        out_sharding=out_sharding,
    )

  del preferred_element_type  # Implied by the output aval
  lhs, rhs, accumulation_aval, _ = _handle_dot_precision(
      ctx, lhs, rhs, precision, platform
  )
  (lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch) = (
      ragged_dot_dimension_numbers.dot_dimension_numbers
  )
  rhs_group_dims = ragged_dot_dimension_numbers.rhs_group_dimensions
  ragged_dot_dnums = chlo.RaggedDotDimensionNumbers.get(
      lhs_batching_dimensions=list(lhs_batch),
      rhs_batching_dimensions=list(rhs_batch),
      lhs_contracting_dimensions=list(lhs_contracting),
      rhs_contracting_dimensions=list(rhs_contracting),
      lhs_ragged_dimensions=list(
          ragged_dot_dimension_numbers.lhs_ragged_dimensions
      ),
      rhs_group_dimensions=list(rhs_group_dims),
  )
  acc_type = mlir.aval_to_ir_type(ctx.module_context, accumulation_aval)
  result = chlo.ragged_dot(
      acc_type,
      lhs,
      rhs,
      group_sizes,
      ragged_dot_dnums,
      precision_config=chlo_precision_attr(precision),
  )
  (aval_out,) = ctx.avals_out
  result = mlir.lower_with_sharding_in_types(ctx, result, aval_out)
  if accumulation_aval.dtype != aval_out.dtype:
    result = mlir.convert_hlo(ctx, result, accumulation_aval, aval_out)
  return [result]


mlir.register_lowering(ragged_dot_general_p, _ragged_dot_general_lower)

for platform in ['tpu', 'gpu']:
  mlir.register_lowering(
      ragged_dot_general_p,
      partial(_ragged_dot_general_lower, platform=platform),
      platform=platform,
  )


def _broadcast_in_dim_shape_rule(operand, *, shape, broadcast_dimensions,
                                 sharding):
  _check_shapelike('broadcast_in_dim', 'shape', shape)
  _check_shapelike('broadcast_in_dim', 'broadcast_dimensions',
                   broadcast_dimensions)
  operand_ndim = np.ndim(operand)
  if operand_ndim != len(broadcast_dimensions):
    msg = ('broadcast_in_dim broadcast_dimensions must have length equal to '
           'operand ndim; got broadcast_dimensions {} for operand ndim {}.')
    raise TypeError(msg.format(broadcast_dimensions, operand_ndim))
  if len(shape) < operand_ndim:
    msg = ('broadcast_in_dim target broadcast shape must have equal or higher rank '
           'to the operand shape; got operand ndim {} and target broadcast ndim {}.')
    raise TypeError(msg.format(operand_ndim, len(shape)))
  if not set(broadcast_dimensions).issubset(set(range(len(shape)))):
    msg = ('broadcast_in_dim broadcast_dimensions must be a subset of output '
           'dimensions, got {} for operand ndim {} and shape {}.')
    raise TypeError(msg.format(broadcast_dimensions, operand_ndim, shape))
  if not all(core.definitely_equal_one_of_dim(operand.shape[i],
                                              [1, shape[broadcast_dimensions[i]]])
             for i in range(operand_ndim)):
    msg = (
        "broadcast_in_dim operand dimension sizes must either be 1, or be "
        "equal to their corresponding dimensions in the target broadcast "
        "shape; got operand of shape {}, target broadcast shape {}, "
        "broadcast_dimensions {} ")
    raise TypeError(msg.format(
        tuple(core.replace_tracer_for_error_message(d) for d in operand.shape),
        shape, broadcast_dimensions))
  if len(broadcast_dimensions) != len(set(broadcast_dimensions)):
    msg = ("broadcast_in_dim broadcast_dimensions must not contain duplicates, "
           "got broadcast_dimensions {}")
    raise TypeError(msg.format(broadcast_dimensions))
  return shape

def _broadcast_in_dim_sharding_rule(operand, *, shape, broadcast_dimensions,
                                    sharding):
  bds = set(broadcast_dimensions)
  orig_spec = iter(operand.sharding.spec.partitions)
  new_spec = [next(orig_spec) if i in bds else None for i in range(len(shape))]
  assert next(orig_spec, None) is None
  if sharding is not None:
    lax_utils._check_no_collectives_dim_change(
        'broadcast_in_dim', new_spec, sharding.spec.partitions)
    return sharding
  mesh = (get_abstract_mesh() if operand.sharding.mesh.empty else
          operand.sharding.mesh)
  return operand.sharding.update(
      mesh=mesh, spec=operand.sharding.spec.update(partitions=new_spec))

def _broadcast_in_dim_unreduced_rule(operand, sharding):
  if (sharding is not None and sharding.mesh.explicit_axes and
      sharding.mesh.are_all_axes_explicit_or_manual):
    assert not operand.mat.unreduced
    if operand.sharding.spec.unreduced:
      if operand.sharding.spec.unreduced != sharding.spec.unreduced:
        raise ValueError(
            'out_sharding passed to broadcast_in_dim must be unreduced over'
            f' the same mesh axes as operand. Got out_sharding:'
            f' {sharding.spec} and operand type: {operand.str_short(True)}')
      if operand.sharding.spec.unreduced_kind != sharding.spec.unreduced_kind:
        raise ValueError(
            'out_sharding passed to broadcast_in_dim must have the same'
            f' unreduced_kind as operand. Got out_sharding: {sharding.spec}'
            f' and operand type: {operand.str_short(True)}')
    elif (sharding.spec.unreduced and
          sharding.spec.unreduced_kind is not UnreducedKind.sum):
      raise ValueError(
          '`out_sharding` passed to `broadcast_in_dim` can only contain'
          f' unreduced of kind `sum` when operand is not unreduced.'
          f' Got out_sharding={sharding}')
    return sharding.spec.unreduced, sharding.spec.unreduced_kind
  return getu(operand, None)

def _broadcast_in_dim_reduced_rule(operand, sharding):
  if (sharding is not None and sharding.mesh.explicit_axes and
      sharding.mesh.are_all_axes_explicit_or_manual):
    assert not operand.mat.reduced
    return sharding.spec.reduced
  return getr(operand)

def _broadcast_in_dim_ur_rule(operand, *, shape, broadcast_dimensions, sharding):
  out_unreduced, kind = _broadcast_in_dim_unreduced_rule(operand, sharding)
  out_reduced = _broadcast_in_dim_reduced_rule(operand, sharding)
  return out_unreduced, out_reduced, kind

def _broadcast_in_dim_memory_space_rule(operand, *, shape, broadcast_dimensions,
                                        sharding):
  return operand.memory_space

def _broadcast_in_dim_typecheck_rule(
    _, operand, shape, broadcast_dimensions, sharding):
  out_aval, effects = broadcast_in_dim_p.abstract_eval(
      operand.aval, shape=shape, broadcast_dimensions=broadcast_dimensions,
      sharding=sharding)
  return [out_aval], effects

def _broadcast_in_dim_transpose_rule(ct, operand,
                                     shape, broadcast_dimensions, sharding):
  if not isinstance(operand, ad.UndefinedPrimal):
    return [None]  # transpose wrt literal
  if type(ct) is ad_util.Zero:
    return [ad_util.Zero(operand.aval)]
  ct_s = operand.aval.sharding
  unit_dims = [
      i for i, (sh, spec) in enumerate(zip(operand.aval.shape, ct_s.spec.partitions))
      if core.definitely_equal(sh, 1) and spec is None
  ]
  bdims = tuple_delete(broadcast_dimensions, unit_dims)
  axes = tuple_delete(tuple(range(len(shape))), bdims)
  ct_s = ct_s.update(spec=ct_s.spec.update(
      partitions=tuple_delete(ct_s.spec.partitions, unit_dims)))
  return [expand_dims(reduce_sum(ct, axes, out_sharding=ct_s), unit_dims)]

def _broadcast_in_dim_batch_rule(axis_data, batched_args, batch_dims, shape,
                                 broadcast_dimensions, sharding):
  # `shape` is the target shape. broadcast_dimensions gives indices where
  # dimensions of the input have to go: dimension i of the input becomes
  # dimension broadcast_dimensions[i] of the output.
  operand, = batched_args
  operand_bdim, = batch_dims
  if operand_bdim is None:
    out = broadcast_in_dim_p.bind(
        operand, shape=shape, broadcast_dimensions=broadcast_dimensions,
        sharding=sharding)
    return out, None
  new_operand = batching.moveaxis(operand, operand_bdim, 0)
  new_broadcast_dimensions = (0,) + tuple(np.add(1, broadcast_dimensions))
  new_shape = (operand.shape[operand_bdim],) + shape

  if sharding is not None:
    sharding = batching.get_sharding_for_vmap(axis_data, sharding, 0)

  result = broadcast_in_dim(new_operand, new_shape, new_broadcast_dimensions,
                            out_sharding=sharding)
  return result, 0

def _broadcast_in_dim_fwd_rule(eqn):
  v, = eqn.invars
  if (core.definitely_equal_shape(eqn.params['shape'], v.aval.shape)
      and (eqn.params['sharding'] is None or
           eqn.params['sharding'] == v.aval.sharding)):
    return [0], None
  else:
    return [None], eqn

def _broadcast_in_dim_staging_rule(
    trace, source_info, x, shape, broadcast_dimensions, sharding):
  params = dict(shape=shape, broadcast_dimensions=broadcast_dimensions,
                sharding=sharding)
  return trace.default_process_primitive(broadcast_in_dim_p, (x,), params,
                                         source_info=source_info)

def _broadcast_in_dim_jvp_rule(primals, tangents, *, shape, broadcast_dimensions,
                               sharding):
  operand, = primals
  operand_dot, *_ = tangents
  y = broadcast_in_dim_p.bind(operand, shape=shape,
                              broadcast_dimensions=broadcast_dimensions,
                              sharding=sharding)
  if type(operand_dot) is ad_util.Zero:
    y_dot = ad_util.p2tz(y)
  else:
    y_dot = broadcast_in_dim_p.bind(operand_dot, shape=shape,
                                    broadcast_dimensions=broadcast_dimensions,
                                    sharding=sharding)
  return y, y_dot

def _broadcast_in_dim_partial_eval(
    trace, operand, shape, broadcast_dimensions, sharding):
  return trace.default_process_primitive(
      broadcast_in_dim_p, (operand,),
      dict(shape=shape, broadcast_dimensions=broadcast_dimensions,
           sharding=sharding))

def _broadcast_in_dim_layout_rule(out_aval, operand, *, shape,
                                  broadcast_dimensions, sharding):
  if operand.ndim == 0:
    if out_aval.ndim == 0:
      return operand.layout
    return Layout(tuple(range(out_aval.ndim)))

  bcast_set = set(broadcast_dimensions)
  new_dims = [i for i in range(out_aval.ndim) if i not in bcast_set]
  out_m2m = (*new_dims,
             *(broadcast_dimensions[d] for d in operand.layout.major_to_minor))
  assert sorted(out_m2m) == list(range(out_aval.ndim))

  if operand.layout.tiling:
    tiles = operand.layout.tiling[0]
    for op_d, out_d, tile_size in zip(
        operand.layout.major_to_minor[-len(tiles):], out_m2m[-len(tiles):], tiles):
      in_size, out_size = operand.shape[op_d], out_aval.shape[out_d]
      if in_size != out_size and (
          in_size == 1 or out_size == 1 or
          in_size < tile_size or out_size < tile_size):
        raise ValueError(
            '`broadcast_in_dim` cannot change the shard shape of a tiled minor'
            f' dimension below its tile size (or from/to size 1). Dimension'
            f' {op_d} has tile size {tile_size}, input shard shape'
            f' {operand.shape}, and output shard shape {out_aval.shape} with'
            f' layout {operand.layout}.')
    if operand.ndim == 1 and out_aval.ndim >= 2:
      return operand.layout.update(major_to_minor=out_m2m, tiling=None)
  return operand.layout.update(major_to_minor=out_m2m)

def _broadcast_in_dim_lower(ctx, x, shape, broadcast_dimensions,
                            sharding) -> Sequence[ir.Value]:
  aval_out, = ctx.avals_out
  out = mlir.broadcast_in_dim(ctx, x, aval_out,
                              broadcast_dimensions=broadcast_dimensions)
  return [mlir.lower_with_explicit_types(ctx, out, aval_out)]

def _broadcast_in_dim_pp_rule(eqn, context, settings):
  params = dict(eqn.params)
  if not params['broadcast_dimensions']:
    del params['broadcast_dimensions']  # don't show trivial case
  del params['shape']  # implied by let binder type
  params.pop('sharding', None)  # implied by let binder type
  return core._pp_eqn(eqn.replace(params=params), context, settings)

broadcast_in_dim_p = standard_primitive(
    _broadcast_in_dim_shape_rule, input_dtype, 'broadcast_in_dim',
    sharding_rule=_broadcast_in_dim_sharding_rule,
    vma_rule=partial(core.standard_vma_rule, 'broadcast_in_dim'),
    ur_rule=_broadcast_in_dim_ur_rule,
    memory_space_rule=_broadcast_in_dim_memory_space_rule,
    layout_rule=_broadcast_in_dim_layout_rule)
broadcast_in_dim_p.def_impl(partial(dispatch.apply_primitive, broadcast_in_dim_p))
ad.primitive_jvps[broadcast_in_dim_p] = _broadcast_in_dim_jvp_rule
ad.primitive_transposes[broadcast_in_dim_p] = _broadcast_in_dim_transpose_rule
batching.fancy_primitive_batchers[broadcast_in_dim_p] = _broadcast_in_dim_batch_rule
pe.forwarding_rules[broadcast_in_dim_p] = _broadcast_in_dim_fwd_rule
pe.custom_partial_eval_rules[broadcast_in_dim_p] = _broadcast_in_dim_partial_eval
pe.custom_staging_rules[broadcast_in_dim_p] = _broadcast_in_dim_staging_rule
core.custom_typechecks[broadcast_in_dim_p] = _broadcast_in_dim_typecheck_rule

def _broadcast_in_dim_collective_rule(
    in_avals, out_avals, *, shape, broadcast_dimensions, sharding):
  from jax._src.lax import parallel
  del shape, sharding
  in_aval, = in_avals
  out_aval, = out_avals
  out_parts = out_aval.sharding.spec.partitions
  out_shard_shape = out_aval.sharding.shard_shape(out_aval.shape)
  per_shard_params = {'shape': out_shard_shape, 'sharding': None}

  slice_dims = []
  for i, (in_size, in_s, out_dim) in enumerate(zip(
      in_aval.shape, in_aval.sharding.spec.partitions, broadcast_dimensions)):
    if in_s == out_parts[out_dim] or (in_s is None and in_size == 1):
      continue
    if in_s is not None:
      raise NotImplementedError
    assert in_s is None and out_parts[out_dim] is not None
    slice_dims.append((i, out_dim))

  if not slice_dims:
    return core.PartitioningRule(per_shard_params=per_shard_params)
  else:
    def _slice_to_shard(x_shard):
      starts = [np.int32(0)] * x_shard.ndim
      sizes = list(x_shard.shape)
      for i, out_dim in slice_dims:
        sizes[i] = out_shard_shape[out_dim]
        starts[i] = parallel.axis_index(out_parts[out_dim]) * sizes[i]
      return [slicing.dynamic_slice(
          x_shard, starts, sizes, allow_negative_indices=False)]

    return core.PartitioningRule(
        in_collective=_slice_to_shard, per_shard_params=per_shard_params)

mlir.register_lowering(
    broadcast_in_dim_p, _broadcast_in_dim_lower)
core.collective_rules[broadcast_in_dim_p] = (
    _broadcast_in_dim_collective_rule)
core.pp_eqn_rules[broadcast_in_dim_p] = _broadcast_in_dim_pp_rule
lax_utils.register_unreduced_lojax(broadcast_in_dim_p, 'sharding')


def _tile_lower(ctx, x, reps) -> Sequence[ir.Value]:
  aval_out, = ctx.avals_out
  x_aval, = ctx.avals_in
  expand_shape = tuple(j for i in x_aval.shape for j in [1, i])
  expand_sharding = NamedSharding(
      x_aval.sharding.mesh.abstract_mesh,
      P(*tuple(s for d in x_aval.sharding.spec for s in [None, d])),
  )
  reshaped_aval = x_aval.update(shape=expand_shape, sharding=expand_sharding)
  reshaped = mlir.reshape(ctx, x, reshaped_aval)
  reshaped = mlir.lower_with_sharding_in_types(ctx, reshaped, reshaped_aval)
  broadcast_shape = tuple(k for pair in zip(reps, x_aval.shape) for k in pair)
  broadcasted_aval = x_aval.update(
      shape=broadcast_shape, sharding=expand_sharding)
  broadcasted = mlir.broadcast_in_dim(ctx, reshaped,
      broadcasted_aval, broadcast_dimensions=tuple(range(2 * x_aval.ndim)))
  broadcasted = mlir.lower_with_sharding_in_types(
      ctx, broadcasted, broadcasted_aval)
  out = mlir.reshape(ctx, broadcasted, aval_out)
  return [mlir.lower_with_sharding_in_types(ctx, out, aval_out)]

def _tile_sharding_rule(x, *, reps):
  for i, (r, sh) in enumerate(zip(reps, x.sharding.spec)):
    if r != 1 and sh is not None:
      raise core.ShardingTypeError(
          f'Operand cannot be sharded on dimension {i} when the tiling is'
          f' non-trivial. Got input type: {x} with reps: {reps}')
  return x.sharding

def _tile_abstract_eval(x, reps):
  if x.ndim != len(reps):
    raise TypeError(
        f"reps length must be equal to the ndim of x, got {len(reps)=} "
        f"and {x.ndim=}.")
  out_s = lax_utils.call_sharding_rule(
      tile_p, _tile_sharding_rule, None, None, x, reps=reps)
  out_aval = x.update(shape=tuple(np.multiply(x.shape, reps)), sharding=out_s)
  out_layout = lax_utils.call_layout_rule(
      tile_p, None, [x], [out_aval], reps=reps)
  return out_aval.update(layout=out_layout)

def _tile_transpose_rule(ct, operand, *, reps):
  if type(ct) is ad_util.Zero:
    return [ad_util.Zero(operand.aval)]
  if not isinstance(operand, ad.UndefinedPrimal):
    return [None]  # transpose wrt literal
  out_spec = tuple(s for sp in operand.aval.sharding.spec for s in [None, sp])
  ct_reshaped = reshape(
      ct, tuple(k for pair in zip(reps, operand.aval.shape) for k in pair),
      out_sharding=operand.aval.sharding.update(spec=out_spec))
  axes = tuple(2 * i for i in range(operand.aval.ndim))
  return [reduce_sum(ct_reshaped, axes)]

def _tile_batch_rule(batched_args, batch_dims, *, reps):
  operand, = batched_args
  bdim, = batch_dims
  new_reps = list(reps)
  new_reps.insert(bdim, 1)
  return tile(operand, reps=new_reps), bdim

tile_p = core.Primitive('tile')
tile_p.def_abstract_eval(_tile_abstract_eval)
tile_p.def_impl(partial(dispatch.apply_primitive, tile_p))
ad.deflinear2(tile_p, _tile_transpose_rule)
batching.primitive_batchers[tile_p] = _tile_batch_rule
mlir.register_lowering(
    tile_p, _tile_lower)
core.collective_rules[tile_p] = _unop_collective_rule


def _clamp_shape_rule(min, operand, max):
  if min.shape and min.shape != operand.shape:
    raise TypeError("clamp requires min.shape == operand.shape or min.shape == "
                    f"(), got min.shape={min.shape}, {operand.shape=}.")
  if max.shape and max.shape != operand.shape:
    raise TypeError("clamp requires max.shape == operand.shape or max.shape == "
                    f"(), got max.shape={max.shape}, {operand.shape=}.")
  return operand.shape

def _clamp_sharding_rule(min, operand, max):
  return operand.sharding

_clamp_dtype_rule = partial(naryop_dtype_rule, input_dtype, [_any, _any, _any],
                            'clamp')

def _clamp_batch_rule(batched_args, batch_dims, **params):
  min, x, max = batched_args
  min_bdim, x_bdim, max_bdim = batch_dims
  size = next(x.shape[i] for x, i in zip(batched_args, batch_dims)
              if i is not None)

  # avoid transposes and some broadcasts in special cases
  if min_bdim == x_bdim == max_bdim:
    if np.shape(min) == np.shape(x) == np.shape(max):
      return clamp_p.bind(min, x, max), x_bdim
    elif np.ndim(min) == np.ndim(max) == 0:
      return clamp_p.bind(min, x, max), x_bdim
    elif np.ndim(min) == np.ndim(max) == 1:
      min = broadcast_in_dim(min, x.shape, [min_bdim])
      max = broadcast_in_dim(max, x.shape, [max_bdim])
      return clamp_p.bind(min, x, max), x_bdim
  elif np.ndim(min) == 0 and np.ndim(max) == 0 and x_bdim is not None:
    return clamp_p.bind(min, x, max), x_bdim

  min = batching.bdim_at_front(min, min_bdim, size) if np.shape(min) else min
  max = batching.bdim_at_front(max, max_bdim, size) if np.shape(max) else max
  x = batching.bdim_at_front(x, x_bdim, size) if np.shape(x) else x
  if np.ndim(min) == 0 and np.ndim(x) > 0:
    min = broadcast(min, x.shape)
  if np.ndim(max) == 0 and np.ndim(x) > 0:
    max = broadcast(max, x.shape)
  if 0 < np.ndim(min) < np.ndim(x):
    assert np.ndim(min) == 1, np.ndim(min)
    min = broadcast_in_dim(min, x.shape, [0])
  if 0 < np.ndim(max) < np.ndim(x):
    assert np.ndim(max) == 1, np.ndim(max)
    max = broadcast_in_dim(max, x.shape, [0])
  if np.ndim(min) > np.ndim(x):
    assert np.ndim(x) == 0, np.ndim(x)
    x = broadcast(x, min.shape)
  return clamp_p.bind(min, x, max), 0

def _clamp_layout_rule(out_aval, min, operand, max):
  if min.ndim and min.layout != operand.layout:
    raise ValueError(
        'layout of all inputs passed to `clamp` must be the same. Got min'
        f' with layout: {min.layout} and operand with layout:'
        f' {operand.layout}')
  if max.ndim and max.layout != operand.layout:
    raise ValueError(
        'layout of all inputs passed to `clamp` must be the same. Got max'
        f' with layout: {max.layout} and operand with layout:'
        f' {operand.layout}')
  return operand.layout

clamp_p = standard_primitive(_clamp_shape_rule, _clamp_dtype_rule, 'clamp',
                             sharding_rule=_clamp_sharding_rule,
                             vma_rule=partial(core.standard_vma_rule, 'clamp'),
                             layout_rule=_clamp_layout_rule)
ad.defjvp(clamp_p,
          lambda g, min, operand, max:
          select(bitwise_and(gt(min, operand), lt(min, max)),
                 g, _zeros(operand)),
          lambda g, min, operand, max:
          select(bitwise_and(gt(operand, min), lt(operand, max)),
                 g, _zeros(operand)),
          lambda g, min, operand, max:
          select(lt(max, operand), g, _zeros(operand)))
batching.primitive_batchers[clamp_p] = _clamp_batch_rule
mlir.register_lowering(
    clamp_p, partial(_nary_lower_hlo, hlo.clamp))
core.collective_rules[clamp_p] = _naryop_collective_rule

def _concatenate_shape_rule(*operands, **kwargs):
  dimension = kwargs.pop('dimension')
  if not operands:
    msg = "concatenate expects at least one operand, got 0."
    raise TypeError(msg)
  if not all(isinstance(operand, ShapedArray) for operand in operands):
    msg = "All objects to concatenate must be arrays, got {}."
    op = next(op for op in operands if not isinstance(op, ShapedArray))
    raise TypeError(msg.format(type(op)))
  if len({operand.ndim for operand in operands}) != 1:
    msg = "Cannot concatenate arrays with different numbers of dimensions: got {}."
    raise TypeError(msg.format(", ".join(str(o.shape) for o in operands)))
  if not 0 <= dimension < operands[0].ndim:
    msg = "concatenate dimension out of bounds: dimension {} for shapes {}."
    raise TypeError(msg.format(dimension, ", ".join([str(o.shape) for o in operands])))
  shapes = [operand.shape[:dimension] + operand.shape[dimension+1:]
            for operand in operands]
  if shapes[:-1] != shapes[1:]:
    msg = ("Cannot concatenate arrays with shapes that differ in dimensions "
           "other than the one being concatenated: concatenating along "
           "dimension {} for shapes {}.")
    shapes = [operand.shape for operand in operands]
    raise TypeError(msg.format(dimension, ", ".join(map(str, shapes))))

  concat_size = sum(o.shape[dimension] for o in operands)
  ex_shape = operands[0].shape
  return ex_shape[:dimension] + (concat_size,) + ex_shape[dimension+1:]

def _concatenate_sharding_rule(*operands, **kwargs):
  non_empty_s = [o.sharding for o in operands if not o.sharding.mesh.empty]
  if not non_empty_s:
    return core.get_cur_mesh_sharding()
  if not all(s == non_empty_s[0] for s in non_empty_s):
    ss = ", ".join(str(o.sharding) for o in operands)
    raise core.ShardingTypeError(
        f"All operands should have the same sharding. Got shardings {ss}")
  return non_empty_s[0]

def _concatenate_reduced_rule(*operands, **kwargs):
  out_reduced = getr(operands[0])
  if any(getr(o) != out_reduced for o in operands[1:]):
    raise core.ShardingTypeError(
        'All operands should be reduced along the same mesh axes. Got reduced'
        f' specs: {[getr(o) for o in operands]}')
  return out_reduced

def _concatenate_unreduced_rule(*operands, **kwargs):
  out_unreduced, kind = getu(operands[0], None)
  if any(getu(o, None) != (out_unreduced, kind) for o in operands[1:]):
    raise core.ShardingTypeError(
        'All operands should be unreduced along the same mesh axes and have the'
        f' same unreduced_kind. Got unreduced specs:'
        f' {[getu(o, None) for o in operands]}')
  return out_unreduced, kind

def _concatenate_ur_rule(*operands, **kwargs):
  out_unreduced, kind = _concatenate_unreduced_rule(*operands, **kwargs)
  out_reduced = _concatenate_reduced_rule(*operands, **kwargs)
  return out_unreduced, out_reduced, kind

def _concatenate_dtype_rule(*operands, **kwargs):
  check_same_dtypes('concatenate', *operands)
  return operands[0].dtype

def _concatenate_transpose_rule(ct, *operands, dimension):
  operand_shapes = [o.aval.shape if ad.is_undefined_primal(o) else o.shape
                    for o in operands]
  if type(ct) is ad_util.Zero:
    return [ad_util.Zero(o.aval) if ad.is_undefined_primal(o) else None
            for o in operands]
  else:
    return split(ct, tuple(shape[dimension] for shape in operand_shapes),
                 axis=dimension)

def _concatenate_batch_rule(batched_args, batch_dims, *, dimension):
  size = next(op.shape[bdim] for op, bdim in zip(batched_args, batch_dims)
              if bdim is not None)
  spec = next(core.typeof(op).sharding.spec[bdim]
              for op, bdim in zip(batched_args, batch_dims) if bdim is not None)
  operands = [batching.moveaxis(op, bdim, 0) if bdim is not None
              else broadcast(
                  op, (size,), out_sharding=core.typeof(op).sharding.update(spec=
                      (spec, *core.typeof(op).sharding.spec)))
              for op, bdim in zip(batched_args, batch_dims)]
  return concatenate(operands, dimension + 1), 0

def _concatenate_layout_rule(out_aval, *operands, dimension):
  first_layout = operands[0].layout
  for o in operands[1:]:
    if o.layout != first_layout:
      raise ValueError(
          'layout of all inputs passed to `concatenate` must be the same. Got'
          f' one operand with layout: {first_layout} and another operand with'
          f' layout: {o.layout}')
  for o in operands:
    lax_utils.check_minor_dims_tile_size('concatenate', o, out_aval)
  return first_layout

concatenate_p = standard_primitive(
    _concatenate_shape_rule, _concatenate_dtype_rule, 'concatenate',
    sharding_rule=_concatenate_sharding_rule,
    vma_rule=partial(core.standard_vma_rule, 'concatenate'),
    ur_rule=_concatenate_ur_rule,
    layout_rule=_concatenate_layout_rule)
ad.deflinear2(concatenate_p, _concatenate_transpose_rule)
ad.primitive_transposes[concatenate_p] = _concatenate_transpose_rule
batching.primitive_batchers[concatenate_p] = _concatenate_batch_rule
lax_utils.register_unreduced_lojax(concatenate_p)

def _concatenate_tree(xs, dimension: int):
  # concatenate can be slow to compile for wide concatenations, so form a
  # tree of concatenations as a workaround especially for op-by-op mode.
  # (https://github.com/jax-ml/jax/issues/653).
  k = 16
  current_xs = list(xs)
  dimension_attr = mlir.i64_attr(dimension)
  while len(current_xs) > 1:
    current_xs = [hlo.concatenate(current_xs[i:i+k], dimension_attr)
                  for i in range(0, len(current_xs), k)]
  return current_xs[0]

def _concatenate_lower(ctx, *xs, dimension):
  aval_out, = ctx.avals_out
  out = _concatenate_tree(xs, dimension)
  return [mlir.lower_with_explicit_types(ctx, out, aval_out)]


def _concatenate_collective_rule(in_avals, out_avals, *, dimension):
  out_aval, = out_avals
  if out_aval.sharding.spec.partitions[dimension] is not None:
    raise NotImplementedError
  return _naryop_collective_rule(in_avals, out_avals)


mlir.register_lowering(
    concatenate_p,
    _concatenate_lower)
core.collective_rules[concatenate_p] = _concatenate_collective_rule

# --- stack and unstack primitives ---

def _stack_shape_rule(*operands, axis):
  if not operands:
    msg = "stack expects at least one operand, got 0."
    raise ValueError(msg)
  if len({op.ndim for op in operands}) != 1:
    msg = "Cannot stack arrays with different numbers of dimensions: got {}."
    raise ValueError(msg.format(", ".join(str(o.shape) for o in operands)))
  if len({op.shape for op in operands}) != 1:
    msg = "All input arrays must have the same shape. Got {}."
    raise ValueError(msg.format(", ".join(str(o.shape) for o in operands)))

  shape = list(operands[0].shape)
  shape.insert(axis, len(operands))
  return tuple(shape)

def _stack_dtype_rule(*operands, axis):
  check_same_dtypes('stack', *operands)
  return operands[0].dtype

def _stack_sharding_rule(*operands, axis):
  non_empty_s = [o.sharding for o in operands if not o.sharding.mesh.empty]
  if not non_empty_s:
    return core.get_cur_mesh_sharding()
  if not all(s == non_empty_s[0] for s in non_empty_s):
    ss = ", ".join(str(o.sharding) for o in operands)
    raise core.ShardingTypeError(
        f"All operands should have the same sharding. Got shardings {ss}")

  s = non_empty_s[0]
  new_spec = list(s.spec.partitions)
  new_spec.insert(axis, None)
  return s.update(spec=s.spec.update(partitions=tuple(new_spec)))

def _stack_transpose_rule(ct, *operands, axis):
  if type(ct) is ad_util.Zero:
    return [ad_util.Zero(o.aval) if ad.is_undefined_primal(o) else None
            for o in operands]
  return unstack_p.bind(ct, axis=axis)

def _stack_lower(ctx, *xs, axis):
  x_aval = ctx.avals_in[0]
  aval_out, = ctx.avals_out
  ndim = x_aval.ndim

  new_shape = list(x_aval.shape)
  new_shape.insert(axis, 1)

  broadcast_dimensions = [i for i in range(ndim + 1) if i != axis]

  out_sharding = aval_out.sharding
  expanded_xs = []
  for x, aval in zip(xs, ctx.avals_in):
    expanded_aval = aval.update(shape=new_shape, sharding=out_sharding)
    expanded_x = mlir.broadcast_in_dim(
        ctx, x, expanded_aval, broadcast_dimensions=broadcast_dimensions)
    expanded_xs.append(expanded_x)

  out = _concatenate_tree(expanded_xs, axis)
  return [mlir.lower_with_explicit_types(ctx, out, aval_out)]

def _stack_batch_rule(batched_args, batch_dims, *, axis):
  bdim = batch_dims[0]
  if all(b == bdim for b in batch_dims) and bdim is not None:
    if axis < bdim:
      out_axis = axis
      out_bdim = bdim + 1
    else:
      out_axis = axis + 1
      out_bdim = bdim
    return stack_p.bind(*batched_args, axis=out_axis), out_bdim
  else:
    size = next(op.shape[bdim] for op, bdim in zip(batched_args, batch_dims)
                if bdim is not None)
    operands = [batching.moveaxis(op, bdim, 0) if bdim is not None
                else broadcast(op, (size,))
                for op, bdim in zip(batched_args, batch_dims)]
    return stack_p.bind(*operands, axis=axis + 1), 0

def _stack_ur_rule(*operands, **kwargs):
  out_unreduced, kind = _concatenate_unreduced_rule(*operands, **kwargs)
  out_reduced = _concatenate_reduced_rule(*operands, **kwargs)
  return out_unreduced, out_reduced, kind

def _stack_layout_rule(out_aval, *operands, axis):
  first_layout = operands[0].layout
  for o in operands[1:]:
    if o.layout != first_layout:
      raise ValueError(
          'layout of all inputs passed to `stack` must be the same. Got'
          f' one operand with layout: {first_layout} and another operand with'
          f' layout: {o.layout}')
  out_m2m = (axis, *(d if d < axis else d + 1 for d in first_layout.major_to_minor))
  assert sorted(out_m2m) == list(range(out_aval.ndim))
  if first_layout.tiling and operands[0].ndim == 1:
    return first_layout.update(major_to_minor=out_m2m, tiling=None)
  return first_layout.update(major_to_minor=out_m2m)

stack_p = standard_primitive(
    _stack_shape_rule, _stack_dtype_rule, 'stack',
    sharding_rule=_stack_sharding_rule,
    vma_rule=partial(core.standard_vma_rule, 'stack'),
    ur_rule=_stack_ur_rule,
    layout_rule=_stack_layout_rule)
ad.deflinear2(stack_p, _stack_transpose_rule)

def _stack_collective_rule(in_avals, out_avals, *, axis):
  out_aval, = out_avals
  out_partitions = out_aval.sharding.spec.partitions
  if out_partitions[axis] is not None:
    raise NotImplementedError
  elem_spec = out_aval.sharding.spec.update(
      partitions=out_partitions[:axis] + out_partitions[axis + 1:])
  elem_aval = in_avals[0].update(sharding=out_aval.sharding.update(spec=elem_spec))
  return _naryop_collective_rule(in_avals, [elem_aval])

mlir.register_lowering(
    stack_p, _stack_lower)
core.collective_rules[stack_p] = _stack_collective_rule
lax_utils.register_unreduced_lojax(stack_p)


def _unstack_shape_rule(operand, *, axis):
  if operand.ndim == 0:
    msg = "unstack requires arrays with rank > 0, however a scalar array of shape {} was passed."
    raise ValueError(msg.format(operand.shape))
  shape = list(operand.shape)
  num_results = shape.pop(axis)
  return (tuple(shape),) * num_results

def _unstack_dtype_rule(operand, *, axis):
  num_results = operand.shape[axis]
  return (operand.dtype,) * num_results

def _unstack_weak_type_rule(operand, *, axis):
  num_results = operand.shape[axis]
  return (operand.weak_type,) * num_results

def _unstack_sharding_rule(operand, *, axis):
  if operand.sharding.spec.partitions[axis] is not None:
    raise core.ShardingTypeError(
        f"unstack operand cannot be sharded on the unstacking axis {axis}. "
        f"Got operand type={operand.str_short(True)}"
    )
  out_shapes = _unstack_shape_rule(operand, axis=axis)
  new_spec = list(operand.sharding.spec.partitions)
  new_spec.pop(axis)
  out_sharding = operand.sharding.update(
    spec=operand.sharding.spec.update(partitions=tuple(new_spec)))
  return [out_sharding] * len(out_shapes)

def _unstack_vma_rule(operand, *, axis):
  out_vma = core.standard_vma_rule('unstack', operand)
  return [out_vma] * operand.shape[axis]

def _unstack_ur_rule(operand, *, axis):
  out_u, kind = getu(operand, None)
  return ([out_u] * operand.shape[axis], [getr(operand)] * operand.shape[axis],
          [kind] * operand.shape[axis])

def _unstack_layout_rule(out_avals, operand, *, axis):
  if axis != operand.layout.major_to_minor[0]:
    raise ValueError(
        f'`unstack` requires `axis` ({axis}) to be the major-most dimension in'
        f' operand layout {operand.layout} for shape {operand.shape}.')
  if operand.layout.tiling:
    tiles = operand.layout.tiling[0]
    if axis in operand.layout.major_to_minor[-len(tiles):]:
      raise ValueError(
          f'`unstack` along axis {axis} cannot remove one of the'
          f' {len(tiles)} tiled minor-most dimensions of operand with shape'
          f' {operand.shape} and layout {operand.layout}.')
  out_m2m = tuple(d if d < axis else d - 1
                  for d in operand.layout.major_to_minor[1:])
  assert sorted(out_m2m) == list(range(operand.ndim - 1))
  out_layout = operand.layout.update(major_to_minor=out_m2m)
  return [out_layout] * len(out_avals)

def _unstack_transpose_rule(cotangents, operand, *, axis):
  if all(type(ct) is ad_util.Zero for ct in cotangents):
    return [ad_util.Zero(operand.aval)]
  cotangents = [ct.instantiate() if type(ct) is ad_util.Zero else ct
                for ct in cotangents]
  return [stack_p.bind(*cotangents, axis=axis)]

def _unstack_lower(ctx, x, *, axis):
  x_aval, = ctx.avals_in

  start_indices = [0] * x_aval.ndim
  limit_indices = list(x_aval.shape)
  strides = (1,) * x_aval.ndim

  slice_shape = list(x_aval.shape)
  slice_shape[axis] = 1
  slice_shape = tuple(slice_shape)

  outs = []
  for aval_out in ctx.avals_out:
    limit_indices[axis] = start_indices[axis] + 1
    slice_out = mlir.slice_op(ctx, x, x_aval.update(shape=slice_shape),
                              start_indices=start_indices,
                              limit_indices=limit_indices, strides=strides)
    squeezed_out = mlir.reshape(ctx, slice_out, aval_out)
    outs.append(mlir.lower_with_explicit_types(ctx, squeezed_out, aval_out))

    start_indices[axis] = limit_indices[axis]

  return outs

def _unstack_batch_rule(batched_args, batch_dims, *, axis):
  operand, = batched_args
  bdim, = batch_dims

  if bdim is None:
    return unstack(operand, axis=axis), (None,) * operand.shape[axis]

  if axis < bdim:
    out_axis = axis
    out_bdim = bdim - 1
  else:
    out_axis = axis + 1
    out_bdim = bdim

  results = unstack_p.bind(operand, axis=out_axis)
  return results, (out_bdim,) * len(results)

unstack_p = core.Primitive('unstack')
unstack_p.multiple_results = True
unstack_p.def_abstract_eval(
    partial(standard_multi_result_abstract_eval, unstack_p, _unstack_shape_rule,
            _unstack_dtype_rule, _unstack_weak_type_rule, _unstack_sharding_rule,
            _unstack_vma_rule, _unstack_ur_rule, _unstack_layout_rule))
unstack_p.def_impl(partial(dispatch.apply_primitive, unstack_p))
ad.deflinear2(unstack_p, _unstack_transpose_rule)
mlir.register_lowering(
    unstack_p, _unstack_lower)
core.collective_rules[unstack_p] = _unop_collective_rule
lax_utils.register_unreduced_lojax(unstack_p)

batching.primitive_batchers[stack_p] = _stack_batch_rule
batching.primitive_batchers[unstack_p] = _unstack_batch_rule


def _split_shape_rule(operand, *, sizes, axis):
  shapes = []
  shape = list(operand.shape)
  if any(s < 0 for s in sizes):
    raise ValueError(
      f"Sizes passed to split must be nonnegative, got {list(sizes)}")
  if operand.shape[axis] != np.sum(sizes):
    raise ValueError(
      f"Sum of sizes {np.sum(sizes)} must be equal to dimension {axis} of the "
      f"operand shape {list(operand.shape)}")
  for size in sizes:
    shape[axis] = size
    shapes.append(tuple(shape))
  return shapes

def _split_dtype_rule(operand, *, sizes, axis):
  return (operand.dtype,) * len(sizes)

def _split_weak_type_rule(operand, *, sizes, axis):
  return (operand.weak_type,) * len(sizes)

def _split_transpose_rule(cotangents, operand, *, sizes, axis):
  assert ad.is_undefined_primal(operand)
  if all(type(t) is ad_util.Zero for t in cotangents):
    return [ad_util.Zero(operand.aval)]
  cotangents = [ct.instantiate() if type(ct) is ad_util.Zero else ct
                for ct in cotangents]
  return [concatenate(cotangents, dimension=axis)]

def _split_batch_rule(batched_args, batch_dims, *, sizes, axis):
  operand, = batched_args
  bdim, = batch_dims
  new_bdims = (bdim,) * len(sizes)
  out = split(operand, sizes=sizes, axis=axis + 1 if axis >= bdim else axis)
  return out, new_bdims

def _split_lower(ctx, x, *, sizes, axis):
  x_aval, = ctx.avals_in
  start_indices = [0] * x_aval.ndim
  limit_indices = list(x_aval.shape)
  strides = (1,) * x_aval.ndim
  outs = []
  for aval_out in ctx.avals_out:
    limit_indices[axis] = start_indices[axis] + aval_out.shape[axis]
    out = mlir.slice_op(ctx, x, aval_out, start_indices=start_indices,
                        limit_indices=limit_indices, strides=strides)
    outs.append(mlir.lower_with_explicit_types(ctx, out, aval_out))
    start_indices[axis] = limit_indices[axis]
  return outs

def _split_sharding_rule(operand, *, sizes, axis):
  # TODO(yashkatariya): Once JAX supports uneven sharding at the top level,
  # change this logic to `return operand.sharding` directly.
  out_shapes = _split_shape_rule(operand, sizes=sizes, axis=axis)
  return [slicing._get_sharding_for_varying_out_shape(out_sh, operand, 'split')
          for out_sh in out_shapes]

def _split_ur_rule(operand, *, sizes, axis):
  out_shapes = _split_shape_rule(operand, sizes=sizes, axis=axis)
  out_u, kind = getu(operand, None)
  return ([out_u] * len(out_shapes), [getr(operand)] * len(out_shapes),
          [kind] * len(out_shapes))

def _split_vma_rule(operand, *, sizes, axis):
  out_vma = core.standard_vma_rule('split', operand)
  out_shapes = _split_shape_rule(operand, sizes=sizes, axis=axis)
  return [out_vma] * len(out_shapes)

def _split_layout_rule(out_avals, operand, *, sizes, axis):
  for out_aval in out_avals:
    lax_utils.check_minor_dims_tile_size('split', operand, out_aval)
  return [operand.layout] * len(sizes)

split_p = core.Primitive('split')
split_p.multiple_results = True
split_p.def_abstract_eval(
    partial(standard_multi_result_abstract_eval, split_p, _split_shape_rule,
            _split_dtype_rule, _split_weak_type_rule, _split_sharding_rule,
            _split_vma_rule, _split_ur_rule, _split_layout_rule))
split_p.def_impl(partial(dispatch.apply_primitive, split_p))
ad.deflinear2(split_p, _split_transpose_rule)
batching.primitive_batchers[split_p] = _split_batch_rule

def _split_collective_rule(in_avals, out_avals, *, sizes, axis):
  del out_avals, sizes
  in_aval, = in_avals
  if in_aval.sharding.spec.partitions[axis] is not None:
    raise NotImplementedError
  return core.PartitioningRule()

mlir.register_lowering(
    split_p, _split_lower)
core.collective_rules[split_p] = _split_collective_rule
lax_utils.register_unreduced_lojax(split_p)

def _pad_dtype_rule(operand, padding_value, *, padding_config):
  if operand.dtype != padding_value.dtype:
    msg = "pad operand and padding_value must be same dtype: got {} and {}."
    raise TypeError(msg.format(operand.dtype, padding_value.dtype))

  return input_dtype(operand, padding_value)

def _pad_shape_rule(operand, padding_value, *, padding_config):
  if np.ndim(padding_value) != 0:
    raise ValueError(f"padding_value must be a scalar; got {np.shape(padding_value)=}")
  op_shape = np.shape(operand)
  if not len(padding_config) == np.ndim(operand):
    raise ValueError("length of padding_config must equal the number of axes "
                     f"of operand, got padding_config {padding_config} "
                     f"for operand shape {op_shape}")
  if not all(i >= 0 for _, _, i in padding_config):
    raise ValueError("interior padding in padding_config must be nonnegative, "
                     f"got padding_config {padding_config}")
  result = tuple(l + h + core.dilate_dim(d, i + 1)
                 for (l, h, i), d in zip(padding_config, op_shape))
  if not all(d >= 0 for d in result):
    msg = (f"Dimension size after padding is not at least 0, "
           f"got result shape {result}, for padding_config {padding_config}"
           f" and operand shape {op_shape}")
    raise ValueError(msg)
  return result

def _pad_sharding_rule(operand, padding_value, *, padding_config):
  # TODO(yashkatariya): Once JAX supports uneven sharding at the top level,
  # change this logic to `return operand.sharding` directly.
  out_shape = _pad_shape_rule(operand, padding_value,
                              padding_config=padding_config)
  return slicing._get_sharding_for_varying_out_shape(
      out_shape, operand, 'padding')

def _pad_ur_rule(operand, padding_value, *, padding_config):
  op_u, op_k = core.getu(operand, None)
  pv_u, pv_k = core.getu(padding_value, None)
  if op_u != pv_u or (op_u and op_k is not pv_k):
    raise core.ShardingTypeError(
        'pad operand and padding_value must be unreduced along the same mesh'
        f' axes and have the same unreduced_kind. Got operand={operand} and'
        f' padding_value={padding_value}')
  if op_u and op_k is not UnreducedKind.sum:
    raise core.ShardingTypeError(
        f'pad only supports UnreducedKind.sum, got {op_k} on operand={operand}')
  op_r, pv_r = core.getr(operand), core.getr(padding_value)
  if op_r != pv_r:
    raise core.ShardingTypeError(
        'pad operand and padding_value must be reduced along the same mesh'
        f' axes. Got operand={operand} and padding_value={padding_value}')
  kind = UnreducedKind.sum if op_u else None
  return op_u, op_r, kind

def _pad_transpose(t, operand, padding_value, *, padding_config):
  if type(t) is ad_util.Zero:
    t_operand = ad_util.Zero(operand.aval) if ad.is_undefined_primal(operand) else None
    t_padv = ad_util.Zero(padding_value.aval) if ad.is_undefined_primal(padding_value) else None
  else:
    lo, hi, interior = util.unzip3(padding_config)
    total = lambda x: reduce_sum(x, list(range(t.ndim)))

    def t_op():
      unpad_config = safe_zip(np.negative(lo), np.negative(hi),
                              np.zeros_like(interior))
      unpadded = pad(t, _zero(t), unpad_config)
      return slicing.slice(unpadded, list(np.zeros_like(lo)), unpadded.shape,
                           list(np.add(interior, 1)))

    t_operand = t_padv = None
    if ad.is_undefined_primal(operand) or ad.is_undefined_primal(padding_value):
      unpadded_op = t_op()
      if ad.is_undefined_primal(operand):
        t_operand = unpadded_op
      if ad.is_undefined_primal(padding_value):
        t_padv = sub(total(t), total(unpadded_op))
  return [t_operand, t_padv]

def _pad_batch_rule(batched_args, batch_dims, *, padding_config):
  operand, padding_value = batched_args
  operand_bdim, padding_value_bdim = batch_dims
  if operand_bdim is None:
    operand_bdim = 0
    operand = broadcast(operand, (padding_value.shape[padding_value_bdim],))

  padding_config = list(padding_config)
  padding_config.insert(operand_bdim, (0, 0, 0))
  if padding_value_bdim is None:
    return pad(operand, padding_value, padding_config), operand_bdim

  assert padding_value_bdim == 0, padding_value_bdim

  x = pad(operand, _zero(operand), padding_config)
  mask = pad(full_like(operand, True, np.bool_), False, padding_config)
  broadcasted_padding = broadcast_in_dim(padding_value, x.shape,
                                         (operand_bdim,))
  return select(mask, x, broadcasted_padding), operand_bdim

pad_p = standard_primitive(_pad_shape_rule, _pad_dtype_rule, 'pad',
                           sharding_rule=_pad_sharding_rule,
                           vma_rule=partial(core.standard_vma_rule, 'pad'),
                           ur_rule=_pad_ur_rule)
ad.deflinear2(pad_p, _pad_transpose)
batching.primitive_batchers[pad_p] = _pad_batch_rule

def _pad_lower(ctx, x, padding_value, *, padding_config):
  aval_out, = ctx.avals_out
  low, high, interior = util.unzip3(padding_config)
  out = mlir.pad(ctx, aval_out, x, padding_value, low, high, interior)
  return [mlir.lower_with_sharding_in_types(ctx, out, aval_out)]

def _pad_collective_rule(in_avals, out_avals, *, padding_config):
  in_aval, _ = in_avals
  if any(s is not None and cfg != (0, 0, 0)
         for s, cfg in zip(in_aval.sharding.spec.partitions, padding_config)):
    raise NotImplementedError
  return core.PartitioningRule()

mlir.register_lowering(
    pad_p, _pad_lower)
core.collective_rules[pad_p] = _pad_collective_rule
lax_utils.register_unreduced_lojax(pad_p)


# The squeeze primitive exists for the benefit of masking and other
# transformations that need to keep track of axis identity.
# For example, consider reshaping a 2D array with shape (1, N) into a 1D array
# with shape (N,). This results in the following JAXpr:
#   reshape[ dimension=None new_sizes=(N,) ]
# For N > 1, we can match up the output array axis with the second axis of the
# input. But for N = 1, it is not clear how axes match up: all we know from the
# JAXpr is that we are reshaping from (1, 1) to (1,).
# In contrast, squeeze[ dimensions=(0,) ] is unambiguous.

def _squeeze_dtype_rule(operand, *, dimensions):
  return operand.dtype

def _squeeze_shape_rule(operand, *, dimensions):
  return _compute_squeeze_shape(np.shape(operand), dimensions)

def _squeeze_sharding_rule(operand, *, dimensions):
  dims_set = set(dimensions)
  new_spec = tuple(s for i, s in enumerate(operand.sharding.spec.partitions)
                   if i not in dims_set)
  return operand.sharding.update(
      spec=operand.sharding.spec.update(partitions=new_spec))

def _squeeze_ur_rule(operand, *, dimensions):
  out_unreduced, kind = core.getu(operand, None)
  return out_unreduced, core.getr(operand), kind

def _compute_squeeze_shape(shape, dimensions):
  dims_set = set(dimensions)
  if len(dims_set) != len(dimensions):
    raise ValueError(f"dimensions are not unique: {dimensions}")
  if not all(0 <= d < len(shape) for d in dims_set):
    raise ValueError(f"dimensions outside range [0, ndim): {dimensions}")
  if any(not core.definitely_equal(shape[d], 1) for d in dimensions):
    raise ValueError(
        "cannot select an axis to squeeze out which has size not equal to "
        f"one, got {shape=} and {dimensions=}")
  return tuple(s for i, s in enumerate(shape) if i not in dims_set)

def _squeeze_transpose_rule(t, operand, *, dimensions):
  assert ad.is_undefined_primal(operand)
  return [expand_dims(t, dimensions)]

def _squeeze_batch_rule(batched_args, batch_dims, *, dimensions):
  operand, = batched_args
  bdim, = batch_dims
  operand = batching.moveaxis(operand, bdim, 0)
  dimensions = tuple(np.add(1, dimensions))

  result_shape = _compute_squeeze_shape(operand.shape, dimensions)
  bdim_out = canonicalize_axis(0, len(result_shape))
  return squeeze(operand, dimensions=dimensions), bdim_out

def _squeeze_layout_rule(out_aval, operand, *, dimensions):
  return _reshape_layout_rule(out_aval, operand, new_sizes=out_aval.shape,
                              dimensions=None, sharding=None)

squeeze_p = standard_primitive(
    _squeeze_shape_rule, _squeeze_dtype_rule, 'squeeze',
    sharding_rule=_squeeze_sharding_rule,
    vma_rule=partial(core.standard_vma_rule, 'squeeze'),
    ur_rule=_squeeze_ur_rule, layout_rule=_squeeze_layout_rule)
ad.deflinear2(squeeze_p, _squeeze_transpose_rule)
batching.primitive_batchers[squeeze_p] = _squeeze_batch_rule

def _squeeze_lower(ctx, operand, *, dimensions):
  del dimensions  # Implied by the output aval.
  aval_out, = ctx.avals_out
  out = mlir.reshape(ctx, operand, aval_out)
  return [mlir.lower_with_explicit_types(ctx, out, aval_out)]

mlir.register_lowering(
    squeeze_p, _squeeze_lower)
core.collective_rules[squeeze_p] = _unop_collective_rule
lax_utils.register_unreduced_lojax(squeeze_p)


def shape_as_value(shape: core.Shape):
  """Converts a shape that may contain Poly values into a JAX value."""
  dtype = lax_utils.int_dtype_for_shape(shape, signed=True)
  if len(shape) == 0:
    return full((0,), np.array(0, dtype=dtype))
  if core.is_constant_shape(shape):
    return np.asarray(shape, dtype=dtype)
  dims = [
      expand_dims(convert_element_type(core.dimension_as_value(d), dtype),
                  (0,))
      for d in shape
  ]
  return concatenate(dims, dimension=0)

def _reshape_shape_rule(operand, *, new_sizes, dimensions, sharding):
  if not all(d >= 0 for d in new_sizes):
    msg = 'reshape new_sizes must all be positive, got {}.'
    raise TypeError(msg.format(new_sizes))
  # TODO(necula): re-enable this check
  if dimensions is not None:
    if set(dimensions) != set(range(np.ndim(operand))):
      msg = ('reshape dimensions must be a permutation of operand dimensions, '
             'got dimensions {} for shape {}.')
      raise TypeError(msg.format(dimensions, np.shape(operand)))
  return tuple(new_sizes)

class ReshapeExplicitError(Exception):
  pass

def _split_on_one_axis(op_shape, new_sizes, allow_multi=False):
  op_shape = [s for s in op_shape if s != 1]
  new_sizes = [s for s in new_sizes if s != 1]

  if len(new_sizes) <= len(op_shape):
    return False, [], []

  i, j, count = 0, 0, 0
  out, out_indices = [], []

  while j < len(new_sizes):
    if op_shape[i] == new_sizes[j]:
      out.append(op_shape[i])
      out_indices.append(j)
    else:
      count += 1
      if not allow_multi and count > 1:
        raise ReshapeExplicitError()
      temp = [new_sizes[j]]
      temp_indices = [j]
      while math.prod(temp) != op_shape[i]:
        if math.prod(temp) > op_shape[i]:
          return False, [], []
        j += 1
        temp.append(new_sizes[j])
        temp_indices.append(j)
      out.append(temp)
      out_indices.append(temp_indices)
    i += 1
    j += 1
  assert len(op_shape) == len(out) == len(out_indices)
  return True, out, out_indices


def _merge_on_one_axis(operand, new_sizes, allow_multi=False):
  return _split_on_one_axis(new_sizes, operand.shape, allow_multi=allow_multi)


def raise_reshape_error(operand, new_sizes) -> Never:
  raise core.ShardingTypeError(
      'This reshape is not supported. Please specify the sharding of the'
      ' output via the `out_sharding` argument of jax.lax.reshape. Got'
      f' operand type: {operand}, new sizes: {new_sizes}')


def _reshape_sharding_rule(operand, *, new_sizes, dimensions, sharding):
  return _reshape_sharding_rule_opt(
      operand, new_sizes=new_sizes, dimensions=dimensions, sharding=sharding,
      allow_multi=False)


def _reshape_sharding_rule_opt(operand, *, new_sizes, dimensions, sharding,
                               allow_multi):
  if sharding is not None:
    return sharding
  if all(s is None for s in operand.sharding.spec.partitions):
    return operand.sharding.update(spec=operand.sharding.spec.update(
        partitions=(None,) * len(new_sizes)))
  non_1s_op_shape = [s for s in operand.shape if s != 1]
  non_1s_new_shape = [s for s in new_sizes if s != 1]
  if non_1s_op_shape == non_1s_new_shape:
    return _split_merge_singleton_dim_sharding_rule(operand, new_sizes)

  try:
    is_split, out_split, _ = _split_on_one_axis(
        operand.shape, new_sizes, allow_multi=allow_multi)
  except ReshapeExplicitError:
    raise_reshape_error(operand, new_sizes)
  if is_split:
    return _split_an_axis_sharding_rule(operand, out_split, new_sizes,
                                        dimensions)

  try:
    is_merge, operand_merge, _ = _merge_on_one_axis(
        operand, new_sizes, allow_multi=allow_multi)
  except ReshapeExplicitError:
    raise_reshape_error(operand, new_sizes)
  if is_merge:
    return _merge_an_axis_sharding_rule(operand, operand_merge, new_sizes,
                                        dimensions)
  raise_reshape_error(operand, new_sizes)


def _split_merge_singleton_dim_sharding_rule(operand, new_sizes):
  filtered_spec = [
      sp for sh, sp in zip(operand.shape, operand.sharding.spec.partitions)
      if sh != 1]
  fs = iter(filtered_spec)
  new_spec = [None if n == 1 else next(fs) for n in new_sizes]
  assert next(fs, None) is None
  return operand.sharding.update(spec=new_spec)

def split_partitions(mesh, tup_sp, out, operand, new_sizes):
  iter_sp = iter(tup_sp)
  partitions = []
  for o in out:
    dim_partitions = []
    while o > 1:
      ns = next(iter_sp, None)
      if ns is None:
        break
      axis_size = mesh.shape[ns]
      o, remainder = divmod(o, axis_size)
      if remainder != 0:
        raise_reshape_error(operand, new_sizes)
      dim_partitions.append(ns)
    partitions.append(tuple(dim_partitions))
  assert next(iter_sp, None) is None
  return partitions

def _split_an_axis_sharding_rule(operand, out_split, new_sizes, dimensions):
  new_spec = []
  mesh = operand.sharding.mesh
  op_partitions, op_shape = operand.sharding.spec.partitions, operand.shape
  partitions = tuple(p for p, s in zip(op_partitions, op_shape) if s != 1)
  for out, sp in zip(out_split, partitions):
    if isinstance(out, list):
      if sp is None:
        new_spec.extend([None] * len(out))
      elif dimensions is None:
        tup_sp = sp if isinstance(sp, tuple) else (sp,)
        new_partitions = split_partitions(mesh, tup_sp, out, operand, new_sizes)
        new_spec.extend(new_partitions)
      else:
        raise_reshape_error(operand, new_sizes)
    else:
      new_spec.append(sp)

  new_spec_iter = iter(new_spec)
  out_spec = []
  for i, n in enumerate(new_sizes):
    if n == 1:
      if i < len(op_shape) and op_shape[i] == 1:
        out_spec.append(op_partitions[i])
      else:
        out_spec.append(None)
    else:
      out_spec.append(next(new_spec_iter))
  assert next(new_spec_iter, None) is None
  assert len(out_spec) == len(new_sizes), (out_spec, new_sizes)
  return operand.sharding.update(spec=out_spec)

def strip_trailing_nones(lst):
  while lst[-1] is None:
    lst.pop()
  return tuple(lst)

def _merge_an_axis_sharding_rule(operand, operand_merge, orig_new_sizes,
                                 dimensions):
  new_spec = []
  mesh = operand.sharding.mesh
  op_partitions, op_shape = operand.sharding.spec.partitions, operand.shape
  new_sizes = [n for n in orig_new_sizes if n != 1]
  op_spec = tuple(p for p, s in zip(op_partitions, op_shape) if s != 1)
  op_spec_iter = iter(op_spec)
  for ns, op_merge in zip(new_sizes, operand_merge):
    if isinstance(op_merge, list):
      tup_sp = [next(op_spec_iter) for _ in op_merge]
      if all(s is None for s in tup_sp):
        new_spec.append(None)
      elif dimensions is None:
        tup_sp = strip_trailing_nones(flatten_spec(tup_sp))
        if None in tup_sp:
          raise_reshape_error(operand, orig_new_sizes)
        partitions = split_partitions(
            mesh, tup_sp, [ns], operand, orig_new_sizes)
        new_spec.extend(partitions)
      else:
        raise_reshape_error(operand, orig_new_sizes)
    else:
      new_spec.append(next(op_spec_iter))
  assert next(op_spec_iter, None) is None

  new_spec_iter = iter(new_spec)
  out_spec = []
  for i, n in enumerate(orig_new_sizes):
    if n == 1:
      if i < len(op_shape) and op_shape[i] == 1:
        out_spec.append(op_partitions[i])
      else:
        out_spec.append(None)
    else:
      out_spec.append(next(new_spec_iter))
  assert next(new_spec_iter, None) is None
  assert len(out_spec) == len(orig_new_sizes), (out_spec, orig_new_sizes)
  return operand.sharding.update(spec=out_spec)


def _reshape_unreduced_rule(operand, *, new_sizes, dimensions, sharding):
  op_unreduced, kind = getu(operand, None)
  if op_unreduced:
    if sharding is not None:  # Explicit mode
      if operand.sharding.spec.unreduced != sharding.spec.unreduced:
        raise ValueError(
            'out_sharding passed to reshape must be unreduced over the same mesh'
            f' axes as operand. Got out_sharding: {sharding.spec} and operand'
            f' type: {operand.str_short(True)}')
      if operand.sharding.spec.unreduced_kind != sharding.spec.unreduced_kind:
        raise ValueError(
            'out_sharding passed to reshape must have the same unreduced_kind'
            f' as operand. Got out_sharding: {sharding.spec} and operand'
            f' type: {operand.str_short(True)}')
    return op_unreduced, kind
  if sharding is not None and sharding.spec.unreduced:
    raise ValueError('out_sharding passed to `reshape` cannot contain '
                     f'unreduced axes. Got {sharding}')
  return op_unreduced, kind

def _reshape_reduced_rule(operand, *, new_sizes, dimensions, sharding):
  op_reduced = getr(operand)
  if op_reduced:
    if (sharding is not None and
        operand.sharding.spec.reduced != sharding.spec.reduced):  # Explicit mode
      raise ValueError(
          'out_sharding passed to reshape must be reduced over the same mesh'
          f' axes as operand. Got out_sharding: {sharding.spec} and operand'
          f' type: {operand.str_short(True)}')
    return op_reduced
  if sharding is not None and sharding.spec.reduced:
    raise ValueError('out_sharding passed to `reshape` cannot contain '
                     f'reduced axes. Got {sharding}')
  return op_reduced

def _reshape_ur_rule(operand, *, new_sizes, dimensions, sharding):
  out_unreduced, kind = _reshape_unreduced_rule(
      operand, new_sizes=new_sizes, dimensions=dimensions, sharding=sharding)
  out_reduced = _reshape_reduced_rule(
      operand, new_sizes=new_sizes, dimensions=dimensions, sharding=sharding)
  return out_unreduced, out_reduced, kind

def raise_reshape_layout_error(operand, new_sizes, msg=None) -> Never:
  if msg is None:
    msg = 'is not possible without a physical copy.'
  raise ValueError(
      f'reshape from {operand.shape} with layout {operand.layout} to'
      f' {new_sizes} {msg}')


def _restore_singleton_dims_layout(operand, simple_out_m2m, new_sizes):
  # Re-insert singleton (size-1) dimensions of `new_sizes` at the most major
  # positions, and map the non-1 indices in `simple_out_m2m` back to their
  # positions in `new_sizes`.
  # Example: new_sizes=(4, 1, 8, 1, 16), simple_out_m2m=[1, 0, 2]
  #   -> singleton_dims = [1, 3], non_singleton_dims = [0, 2, 4]
  #   -> singleton dims [1, 3] go first, followed by [2, 0, 4] -> (1, 3, 2, 0, 4)
  singleton_dims = [i for i, s in enumerate(new_sizes) if s == 1]
  non_singleton_dims = [i for i, s in enumerate(new_sizes) if s != 1]
  out_m2m = (*singleton_dims, *(non_singleton_dims[d] for d in simple_out_m2m))
  return operand.layout.update(major_to_minor=out_m2m)


def _split_an_axis_layout_rule(operand, out_indices, phys_op_dims, new_sizes,
                               num_tiles):
  # `out_indices` has the dst dim index (int) or split dst dim indices (list)
  # for each input dim. E.g. for (4, 12, 8, 16) -> (4, 2, 2, 3, 8, 16):
  #   out_indices = [0, [1, 2, 3], 4, 5]
  #   phys_op_dims = [1, 0, 2, 3] -> phys_dst_dims = [1, 2, 3, 0, 4, 5]
  phys_dst_dims = []
  for d in phys_op_dims:
    out_d = out_indices[d]
    if isinstance(out_d, list):
      if num_tiles is not None and d in phys_op_dims[-num_tiles:]:
        raise_reshape_layout_error(operand, new_sizes,
                                   'cannot split the 2 minor-most dimensions.')
      phys_dst_dims.extend(out_d)
    else:
      phys_dst_dims.append(out_d)
  return _restore_singleton_dims_layout(operand, phys_dst_dims, new_sizes)


def _merge_an_axis_layout_rule(operand, dst_dims, phys_op_dims, new_sizes,
                               num_tiles):
  # 1. `phys_op_dims` is the physical input dim order, e.g. [1, 2, 3, 0, 4, 5].
  #    `dst_dims` (from `_merge_on_one_axis`) is the logical dst dims in terms
  #    of input dims, e.g. [0, [1, 2, 3], 4, 5].
  merged_dims = next(x for x in dst_dims if isinstance(x, list))
  if any(num_tiles is not None and d in phys_op_dims[-num_tiles:]
         for d in merged_dims):
    raise_reshape_layout_error(operand, new_sizes,
                               'cannot merge the 2 minor-most dimensions.')
  pos = phys_op_dims.index(merged_dims[0])
  if phys_op_dims[pos:pos+len(merged_dims)] != merged_dims:
    raise_reshape_layout_error(operand, new_sizes)
  # 2. Merge `merged_dims` in `phys_op_dims` -> `phys_dst_dims = [[1, 2, 3], 0, 4, 5]`.
  phys_dst_dims = (
      phys_op_dims[:pos] + [merged_dims] + phys_op_dims[pos+len(merged_dims):]
  )
  # 3. Look up each element of `phys_dst_dims` in `dst_dims` -> [1, 0, 2, 3].
  out_m2m = [dst_dims.index(x) for x in phys_dst_dims]
  return _restore_singleton_dims_layout(operand, out_m2m, new_sizes)


def _reshape_layout_rule(out_aval, operand, *, new_sizes, dimensions, sharding):
  op_shape, new_sizes = operand.shape, out_aval.shape
  if dimensions is not None:
    raise_reshape_layout_error(operand, new_sizes)
  op_m2m = operand.layout.major_to_minor
  num_tiles = (None if not operand.layout.tiling else
               len(operand.layout.tiling[0]))
  if (num_tiles is not None and
      any(op_shape[d] == 1 for d in op_m2m[-num_tiles:])):
    raise_reshape_layout_error(
        operand, new_sizes,
        f'cannot reshape when any of the {num_tiles} minor-most dimensions'
        ' has size 1.')

  non_1_dims = [d for d, s in enumerate(op_shape) if s != 1]
  phys_op_dims = [non_1_dims.index(m) for m in op_m2m if op_shape[m] != 1]
  non_1s_op_shape = [s for s in op_shape if s != 1]
  non_1s_new_shape = [s for s in new_sizes if s != 1]
  if non_1s_op_shape == non_1s_new_shape:
    return _restore_singleton_dims_layout(operand, phys_op_dims, new_sizes)

  try:
    is_split, _, out_indices = _split_on_one_axis(op_shape, new_sizes)
  except ReshapeExplicitError:
    raise_reshape_layout_error(operand, new_sizes)
  if is_split:
    return _split_an_axis_layout_rule(operand, out_indices, phys_op_dims,
                                      new_sizes, num_tiles)

  try:
    is_merge, _, dst_dims = _merge_on_one_axis(operand, new_sizes)
  except ReshapeExplicitError:
    raise_reshape_layout_error(operand, new_sizes)
  if is_merge:
    return _merge_an_axis_layout_rule(operand, dst_dims, phys_op_dims,
                                      new_sizes, num_tiles)
  raise_reshape_layout_error(operand, new_sizes)


def _reshape_typecheck_rule(_, operand, new_sizes, dimensions,
                            sharding):
  out_aval, effects = reshape_p.abstract_eval(
      operand.aval, new_sizes=new_sizes, dimensions=dimensions,
      sharding=sharding)
  return [out_aval], effects


def _reshape_dtype_rule(operand, *, new_sizes, dimensions, sharding):
  return operand.dtype

def _reshape_transpose_rule(ct, operand, *, new_sizes, dimensions, sharding):
  assert ad.is_undefined_primal(operand)
  if dimensions is None:
    out = reshape(ct, operand.aval.shape, out_sharding=operand.aval.sharding)
  else:
    new_sizes = tuple(operand.aval.shape[d] for d in dimensions)
    new_partitions = tuple(operand.aval.sharding.spec[d] for d in dimensions)
    ct_s = operand.aval.sharding.update(
        spec=operand.aval.sharding.spec.update(partitions=new_partitions))
    out = reshape(ct, new_sizes, out_sharding=ct_s)
    out = transpose(out, np.argsort(dimensions))
  # TODO(yashkatariya): Maybe add out_layout to reshape.
  if core.typeof(out).layout != operand.aval.layout:
    out = pjit.relayout(out, operand.aval.layout)
  return [out]

def _reshape_batch_rule(axis_data, batched_args, batch_dims, *, new_sizes,
                        dimensions, sharding):
  operand, = batched_args
  bdim, = batch_dims
  if bdim is None:
    out = reshape_p.bind(operand, new_sizes=new_sizes, dimensions=dimensions,
                         sharding=sharding)
    return out, None
  operand = batching.moveaxis(operand, bdim, 0)
  if dimensions is not None:
    dimensions = (0,) + tuple(np.add(1, dimensions))

  if sharding is not None:
    sharding = batching.get_sharding_for_vmap(axis_data, sharding, 0)

  out = reshape(operand, operand.shape[:1] + new_sizes, dimensions,
                out_sharding=sharding)
  return out, 0


def _roundtrip_reshape_sharding(src_aval, dst_aval):
  try:
    mid_dst = _reshape_sharding_rule_opt(
        src_aval, new_sizes=dst_aval.shape, dimensions=None, sharding=None,
        allow_multi=True)
    mid_src = _reshape_sharding_rule_opt(
        dst_aval.update(sharding=mid_dst), new_sizes=src_aval.shape,
        dimensions=None, sharding=None, allow_multi=True)
  except core.ShardingTypeError:
    return None
  return mid_src, mid_dst


def _reshard_cost(steps):
  num_collectives = sum(not isinstance(s, pjit.ReshardSlice) for s in steps)
  num_ag = sum(isinstance(s, pjit.ReshardAG) for s in steps)
  return (num_collectives, num_ag, len(steps))


def _reshape_collective_rule(in_avals, out_avals, *, new_sizes, dimensions,
                             sharding):
  if dimensions is not None:
    raise NotImplementedError

  (in_aval,), (out_aval,) = in_avals, out_avals
  in_spec = in_aval.sharding.spec.partitions
  out_spec = out_aval.sharding.spec.partitions
  mesh = get_abstract_mesh()

  pairs = []
  if (fwd := _roundtrip_reshape_sharding(in_aval, out_aval)) is not None:
    pairs.append(fwd)
  if (bwd := _roundtrip_reshape_sharding(out_aval, in_aval)) is not None:
    mid_out, mid_in = bwd
    pairs.append((mid_in, mid_out))

  if not pairs:
    raise NotImplementedError

  candidates = []
  for mid_in, mid_out in pairs:
    in_steps = pjit._plan_reshard(in_spec, mid_in.spec, mesh)
    out_steps = pjit._plan_reshard(mid_out.spec, out_spec, mesh)
    candidates.append((mid_out, in_steps, out_steps))

  mid_out, in_steps, out_steps = _min(
      candidates, key=lambda c: _reshard_cost(c[1] + c[2]))

  return core.PartitioningRule(
      in_collective=(None if not in_steps else
                     lambda x: (pjit._apply_reshard_steps(x, in_steps, mesh),)),
      out_collective=(None if not out_steps else
                      lambda y: pjit._apply_reshard_steps(y, out_steps, mesh)),
      per_shard_params={
          'new_sizes': mid_out.shard_shape(out_aval.shape),
          'sharding': None,
      })


def _reshape_lower(ctx, x, new_sizes, dimensions, sharding):
  aval_out, = ctx.avals_out
  if dimensions is not None:
    x = hlo.transpose(x, mlir.dense_int_array(dimensions))
  out = mlir.reshape(ctx, x, aval_out)
  return [mlir.lower_with_explicit_types(ctx, out, aval_out)]

def _reshape_staging_rule(
    trace, source_info, x, new_sizes, dimensions, sharding):
  params = dict(new_sizes=new_sizes, dimensions=dimensions, sharding=sharding)
  return trace.default_process_primitive(reshape_p, (x,), params,
                                         source_info=source_info)

reshape_p = standard_primitive(
    _reshape_shape_rule, _reshape_dtype_rule, 'reshape',
    sharding_rule=_reshape_sharding_rule,
    vma_rule=partial(core.standard_vma_rule, 'reshape'),
    ur_rule=_reshape_ur_rule, layout_rule=_reshape_layout_rule)
ad.deflinear2(reshape_p, _reshape_transpose_rule)
batching.fancy_primitive_batchers[reshape_p] = _reshape_batch_rule
mlir.register_lowering(
    reshape_p, _reshape_lower)
core.collective_rules[reshape_p] = _reshape_collective_rule
core.custom_typechecks[reshape_p] = _reshape_typecheck_rule
pe.custom_staging_rules[reshape_p] = _reshape_staging_rule
lax_utils.register_unreduced_lojax(reshape_p, 'sharding')


def _rev_shape_rule(operand, *, dimensions):
  _check_shapelike('rev', 'dimensions', dimensions)
  if len(set(dimensions)) != len(dimensions):
    msg = 'rev dimensions must be unique, got {}.'
    raise TypeError(msg.format(dimensions))
  if dimensions and not _max(dimensions) < operand.ndim:
    msg = ('rev dimensions must all be less than operand ndim, got dimensions '
           '{} for operand ndim {}.')
    raise TypeError(msg.format(dimensions, operand.ndim))
  return operand.shape

def _rev_sharding_rule(operand, *, dimensions):
  # TODO(yashkatariya): Will lead to data movement. Maybe just error out and
  # require the operand to be unsharded?
  return operand.sharding

def _rev_batch_rule(batched_args, batch_dims, *, dimensions):
  operand, = batched_args
  bdim, = batch_dims
  new_dimensions = [i + 1 if i >= bdim else i for i in dimensions]
  return rev(operand, new_dimensions), bdim

rev_p = standard_primitive(_rev_shape_rule, input_dtype, 'rev',
                           sharding_rule=_rev_sharding_rule,
                           vma_rule=partial(core.standard_vma_rule, 'rev'))
ad.deflinear2(rev_p, lambda t, _, dimensions: [rev(t, dimensions)])
batching.primitive_batchers[rev_p] = _rev_batch_rule

def _rev_lower(ctx, x, *, dimensions):
  aval_out, = ctx.avals_out
  out = hlo.reverse(x, mlir.dense_int_array(dimensions))
  return [mlir.lower_with_sharding_in_types(ctx, out, aval_out)]

def _rev_collective_rule(in_avals, out_avals, *, dimensions):
  from jax._src.lax import parallel
  in_aval, = in_avals
  mesh = get_abstract_mesh()
  rev_axes = set(flatten_spec_no_none(in_aval.sharding.spec.partitions[d]
                                      for d in dimensions))
  rev_axes = core.order_wrt_mesh(mesh, rev_axes)

  n = math.prod(mesh.shape[a] for a in rev_axes)
  if n == 1:
    return core.PartitioningRule()

  perm = tuple((i, n - 1 - i) for i in range(n))
  def in_collective(x):
    return [parallel.ppermute(x, rev_axes, perm)]
  return core.PartitioningRule(in_collective=in_collective)
mlir.register_lowering(rev_p, _rev_lower)
core.collective_rules[rev_p] = _rev_collective_rule


def _transpose_shape_rule(operand, *, permutation):
  if not isinstance(permutation, (tuple, list, np.ndarray)):
    msg = "transpose permutation must be a tuple/list/ndarray, got {}."
    raise TypeError(msg.format(type(permutation)))
  if tuple(sorted(permutation)) != tuple(range(operand.ndim)):
    msg = ("transpose permutation isn't a permutation of operand dimensions, "
           "got permutation {} for operand shape {}.")
    raise TypeError(msg.format(permutation, operand.shape))
  return tuple(operand.shape[old_idx] for old_idx in permutation)

def _transpose_sharding_rule(operand, *, permutation):
  o_spec = operand.sharding.spec
  new_spec = [o_spec.partitions[idx] for idx in permutation]
  return operand.sharding.update(spec=o_spec.update(partitions=new_spec))

def _transpose_ur_rule(operand, *, permutation):
  out_unreduced, kind = core.getu(operand, None)
  return out_unreduced, core.getr(operand), kind

def _transpose_layout_rule(out_aval, operand, *, permutation):
  out_m2m = tuple(permutation.index(d) for d in operand.layout.major_to_minor)
  return operand.layout.update(major_to_minor=out_m2m)

def _transpose_batch_rule(batched_args, batch_dims, *, permutation):
  operand, = batched_args
  bdim, = batch_dims
  perm = (bdim,) + tuple(i if i < bdim else i+1 for i in permutation)
  res_bdim = 0
  return transpose(operand, perm), res_bdim

def _transpose_lower(ctx, x, *, permutation):
  aval_out, = ctx.avals_out
  if dtypes.issubdtype(aval_out.dtype, dtypes.extended):
    elt_shape = core.physical_element_aval(aval_out.dtype).shape
    trailing_dims = [aval_out.ndim + i for i in range(len(elt_shape))]
    permutation = [*permutation, *trailing_dims]
  out = hlo.transpose(x, mlir.dense_int_array(permutation))
  return [mlir.lower_with_explicit_types(ctx, out, aval_out)]

transpose_p = standard_primitive(
    _transpose_shape_rule, input_dtype, 'transpose',
    sharding_rule=_transpose_sharding_rule,
    vma_rule=partial(core.standard_vma_rule, 'transpose'),
    ur_rule=_transpose_ur_rule,
    layout_rule=_transpose_layout_rule)
ad.deflinear2(transpose_p,
              lambda t, _, permutation: [transpose(t, np.argsort(permutation))])
batching.primitive_batchers[transpose_p] = _transpose_batch_rule
mlir.register_lowering(
    transpose_p, _transpose_lower)
core.collective_rules[transpose_p] = _unop_collective_rule
lax_utils.register_unreduced_lojax(transpose_p)


def _select_shape_rule(which, *cases):
  if len(cases) == 0:
    raise TypeError("select must have at least one case")
  if any(case.shape != cases[0].shape for case in cases[1:]):
    msg = "select cases must have the same shapes, got [{}]."
    raise TypeError(msg.format(", ".join([str(c.shape) for c in cases])))
  if which.shape and which.shape != cases[0].shape:
    msg = ("select `which` must be scalar or have the same shape as cases, "
           "got `which` shape {} but case shape {}.")
    raise TypeError(msg.format(which.shape, cases[0].shape))
  return cases[0].shape

def _select_sharding_rule(which, *cases):
  non_empty_s = [c.sharding for c in cases if not c.sharding.mesh.empty]
  if not non_empty_s:
    return core.get_cur_mesh_sharding()
  first_s = non_empty_s[0]
  if any(s != first_s for s in non_empty_s[1:]):
    msg = "select cases must have the same shardings, got [{}]."
    raise core.ShardingTypeError(
        msg.format(", ".join([str(c.sharding) for c in cases])))
  # We only check mesh and partitions here (not unreduced/reduced) because
  # select_transpose_rule passes in the primal which to select with cotangent
  # cases. The gradient of which is None anyways.
  eq_p = lambda x, y: x.mesh == y.mesh and x.spec.partitions == y.spec.partitions
  if (which.shape and not which.sharding.mesh.empty and
      not eq_p(which.sharding, first_s)):
    raise core.ShardingTypeError(
        'select `which` must be scalar or have the same sharding as cases, got'
        f' `which` sharding {which.sharding} but case sharding'
        f' {cases[0].sharding}.')
  return first_s

def _select_ur_rule(which, *cases):
  if core.getu(which, None)[0]:
    raise core.ShardingTypeError(
        f'select `which` cannot have unreduced axes. Got which={which}')
  out_unreduced, kind = core.getu(cases[0], None)
  if any(core.getu(c, None) != (out_unreduced, kind) for c in cases[1:]):
    raise core.ShardingTypeError(
        'All select cases should be unreduced along the same mesh axes and'
        ' have the same unreduced_kind. Got unreduced specs:'
        f' {[core.getu(c, None) for c in cases]}')
  out_reduced = core.getr(cases[0])
  if any(core.getr(c) != out_reduced for c in cases[1:]):
    raise core.ShardingTypeError(
        'All select cases should be reduced along the same mesh axes. Got'
        f' reduced specs: {[core.getr(c) for c in cases]}')
  return out_unreduced, out_reduced, kind

def _select_dtype_rule(which, *cases):
  check_same_dtypes("select", *cases)
  if (not dtypes.issubdtype(which.dtype, np.bool_) and
      not dtypes.issubdtype(which.dtype, np.integer)):
    raise TypeError("select `which` must be boolean or integer type, got "
                    f"{which.dtype}.")
  if dtypes.issubdtype(which.dtype, np.bool_) and len(cases) > 2:
    raise TypeError("select with boolean `which` cannot have > 2 cases.")
  return cases[0].dtype

def _select_weak_type_rule(which, *cases):
  return all(c.weak_type for c in cases)

def _select_transpose_rule(ct, which, *cases):
  assert not ad.is_undefined_primal(which)
  if type(ct) is ad_util.Zero:
    return [None] + [ad_util.Zero(c.aval) if ad.is_undefined_primal(c) else None
                     for c in cases]
  elif len(cases) == 1:
    return (None, ct if ad.is_undefined_primal(cases[0]) else None)
  else:
    zeros = full_like(ct, 0)
    if dtypes.dtype(which) == np.dtype(np.bool_):
      ct0 = select(which, zeros, ct) if ad.is_undefined_primal(cases[0]) else None
      ct1 = select(which, ct, zeros) if ad.is_undefined_primal(cases[1]) else None
      return (None, ct0, ct1)
    else:
      which = clamp(_const(which, 0), which, _const(which, len(cases) - 1))
      return [None] + [
          select(eq(which, _const(which, i)), ct, zeros)
          if ad.is_undefined_primal(case) else None for i, case in enumerate(cases)
      ]

def _select_batch_rule(axis_data, batched_args, batch_dims, **unused_kwargs):
  which, *cases = batched_args
  which_bdim, *case_bdims = batch_dims
  if all(bdim is None for bdim in batch_dims):
    out = select_n_p.bind(which, *cases, **unused_kwargs)
    return out, None

  size = next(x.shape[i] for x, i in zip(batched_args, batch_dims)
              if i is not None)

  # avoid transposes and some broadcasts in special cases
  if all(which_bdim == bdim for bdim in case_bdims):
    if np.shape(which) == np.shape(cases[0]):
      return select_n(which, *cases), which_bdim
    else:
      # vmapped function had a scalar which with nonscalar args
      assert np.ndim(which) == 1
      which = broadcast_in_dim(which, cases[0].shape, [which_bdim],
                               out_sharding=typeof(cases[0]).sharding)
      return select_n(which, *cases), which_bdim
  elif np.ndim(which) == 0 and all(bdim is not None for bdim in case_bdims):
    if all(case_bdims[0] == bdim for bdim in case_bdims[1:]):
      return select_n(which, *cases), case_bdims[0]
    elif all(np.shape(cases[0]) == np.shape(c) for c in cases):
      bdim = case_bdims[0]
      other_cases = [batching.moveaxis(c, c_bdim, bdim)
                     for c, c_bdim in zip(cases[1:], case_bdims[1:])]
      return select_n(which, cases[0], *other_cases), bdim

  which = (batching.bdim_at_front(which, which_bdim, size,
                                  axis_data.explicit_mesh_axis)
           if np.shape(which) else which)
  if not all(() == np.shape(c) for c in cases):
    cases = [batching.bdim_at_front(c, bdim, size, axis_data.explicit_mesh_axis)
             for c, bdim in zip(cases, case_bdims)]
  assert all(np.shape(cases[0]) == np.shape(c) for c in cases[1:])
  if 0 < np.ndim(which) < np.ndim(cases[0]):
    # vmapped function had a scalar which with nonscalar args
    assert np.ndim(which) == 1
    which = broadcast_in_dim(which, cases[0].shape, [0],
                             out_sharding=typeof(cases[0]).sharding)
  if np.ndim(which) > np.ndim(cases[0]):
    assert np.ndim(cases[0]) == 0
    cases = [broadcast_like(c, which) for c in cases]
  return select_n(which, *cases), 0

def _select_jvp(primals, tangents):
  which, *case_primals = primals
  case_tangents = tangents[1:]
  out = select_n(which, *case_primals)
  if all(type(t) is ad_util.Zero for t in case_tangents):
    out_dot = ad_util.Zero(case_tangents[0].aval)
  else:
    z = _zeros(next(t for t in case_tangents if type(t) is not ad_util.Zero))
    case_tangents = [z if type(t) is ad_util.Zero else t for t in case_tangents]
    out_dot = select_n(which, *case_tangents)
  return out, out_dot

def _select_hlo_lowering_opaque(ctx, which, *cases):
  avals_in = ctx.avals_in
  aval_out, = ctx.avals_out
  assert all((aval_case.shape, aval_case.dtype) == (aval_out.shape, aval_out.dtype)
             for aval_case in avals_in[1:])
  assert all(
      aval_case == aval_out for aval_case in avals_in[1:]
      if not aval_case.sharding.mesh.empty and not aval_out.sharding.mesh.empty)
  select_lower = _select_hlo_lowering

  physical_aval_out = core.physical_aval(aval_out)
  physical_avals_cases = [physical_aval_out] * (len(avals_in) - 1)
  aval_which = avals_in[0]
  aval_which_bcast = physical_aval_out.update(dtype=aval_which.dtype)
  assert aval_which_bcast.shape[:aval_which.ndim] == aval_which.shape

  bcast_dims = list(range(aval_which.ndim))
  which_bcast = mlir.broadcast_in_dim(
      ctx, which, aval_which_bcast, broadcast_dimensions=bcast_dims)

  return mlir.delegate_lowering(
      ctx, select_lower, which_bcast, *cases,
      avals_in=[aval_which_bcast, *physical_avals_cases],
      avals_out=[physical_aval_out])[0]


def _select_hlo_lowering(ctx, which, *cases):
  which_aval = ctx.avals_in[0]
  aval_out, = ctx.avals_out

  if dtypes.issubdtype(aval_out.dtype, dtypes.extended):
    op = _select_hlo_lowering_opaque(ctx, which, *cases)
    return [mlir.lower_with_explicit_types(ctx, op, aval_out)]

  if which_aval.dtype == np.dtype(np.bool_):
    assert len(cases) <= 2
    if len(cases) == 1: return cases
    op = hlo.select(which, cases[1], cases[0])
    return [mlir.lower_with_explicit_types(ctx, op, aval_out)]

  if dtypes.issubdtype(which_aval.dtype, np.signedinteger):
    compare_type = 'SIGNED'
  else:
    compare_type = 'UNSIGNED'
  lt = 'LT'

  def _select(offset, cases):
    assert len(cases) > 0
    if len(cases) == 1:
      return cases[0]
    mid = len(cases) // 2
    pred = mlir.compare_hlo(which,
                            mlir.full_like_aval(ctx, offset + mid, which_aval),
                            lt, compare_type)
    return hlo.select(pred, _select(offset, cases[:mid]),
                      _select(offset + mid, cases[mid:]))

  op = _select(0, cases)
  return [mlir.lower_with_explicit_types(ctx, op, aval_out)]

def _select_layout_rule(out_aval, which, *cases):
  first_layout = cases[0].layout
  for c in cases[1:]:
    if c.layout != first_layout:
      raise ValueError(
          'layout of all inputs passed to `select_n` must be the same. Got'
          f' one case with layout: {first_layout} and another case with'
          f' layout: {c.layout}')
  if which.ndim and which.layout != first_layout:
    raise ValueError(
        'layout of all inputs passed to `select_n` must be the same. Got'
        f' `which` with layout: {which.layout} and case with layout:'
        f' {first_layout}')
  return first_layout

select_n_p = standard_primitive(
    _select_shape_rule, _select_dtype_rule, 'select_n',
    weak_type_rule=_select_weak_type_rule, sharding_rule=_select_sharding_rule,
    vma_rule=partial(core.standard_vma_rule, 'select_n'),
    ur_rule=_select_ur_rule,
    layout_rule=_select_layout_rule)
ad.primitive_jvps[select_n_p] = _select_jvp
ad.primitive_transposes[select_n_p] = _select_transpose_rule
batching.fancy_primitive_batchers[select_n_p] = _select_batch_rule
mlir.register_lowering(
    select_n_p, _select_hlo_lowering)
core.collective_rules[select_n_p] = _naryop_collective_rule
lax_utils.register_unreduced_lojax(select_n_p)


def _reduce_shape_rule(*avals, computation, jaxpr, dimensions):
  operand_avals, init_val_avals = split_list(avals, [len(avals) // 2])
  if any(arg.shape != () for arg in init_val_avals):
    init_val_shapes = [a.shape for a in init_val_avals]
    raise ValueError(f'reduce found non-scalar initial value: {init_val_shapes}')
  return [tuple(np.delete(op.shape, dimensions)) for op in operand_avals]

def _reduce_sharding_rule(*avals, computation, jaxpr, dimensions):
  operand_avals, _ = split_list(avals, [len(avals) // 2])
  return [op.sharding.update(spec=tuple_delete(op.sharding.spec, dimensions))
          for op in operand_avals]

def _reduce_vma_rule(*avals, computation, jaxpr, dimensions):
  operand_avals, _ = split_list(avals, [len(avals) // 2])
  out_vma = core.standard_vma_rule('reduce', *operand_avals)
  return [out_vma] * len(operand_avals)

def _reduce_dtype_rule(*avals, computation, jaxpr, dimensions):
  operand_avals, init_val_avals = split_list(avals, [len(avals) // 2])
  operand_dtypes = [op.dtype for op in operand_avals]
  init_val_dtypes = [init.dtype for init in init_val_avals]
  if operand_dtypes != init_val_dtypes:
    raise TypeError(
        "reduce operand dtypes should match corresponding initial value dtypes, "
        f"got operands={operand_avals} and initial_values={init_val_avals}")
  return operand_dtypes

def _reduce_weak_type_rule(*avals, computation, jaxpr, dimensions):
  operand_avals, init_val_avals = split_list(avals, [len(avals) // 2])
  return [op.weak_type and init_val.weak_type
          for op, init_val in safe_zip(operand_avals, init_val_avals)]

def _reduce_batch_rule(axis_data, batched_args, batch_dims, *, computation,
                       jaxpr, dimensions):
  # TODO(mattjj,frostig): use batch_jaxpr, delete computation (assumes poly??)
  num_operands = len(batched_args) // 2
  operands, init_values = split_list(batched_args, [num_operands])
  operand_bdims, init_value_bdims = split_list(batch_dims, [num_operands])
  if all(init_value_bdim is None
         for init_value_bdim in init_value_bdims):
    size = next(x.shape[ax] for x, ax in zip(batched_args, batch_dims)
                if ax is not None)
    operands = [batching.bdim_at_front(arg, bdim, size,
                                       mesh_axis=axis_data.explicit_mesh_axis)
                for arg, bdim in zip(operands, operand_bdims)]
    new_dimensions = [d + 1 for d in dimensions]
    new_operand_bdims = [0] * num_operands
    return reduce_p.bind(*(operands + init_values),
                         computation=computation,
                         dimensions=tuple(new_dimensions),
                         jaxpr=jaxpr), new_operand_bdims
  else:
    raise NotImplementedError  # loop and stack

def _reduce_jvp(reducer, init_values, primals, tangents, axes):
  input_shape = np.array(primals[0].shape, dtype=int)

  n = np.prod(input_shape[list(axes)])
  non_axes = np.delete(np.arange(len(input_shape)), axes)

  # Move the reduced axes to the front, and flatten them to 1D.
  permutation = axes + tuple(non_axes)
  new_shape = (n,) + tuple(input_shape[non_axes])
  primals = tuple(reshape(x, new_shape, permutation) for x in primals)
  tangents = tuple(reshape(t, new_shape, permutation) for t in tangents)

  for d in range(len(non_axes) + 1):
    reducer = api.vmap(reducer)
  def _reduce_tree(*xs, axis=0):
    """Reduce by repeatedly splitting the array and multiplying."""
    while xs[0].shape[axis] > 1:
      n = xs[0].shape[axis]
      n1 = (n + 1) // 2
      n2 = n - n1
      xs1 = [slicing.slice_in_dim(x, 0, n1) for x in xs]
      xs2 = [slicing.slice_in_dim(x, n1, None) for x in xs]
      if n2 != n1:
        paddings = [(0, 0, 0)] * len(xs[0].shape)
        paddings[axis] = (0, 1, 0)
        xs2 = [pad(x2, i, paddings) for x2, i in zip(xs2, init_values)]
      xs = reducer(*(xs1 + xs2))
    if xs[0].shape[axis] == 0:
      return [full(tuple(input_shape[non_axes]), i) for i in init_values]
    return tuple(squeeze(x, (axis,)) for x in xs)

  return api.jvp(_reduce_tree, primals, tangents)

def _reduce_jvp_rule(primals, tangents, *, computation, jaxpr, dimensions):
  primal_xs, init_values = split_list(primals, [len(primals) // 2])
  tangent_xs, tangent_init = split_list(tangents, [len(tangents) // 2])
  # This test may be too strict, if a value is actually zero but we cannot prove
  # it is symbolically zero.
  if any(type(t) is not ad_util.Zero for t in tangent_init):
    raise NotImplementedError(
      "Gradient of general lax.reduce with non-zero tangents for "
      "initial values to reduction not implemented")
  reducer = core.jaxpr_as_fun(jaxpr)
  return _reduce_jvp(reducer, init_values, primal_xs, tangent_xs, dimensions)

reduce_p = core.Primitive('reduce')
reduce_p.multiple_results = True
reduce_p.def_impl(partial(dispatch.apply_primitive, reduce_p))
reduce_p.def_abstract_eval(
    partial(standard_multi_result_abstract_eval, reduce_p, _reduce_shape_rule,
            _reduce_dtype_rule, _reduce_weak_type_rule, _reduce_sharding_rule,
            _reduce_vma_rule, None, None))
batching.fancy_primitive_batchers[reduce_p] = _reduce_batch_rule
ad.primitive_jvps[reduce_p] = _reduce_jvp_rule

def _reduce_to_lojax(*args, jaxpr, **params):
  return reduce_p.bind(*args, jaxpr=pe.lower_jaxpr2(jaxpr), **params)
reduce_p.to_lojax = _reduce_to_lojax

def _reduce_lower(ctx: mlir.LoweringRuleContext, *values,
                  computation, jaxpr: core.Jaxpr, dimensions):
  assert all(isinstance(x, core.ShapedArray) for x in ctx.avals_in), ctx.avals_in
  operands, init_values = util.split_list(values, [len(values) // 2])
  init_value_avals = ctx.avals_in[len(values) // 2:]
  flat_out_types, _ = mlir.ir_tree_registry.flatten(
      map(partial(mlir.aval_to_ir_types, ctx.module_context), ctx.avals_out))
  op = hlo.ReduceOp(flat_out_types,
                    operands, init_values, mlir.dense_int_array(dimensions))
  ir_types, _ = mlir.ir_tree_registry.flatten(
      map(partial(mlir.aval_to_ir_types, ctx.module_context), init_value_avals))
  reducer = op.regions[0].blocks.append(*(ir_types + ir_types))
  with ir.InsertionPoint(reducer):
    name_stack = source_info_util.new_name_stack()
    if jaxpr.effects:
      raise NotImplementedError('Cannot lower effectful `reduce`.')
    out_nodes, _ = mlir.jaxpr_subcomp(ctx.module_context, jaxpr,
                                      name_stack, mlir.TokenSet(),
                                      jaxpr.consts,
                                      *reducer.arguments,
                                      dim_var_values=ctx.dim_var_values,
                                      const_lowering=ctx.const_lowering,
                                      outer_traceback=ctx.traceback)
    flat_out_nodes, _ = mlir.ir_tree_registry.flatten(out_nodes)
    hlo.return_(flat_out_nodes)
  return [mlir.lower_with_sharding_in_types(ctx, r, aval)
          for r, aval in safe_zip(op.results, ctx.avals_out)]

mlir.register_lowering(reduce_p, _reduce_lower)


def _reduce_number_dtype_rule(name, operand, *_, **__):
  if not dtypes.issubdtype(operand.dtype, np.number):
    raise TypeError("{} does not accept dtype {}. Accepted dtypes are subtypes "
                    "of number.".format(name, dtype_to_string(operand.dtype)))
  return operand.dtype

def _reduce_sum_transpose_rule(cotangent, operand, *, axes, out_sharding, reduction_order=None):
  assert ad.is_undefined_primal(operand)
  input_shape = operand.aval.shape
  broadcast_dimensions = tuple(np.delete(np.arange(len(input_shape)), axes))
  result = broadcast_in_dim(
      cotangent, input_shape, broadcast_dimensions,
      out_sharding=operand.aval.sharding)
  assert result.shape == input_shape
  return [result]

def _reduce_op_shape_rule(operand, *, axes, **_):
  if len(axes) != len(set(axes)):
    raise ValueError(f"duplicate value in 'axes' of reduction: {axes}")
  if not all(0 <= a < operand.ndim for a in axes):
    raise ValueError(f"reduction axes {axes} contains out-of-bounds indices for {operand}.")
  axes = frozenset(axes)
  return tuple(d for i, d in enumerate(operand.shape) if i not in axes)

def _reduce_op_sharding_rule_with_out_sharding(operand, *, axes, out_sharding, **_):
  axes = frozenset(axes)
  natural_parts = tuple(s for i, s in enumerate(operand.sharding.spec.partitions)
                        if i not in axes)
  if out_sharding is not None:
    assert isinstance(out_sharding, NamedSharding)
    if (forbidden_axes := config.no_collectives.value):
      reduced_axes = set(flatten_spec_no_none(
          s for i, s in enumerate(operand.sharding.spec.partitions) if i in axes))
      for r in forbidden_axes:
        if r in reduced_axes and r not in out_sharding.spec.unreduced:
          raise core.ForbiddenCollectiveError(
              f"Collective across axis '{r}' is forbidden by `no_collectives`,"
              f" but reduction over axis '{r}' does not mark it unreduced in"
              " the output."
          )
      lax_utils._check_no_collectives_dim_change(
          'reduce', natural_parts, out_sharding.spec.partitions)
    return out_sharding
  return operand.sharding.update(spec=P(*natural_parts))

def _reduce_op_unreduced_rule(operand, axes, out_sharding, out_kind, name):
  in_u, _ = getu(operand, out_kind)
  if out_sharding is not None and out_sharding.spec.unreduced:  # explicit mode
    if out_sharding.spec.unreduced_kind is not out_kind:
      raise core.ShardingTypeError(
          f"{name} requires `out_sharding`'s unreduced_kind to be {out_kind}"
          f' but got {out_sharding.spec}')
    axes = frozenset(axes)
    used_spec = frozenset(
        s for i, spec in enumerate(operand.sharding.spec.partitions)
        if i in axes for s in (spec if isinstance(spec, tuple) else (spec,))
    ) | operand.sharding.spec.unreduced
    if not all(u in used_spec for u in out_sharding.spec.unreduced):
      raise core.ShardingTypeError(
          "out_sharding's unreduced axes should be in operand's specs that"
          f' were {name} over. Got {operand=}, {axes=},'
          f' unreduced_spec={out_sharding.spec.unreduced}')
    out_u = out_sharding.spec.unreduced
  else:
    out_u = in_u
  return out_u, out_kind if out_u else None

def _reduce_op_reduced_rule(operand, out_sharding, name):
  if out_sharding is not None and out_sharding.spec.reduced:
    raise ValueError(
        f'out_sharding passed to {name} cannot be reduced. Got {out_sharding=}')
  return getr(operand)

def _reduce_sum_ur_rule(operand, *, axes, out_sharding, reduction_order=None):
  del reduction_order
  out_unreduced, kind = _reduce_op_unreduced_rule(
      operand, axes, out_sharding, UnreducedKind.sum, 'reduce_sum')
  out_reduced = _reduce_op_reduced_rule(operand, out_sharding, 'reduce_sum')
  return out_unreduced, out_reduced, kind

def _reduce_sum_dtype_rule(operand, *, axes, **_):
  dt = _reduce_number_dtype_rule('reduce_sum', operand)
  if (operand.dtype in [np.float16, dtypes.bfloat16] and
      not config.allow_f16_reductions.value and
      not all(core.definitely_equal(operand.shape[d], 1) for d in axes)):
    raise ValueError(f"reduce_sum on operand {operand.str_short(True)} is not "
                     "allowed when jax_allow_f16_reductions=False.")
  return dt

def _reduce_op_batcher(
    prim, axis_data, batched_args, batch_dims, *, axes, **params):
  bdim, = batch_dims
  if bdim is not None and (order := params.get('reduction_order')) is not None:
    out_bdim = bdim - sum(a < bdim for a in axes)
    old_out_ndim = batched_args[0].ndim - 1 - len(axes)
    shifted = reduction_order_lib.shift_order_for_vmap(
        order, out_bdim, old_out_ndim, bool(axes and axes[0] < bdim))
    params = params | {'reduction_order': shifted}
  return batching.reducer_batcher(
      prim, axis_data, batched_args, batch_dims, axes=axes, **params)


def _reduce_op_to_lojax(prim, hi_operand, *, axes, out_sharding, **params):
  from jax._src import shard_map  # pyrefly: ignore[missing-import]

  in_aval = core.typeof(hi_operand)
  out_aval, _ = prim.abstract_eval(
      in_aval, axes=axes, out_sharding=out_sharding, **params)
  lo_in, = in_aval.lower_val(hi_operand)
  out_u_set = out_aval.sharding.spec.unreduced
  if not out_u_set:
    assert in_aval.mat.unreduced
    return out_aval.raise_val(
        prim.bind(lo_in, axes=axes, out_sharding=out_sharding, **params))

  mesh = out_aval.sharding.mesh
  in_u = core.order_wrt_mesh(mesh, in_aval.sharding.spec.unreduced)
  out_u = core.order_wrt_mesh(mesh, out_u_set)

  dropped_u_dims = tuple(i for i, a in enumerate(in_u) if a not in out_u_set)
  num_kept_u_ndim = len(in_u) - len(dropped_u_dims)
  new_u_pos = tuple(i for i, a in enumerate(out_u) if a not in in_u)
  lo_axes = (*dropped_u_dims, *(len(in_u) + d for d in axes))
  out_specs = P(*out_u, *(None,) * out_aval.ndim)

  def _local_reduce(v):
    lo_s = (NamedSharding(get_abstract_mesh(),
                          P(*(None,) * num_kept_u_ndim, *out_sharding.spec.partitions))
            if out_sharding is not None else None)
    v = prim.bind(v, axes=lo_axes, out_sharding=lo_s, **params)
    return expand_dims(v, new_u_pos) if new_u_pos else v

  lo_out = shard_map.shard_map(_local_reduce, mesh=mesh, out_specs=out_specs,
                               axis_names=out_u_set)(lo_in)
  return out_aval.raise_val(lo_out)


reduce_sum_p = standard_primitive(
  _reduce_op_shape_rule, _reduce_sum_dtype_rule,
  'reduce_sum', sharding_rule=_reduce_op_sharding_rule_with_out_sharding,
  vma_rule=partial(core.standard_vma_rule, 'reduce_sum'),
  ur_rule=_reduce_sum_ur_rule)

ad.deflinear2(reduce_sum_p, _reduce_sum_transpose_rule)
batching.fancy_primitive_batchers[reduce_sum_p] = partial(
    _reduce_op_batcher, reduce_sum_p)
reduce_sum_p.is_high = lax_utils.unreduced_is_high('out_sharding')  # type: ignore
reduce_sum_p.to_lojax = partial(_reduce_op_to_lojax, reduce_sum_p)  # type: ignore

def _reduce_prod_jvp_rule(primals, tangents, *, axes):
  reducer = lambda x, y: [mul(x, y)]
  primals_out, tangents_out = _reduce_jvp(reducer, [_const(primals[0], 1)],
                                          primals, tangents, axes)
  return primals_out[0], tangents_out[0]

def _reduce_op_sharding_rule(operand, *, axes):
  axes = frozenset(axes)
  new_spec = P(*tuple(s for i, s in enumerate(operand.sharding.spec)
                      if i not in axes))
  return operand.sharding.update(spec=new_spec)

reduce_prod_p = standard_primitive(
  _reduce_op_shape_rule, partial(_reduce_number_dtype_rule, 'reduce_prod'),
  'reduce_prod', sharding_rule=_reduce_op_sharding_rule,
  vma_rule=partial(core.standard_vma_rule, 'reduce_prod'))
ad.primitive_jvps[reduce_prod_p] = _reduce_prod_jvp_rule
batching.defreducer(reduce_prod_p)

def _dim_as_index(dim, dtype):
  return np.array(dim, dtype) if core.is_constant_dim(dim) else convert_element_type(core.dimension_as_value(dim), dtype)


def _gather_at_reduced_index(operand: Array, arg_idx: Array,
                             axes_sorted: tuple[int, ...]) -> Array:
  kept_axes = tuple(i for i in range(operand.ndim) if i not in axes_sorted)
  coords, rem_idx = [], arg_idx
  for a in reversed(axes_sorted[1:]):
    size = _dim_as_index(operand.shape[a], arg_idx.dtype)
    coords.append(rem(rem_idx, size))
    rem_idx = div(rem_idx, size)
  coords = [expand_dims(c, (-1,)) for c in reversed([*coords, rem_idx])]
  start_indices = coords[0] if len(coords) == 1 else concatenate(coords, arg_idx.ndim)
  dnums = slicing.GatherDimensionNumbers(
      offset_dims=(),
      collapsed_slice_dims=axes_sorted,
      start_index_map=axes_sorted,
      operand_batching_dims=kept_axes,
      start_indices_batching_dims=tuple(range(len(kept_axes))),
  )
  slice_sizes = tuple(0 if core.definitely_equal(d, 0) else 1 for d in operand.shape)
  idx_s = typeof(arg_idx).sharding
  out_sharding = idx_s if idx_s.mesh.explicit_axes else None
  return slicing.gather(
      operand, start_indices, dnums, slice_sizes=slice_sizes,
      unique_indices=True, mode=slicing.GatherScatterMode.PROMISE_IN_BOUNDS,
      out_sharding=out_sharding)


@partial(custom_jvp,
         nondiff_argnames=('axes_sorted', 'value_comparator', 'get_identity'))
def _reduce_val_and_idx(
    operand: Array,
    axes_sorted: tuple[int, ...],
    value_comparator: Callable[[Any, Any], Any],
    get_identity: Callable[[DTypeLike], Any],
) -> tuple[Array, Array]:
  reduced_size = math.prod(operand.shape[a] for a in axes_sorted)
  index_dtype = dtypes.canonicalize_dtype(
      lax_utils.int_dtype_for_dim(reduced_size, signed=False))
  return _compute_minmax_val_and_idx(
      value_comparator, get_identity, operand,
      axes=axes_sorted, index_dtype=index_dtype)


@partial(_reduce_val_and_idx.defjvp, symbolic_zeros=True)
def _reduce_val_and_idx_jvp(
    axes_sorted, value_comparator, get_identity, primals, tangents
):
  (operand,), (g,) = primals, tangents
  ans, arg_idx = _reduce_val_and_idx(
      operand, axes_sorted, value_comparator, get_identity)
  t_out = _gather_at_reduced_index(g, arg_idx, axes_sorted)
  return (ans, arg_idx), (
      t_out, SymbolicZero(core.typeof(arg_idx).to_tangent_aval()))


def _reduce_chooser_jvp_rule(prim, primals, tangents, **params):
  # TODO(mattjj): an alternative is to use variadic reduce to compute the chosen
  # locations in a single pass (rather than comparing equality) and use a
  # gather, and/or even push along the chosen elements of g (b/112040122)
  (operand,), (g,) = primals, tangents
  if type(g) is ad_util.Zero:
    ans = prim.bind(operand, **params)
    return ans, ad_util.p2tz(ans)
  axes = params['axes']
  shape = [1 if i in axes else d for i, d in enumerate(operand.shape)]
  if config.fix_reduce_chooser_jvp.value:
    # Fix operand so the reduction and equality check see bitwise-equivalent values.
    operand = fix_value_p.bind(operand)
    ans = prim.bind(operand, **params)
    # Fix the bool mask so remat saves it rather than recomputing against ans.
    mask = fix_value_p.bind(_eq_meet(operand, reshape(ans, shape)))
    counts = reduce_sum(convert_element_type(mask, g.dtype), axes)
    return ans, div(reduce_sum(select(mask, g, full_like(g, 0)), axes), counts)
  ans = prim.bind(operand, **params)
  location_indicators = convert_element_type(
      _eq_meet(operand, reshape(ans, shape)), g.dtype)
  counts = reduce_sum(location_indicators, axes)
  return ans, div(reduce_sum(mul(g, location_indicators), axes), counts)


def _def_reduce_chooser_jvp(prim, value_comparator, get_identity):
  distribute_jvp = partial(_reduce_chooser_jvp_rule, prim)

  def jvp_rule(primals, tangents, *, axes, out_sharding,
               reduction_order=None, gradient_convention='distribute'):
    if gradient_convention == 'distribute':
      return distribute_jvp(
          primals, tangents, axes=axes, out_sharding=out_sharding,
          **_reduction_order_kw(reduction_order))
    (operand,), (g,) = primals, tangents
    bind_kwargs = dict(
        axes=axes, out_sharding=out_sharding,
        **_reduction_order_kw(reduction_order),
        **_gradient_convention_kw(gradient_convention),
    )
    operand_aval = core.typeof(operand)
    if dtypes.issubdtype(operand_aval.dtype, np.complexfloating):
      raise NotImplementedError(
          f"{prim.name} with gradient_convention='first' does not support "
          f"complex dtypes under autodiff; got {operand_aval.dtype}.")
    if ((out_sharding is not None and out_sharding.spec.unreduced) or
        getu(operand_aval, kind=None)[0] or getr(operand_aval)):
      raise NotImplementedError(
          f"{prim.name} with gradient_convention='first' does not support "
          "unreduced or reduced sharding under autodiff.")
    if reduction_order is not None:
      raise NotImplementedError(
          f"{prim.name} with gradient_convention='first' does not support "
          "reduction_order under autodiff.")
    prim.abstract_eval(operand_aval, **bind_kwargs)
    if not axes or any(core.definitely_equal(operand.shape[a], 0) for a in axes):
      ans = prim.bind(operand, **bind_kwargs)
      if not axes:
        return ans, pjit.reshard(g, out_sharding) if out_sharding is not None else g
      return ans, ad_util.p2tz(ans)
    axes_sorted = tuple(sorted(axes))
    ans, arg_idx = _reduce_val_and_idx(
        operand, axes_sorted, value_comparator, get_identity)
    t_out = _gather_at_reduced_index(g, arg_idx, axes_sorted)
    if out_sharding is not None:
      ans = pjit.reshard(ans, out_sharding)
      t_out = pjit.reshard(t_out, out_sharding)
    return ans, t_out

  ad.primitive_jvps[prim] = jvp_rule

def _reduce_max_ur_rule(operand, *, axes, out_sharding, **_):
  out_unreduced, kind = _reduce_op_unreduced_rule(
      operand, axes, out_sharding, UnreducedKind.max, 'reduce_max')
  out_reduced = _reduce_op_reduced_rule(operand, out_sharding, 'reduce_max')
  return out_unreduced, out_reduced, kind

reduce_max_p = standard_primitive(
    _reduce_op_shape_rule, input_dtype, 'reduce_max',
    sharding_rule=_reduce_op_sharding_rule_with_out_sharding,
    vma_rule=partial(core.standard_vma_rule, 'reduce_max'),
    ur_rule=_reduce_max_ur_rule)
_def_reduce_chooser_jvp(reduce_max_p, gt, _get_max_identity)
batching.fancy_primitive_batchers[reduce_max_p] = partial(
    _reduce_op_batcher, reduce_max_p)
reduce_max_p.is_high = lax_utils.unreduced_is_high('out_sharding')  # type: ignore
reduce_max_p.to_lojax = partial(_reduce_op_to_lojax, reduce_max_p)  # type: ignore


def _reduce_min_ur_rule(operand, *, axes, out_sharding, **_):
  out_unreduced, kind = _reduce_op_unreduced_rule(
      operand, axes, out_sharding, UnreducedKind.min, 'reduce_min')
  out_reduced = _reduce_op_reduced_rule(operand, out_sharding, 'reduce_min')
  return out_unreduced, out_reduced, kind

reduce_min_p = standard_primitive(
    _reduce_op_shape_rule, input_dtype, 'reduce_min',
    sharding_rule=_reduce_op_sharding_rule_with_out_sharding,
    vma_rule=partial(core.standard_vma_rule, 'reduce_min'),
    ur_rule=_reduce_min_ur_rule)
_def_reduce_chooser_jvp(reduce_min_p, lt, _get_min_identity)
batching.defreducer(reduce_min_p)
reduce_min_p.is_high = lax_utils.unreduced_is_high('out_sharding')  # type: ignore
reduce_min_p.to_lojax = partial(_reduce_op_to_lojax, reduce_min_p)  # type: ignore

def _argminmax_shape_rule(operand, *, axes, index_dtype):
  axis, = axes
  if not (0 <= axis < len(operand.shape)):
    raise ValueError(f"Invalid axis {axis} for operand shape {operand.shape}")
  if operand.shape[axis] < 1:
    raise ValueError("argmin and argmax require non-empty reduced dimension. "
                     f"operand.shape={operand.shape} {axis=}")
  return util.tuple_delete(operand.shape, axis)

def _argminmax_sharding_rule(operand, *, axes, index_dtype):
  axis, = axes
  return operand.sharding.update(spec=
      util.tuple_delete(operand.sharding.spec, axis))

def _argminmax_dtype_rule(operand, *, axes, index_dtype):
  if not dtypes.issubdtype(index_dtype, np.integer):
    raise TypeError("index_dtype must be an integer type, but got {}"
                    .format(dtype_to_string(index_dtype)))
  return index_dtype

class _ArgMinMaxReducer:

  def __init__(self, value_comparator: Callable[[Any, Any], Any]):
    self._value_comparator = value_comparator

  def __repr__(self):
    # Override the repr so that the metadata attached to the lowered op does not
    # contain unstable function ids. This plays more nicely with computation
    # fingerprint calculation in the compilation cache.
    return f'_ArgMinMaxReducer({self._value_comparator.__name__})'

  def __call__(self, op_val_index, acc_val_index):
    op_val, op_index = op_val_index
    acc_val, acc_index = acc_val_index
    # Pick op_val if Lt (for argmin) or if NaN
    pick_op_val = bitwise_or(self._value_comparator(op_val, acc_val),
                             ne(op_val, op_val))
    # If x and y are not NaN and x = y, then pick the first
    pick_op_index = bitwise_or(pick_op_val,
                               bitwise_and(eq(op_val, acc_val),
                                           lt(op_index, acc_index)))
    return (select(pick_op_val, op_val, acc_val),
            select(pick_op_index, op_index, acc_index))

def _compute_minmax_val_and_idx(
    value_comparator, get_identity, operand, *, axes, index_dtype):
  operand_aval = core.typeof(operand)
  indices = broadcasted_iota(index_dtype, operand.shape, axes[0],
                             out_sharding=operand_aval.sharding)
  for a in axes[1:]:
    indices = add(
        mul(indices, _dim_as_index(operand.shape[a], index_dtype)),
        broadcasted_iota(index_dtype, operand.shape, a,
                         out_sharding=operand_aval.sharding),
    )
  indices = core.pvary(indices, tuple(operand_aval.mat.varying))
  init_val = _convert_element_type(
      get_identity(operand.dtype), operand.dtype,
      weak_type=operand_aval.weak_type)
  return tuple(reduce(
      [operand, indices],
      [init_val, np.array(0, index_dtype)],
      _ArgMinMaxReducer(value_comparator),
      axes,
  ))

def _compute_argminmax(value_comparator, get_identity,
                       operand, *, index_dtype, axes):
  return _compute_minmax_val_and_idx(
      value_comparator, get_identity, operand,
      axes=axes, index_dtype=index_dtype)[1]

argmin_p = standard_primitive(_argminmax_shape_rule, _argminmax_dtype_rule,
                              'argmin', weak_type_rule=_strip_weak_type,
                              sharding_rule=_argminmax_sharding_rule,
                              vma_rule=partial(core.standard_vma_rule, 'argmin'))
batching.defreducer(argmin_p)
ad.defjvp_zero(argmin_p)

argmax_p = standard_primitive(_argminmax_shape_rule, _argminmax_dtype_rule,
                              'argmax', weak_type_rule=_strip_weak_type,
                              sharding_rule=_argminmax_sharding_rule,
                              vma_rule=partial(core.standard_vma_rule, 'argmax'))
batching.defreducer(argmax_p)
ad.defjvp_zero(argmax_p)

def _argminmax_collective_rule(
    value_comparator, get_identity, reduce_fn,
    in_avals, out_avals, *, axes, index_dtype,
):
  from jax._src.lax import parallel
  del out_avals
  in_aval, = in_avals
  axis, = axes
  part = in_aval.sharding.spec.partitions[axis]

  if part is None:
    return core.PartitioningRule()

  shard_size = in_aval.sharding.shard_shape(in_aval.shape)[axis]
  local_val = None

  def in_collective(x_shard):
    nonlocal local_val
    local_val = reduce_fn(x_shard, (axis,))
    return (x_shard,)

  def out_collective(local_idx):
    offset = parallel.axis_index(part).astype(index_dtype) * shard_size
    global_idx = local_idx + offset
    vals, idxs = parallel.all_gather(
        (local_val, global_idx), part, axis=0, tiled=False
    )
    _, out_idx = reduce(
        [vals, idxs],
        [get_identity(in_aval.dtype), np.array(0, index_dtype)],
        _ArgMinMaxReducer(value_comparator),
        (0,),
    )
    return out_idx

  return core.PartitioningRule(
      in_collective=in_collective, out_collective=out_collective
  )

mlir.register_lowering(
    argmin_p,
    mlir.lower_fun(
        partial(_compute_argminmax, lt, _get_min_identity),
        multiple_results=False,
    ),
    inline=False)
core.collective_rules[argmin_p] = partial(
        _argminmax_collective_rule, lt, _get_min_identity, reduce_min
    )

mlir.register_lowering(
    argmax_p,
    mlir.lower_fun(
        partial(_compute_argminmax, gt, _get_max_identity),
        multiple_results=False,
    ),
    inline=False)
core.collective_rules[argmax_p] = partial(
        _argminmax_collective_rule, gt, _get_max_identity, reduce_max
    )

def _reduce_logical_shape_rule(operand, *, axes):
  if operand.dtype != np.bool_ and not np.issubdtype(operand.dtype, np.integer):
    raise TypeError(f"logical reduction requires operand dtype bool or int, got {operand.dtype}.")
  return tuple(np.delete(operand.shape, axes))

def _reduce_logical_sharding_rule(operand, *, axes):
  return operand.sharding.update(spec=tuple_delete(operand.sharding.spec, axes))

def _reduce_or_lin(_is_vjp, nzs, x, *, axes):
  nz, = nzs
  y = reduce_or_p.bind(x, axes=axes)
  aval = typeof(y).to_tangent_aval()
  return y, False, (), None, lambda _, __, t: ad_util.Zero(aval)

reduce_or_p = standard_primitive(
    _reduce_logical_shape_rule, input_dtype, 'reduce_or',
    weak_type_rule=_strip_weak_type, sharding_rule=_reduce_logical_sharding_rule,
    vma_rule=partial(core.standard_vma_rule, 'reduce_or'))
batching.defreducer(reduce_or_p)
ad.primitive_linearizations[reduce_or_p] = _reduce_or_lin


reduce_and_p = standard_primitive(
    _reduce_logical_shape_rule, input_dtype, 'reduce_and',
    weak_type_rule=_strip_weak_type, sharding_rule=_reduce_logical_sharding_rule,
    vma_rule=partial(core.standard_vma_rule, 'reduce_and'))
batching.defreducer(reduce_and_p)


reduce_xor_p = standard_primitive(
    _reduce_logical_shape_rule, input_dtype, 'reduce_xor',
    weak_type_rule=_strip_weak_type, sharding_rule=_reduce_logical_sharding_rule,
    vma_rule=partial(core.standard_vma_rule, 'reduce_xor'))
batching.defreducer(reduce_xor_p)


def _unary_reduce_lower(reducer, unit_factory, ctx, x, *, axes, **kwargs):
  reduction_order_lib.check_xla_lowering('reduce', kwargs.get('reduction_order'))
  (aval_in,), (aval_out,) = ctx.avals_in, ctx.avals_out
  if all(core.definitely_equal(aval_in.shape[a], 1) for a in axes):
    out = mlir.reshape(ctx, x, aval_out) if axes else x
    return [mlir.lower_with_sharding_in_types(ctx, out, aval_out)]
  dtype = aval_out.dtype
  out_type = mlir.aval_to_ir_type(ctx.module_context, aval_out)
  op = hlo.ReduceOp([out_type], [x],
                    [mlir.ir_constant(unit_factory(aval_out.dtype))],
                    mlir.dense_int_array(axes))
  scalar_type = mlir.aval_to_ir_type(ctx.module_context, core.ShapedArray((), dtype))
  reducer_region = op.regions[0].blocks.append(scalar_type, scalar_type)
  with ir.InsertionPoint(reducer_region):
    hlo.return_([reducer(*reducer_region.arguments)])
  return [mlir.lower_with_sharding_in_types(ctx, op.result, aval_out)]

def _reduce_collective_rule(
    all_reduce_fn, scatter_fn, in_avals, out_avals, axes,
    per_shard_params=None):
  (in_aval,), (out_aval,) = in_avals, out_avals
  in_parts = in_aval.sharding.spec.partitions
  to_tuple = lambda s: () if s is None else s if isinstance(s, tuple) else (s,)
  kept_parts = [to_tuple(s) for i, s in enumerate(in_parts) if i not in axes]
  out_parts = [to_tuple(s) for s in out_aval.sharding.spec.partitions]
  reduced_axes = set(flatten_spec_no_none(in_parts[i] for i in axes))
  mesh = get_abstract_mesh()

  # 1. Reduce-scatter reduced axes onto output dims that keep all existing
  #    axes (so current_axes + scatter_axes is a subset of out_axes and always
  #    divides the dim). Reject dims that both drop a kept axis and add a
  #    reduced axis instead of silently emitting a full-size all_gather
  #    (e.g. f32[8@y]{U:x} -> f32[8@x]).
  scatters = []
  if scatter_fn is not None and reduced_axes:
    scattered_parts = []
    for dim, (current_axes, out_axes) in enumerate(
        safe_zip(kept_parts, out_parts)):
      scatter_axes = tuple(axis for axis in out_axes if axis in reduced_axes)
      if not scatter_axes:
        scattered_parts.append(current_axes)
        continue
      if not set(current_axes).issubset(out_axes):
        raise NotImplementedError
      scatters.append((dim, scatter_axes))
      scattered_parts.append(current_axes + scatter_axes)
      reduced_axes = reduced_axes - set(scatter_axes)
  else:
    scattered_parts = kept_parts

  all_reduce_axes = core.order_wrt_mesh(mesh, reduced_axes)
  # 2. Plan any leftover kept-dim reshard after scattering. For example, for
  #    f32[8@z]{U:x} -> f32[8@(x, z)], step 1 appends 'x' to give
  #    scattered_parts = [('z', 'x')], so _plan_reshard emits the ppermute to
  #    out_parts = [('x', 'z')].
  reshard_steps = pjit._plan_reshard(scattered_parts, out_parts, mesh)
  if not (scatters or all_reduce_axes or reshard_steps):
    return core.PartitioningRule(per_shard_params=per_shard_params)

  def out_collective(y):
    for dim, scatter_axes in scatters:
      y = scatter_fn(y, scatter_axes, scatter_dimension=dim, tiled=True)
    # 3. Run a leading ReshardSlice before all_reduce to shrink its payload.
    #    When scatter_fn is set, step 1 removed (or rejected) every reduced
    #    axis in out_parts, so all_reduce_axes is disjoint from out_parts.
    steps = reshard_steps
    if (all_reduce_axes and scatter_fn is not None and steps and
        isinstance(steps[0], pjit.ReshardSlice)):
      y = pjit._apply_reshard_steps(y, steps[:1], mesh)
      steps = steps[1:]
    if all_reduce_axes:
      y = all_reduce_fn(y, all_reduce_axes)
    return pjit._apply_reshard_steps(y, steps, mesh)
  return core.PartitioningRule(
      out_collective=out_collective, per_shard_params=per_shard_params)

def _reduce_sum_collective_rule(in_avals, out_avals, *, axes, out_sharding, reduction_order=None):
  from jax._src.lax import parallel
  return _reduce_collective_rule(
      parallel.psum, parallel.psum_scatter, in_avals, out_avals, axes,
      per_shard_params={'out_sharding': None})

def _reduce_prod_collective_rule(in_avals, out_avals, *, axes):
  in_aval, = in_avals
  if flatten_spec_no_none(in_aval.sharding.spec.partitions[i] for i in axes):
    raise NotImplementedError
  return core.PartitioningRule()

def _reduce_or_collective_rule(in_avals, out_avals, *, axes):
  from jax._src.lax import parallel
  # Integer reduce_or is bitwise, so pmax only applies to bool.
  in_aval, = in_avals
  if in_aval.dtype != np.bool_:
    raise NotImplementedError
  return _reduce_collective_rule(
      parallel.pmax, None, in_avals, out_avals, axes)

def _reduce_and_collective_rule(in_avals, out_avals, *, axes):
  from jax._src.lax import parallel
  # Integer reduce_and is bitwise, so pmin only applies to bool.
  in_aval, = in_avals
  if in_aval.dtype != np.bool_:
    raise NotImplementedError
  return _reduce_collective_rule(
      parallel.pmin, None, in_avals, out_avals, axes)

def _reduce_xor_collective_rule(in_avals, out_avals, *, axes):
  from jax._src.lax import parallel
  return _reduce_collective_rule(
      parallel._pxor, None, in_avals, out_avals, axes)

def _reduce_min_collective_rule(in_avals, out_avals, *, axes, out_sharding, **_):
  from jax._src.lax import parallel
  return _reduce_collective_rule(
      parallel.pmin, parallel.pmin_scatter, in_avals, out_avals, axes,
      per_shard_params={'out_sharding': None})

def _reduce_max_collective_rule(in_avals, out_avals, *, axes, out_sharding, **_):
  from jax._src.lax import parallel
  return _reduce_collective_rule(
      parallel.pmax, parallel.pmax_scatter, in_avals, out_avals, axes,
      per_shard_params={'out_sharding': None})

mlir.register_lowering(
    reduce_sum_p, partial(_unary_reduce_lower, hlo.AddOp, _get_sum_identity))
core.collective_rules[reduce_sum_p] = _reduce_sum_collective_rule
mlir.register_lowering(
    reduce_prod_p, partial(_unary_reduce_lower, hlo.MulOp, _get_prod_identity))
core.collective_rules[reduce_prod_p] = _reduce_prod_collective_rule
mlir.register_lowering(
    reduce_or_p,
    partial(_unary_reduce_lower, hlo.OrOp, _get_bitwise_or_identity))
core.collective_rules[reduce_or_p] = _reduce_or_collective_rule
mlir.register_lowering(
    reduce_and_p,
    partial(_unary_reduce_lower, hlo.AndOp, _get_bitwise_and_identity))
core.collective_rules[reduce_and_p] = _reduce_and_collective_rule
mlir.register_lowering(
    reduce_xor_p,
    partial(_unary_reduce_lower, hlo.XorOp, _get_bitwise_or_identity))
core.collective_rules[reduce_xor_p] = _reduce_xor_collective_rule
mlir.register_lowering(
    reduce_min_p, partial(_unary_reduce_lower, mlir.min_hlo, _get_min_identity))
core.collective_rules[reduce_min_p] = _reduce_min_collective_rule
mlir.register_lowering(
    reduce_max_p, partial(_unary_reduce_lower, mlir.max_hlo, _get_max_identity))
core.collective_rules[reduce_max_p] = _reduce_max_collective_rule


def _reduce_precision_shape_rule(operand, *, exponent_bits, mantissa_bits):
  exponent_bits = operator.index(exponent_bits)
  mantissa_bits = operator.index(mantissa_bits)
  if exponent_bits < 1:
    raise ValueError(f"reduce_precision: exponent_bits must be positive; got {exponent_bits}")
  if mantissa_bits < 0:
    raise ValueError(f"reduce_precision: mantissa_bits must be non-negative; got {mantissa_bits}")
  return operand.shape

def _reduce_precision_sharding_rule(operand, *, exponent_bits, mantissa_bits):
  return operand.sharding

def _reduce_precision_memory_space_rule(operand, *, exponent_bits, mantissa_bits):
  return operand.memory_space

def _reduce_precision_ur_rule(operand, *, exponent_bits, mantissa_bits):
  out_unreduced, _ = core.getu(operand)
  kind = UnreducedKind.sum if out_unreduced else None
  return out_unreduced, core.getr(operand), kind

def _reduce_precision_layout_rule(out_aval, operand, *, exponent_bits,
                                  mantissa_bits):
  return operand.layout

reduce_precision_p = standard_primitive(
    _reduce_precision_shape_rule,
    partial(unop_dtype_rule, _identity, _float, 'reduce_precision'),
    name='reduce_precision', sharding_rule=_reduce_precision_sharding_rule,
    vma_rule=partial(core.standard_vma_rule, 'reduce_precision'),
    ur_rule=_reduce_precision_ur_rule,
    memory_space_rule=_reduce_precision_memory_space_rule,
    layout_rule=_reduce_precision_layout_rule)
ad.deflinear(reduce_precision_p, lambda t, **kwargs: [reduce_precision_p.bind(t, **kwargs)])
batching.defvectorized(reduce_precision_p)

def _reduce_precision_lower(ctx, operand, *, exponent_bits, mantissa_bits):
  aval_out, = ctx.avals_out
  out = hlo.reduce_precision(operand, mlir.i32_attr(exponent_bits),
                             mlir.i32_attr(mantissa_bits))
  return [mlir.lower_with_explicit_types(ctx, out, aval_out)]

mlir.register_lowering(
    reduce_precision_p, _reduce_precision_lower)
core.collective_rules[reduce_precision_p] = _unop_collective_rule
lax_utils.register_unreduced_lojax(reduce_precision_p)


_UINT_DTYPES = {
  16: np.dtype(np.uint16),
  32: np.dtype(np.uint32),
  64: np.dtype(np.uint64),
}

_INT_DTYPES = {
  16: np.dtype(np.int16),
  32: np.dtype(np.int32),
  64: np.dtype(np.int64),
}


def _sort_sharding_rule(*avals, dimension, is_stable, num_keys):
  non_empty_s = [
      a.sharding for a in avals
      if not a.sharding.mesh.empty and a.sharding.mesh._any_axis_explicit]
  if not non_empty_s:
    return [core.get_cur_mesh_sharding()] * len(avals)
  for s in non_empty_s:
    if s.spec[dimension] is not None:
      raise core.ShardingTypeError(
          "Arguments to sort must be unsharded over the sorting dimension. "
          f"Got arg sharding={s} and sorting dimension={dimension}")
    if s != non_empty_s[0]:
      shardings = " ".join(str(s) for s in non_empty_s)
      raise core.ShardingTypeError(
          f'Arguments to sort must have equal shardings, got: {shardings}')
  return [non_empty_s[0]] * len(avals)

def _sort_abstract_eval(*avals, dimension, is_stable, num_keys):
  avals = tuple(avals)
  if any(arg.shape != avals[0].shape for arg in avals[1:]):
    shapes = " ".join(str(a.shape) for a in avals)
    raise TypeError(f"Arguments to sort must have equal shapes, got: {shapes}")
  # All operands vary over the same axes, so an operand reduced over an axis
  # means no key varies over it and every device sorts it the same way.
  core.standard_vma_rule('sort', *avals)
  if any(a.mat.unreduced for a in avals):
    raise core.ShardingTypeError(
        f'sort cannot accept unreduced inputs. Got {[a.str_short() for a in avals]}')
  out_shardings = lax_utils.call_sharding_rule(
      sort_p, _sort_sharding_rule, None, len(avals), *avals,
      dimension=dimension, is_stable=is_stable, num_keys=num_keys)
  out_avals = [a.update(sharding=s) for a, s in zip(avals, out_shardings)]
  out_layouts = lax_utils.call_layout_rule(
      sort_p, None, avals, out_avals, dimension=dimension,
      is_stable=is_stable, num_keys=num_keys)
  return tuple(o.update(layout=l) for o, l in zip(out_avals, out_layouts))


def _canonicalize_float_for_sort(x):
  # In the sort comparator, we are going to use a comparison operator where -0
  # would be before 0, and -NaN and NaN appear at the beginning and end of the
  # ordering. In this scheme, -0 would be before 0, and -NaN and NaN appear at
  # the beginning and end of the ordering. This causes issues for stable
  # sorts, so we avoid this by standardizing the representation of zeros
  # and NaNs in the output.
  result = select(eq(x, _zero(x)), _zeros(x), x)
  with config.debug_nans(False):
    result = select(_isnan(x), full_like(result, np.nan), result)
  return result


# Default comparator that sorts the operands lexicographically on the
# first `num_keys` arguments.
# For floating point types, a total order is created where
# -infinity < ... < 0 < ... < infinity < NaN.
# 0.0 and -0.0 are treated as equivalent, as are all NaN representations.
# For complex types, the (real, imag) pairs are sorted lexicographically
# (following NumPy's semantics).
# This code adds complex-number support and lexicographic ordering to the algorithm from:
# https://github.com/tensorflow/tensorflow/blob/ba43780830f09da72081fe5061c436f1c6203a92/tensorflow/compiler/xla/client/lib/comparators.h#L33
def _sort_lt_comparator(*operands, num_keys=1):
  x_keys, y_keys = _operands_to_keys(*operands, num_keys=num_keys)
  p: Array | None = None
  for xk, yk in zip(x_keys[::-1], y_keys[::-1]):
    xk, yk = core.auto_insert_reshard(xk, yk)
    p = (bitwise_or(lt_to_p.bind(xk, yk), bitwise_and(eq_to_p.bind(xk, yk), p)) if p is not None
         else lt_to_p.bind(xk, yk))
  return p

# Similar to sort_lt_comparator, but implements less than or equal. Used by
# the searchsorted() implementation.
def _sort_le_comparator(*operands, num_keys=1):
  x_keys, y_keys = _operands_to_keys(*operands, num_keys=num_keys)
  p: Array | None = None
  for xk, yk in zip(x_keys[::-1], y_keys[::-1]):
    xk, yk = core.auto_insert_reshard(xk, yk)
    p = (bitwise_or(lt_to_p.bind(xk, yk), bitwise_and(eq_to_p.bind(xk, yk), p)) if p is not None
         else le_to_p.bind(xk, yk))
  return p

def _operands_to_keys(*operands, num_keys=1):
  assert len(operands) >= 2 and len(operands) % 2 == 0, operands
  assert len(operands) // 2 >= num_keys, (operands, num_keys)
  x_keys, y_keys = [], []
  for x, y in zip(operands[:2*num_keys:2], operands[1:2*num_keys:2]):
    assert x.dtype == y.dtype, (x.dtype, y.dtype)
    if dtypes.issubdtype(x.dtype, np.complexfloating):
      x_keys.extend([_canonicalize_float_for_sort(real(x)), _canonicalize_float_for_sort(imag(x))])
      y_keys.extend([_canonicalize_float_for_sort(real(y)), _canonicalize_float_for_sort(imag(y))])
    elif dtypes.issubdtype(x.dtype, np.floating):
      x_keys.append(_canonicalize_float_for_sort(x))
      y_keys.append(_canonicalize_float_for_sort(y))
    else:
      x_keys.append(x)
      y_keys.append(y)
  return x_keys, y_keys


def _sort_jvp(primals, tangents, *, dimension, is_stable, num_keys):
  shape = primals[0].shape
  index_dtype = lax_utils.int_dtype_for_shape(shape, signed=False)
  sorted_primals_and_idx = sort_p.bind(
      *primals,
      core.pvary(broadcasted_iota(index_dtype, shape, dimension,
                                  out_sharding=core.typeof(primals[0]).sharding),
                 tuple(core.typeof(primals[0]).mat.varying)),
      dimension=dimension, is_stable=is_stable, num_keys=num_keys)
  batch_dims = tuple(np.delete(np.arange(len(shape), dtype=np.int64),
                               dimension))
  dnums = slicing.GatherDimensionNumbers(
    offset_dims=(),
    collapsed_slice_dims=(dimension,),
    start_index_map=(dimension,),
    operand_batching_dims=batch_dims,
    start_indices_batching_dims=batch_dims,
  )
  idx = expand_dims(sorted_primals_and_idx[-1], (len(shape),))
  gather_idx = partial(
    slicing.gather,
    start_indices=idx, dimension_numbers=dnums, slice_sizes=(1,) * len(shape),
    mode=slicing.GatherScatterMode.PROMISE_IN_BOUNDS
  )
  tangents_out = [t if type(t) is ad_util.Zero else gather_idx(t)
                  for t in tangents]
  return tuple(sorted_primals_and_idx[:-1]), tangents_out

def _sort_batch_rule(batched_args, batch_dims, *, dimension, is_stable, num_keys):
  prototype_arg, new_bdim = next(
    (a, b) for a, b in zip(batched_args, batch_dims) if b is not None)
  new_args = []
  for arg, bdim in zip(batched_args, batch_dims):
    if bdim is None:
      dims = [int(dim) for dim in np.delete(np.arange(prototype_arg.ndim), new_bdim)]
      new_args.append(broadcast_in_dim(
          arg, prototype_arg.shape, dims,
          out_sharding=typeof(prototype_arg).sharding))
    else:
      new_args.append(batching.moveaxis(arg, bdim, new_bdim))
  new_dimension = dimension + (new_bdim <= dimension)
  bdims = (new_bdim,) * len(new_args)
  return (sort_p.bind(*new_args, dimension=new_dimension, is_stable=is_stable, num_keys=num_keys),
          bdims)


sort_p = Primitive('sort')
sort_p.multiple_results = True
sort_p.def_impl(partial(dispatch.apply_primitive, sort_p))
sort_p.def_abstract_eval(_sort_abstract_eval)
ad.primitive_jvps[sort_p] = _sort_jvp
batching.primitive_batchers[sort_p] = _sort_batch_rule


def _sort_lower(ctx, *operands, dimension, is_stable, num_keys):
  assert all(isinstance(x, core.ShapedArray) for x in ctx.avals_in), ctx.avals_in
  flat_out_types, _ = mlir.ir_tree_registry.flatten(
      map(partial(mlir.aval_to_ir_types, ctx.module_context), ctx.avals_out))
  flat_operands, _ = mlir.ir_tree_registry.flatten(operands)
  sort = hlo.SortOp(flat_out_types,
                    flat_operands,
                    dimension=mlir.i64_attr(dimension),
                    is_stable=ir.BoolAttr.get(is_stable))
  scalar_s = lambda a: a.sharding.update(spec=P())
  scalar_avals = [aval.update(shape=(), sharding=scalar_s(aval))
                  for aval in ctx.avals_in]
  scalar_types = safe_map(partial(mlir.aval_to_ir_type, ctx.module_context), scalar_avals)
  comparator = sort.comparator.blocks.append(
      *util.flatten(zip(scalar_types, scalar_types)))
  with ir.InsertionPoint(comparator):
    lower_comparator = mlir.lower_fun(partial(_sort_lt_comparator),
                                      multiple_results=False)
    sub_ctx = ctx.replace(primitive=None,
                          avals_in=util.flatten(zip(scalar_avals, scalar_avals)),
                          avals_out=[core.ShapedArray((), np.bool_)])

    out = lower_comparator(sub_ctx, *comparator.arguments, num_keys=num_keys)
    flat_out, _ = mlir.ir_tree_registry.flatten(out)
    hlo.return_(flat_out)
  return [mlir.lower_with_sharding_in_types(ctx, op, aval)
          for op, aval in zip(sort.results, ctx.avals_out)]

def _sort_collective_rule(in_avals, out_avals, *, dimension, **params):
  if out_avals[0].sharding.spec.partitions[dimension] is not None:
    raise NotImplementedError
  return _naryop_collective_rule(in_avals, out_avals)

mlir.register_lowering(
    sort_p, _sort_lower)
core.collective_rules[sort_p] = _sort_collective_rule


def _top_k_shape_rule(operand, *, k, axis, is_stable):
  if k < 0:
    raise ValueError(f"k argument to top_k must be nonnegative, got {k}")
  if len(operand.shape) == 0:
    raise TypeError("top_k operand must have >= 1 dimension, got {}"
                    .format(operand.shape))
  if not (0 <= axis < len(operand.shape)):
    raise ValueError(f"axis argument out of range: {axis=} for {operand.shape=}")
  shape = list(operand.shape)
  if shape[axis] < k:
    raise ValueError("k argument to top_k must be no larger than size along axis;"
                     f" got {k=} with {shape=} and {axis=}")
  int32_max = dtypes.iinfo('int32').max
  try:
    too_large = (shape[axis] > int32_max + 1)
  except core.InconclusiveDimensionOperation:
    pass
  else:
    if too_large:
      raise ValueError(
          'top_k returns int32 indices, which will overflow for array'
          f' dimensions larger than the maximum int32 ({int32_max}). Got'
          f' {operand.shape=}')
  shape[axis] = k
  return (tuple(shape), tuple(shape))

def _top_k_dtype_rule(operand, *, k, axis, is_stable):
  if dtypes.issubdtype(operand.dtype, np.complexfloating):
    raise ValueError("top_k is not compatible with complex inputs.")
  return (operand.dtype, np.dtype(np.int32))

def _top_k_weak_type_rule(operand, *, k, axis, is_stable):
  return (operand.weak_type, False)

def _top_k_sharding_rule(operand, *, k, axis, is_stable):
  parts = util.tuple_update(operand.sharding.spec.partitions, axis, None)
  out_s = operand.sharding.update(
      spec=operand.sharding.spec.update(partitions=parts))
  return (out_s, out_s)

def _top_k_vma_rule(operand, *, k, axis, is_stable):
  return [core.standard_vma_rule('top_k', operand)] * 2

def _top_k_ur_rule(operand, *, k, axis, is_stable):
  if getu(operand, kind=None)[0]:
    raise core.ShardingTypeError(
        'top_k cannot accept unreduced inputs. Got'
        f' {operand.str_short(mesh_axis_types=True)}')
  return [frozenset()] * 2, [getr(operand), frozenset()], [None] * 2

def _top_k_jvp(primals, tangents, *, k, axis, is_stable):
  operand, = primals
  tangent, = tangents
  primals_out = top_k(operand, k, axis=axis, is_stable=is_stable)
  if type(tangent) is ad_util.Zero:
    tangent_out = ad_util.p2tz(primals_out[0])
  else:
    out_val, k_idxs = primals_out
    idx_shape = k_idxs.shape
    rank = len(idx_shape)
    gather_index_shape = idx_shape + (1,)
    gather_indices = reshape(k_idxs, gather_index_shape)
    slice_sizes = (1,) * rank
    dnums = slicing.GatherDimensionNumbers(
        offset_dims=(),
        collapsed_slice_dims=(axis,),
        operand_batching_dims=tuple(i for i in range(rank) if i != axis),
        start_indices_batching_dims=tuple(i for i in range(rank) if i != axis),
        start_index_map=(axis,))
    out_s = typeof(out_val).sharding
    tangent_out = slicing.gather(
        tangent, gather_indices, dnums, slice_sizes,
        out_sharding=out_s if out_s.mesh.explicit_axes else None)
  return primals_out, (tangent_out, ad_util.p2tz(primals_out[1]))

def _top_k_batch_rule(batched_args, batch_dims, *, k, axis, is_stable):
  operand, = batched_args
  bdim, = batch_dims
  if bdim <= axis:
    axis += 1
  return top_k(operand, k=k, axis=axis, is_stable=is_stable), (bdim, bdim)


top_k_p = Primitive('top_k')
top_k_p.multiple_results = True
top_k_p.def_impl(partial(dispatch.apply_primitive, top_k_p))
top_k_p.def_abstract_eval(
    partial(standard_multi_result_abstract_eval, top_k_p, _top_k_shape_rule,
            _top_k_dtype_rule, _top_k_weak_type_rule, _top_k_sharding_rule,
            _top_k_vma_rule, _top_k_ur_rule, None))

def _top_k_lower(ctx, operand, k, axis, is_stable):
  # Move axis to last dimension:
  ndim = len(ctx.avals_in[0].shape)
  if axis != ndim - 1:
    perm = list(range(ndim))
    perm[axis], perm[-1] = perm[-1], perm[axis]
    operand = hlo.transpose(operand, mlir.dense_int_array(perm))
  else:
    perm = None

  # Compute the top-k along the last dimension
  if core.is_constant_dim(k):
    results = chlo.top_k(
        operand, mlir.i64_attr(k), is_stable=ir.BoolAttr.get(is_stable)
    )
  else:
    k_value, = mlir.eval_dynamic_shape_as_vals(ctx, (k,))
    out_values_aval, out_indices_aval, = ctx.avals_out
    flat_result_types, _ = mlir.ir_tree_registry.flatten([
        mlir.aval_to_ir_types(ctx.module_context, out_values_aval),
        mlir.aval_to_ir_types(ctx.module_context, out_indices_aval)
    ])
    custom_call_op = mlir.custom_call(
        "stablehlo.dynamic_top_k",
        result_types=flat_result_types,
        operands=[operand, k_value],
    )
    if not is_stable:
      custom_call_op.operation.attributes['is_stable'] = ir.BoolAttr.get(
          is_stable
      )
    results = custom_call_op.results

  results = [mlir.lower_with_sharding_in_types(ctx, r, aval)
             for r, aval in zip(results, ctx.avals_out)]
  # Move last dimension back into place
  if perm is not None:
    results = [hlo.transpose(result, mlir.dense_int_array(perm))
               for result in results]
  return results

def _top_k_collective_rule(in_avals, out_avals, *, k, axis, is_stable):
  from jax._src.lax import parallel
  del out_avals
  in_aval, = in_avals
  part = in_aval.sharding.spec.partitions[axis]
  if part is None or k == 0:
    return core.PartitioningRule()

  shard_size = in_aval.sharding.shard_shape(in_aval.shape)[axis]
  batch_dims = tuple(i for i in range(in_aval.ndim) if i != axis)
  dnums = slicing.GatherDimensionNumbers(
      offset_dims=(),
      collapsed_slice_dims=(axis,),
      operand_batching_dims=batch_dims,
      start_indices_batching_dims=batch_dims,
      start_index_map=(axis,),
  )
  slice_sizes = (1,) * in_aval.ndim

  def out_collective(out):
    local_vals, local_idxs = out
    offset = parallel.axis_index(part).astype(np.int32) * shard_size
    vals, idxs = parallel.all_gather(
        (local_vals, local_idxs + offset), part, axis=axis, tiled=True
    )
    top_vals, pick = top_k(vals, k, axis=axis, is_stable=is_stable)
    top_idxs = slicing.gather(
        idxs, expand_dims(pick, (in_aval.ndim,)), dnums, slice_sizes
    )
    return [top_vals, top_idxs]

  return core.PartitioningRule(
      out_collective=out_collective,
      per_shard_params={'k': _min(k, shard_size)},
  )

mlir.register_lowering(
    top_k_p, _top_k_lower)
core.collective_rules[top_k_p] = _top_k_collective_rule

ad.primitive_jvps[top_k_p] = _top_k_jvp
batching.primitive_batchers[top_k_p] = _top_k_batch_rule

def _stop_gradient_jvp_rule(primals, tangents):
  # if we don't call stop_gradient here, we'd only peel off one autodiff tracer
  x, = primals
  return stop_gradient(x), ad_util.p2tz(x)

def _stop_gradient_batch_rule(batched_args, batch_dims):
  x, = batched_args
  dim, = batch_dims
  return stop_gradient(x), dim

def _stop_gradient_to_lojax(hi_x):
  aval = core.typeof(hi_x)
  return aval.raise_val(*(_stop_gradient(x) for x in aval.lower_val(hi_x)))

ad.primitive_jvps[ad_util.stop_gradient_p] = _stop_gradient_jvp_rule
batching.primitive_batchers[ad_util.stop_gradient_p] = _stop_gradient_batch_rule
ad_util.stop_gradient_p.is_high = lambda aval: aval.is_high  # type: ignore
ad_util.stop_gradient_p.to_lojax = _stop_gradient_to_lojax  # type: ignore


def create_token(_=None):
  """Creates an XLA token value with no preconditions for sequencing effects.

  Experimental.

  The argument is ignored. It exists for backward compatibility.
  """
  return create_token_p.bind()

create_token_p = Primitive("create_token")
create_token_p.def_impl(partial(dispatch.apply_primitive, create_token_p))
create_token_p.def_abstract_eval(lambda *_: abstract_token)

def _create_token_lowering(ctx, *operands):
  aval_out, = ctx.avals_out
  return [hlo.create_token()]
mlir.register_lowering(
    create_token_p, _create_token_lowering)
core.collective_rules[create_token_p] = lambda *_, **__: None


def after_all(*operands):
  """Merges one or more XLA token values. Experimental.

  Wraps the XLA after all operator."""
  operands = core.auto_insert_reshard(*operands)
  return after_all_p.bind(*operands)

def _after_all_abstract_eval(*operands):
  if any(x is not abstract_token for x in operands):
    raise TypeError("Arguments to after_all must be tokens")
  return abstract_token


after_all_p = Primitive("after_all")
after_all_p.def_impl(partial(dispatch.apply_primitive, after_all_p))
after_all_p.def_abstract_eval(_after_all_abstract_eval)

def _after_all_lowering(ctx, *operands):
  aval_out, = ctx.avals_out
  return [hlo.after_all(operands)]
mlir.register_lowering(after_all_p, _after_all_lowering)


def rng_uniform(a, b, shape):
  """Stateful PRNG generator. Experimental and its use is discouraged.

  Returns uniformly distributed random numbers in the range [a, b). If
  b <= a, then the result is undefined, and different implementations may
  return different results.

  You should use jax.random for most purposes; this function exists only for
  niche use cases with special performance requirements.

  This API may be removed at any time.
  """
  a, b = core.auto_insert_reshard(a, b)
  return rng_uniform_p.bind(a, b, shape=tuple(shape))

def _rng_uniform_abstract_eval(a, b, *, shape):
  if a.dtype != b.dtype:
    raise ValueError(
      "Arguments to rng_uniform must have identical dtypes, got {} "
      "and {}.".format(a.dtype, b.dtype))
  if a.shape != () or b.shape != ():
    raise ValueError(
      "Arguments to rng_uniform must be scalars; got shapes {} and {}."
      .format(a.shape, b.shape))
  return a.update(shape=shape, dtype=a.dtype,
                  weak_type=(a.weak_type and b.weak_type))

rng_uniform_p = Primitive("rng_uniform")
rng_uniform_p.def_impl(partial(dispatch.apply_primitive, rng_uniform_p))
rng_uniform_p.def_abstract_eval(_rng_uniform_abstract_eval)

def _rng_uniform_lowering(ctx, a, b, *, shape):
  aval_out, = ctx.avals_out
  shape = mlir.ir_constant(np.array(aval_out.shape, np.int64))
  return [hlo.rng(a, b, shape, hlo.RngDistributionAttr.get('UNIFORM'))]

mlir.register_lowering(rng_uniform_p, _rng_uniform_lowering)


def _rng_bit_generator_shape_rule(key, *, shape, dtype, algorithm, out_sharding):
  del dtype, algorithm
  return (key.shape, tuple(shape))

def _rng_bit_generator_sharding_rule(key, *, shape, dtype, algorithm,
                                     out_sharding):
  if out_sharding is None:
    out_sharding = core.get_cur_mesh_sharding()
  return (key.sharding, out_sharding)

def _rng_bit_generator_vma_rule(key, *, shape, dtype, algorithm, out_sharding):
  return (core.standard_vma_rule('rng_bit_generator', key),) * 2

def _rng_bit_generator_dtype_rule(key, *, shape, dtype, algorithm, out_sharding):
  del shape, algorithm
  return (key.dtype, dtype)

def _rng_bit_generator_weak_type_rule(key, *, shape, dtype, algorithm,
                                      out_sharding):
  del shape, dtype, algorithm
  return (key.weak_type, False)


class RandomAlgorithm(enum.IntEnum):
  """Describes which PRNG algorithm to use for rng_bit_generator."""

  RNG_DEFAULT = 0
  "The platform's default algorithm."

  RNG_THREE_FRY = 1
  "The Threefry-2x32 PRNG algorithm."

  RNG_PHILOX = 2
  "The Philox-4x32 PRNG algorithm."

  def __str__(self):
    return self.name


def _rng_algorithm(algorithm: RandomAlgorithm):
  if algorithm == RandomAlgorithm.RNG_THREE_FRY:
    return hlo.RngAlgorithmAttr.get("THREE_FRY")
  elif algorithm == RandomAlgorithm.RNG_PHILOX:
    return hlo.RngAlgorithmAttr.get("PHILOX")
  elif algorithm == RandomAlgorithm.RNG_DEFAULT:
    return hlo.RngAlgorithmAttr.get("DEFAULT")
  else:
    assert False

def _rng_bit_generator_lowering(
    ctx, key, *, shape, dtype, algorithm, out_sharding):
  key_type = ir.RankedTensorType(key.type)
  key_shape, key_etype = key_type.shape, key_type.element_type
  # While the RngBitGenerator HLO accepts a u64[2] key on all backends, we
  # typically represent the key argument to this primitive as a u32[4] so as to
  # sidestep issues with the jax_enable_x64=False configuration. As a result, we
  # need to convert u32[4] -> u64[2] here in the translation rule. However, we
  # also polymorphically allow a u64[2] for backward compatibility.
  #
  # Separately, RngBitGenerator doesn't support generating u8 or
  # u16, so we request u32 and truncate in that case.
  u32_type = ir.IntegerType.get_unsigned(32)
  u64_type = ir.IntegerType.get_unsigned(64)
  assert ((key_shape == [4] and key_etype == u32_type) or
          (key_shape == [2] and key_etype == u64_type)), (key_shape, key_etype)
  dtype = np.dtype(dtype)
  etype = mlir.dtype_to_ir_type(dtype)
  if dtype in (np.dtype('uint8'), np.dtype('uint16'), np.dtype('uint32'),
               np.dtype('uint64')):
    rbg_etype = etype
    rbg_dtype = dtype
  else:
    rbg_etype = u32_type
    rbg_dtype = np.uint32
  if key_etype == u32_type:
    key = hlo.bitcast_convert(
        ir.RankedTensorType.get([2], u64_type),
        hlo.reshape(ir.RankedTensorType.get([2, 2], u32_type), key))
  algorithm_attr = _rng_algorithm(algorithm)
  out_key_aval, out_vals_aval = ctx.avals_out
  if any(not core.is_constant_shape(a.shape) for a in ctx.avals_out):
    output_shape = mlir.shape_tensor(ctx.module_context,
      mlir.eval_dynamic_shape(ctx, out_vals_aval.shape))
    flat_operands, _ = mlir.ir_tree_registry.flatten([key, output_shape])
    out_key, out_vals = mlir.custom_call(
        "stablehlo.dynamic_rng_bit_generator",
        result_types=[
            key.type,
            mlir.aval_to_ir_type(ctx.module_context, core.ShapedArray(shape, rbg_dtype))
        ],
        operands=flat_operands,
        extra_attributes=dict(rng_algorithm=algorithm_attr),
    ).results
  else:
    out_key, out_vals = hlo.RngBitGeneratorOp(
        key.type,
        ir.RankedTensorType.get(shape, rbg_etype),
        algorithm_attr, key).results
  if key_etype == u32_type:
    out_key = hlo.reshape(
        ir.RankedTensorType.get([4], u32_type),
        hlo.bitcast_convert(
            ir.RankedTensorType.get([2, 2], u32_type), out_key))
  if rbg_etype != etype:
    out_vals = hlo.convert(
      ir.RankedTensorType.get(ir.RankedTensorType(out_vals.type).shape, etype),
      out_vals)
  return [mlir.lower_with_sharding_in_types(ctx, out_key, out_key_aval),
          mlir.lower_with_sharding_in_types(ctx, out_vals, out_vals_aval)]


rng_bit_generator_p = Primitive("rng_bit_generator")
rng_bit_generator_p.multiple_results = True
rng_bit_generator_p.def_impl(
    partial(dispatch.apply_primitive, rng_bit_generator_p))
rng_bit_generator_p.def_abstract_eval(
    partial(standard_multi_result_abstract_eval, rng_bit_generator_p,
            _rng_bit_generator_shape_rule, _rng_bit_generator_dtype_rule,
            _rng_bit_generator_weak_type_rule, _rng_bit_generator_sharding_rule,
            _rng_bit_generator_vma_rule, None, None))
mlir.register_lowering(rng_bit_generator_p,
                       _rng_bit_generator_lowering)


def _array_copy(arr: ArrayLike) -> Array:
  return copy_p.bind(arr)


# TODO(https://github.com/jax-ml/jax/issues/13552): Look into making this a
# method on jax.Array so that we can bypass the XLA compilation here.
def _copy_impl(prim, *args, **kwargs):
  return dispatch.apply_primitive(prim, *args, **kwargs)

# The copy_p primitive exists for expressing making copies of runtime arrays.
# For that reason we don't simplify it out of jaxprs (e.g. for jit invariance).
# It's used in jnp.array(x, copy=True), which is the user-facing API.
copy_p = core.Primitive('copy')
copy_p.def_impl(partial(_copy_impl, copy_p))
copy_p.def_abstract_eval(lambda x: x)

def _copy_lowering(ctx, x):
  out_aval, = ctx.avals_out
  return [mlir.lower_with_sharding_in_types(ctx, x, out_aval)]
mlir.register_lowering(
    copy_p, _copy_lowering)
core.noop_partition_primitives.add(copy_p)
ad.deflinear(copy_p, lambda t: [copy_p.bind(t)])
batching.defvectorized(copy_p)
copy_p.is_high = lambda x: x.is_high  # type: ignore

def _copy_to_lojax(hi_x):
  aval = core.typeof(hi_x)
  return aval.raise_val(*(copy_p.bind(x) for x in aval.lower_val(hi_x)))
copy_p.to_lojax = _copy_to_lojax  # type: ignore


class NoDCEEffect(effects.Effect):
  # we don't inherit these from `object` due to serialization.py
  def __hash__(self): return hash(type(self))
  def __eq__(self, other): return type(self) is type(other)
no_dce_effect = NoDCEEffect()
effects.control_flow_allowed_effects.add_type(NoDCEEffect)
effects.lowerable_effects.add_type(NoDCEEffect)
effects.custom_derivatives_allowed_effects.add_type(NoDCEEffect)

# The dce_sink_p primitive marks a value as "used" from the perspective of DCE
# so the computation producing it won't be eliminated.
def dce_sink(val, *, prevent_mlir_dce: bool = False):
  mesh = get_abstract_mesh()
  def sink(x):
    if mesh.are_all_axes_explicit:
      from jax._src.shard_map import shard_map
      shard_map(lambda x: dce_sink_p.bind(x, prevent_mlir_dce=prevent_mlir_dce),
                out_specs=[])(x)
    else:
      dce_sink_p.bind(x, prevent_mlir_dce=prevent_mlir_dce)
  tree_util.tree_map(sink, val)

dce_sink_p = core.Primitive('dce_sink')
dce_sink_p.def_impl(lambda _, **__: [])
dce_sink_p.multiple_results = True
dce_sink_p.def_effectful_abstract_eval(lambda _, **__: ([], {no_dce_effect}))
ad.deflinear(dce_sink_p, lambda _, **__: [])
def _dce_sink_batcher(batched_args, batch_dims, **params):
  (x,) = batched_args
  dce_sink_p.bind(x, **params)
  return [], []
batching.primitive_batchers[dce_sink_p] = _dce_sink_batcher

@partial(mlir.register_lowering, dce_sink_p)
def _dce_sink_lowering(ctx, x, *, prevent_mlir_dce):
  if not prevent_mlir_dce:
    return []
  rule = ffi.ffi_lowering("dce_sink", has_side_effect=True)
  return rule(ctx, x)


def rng_bit_generator(key, shape, dtype=np.uint32,
                      algorithm=RandomAlgorithm.RNG_DEFAULT,
                      *, out_sharding=None):
  """Stateless PRNG bit generator. Experimental and its use is discouraged.

  Returns uniformly distributed random bits with the specified shape and dtype
  (what is required to be an integer type) using the platform specific
  default algorithm or the one specified.

  It provides direct access to the RngBitGenerator primitive exposed by XLA
  (https://www.openxla.org/xla/operation_semantics#rngbitgenerator) for low
  level API access.

  Most users should use `jax.random` instead for a stable and more user
  friendly API.
  """
  shape = core.canonicalize_shape(shape)
  dtype = dtypes.check_and_canonicalize_user_dtype(dtype, 'rng_bit_generator')
  out_sharding = canonicalize_sharding(out_sharding, 'rng_bit_generator')
  if np.dtype(dtype) not in {np.dtype('uint8'), np.dtype('uint16'),
                             np.dtype('uint32'), np.dtype('uint64')}:
    raise TypeError(f'rng_bit_generator: unsupported dtype {dtype}')
  return tuple(
      rng_bit_generator_p.bind(
          key, shape=shape, dtype=dtype, algorithm=algorithm,
          out_sharding=out_sharding))


def _iota_layout_rule(out_aval, *, dtype, shape, dimension, sharding):
  return Layout(tuple(range(out_aval.ndim)))

def _iota_abstract_eval(dtype, shape, dimension, sharding):
  # TODO(mattjj) Generalize shape_like checking to permit dynamic shapes
  _check_shapelike("iota", "shape", shape)
  if not any(dtypes.issubdtype(dtype, t) for t in _num):
    msg = 'iota does not accept dtype {}. Accepted dtypes are subtypes of {}.'
    typename = dtype_to_string(dtype)
    accepted_typenames = (t.__name__ for t in _num)
    raise TypeError(msg.format(typename, ', '.join(accepted_typenames)))
  if not 0 <= dimension < len(shape):
    raise ValueError("iota dimension must be between 0 and len(shape), got "
                     f"{dimension=} for {shape=}")
  if sharding is None:
    sharding = core.get_cur_mesh_sharding(spec=core.P(*[None] * len(shape)))
  out_aval = ShapedArray(shape, dtype, sharding=sharding)
  out_layout = lax_utils.call_layout_rule(
      iota_p, _iota_layout_rule, (), (out_aval,),
      dtype=dtype, shape=shape, dimension=dimension, sharding=sharding)
  return out_aval.update(layout=out_layout)

iota_p = Primitive('iota')
iota_p.def_impl(partial(dispatch.apply_primitive, iota_p))
iota_p.def_abstract_eval(_iota_abstract_eval)

def _iota_staging_rule(trace, source_info, dtype, shape, dimension,
                       sharding):
  params = dict(dtype=dtype, shape=shape, dimension=dimension,
                sharding=sharding)
  return trace.default_process_primitive(iota_p, (), params,
                                           source_info=source_info)
pe.custom_staging_rules[iota_p] = _iota_staging_rule

def _iota_typecheck_rule(_, dtype, shape, dimension, sharding):
  out_aval, effects = iota_p.abstract_eval(
      dtype=dtype, shape=shape, dimension=dimension, sharding=sharding)
  return [out_aval], effects
core.custom_typechecks[iota_p] = _iota_typecheck_rule

def _iota_lower(ctx, dtype, shape, dimension, sharding):
  del dtype
  aval_out, = ctx.avals_out
  out = mlir.iota(ctx, aval_out, dimension=dimension)
  return [mlir.lower_with_explicit_types(ctx, out, aval_out)]

def _iota_collective_rule(in_avals, out_avals, *, dimension, **_):
  from jax._src.lax import parallel
  del in_avals
  out_aval, = out_avals
  shard_shape = out_aval.sharding.shard_shape(out_aval.shape)
  out_collective = None
  if (part := out_aval.sharding.spec.partitions[dimension]) is not None:
    def out_collective(x_shard):
      idx = parallel.axis_index(part).astype(dtypes.default_int_dtype())
      offset = idx * shard_shape[dimension]
      return x_shard + offset.astype(out_aval.dtype)
  return core.PartitioningRule(
      out_collective=out_collective,
      per_shard_params={'shape': shard_shape, 'sharding': None},
  )

mlir.register_lowering(
    iota_p, _iota_lower)
core.collective_rules[iota_p] = _iota_collective_rule

### util

_ndim = np.ndim


def _dilate_shape(shape, dilation):
  """Utility function for computing the shape resulting from a dilation."""
  if not np.all(np.greater(dilation, 0)):
    msg = "All dilations must be positive, got {}."
    raise TypeError(msg.format(dilation))
  dilation = (1,) * (len(shape) - len(dilation)) + tuple(dilation)
  return tuple(map(core.dilate_dim, shape, dilation))

def _ceil_divide(x1, x2):
  return -np.floor_divide(np.negative(x1), x2)


class PaddingType(enum.Enum):
  VALID = 1
  SAME = 2
  SAME_LOWER = 3


def padtype_to_pads(
    in_shape: Sequence[int] | np.ndarray,
    window_shape: Sequence[int] | np.ndarray,
    window_strides: Sequence[int] | np.ndarray,
    padding: str | PaddingType) -> list[tuple[int, int]]:
  """Convert a padding specification to a list of pad value pairs.

  This utility resolves abstract convolution padding modes into concrete
  per-dimension integer padding values based on the input and window geometry.

  Args:
    in_shape: Sequence of integers specifying the input spatial shape.
    window_shape: Sequence of integers specifying the kernel/window spatial shape.
    window_strides: Sequence of integers specifying the spatial strides.
    padding: Either a padding string (``'SAME'``, ``'SAME_LOWER'``, or ``'VALID'``)
      or a ``PaddingType`` enum value. Other values will result in an error.

  Returns:
    A list of ``(low, high)`` integer tuples, one for each spatial dimension,
    specifying the padding to apply before and after each dimension.

  Raises:
    RuntimeError: If ``padding`` is a string but not one of the supported values.
    TypeError: If ``padding`` is not a supported string or ``PaddingType`` value.

  Notes:
    - ``'VALID'``: Returns zero padding ``(0, 0)`` for all dimensions.
    - ``'SAME'``: Pads such that the output spatial shape is computed via
      ceiling division of ``in_shape`` by ``window_strides``. If the required
      padding amount is odd, the extra padding is added to the **end**
      (high side) of the dimension.
    - ``'SAME_LOWER'``: Similar to ``'SAME'``, but if the required padding
      amount is odd, the extra padding is added to the **start**
      (low side) of the dimension.
  """
  if isinstance(padding, str):
    try:
      padding = PaddingType[padding.upper()]
    except KeyError as err:
      raise RuntimeError(
        f"Unrecognized padding type: expected 'VALID', 'SAME', or 'SAME_LOWER', got {padding}."
      ) from err

  if padding in (PaddingType.SAME, PaddingType.SAME_LOWER):
    out_shape = _ceil_divide(in_shape, window_strides)
    pad_sizes = (core.max_dim(d, 0)
                 for d in (out_shape - 1) * window_strides +
                          window_shape - in_shape)
    if padding == PaddingType.SAME:
      pads = [
          (pad_size // 2, pad_size - pad_size // 2) for pad_size in pad_sizes
      ]
    else:
      pads = [
          (pad_size - pad_size // 2, pad_size // 2) for pad_size in pad_sizes
      ]
    # Avoids verbose numpy scalars in jaxprs.
    return tree_util.tree_map(lambda x: x.item() if isinstance(x, np.generic) else x, pads)
  elif padding == PaddingType.VALID:
    return [(0, 0)] * len(in_shape)
  else:
    raise TypeError(f"Unknown padding type: {padding}.")


# Map of lax function to equivalent jax.numpy function for use in error string below.
_JNP_FUNCTION_EQUIVALENTS = {
  'abs': 'fabs',
  'acos': 'arccos',
  'acosh': 'arccosh',
  'add': 'add',
  'asin': 'arcsin',
  'asinh': 'arcsinh',
  'atan': 'arctan',
  'atan2': 'arctan2',
  'atanh': 'arctanh',
  'bitwise_and': 'bitwise_and',
  'bitwise_not': 'bitwise_not',
  'bitwise_or': 'bitwise_or',
  'bitwise_xor': 'bitwise_xor',
  'cbrt': 'cbrt',
  'ceil': 'ceil',
  'concatenate': 'concatenate',
  'cos': 'cos',
  'cosh': 'cosh',
  'div': 'divide',
  'eq': 'equal',
  'exp': 'exp',
  'expm1': 'expm1',
  'floor': 'floor',
  'greater': 'greater',
  'greater_equal': 'greater_equal',
  'less': 'less',
  'less_equal': 'less_equal',
  'log': 'log',
  'logical_and': 'logical_and',
  'logical_not': 'logical_not',
  'logical_or': 'logical_or',
  'logical_xor': 'logical_xor',
  'log1p': 'log1p',
  'max': 'maximum',
  'min': 'minimum',
  'mul': 'multiply',
  'ne': 'not_equal',
  'neg': 'negative',
  'nextafter': 'nextafter',
  'pow': 'float_power',
  'round': 'round',
  'select': 'where',
  'shift_left': 'left_shift',
  'shift_right_logical': 'right_shift',
  'shift_right_arithmetic': 'right_shift',
  'sign': 'sign',
  'sin': 'sin',
  'sinh': 'sinh',
  'sqrt': 'sqrt',
  'sub': 'subtract',
  'tan': 'tan',
  'tanh': 'tanh'
}

def check_same_dtypes(name: str, *avals: ShapedArray) -> None:
  """Check that dtypes agree, possibly ignoring float precision."""
  # the `ignore_fp_precision` flag exists because the XLA shape inference logic
  # allows mixed floating point precision, but the HLO verifier often rejects it
  if any(dtypes.issubdtype(aval.dtype, dtypes.extended) for aval in avals):
    return  # TODO(mattjj,frostig): do some checking, friend
  if len(avals) < 2:
    return

  dtype = avals[0].dtype
  if any(aval.dtype != dtype for aval in avals[1:]):
    msg = "lax.{} requires arguments to have the same dtypes, got {}."
    if name in _JNP_FUNCTION_EQUIVALENTS:
      equiv = _JNP_FUNCTION_EQUIVALENTS[name]
      msg += f" (Tip: jnp.{equiv} is a similar function that does automatic type promotion on inputs)."
    raise TypeError(msg.format(name, ", ".join(str(a.dtype) for a in avals)))


def _check_shapelike(fun_name, arg_name, obj, non_zero_shape=False):
  """Check that `obj` is a shape-like value (e.g. tuple of nonnegative ints)."""
  if not isinstance(obj, (tuple, list, np.ndarray)):
    msg = "{} {} must be of type tuple/list/ndarray, got {}."
    raise TypeError(msg.format(fun_name, arg_name, type(obj)))
  # bool(obj) for an ndarray raises an error, so we check len
  if not len(obj):
    return
  obj_arr = np.array(obj)
  if obj_arr.ndim != 1:
    msg = "{} {} must be 1-dimensional, got {}."
    raise TypeError(msg.format(obj_arr.ndim))
  try:
    canonicalize_shape(list(obj_arr))
  except TypeError as err:
    msg = "{} {} must have every element be an integer type, got {}."
    raise TypeError(msg.format(fun_name, arg_name, tuple(map(type, obj)))) from err
  lower_bound, bound_error = (
      (1, "strictly positive") if non_zero_shape else (0, "nonnegative"))
  if not all(d >= lower_bound for d in obj_arr):
    msg = "{} {} must have every element be {}, got {}."
    raise TypeError(msg.format(fun_name, arg_name, bound_error, obj))


def _const(example, val):
  dtype = _dtype(example)
  if dtypes.is_weakly_typed_scalar(example) and np.ndim(val) == 0:
    val = dtypes.scalar_type_of(example)(val)
    return val if dtype == _dtype(val) else np.array(val, dtype)
  return literals.TypedNdArray(np.array(val, dtype))

_zeros: Callable = partial(full_like, fill_value=0)

def _zero(x):
  s = core.typeof(x).sharding
  return full_like(x, shape=(), fill_value=0,
                   sharding=s.update(spec=s.spec.update(partitions=())))

_ones: Callable = partial(full_like, fill_value=1)

def _one(x):
  x_aval = core.typeof(x)
  out = full_like(x, shape=(), fill_value=1,
                  sharding=x_aval.sharding.update(spec=P()))
  return out

def _one_vjp(x):
  ct_aval = core.typeof(x).to_ct_aval()
  ct_s = ct_aval.sharding
  out = full((), _convert_element_type(1, ct_aval.dtype, ct_aval.weak_type),
             sharding=ct_s.update(spec=ct_s.spec.update(partitions=())))
  out = core.pvary(out, tuple(ct_aval.mat.varying))
  return _insert_reduced_unreduced(out, ct_aval.mat)

_twos: Callable = partial(full_like, fill_value=2)
_two: Callable = partial(full_like, shape=(), fill_value=2)

dtype: Callable = dtypes.dtype
_dtype: Callable = dtypes.dtype

def _isnan(x: ArrayLike) -> Array:
  return ne(x, x)

def _iscomplex(x) -> bool:
  return dtypes.issubdtype(_dtype(x), np.complexfloating)


def ranges_like(*xs):
  start = 0
  for x in xs:
    x_len = len(x)
    yield range(start, start + x_len)
    start += x_len


def remaining(original, *removed_lists):
  removed = set(itertools.chain(*removed_lists))
  return [i for i in original if i not in removed]


def canonicalize_precision(precision: PrecisionLike) -> CanonicalPrecision:
  """Turns an API precision specification into a pair of enumeration values.

  The API can take the precision as a string, or int, and either as a single
  value to apply to both operands, or as a sequence of two values.
  """
  if precision is None:
    if config.default_matmul_precision.value is None:
      return None
    try:
      return canonicalize_precision(config.default_matmul_precision.value)
    except ValueError:
      raise ValueError(
          "jax_default_matmul_precision flag must be set to None, a value in "
          f"{list(_precision_strings)}, or the name of a lax.DotAlgorithmPreset, "
          f"but got {config.default_matmul_precision.value}"
      ) from None
  elif isinstance(precision, str):
    if precision in _precision_strings:
      return Precision(precision), Precision(precision)
    else:
      try:
        return DotAlgorithmPreset[precision]
      except KeyError:
        pass
  elif isinstance(precision, Precision):
    return precision, precision
  elif isinstance(precision, (DotAlgorithm, DotAlgorithmPreset)):
    return precision
  elif (isinstance(precision, (list, tuple)) and len(precision) == 2 and
        all(isinstance(p, Precision) for p in precision)):
    return type_cast(tuple[Precision, Precision], precision)
  elif (isinstance(precision, (list, tuple)) and len(precision) == 2 and
        all(isinstance(s, str) for s in precision)):
    s1, s2 = type_cast(tuple[str, str], precision)
    p1 = type_cast(tuple[Precision, Precision], canonicalize_precision(s1))[0]
    p2 = type_cast(tuple[Precision, Precision], canonicalize_precision(s2))[0]
    return (p1, p2)
  raise ValueError(
      "Precision argument must be one of:\n"
      "- None,\n"
      f"- a string in {list(_precision_strings)},\n"
      "- a lax.Precision value,\n"
      "- a tuple of two lax.Precision values or strings,\n"
      "- a lax.DotAlgorithmPreset or the name of one of these presets, or\n"
      "- a lax.DotAlgorithm value;\n"
      f"but got {precision}.")


def _swap_precision(precision: PrecisionLike) -> PrecisionLike:
  """Swaps the LHS and RHS operand precisions of a dot precision spec."""
  if isinstance(precision, DotAlgorithm):
    return precision._replace(
        lhs_precision_type=precision.rhs_precision_type,
        rhs_precision_type=precision.lhs_precision_type,
        lhs_component_count=precision.rhs_component_count,
        rhs_component_count=precision.lhs_component_count,
    )
  if isinstance(precision, (list, tuple)) and len(precision) == 2:
    return type_cast(PrecisionLike, (precision[1], precision[0]))
  return precision


def _balanced_cmp(x, y):
  # 1.0 if x > y, 0.5 if x == y, 0.0 if x < y or NaN
  gt_mask = gt(x, y)
  eq_mask = eq(x, y)
  ones = full_like(gt_mask, 1, dtype=x.dtype)
  zeros = full_like(gt_mask, 0, dtype=x.dtype)
  half = full_like(gt_mask, 0.5, dtype=x.dtype)
  return select(gt_mask, ones, select(eq_mask, half, zeros))


def _eq_meet(a, b):
  a_dtype, b_dtype = _dtype(a), _dtype(b)
  if a_dtype != b_dtype:
    higher_dtype = dtypes.promote_types(a_dtype, b_dtype)
    if higher_dtype == a_dtype:
      a = convert_element_type(a, b_dtype)
    else:
      b = convert_element_type(b, a_dtype)
  return eq(a, b)


def empty(shape, dtype, *, out_sharding=None):
  """Create an empty array of possibly uninitialized values.

  This initialization is backend dependent.

  Args:
    shape: int or sequence of ints specifying the shape of the created array.
    dtype: dtype for the created array.
    out_sharding: (optional) :class:`~jax.sharding.PartitionSpec` or
      :class:`~jax.NamedSharding` representing the sharding of the created
      array (see `explicit sharding`_ for more details).

  Returns:
    Uninitialized array of the specified shape, dtype, and sharding.

  Examples:
    >>> lax.empty(3, jnp.float32)  # doctest: +SKIP
    Array([-5.7326739e+29 -7.7323739e+29 -3.14159256e-29], dtype=float32)

  .. _explicit sharding: https://docs.jax.dev/en/latest/201/sharding.html#explicit-sharding-mode-makes-sharding-queryable-at-trace-time
  """
  out_sharding = canonicalize_sharding(out_sharding, 'lax.empty')
  return empty_p.bind(shape=shape, dtype=dtype, out_sharding=out_sharding)

empty_p = core.Primitive('empty')
empty_p.def_impl(partial(dispatch.apply_primitive, empty_p))

def _empty_layout_rule(out_aval, *, shape, dtype, out_sharding):
  return Layout(tuple(range(out_aval.ndim)))

def _empty_abstract_eval(*, shape, dtype, out_sharding):
  out_aval = core.ShapedArray(shape, dtype, sharding=out_sharding)
  out_layout = lax_utils.call_layout_rule(
      empty_p, _empty_layout_rule, (), (out_aval,),
      shape=shape, dtype=dtype, out_sharding=out_sharding)
  return out_aval.update(layout=out_layout)
empty_p.def_abstract_eval(_empty_abstract_eval)

def _empty_custom_call_lower(ctx, *, shape, dtype, out_sharding):
  if not core.is_constant_shape(shape):
    return _empty_lower(ctx, shape=shape, dtype=dtype, out_sharding=out_sharding)
  aval_out, = ctx.avals_out
  phys_aval = core.physical_aval(aval_out)
  custom_call_op = hlo.CustomCallOp(
      [mlir.ir.RankedTensorType.get(
          list(phys_aval.shape), mlir.dtype_to_ir_type(phys_aval.dtype))],
      [],
      call_target_name=mlir.ir.StringAttr.get("AllocateBuffer"),
      has_side_effect=mlir.ir.BoolAttr.get(False),
  )
  assert len(custom_call_op.results) == 1
  res = custom_call_op.results[0]
  return [mlir.lower_with_explicit_types(ctx, res, aval_out)]
mlir.register_lowering(empty_p, _empty_custom_call_lower, 'tpu')
mlir.register_lowering(empty_p, _empty_custom_call_lower, 'gpu')

def _empty_lower(ctx, *, shape, dtype, out_sharding):
  aval_out, = ctx.avals_out
  phys_aval = core.physical_aval(aval_out)
  out = mlir.ir_constant(np.zeros((), phys_aval.dtype))
  out = mlir.broadcast_in_dim(ctx, out, phys_aval, broadcast_dimensions=[])
  return [mlir.lower_with_explicit_types(ctx, out, aval_out)]


def _empty_collective_rule(in_avals, out_avals, **params):
  del in_avals, params
  (out_aval,) = out_avals
  return core.PartitioningRule(
      per_shard_params={
          'shape': out_aval.sharding.shard_shape(out_aval.shape),
          'out_sharding': None,
      }
  )


mlir.register_lowering(
    empty_p, _empty_lower)
core.collective_rules[empty_p] = _empty_collective_rule

# TODO(yashkatariya): Delete `empty2` and replace scan's usage with `empty` once
# AllocateBuffer issues are fixed
def empty2(dtype, *, memory_space):
  return empty2_p.bind(dtype=dtype, memory_space=memory_space)
empty2_p = core.Primitive('empty2')
dispatch.simple_impl(empty2_p)

def _empty2_layout_rule(out_aval, *, dtype, memory_space):
  return Layout(tuple(range(out_aval.ndim)))

def _empty2_abstract_eval(*, dtype, memory_space):
  out_aval = core.ShapedArray((), dtype, memory_space=memory_space)
  out_layout = lax_utils.call_layout_rule(
      empty2_p, _empty2_layout_rule, (), (out_aval,),
      dtype=dtype, memory_space=memory_space)
  return out_aval.update(layout=out_layout)
empty2_p.def_abstract_eval(_empty2_abstract_eval)

def _empty2_lower(ctx, *, dtype, memory_space):
  aval_out, = ctx.avals_out
  phys_aval = core.physical_aval(aval_out)
  out = mlir.ir_constant(np.zeros(phys_aval.shape, phys_aval.dtype))
  return [mlir.lower_with_explicit_types(ctx, out, aval_out)]
mlir.register_lowering(
    empty2_p, _empty2_lower)
core.collective_rules[empty2_p] = _unop_collective_rule


tie_p = core.Primitive('tie')
tie_p.def_impl(lambda x, y: y)
tie_p.def_abstract_eval(lambda x, y: y)
mlir.register_lowering(tie_p, lambda ctx, x, y: [y])
ad.primitive_jvps[tie_p] = \
    lambda primals, tangents: (tie_p.bind(*primals), tangents[-1])
ad.primitive_transposes[tie_p] = lambda ct, x, _: [None, ct]
batching.defvectorized(tie_p)


def optimization_barrier(operand, /):
  """Prevents the compiler from moving operations across the barrier.

  Optimization barriers have a number of possible uses:

  * An optimization barrier ensures that every output of the barrier that is
    used by any operator, has been evaluated before any operator that depends
    on one of the barrier's outputs. This can be used to enforce a particular
    order of operations.

    Note that all operands must be used through the barrier for this to work.
    There are no ordering constraints between an operator that uses one of the
    barrier's outputs, and an operator that directly (not through the barrier)
    uses one of the barrier's inputs.
  * An optimization barrier prevents common subexpression elimination. This is
    used by JAX to implement rematerialization.
  * Optimization barriers prevent compiler fusions. That is, operations before
    the barrier may not be fused into the same kernel as operations after the
    barrier by the compiler.

  JAX does not define derivative or batching rules for an optimization barrier.

  Optimization barriers have no effect outside a compiled function.

  Args:
    operand: a pytree of JAX values, possibly including mutable array
      references. Refs are pinned as barrier inputs (their current value is
      threaded through the barrier when state is discharged) but appear only
      on the input side, and are returned unchanged.

  Returns:
    A pytree of JAX values, with the same structure and contents as ``operand``.

  Examples:
    Prevents common-subexpression elimination between the two calls to `sin`:

    >>> def f(x):
    ...   return jax.lax.optimization_barrier(jax.lax.sin(x)) + jax.lax.sin(x)
    >>> jax.jit(f)(0.)
    Array(0., dtype=float32, weak_type=True)
  """
  flat_args, treedef = tree_util.tree_flatten(operand)
  is_ref = [isinstance(core.typeof(x), AbstractRef) for x in flat_args]
  vals, refs = util.partition_list(is_ref, flat_args)
  out = optimization_barrier_p.bind(*util.merge_lists(is_ref, vals, refs))
  return tree_util.tree_unflatten(treedef, util.merge_lists(is_ref, out, refs))


optimization_barrier_p = core.Primitive('optimization_barrier')
optimization_barrier_p.multiple_results = True
optimization_barrier_p.def_impl(
    partial(dispatch.apply_primitive, optimization_barrier_p))

def _optimization_barrier_abstract_eval(*args):
  is_ref = [isinstance(a, AbstractRef) for a in args]
  vals = [a for a, r in zip(args, is_ref) if not r]
  effects = {WriteEffect(i) for i, r in enumerate(is_ref) if r}
  return vals, effects
optimization_barrier_p.def_effectful_abstract_eval(
    _optimization_barrier_abstract_eval)

def _optimization_barrier_lowering_rule(ctx, *args, frontend_attributes=None):
  barrier_types = map(partial(mlir._aval_to_ir_types, ctx.module_context),
                      ctx.avals_in)
  flat_args, _ = mlir.ir_tree_registry.flatten(args)
  barrier_op = hlo.OptimizationBarrierOp(flat_args)
  if frontend_attributes:
    mlir._update_frontend_attributes(
        barrier_op.operation,
        {k: ir.StringAttr.get(v) for k, v in frontend_attributes.items()},
    )
  _, treedef = mlir.ir_tree_registry.flatten(barrier_types)
  out = [mlir.lower_with_sharding_in_types(ctx, op, aval)
         if isinstance(aval, core.ShapedArray) else op
         for op, aval in zip(barrier_op.results, ctx.avals_out)]
  return treedef.unflatten(out)

def _optimization_barrier_collective_rule(in_avals, out_avals):
  for a in in_avals:
    if not isinstance(a, (core.ShapedArray, core.AbstractToken)):
      raise NotImplementedError(
          f'Partitioning rule for `optimization_barrier` does not support {a}.')
  return core.PartitioningRule()

mlir.register_lowering(
    optimization_barrier_p,
    _optimization_barrier_lowering_rule)
core.collective_rules[optimization_barrier_p] = (
    _optimization_barrier_collective_rule)

def _optimization_barrier_batcher(batched_args, batch_dims, **params):
  out_dims = [d for x, d in zip(batched_args, batch_dims)
              if not isinstance(core.typeof(x), AbstractRef)]
  return optimization_barrier_p.bind(*batched_args, **params), out_dims
batching.primitive_batchers[optimization_barrier_p] = _optimization_barrier_batcher

def _opt_barrier_jvp(primals, tangents):
  is_ref = [isinstance(core.typeof(x), AbstractRef) for x in primals]
  primals_out = optimization_barrier_p.bind(*primals)
  nzs = [not isinstance(t, ad.Zero) for t in tangents]
  nz_ts = [t for t, nz in zip(tangents, nzs) if nz]
  if not nz_ts:
    return primals_out, [t for t, r in zip(tangents, is_ref) if not r]
  out = iter(optimization_barrier_p.bind(*nz_ts))
  tangents_out = [next(out) if nz else t
                  for t, nz, r in zip(tangents, nzs, is_ref) if not r]
  return primals_out, tangents_out
ad.primitive_jvps[optimization_barrier_p] = _opt_barrier_jvp

def _opt_barrier_fancy_transpose(cts, *accums):
  nzs = [not isinstance(ct, ad.Zero) for ct in cts]
  nz_cts = [ct for ct, nz in zip(cts, nzs) if nz]
  ct_refs = [x.ref for x in accums
             if isinstance(x, ad.RefAccum) and x.ref is not None]
  if not nz_cts and not ct_refs:
    return
  out = iter(optimization_barrier_p.bind(*nz_cts, *ct_refs))
  cts_out = (next(out) if nz else ct for ct, nz in zip(cts, nzs))
  for x in accums:
    if not isinstance(x, ad.RefAccum) and not isinstance(
        x.aval if isinstance(x, ad.GradAccum) else core.typeof(x), AbstractRef):
      ct = next(cts_out)
      if isinstance(x, ad.GradAccum):
        x.accum(ct)
  assert next(cts_out, None) is None
ad.fancy_transposes[optimization_barrier_p] = _opt_barrier_fancy_transpose

optimization_barrier_p.is_high = lambda *avals: any(a.is_high for a in avals)  # type: ignore

def _optimization_barrier_to_lojax(*hi_args):
  in_avals = [core.typeof(x) for x in hi_args]
  out_avals, _ = optimization_barrier_p.abstract_eval(*in_avals)
  lo_args = [lo_x for x, a in zip(hi_args, in_avals)
             for lo_x in a.lower_val(x)]
  lo_outs = iter(optimization_barrier_p.bind(*lo_args))
  hi_outs = [a.raise_val(*itertools.islice(lo_outs, len(a.lo_ty())))
             for a in out_avals]
  assert next(lo_outs, None) is None
  return hi_outs
optimization_barrier_p.to_lojax = _optimization_barrier_to_lojax  # type: ignore


def fix_value(operand: Any) -> Any:
  """Fix ``operand`` so all consumers observe bitwise-equivalent values."""
  return tree_util.tree_map(fix_value_p.bind, operand)


fix_value_p = core.Primitive('fix_value')
fix_value_p.def_impl(lambda x: x)
fix_value_p.def_abstract_eval(lambda x: x)
mlir.register_lowering(
    fix_value_p,
    partial(
        _optimization_barrier_lowering_rule,
        frontend_attributes={"xla_fix_value": "true"},
    ),
)
core.collective_rules[fix_value_p] = _optimization_barrier_collective_rule
batching.defvectorized(fix_value_p)
ad.defjvp(fix_value_p, lambda g, x: g)
ad.primitive_transposes[fix_value_p] = lambda ct, x: [ct]
pe.partial_eval_jaxpr_custom_rules[fix_value_p] = (
    lambda saveable, unks_in, inst_in, eqn:
    (None, eqn, [True], [True], []) if unks_in[0] else (eqn, None, [False], [False], []))

def _fix_value_remat(trace, x):
  del trace
  from jax._src.ad_checkpoint import primal_left_tangent_right
  out = remat.reduce_precision(fix_value_p.bind(x))
  return out, out, primal_left_tangent_right
remat.rules[fix_value_p] = _fix_value_remat

fix_value_p.is_high = lambda aval: aval.is_high  # type: ignore
def _fix_value_to_lojax(hi_x):
  aval = core.typeof(hi_x)
  return aval.raise_val(*(fix_value_p.bind(x) for x in aval.lower_val(hi_x)))
fix_value_p.to_lojax = _fix_value_to_lojax  # type: ignore


def _array_reduce_precision_handler(t, x):
  assert isinstance(t, core.ShapedArray)
  if dtypes.issubdtype(t.dtype, np.inexact):
    finfo = dtypes.finfo(t.dtype)
    return reduce_precision(x, exponent_bits=finfo.nexp, mantissa_bits=finfo.nmant)
  return x
remat.reduce_precision_handlers[core.ShapedArray] = _array_reduce_precision_handler
