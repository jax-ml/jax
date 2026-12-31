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


import builtins
import collections
import itertools
import math

import numpy as np
import opt_einsum
import scipy.special

from jax._src import dtypes
from jax._src import util

_abs = builtins.abs
_slice = builtins.slice
_max = builtins.max
_min = builtins.min
_map = builtins.map

neg = np.negative
sign = np.sign
floor = np.floor
ceil = np.ceil

def round(x):
  return np.trunc(
    x + np.copysign(np.nextafter(np.array(.5, dtype=x.dtype),
                                 np.array(0., dtype=x.dtype),
                                 dtype=x.dtype), x)).astype(x.dtype)

nextafter = np.nextafter

is_finite = np.isfinite

exp = np.exp
exp2 = np.exp2
expm1 = np.expm1
log = np.log
log2 = np.log2
log1p = np.log1p


def exp2m1(x):
  x = np.asarray(x)
  x64 = x.astype(np.float64)
  small = np.abs(x64) <= 0.5
  x_small = np.where(small, x64, 0.0)
  x_large = np.where(small, 0.0, x64)
  return np.where(
      small, np.expm1(x_small * np.log(2.0)), np.exp2(x_large) - 1.0
  ).astype(x.dtype)


def log2p1(x):
  x = np.asarray(x)
  x64 = x.astype(np.float64)
  small = np.abs(x64) <= 0.5
  x_small = np.where(small, x64, 0.0)
  x_large = np.where(small, 0.0, x64)
  return np.where(
      small, np.log1p(x_small) / np.log(2.0), np.log2(1.0 + x_large)
  ).astype(x.dtype)
tanh = np.tanh
sin = np.sin
cos = np.cos
atan2 = np.arctan2

sqrt = np.sqrt
rsqrt = lambda x: np.ones_like(x) / np.sqrt(x)
cbrt = np.cbrt

square = np.square
reciprocal = np.reciprocal
tan = np.tan
asin = np.arcsin
acos = np.arccos
atan = np.arctan
sinh = np.sinh
cosh = np.cosh
asinh = np.arcsinh
acosh = np.arccosh
atanh = np.arctanh


def _pi_trig_reduce(x):
  t = np.fmod(x.astype(np.float64), 2.0)
  k = np.rint(2.0 * t)
  r = np.where(k == 0.0, t, t - 0.5 * k)
  q = np.where(np.isfinite(k), k, 0.0).astype(np.int64) & 3
  return t, r, q


def sinpi(x):
  x = np.asarray(x)
  with np.errstate(all='ignore'):
    t, r, q = _pi_trig_reduce(x)
    theta = np.pi * r
    res = np.where((q & 1) != 0, np.cos(theta), np.sin(theta))
    res = np.where((q & 2) != 0, -res, res)
    res = np.where(np.abs(t) == 1.0, np.copysign(0.0, t), res)
    return res.astype(x.dtype)


def cospi(x):
  x = np.asarray(x)
  with np.errstate(all='ignore'):
    t, r, q = _pi_trig_reduce(x)
    theta = np.pi * r
    res = np.where((q & 1) != 0, np.sin(theta), np.cos(theta))
    res = np.where((q == 1) | (q == 2), -res, res)
    res = np.where((np.abs(t) == 0.5) | (np.abs(t) == 1.5), 0.0, res)
    return res.astype(x.dtype)


def tanpi(x):
  x = np.asarray(x)
  with np.errstate(all='ignore'):
    t, r, q = _pi_trig_reduce(x)
    at = np.abs(t)
    tan_r = np.tan(np.pi * r)
    res = np.where((q & 1) != 0, -1.0 / tan_r, tan_r)
    res = np.where(at == 1.0, np.copysign(0.0, -t), res)
    res = np.where(at == 0.5, np.copysign(np.inf, t), res)
    res = np.where(at == 1.5, np.copysign(np.inf, -t), res)
    res = np.where((at == 0.25) | (at == 1.25), np.copysign(1.0, t), res)
    res = np.where((at == 0.75) | (at == 1.75), np.copysign(1.0, -t), res)
    return res.astype(x.dtype)


def asinpi(x):
  x = np.asarray(x)
  with np.errstate(all='ignore'):
    x64 = x.astype(np.float64)
    res = np.arcsin(x64) / np.pi
    res = np.where(np.abs(x64) == 1.0, np.copysign(0.5, x64), res)
    return res.astype(x.dtype)


def acospi(x):
  x = np.asarray(x)
  with np.errstate(all='ignore'):
    x64 = x.astype(np.float64)
    res = np.arccos(x64) / np.pi
    res = np.where(x64 == 1.0, 0.0, np.where(x64 == -1.0, 1.0, res))
    return res.astype(x.dtype)


def atanpi(x):
  x = np.asarray(x)
  with np.errstate(all='ignore'):
    x64 = x.astype(np.float64)
    res = np.arctan(x64) / np.pi
    res = np.where(np.isinf(x64), np.copysign(0.5, x64), res)
    return res.astype(x.dtype)


def atan2pi(x, y):
  x, y = np.asarray(x), np.asarray(y)
  with np.errstate(all='ignore'):
    x64, y64 = x.astype(np.float64), y.astype(np.float64)
    res = np.arctan2(x64, y64) / np.pi
    neg_y = np.signbit(y64)
    both_inf = np.isinf(x64) & np.isinf(y64)
    only_x_inf = np.isinf(x64) & np.isfinite(y64)
    only_y_inf = np.isfinite(x64) & np.isinf(y64)
    res = np.where(
        both_inf, np.copysign(np.where(neg_y, 0.75, 0.25), x64), res
    )
    res = np.where(only_x_inf, np.copysign(0.5, x64), res)
    res = np.where(
        only_y_inf, np.copysign(np.where(neg_y, 1.0, 0.0), x64), res
    )
    return res.astype(x.dtype)

def _scipy_special(fn, *args):
  out_dtype = np.asarray(args[-1]).dtype
  args = [
      np.asarray(a, dtype=np.float32) if np.asarray(a).dtype == dtypes.bfloat16 else a
      for a in args
  ]
  return fn(*args).astype(out_dtype)

def logistic(x): return (1 / (1 + np.exp(-x))).astype(x.dtype)
def betainc(a, b, x): return _scipy_special(scipy.special.betainc, a, b, x)
def lgamma(x): return _scipy_special(scipy.special.gammaln, x)
def digamma(x): return _scipy_special(scipy.special.digamma, x)
def igamma(a, x): return _scipy_special(scipy.special.gammainc, a, x)
def igammac(a, x): return _scipy_special(scipy.special.gammaincc, a, x)
def erf(x): return _scipy_special(scipy.special.erf, x)
def erfc(x): return _scipy_special(scipy.special.erfc, x)
def erf_inv(x): return _scipy_special(scipy.special.erfinv, x)

def bessel_i0e(x): return _scipy_special(scipy.special.i0e, x)
def bessel_i1e(x): return _scipy_special(scipy.special.i1e, x)

real = np.real
imag = np.imag

def conj(x):
  return np.conj(x) + np.complex64(0)

def complex(x, y):
  return x + np.complex64(1j) * y

abs = np.absolute
pow = np.power

bitwise_not = np.bitwise_not
bitwise_and = np.bitwise_and
bitwise_or = np.bitwise_or
bitwise_xor = np.bitwise_xor

add = np.add
sub = np.subtract

def mul(x, y, /, *, out_dtype=None):
  if out_dtype is not None:
    x = np.astype(x, out_dtype)
    y = np.astype(y, out_dtype)
  return np.multiply(x, y)


def mulhi(x, y):
  x = np.asarray(x)
  y = np.asarray(y)
  dtype = x.dtype
  if not np.issubdtype(dtype, np.integer):
    raise TypeError(f'mulhi requires integer inputs, got {dtype}')
  if dtype != y.dtype:
    raise TypeError(
        f'mulhi operands must have the same dtype, got {dtype} and {y.dtype}'
    )
  info = np.iinfo(dtype)
  bits = info.bits
  is_signed = np.issubdtype(dtype, np.signedinteger)
  # For 64-bit inputs, use Python object dtype for arbitrary precision.
  if bits == 64:
    widen_dtype = np.dtype(object)
  else:
    widen_bits = bits * 2
    widen_dtype = np.dtype(f'{"i" if is_signed else "u"}{widen_bits // 8}')
  prod = x.astype(widen_dtype) * y.astype(widen_dtype)
  return (prod >> bits).astype(dtype)


def _float64_fma_scalar(x: float, y: float, z: float) -> float:
  x, y, z = float(x), float(y), float(z)
  if math.isnan(x) or math.isnan(y) or math.isnan(z):
    return math.nan
  if math.isinf(x) or math.isinf(y):
    if x == 0.0 or y == 0.0:
      return math.nan
    return (x * y) + z
  if math.isinf(z):
    return z
  if x == 0.0 or y == 0.0:
    return (x * y) + z
  if z == 0.0:
    return x * y
  mx, ex = math.frexp(x)
  my, ey = math.frexp(y)
  mz, ez = math.frexp(z)
  ix = int(math.ldexp(mx, 53))
  iy = int(math.ldexp(my, 53))
  iz = int(math.ldexp(mz, 53))
  ep = ex + ey - 106
  ec = ez - 53
  e0 = _min(ep, ec)
  total = ((ix * iy) << (ep - e0)) + (iz << (ec - e0))
  if total == 0:
    return 0.0
  sign = -1.0 if total < 0 else 1.0
  m = _abs(total)
  e_top = e0 + m.bit_length() - 1
  q = _max(-1074, e_top - 52)
  if e0 >= q:
    q_int = m << (e0 - q)
  else:
    shift = q - e0
    q_int = m >> shift
    rem = m & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    if rem > half or (rem == half and (q_int & 1)):
      q_int += 1
  if q + q_int.bit_length() - 1 > 1023:
    return math.copysign(math.inf, sign)
  return math.copysign(math.ldexp(q_int, q), sign)


_float64_fma = np.vectorize(
    getattr(math, 'fma', _float64_fma_scalar), otypes=[np.float64]
)


def fma(a, b, c):
  dtype = dtypes.result_type(a, b, c)
  if dtype == np.float64:
    return _float64_fma(a, b, c).astype(np.float64)
  # For types narrower than float64 (float32, float16, bfloat16, float8_*),
  # the exact product a * b has at most 48 significand bits and fits exactly in
  # float64 (53 bits). Compute (a * b) + c in float64 with Knuth's 2Sum and
  # Round-To-Odd so the subsequent narrowing to dtype never double-rounds.
  da = np.asarray(a, dtype=np.float64)
  db = np.asarray(b, dtype=np.float64)
  dc = np.asarray(c, dtype=np.float64)
  with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
    p = np.multiply(da, db)
    s = np.add(p, dc)
    v = s - p
    err = (p - (s - v)) + (dc - v)
  s_arr = np.asarray(s, dtype=np.float64)
  nudge_64 = (
      np.isfinite(s_arr) & (err != 0) & ((s_arr.view(np.uint64) & 1) == 0)
  )
  s_rto = np.where(
      nudge_64,
      np.nextafter(s_arr, np.where(err > 0, np.inf, -np.inf)),
      s_arr,
  )
  with np.errstate(over='ignore'):
    f = s_rto.astype(np.float32)
  if dtype == np.float32:
    return f
  # ml_dtypes narrow floats (such as bfloat16) cast float64 -> float32 -> dtype,
  # so apply Round-To-Odd in float32 before narrowing to dtype.
  fd = f.astype(np.float64)
  nudge_32 = (
      np.isfinite(s_rto)
      & np.isfinite(f)
      & (fd != s_rto)
      & ((f.view(np.uint32) & 1) == 0)
  )
  f_rto = np.where(
      nudge_32,
      np.nextafter(
          f, np.where(s_rto > fd, np.float32(np.inf), np.float32(-np.inf))
      ),
      f,
  )
  with np.errstate(over='ignore'):
    return f_rto.astype(dtype)


fmuladd = fma


def div(lhs, rhs):
  if dtypes.issubdtype(dtypes.result_type(lhs), np.integer):
    quotient = np.floor_divide(lhs, rhs)
    select = np.logical_and(np.sign(lhs) != np.sign(rhs),
                             np.remainder(lhs, rhs) != 0)
    return np.where(select, quotient + 1, quotient)
  else:
    return np.divide(lhs, rhs)

def rem(lhs, rhs):
  return np.sign(lhs) * np.remainder(np.abs(lhs), np.abs(rhs))

max = np.maximum
min = np.minimum

shift_left = np.left_shift
shift_right_arithmetic = np.right_shift
# TODO shift_right_logical

def population_count(x):
  assert np.issubdtype(x.dtype, np.integer)
  dtype = x.dtype
  iinfo = np.iinfo(x.dtype)
  if np.iinfo(x.dtype).bits < 32:
    assert iinfo.kind in ('i', 'u')
    x = x.astype(np.uint32 if iinfo.kind == 'u' else np.int32)
  if iinfo.kind == 'i':
    x = x.view(f"uint{np.iinfo(x.dtype).bits}")
  assert x.dtype in (np.uint32, np.uint64)
  m = [
      np.uint64(0x5555555555555555),  # binary: 0101...
      np.uint64(0x3333333333333333),  # binary: 00110011..
      np.uint64(0x0f0f0f0f0f0f0f0f),  # binary:  4 zeros,  4 ones ...
      np.uint64(0x00ff00ff00ff00ff),  # binary:  8 zeros,  8 ones ...
      np.uint64(0x0000ffff0000ffff),  # binary: 16 zeros, 16 ones ...
      np.uint64(0x00000000ffffffff),  # binary: 32 zeros, 32 ones
  ]

  if x.dtype == np.uint32:
    m = list(map(np.uint32, m[:-1]))

  x = (x & m[0]) + ((x >>  1) & m[0])  # put count of each  2 bits into those  2 bits
  x = (x & m[1]) + ((x >>  2) & m[1])  # put count of each  4 bits into those  4 bits
  x = (x & m[2]) + ((x >>  4) & m[2])  # put count of each  8 bits into those  8 bits
  x = (x & m[3]) + ((x >>  8) & m[3])  # put count of each 16 bits into those 16 bits
  x = (x & m[4]) + ((x >> 16) & m[4])  # put count of each 32 bits into those 32 bits
  if x.dtype == np.uint64:
    x = (x & m[5]) + ((x >> 32) & m[5])  # put count of each 64 bits into those 64 bits
  return x.astype(dtype)

def clz(x):
  assert np.issubdtype(x.dtype, np.integer)
  nbits = np.iinfo(x.dtype).bits
  mask = (2 ** np.arange(nbits, dtype=x.dtype))[::-1]
  bits = (x[..., None] & mask).astype(np.bool_)
  out = np.argmax(bits, axis=-1).astype(x.dtype)
  out[x == 0] = nbits
  return out

eq = np.equal
ne = np.not_equal
ge = np.greater_equal
gt = np.greater
le = np.less_equal
lt = np.less

def convert_element_type(operand, dtype):
  return np.asarray(operand, dtype=dtype)

def _bitcast_uint4_to_uint8(operand):
  # Note: assumes little-endian byte order.
  assert operand.dtype == 'uint4'
  operand = operand.astype('uint8')
  return operand[..., ::2] + (operand[..., 1::2] << 4)

def _bitcast_uint8_to_uint4(operand):
  # Note: assumes little-endian byte order.
  assert operand.dtype == 'uint8'
  result = np.zeros((*operand.shape[:-1], operand.shape[-1] * 2), dtype='uint4')
  result[..., ::2] = (operand & 0b00001111).astype('uint4')
  result[..., 1::2] = ((operand & 0b11110000) >> 4).astype('uint4')
  return result

def bitcast_convert_type(operand, dtype):
  operand = np.asarray(operand)
  nbits_in = dtypes.itemsize_bits(operand.dtype)
  nbits_out = dtypes.itemsize_bits(dtype)

  if nbits_out > nbits_in:
    assert operand.shape[-1] == nbits_out // nbits_in
    out_shape = operand.shape[:-1]
  elif nbits_out == nbits_in:
    out_shape = operand.shape
  else:
    out_shape = (*operand.shape, nbits_in // nbits_out)

  # Special handling for 4-bit integers.
  if nbits_in == 4:
    operand = _bitcast_uint4_to_uint8(operand.view('uint4'))
  if nbits_out == 4:
    operand = _bitcast_uint8_to_uint4(operand.view('uint8'))

  return operand.view(dtype).reshape(out_shape)

def clamp(min, operand, max):
  return np.clip(operand, np.clip(min, None, max), max).astype(operand.dtype)

def concatenate(operands, dimension):
  return np.concatenate(operands, axis=dimension)

def conv(lhs, rhs, window_strides, padding):
  pads = padtype_to_pads(lhs.shape[2:], rhs.shape[2:], window_strides, padding)
  return _conv(lhs, rhs, window_strides, pads)

def conv_with_general_padding(
    lhs, rhs, window_strides, padding, lhs_dilation, rhs_dilation):
  return _conv(_dilate(lhs, lhs_dilation), _dilate(rhs, rhs_dilation),
               window_strides, padding)

def conv_general_dilated(lhs, rhs, window_strides, padding, lhs_dilation,
                         rhs_dilation, dimension_numbers):
  lhs_perm, rhs_perm, out_perm = _conv_general_permutations(dimension_numbers)
  if isinstance(padding, str):
    padding = padtype_to_pads(np.take(lhs.shape, lhs_perm)[2:],
                              np.take(rhs.shape, rhs_perm)[2:],
                              window_strides, padding)
  trans_lhs = transpose(lhs, lhs_perm)
  trans_rhs = transpose(rhs, rhs_perm)
  out = conv_with_general_padding(trans_lhs, trans_rhs, window_strides, padding,
                                  lhs_dilation, rhs_dilation)
  return transpose(out, np.argsort(out_perm))

dot = np.dot

def dot_general(lhs, rhs, dimension_numbers):
  (lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch) = dimension_numbers
  new_id = itertools.count()
  lhs_axis_ids: list[int | None] = [next(new_id) for _ in lhs.shape]
  rhs_axis_ids: list[int | None] = [next(new_id) for _ in rhs.shape]
  lhs_out_axis_ids = lhs_axis_ids[:]
  rhs_out_axis_ids = rhs_axis_ids[:]

  for lhs_axis, rhs_axis in zip(lhs_contracting, rhs_contracting):
    shared_id = next(new_id)
    lhs_axis_ids[lhs_axis] = shared_id
    rhs_axis_ids[rhs_axis] = shared_id
    lhs_out_axis_ids[lhs_axis] = None
    rhs_out_axis_ids[rhs_axis] = None

  batch_ids = []
  for lhs_axis, rhs_axis in zip(lhs_batch, rhs_batch):
    shared_id = next(new_id)
    lhs_axis_ids[lhs_axis] = shared_id
    rhs_axis_ids[rhs_axis] = shared_id
    lhs_out_axis_ids[lhs_axis] = None
    rhs_out_axis_ids[rhs_axis] = None
    batch_ids.append(shared_id)

  not_none = lambda x: x is not None
  out_axis_ids = filter(not_none,
                        batch_ids + lhs_out_axis_ids + rhs_out_axis_ids)
  assert lhs.dtype == rhs.dtype
  dtype = np.float32 if lhs.dtype == dtypes.bfloat16 else None
  out = np.einsum(  # pyrefly: ignore[no-matching-overload]
      lhs, lhs_axis_ids, rhs, rhs_axis_ids, out_axis_ids, dtype=dtype
  )
  return out.astype(dtypes.bfloat16) if lhs.dtype == dtypes.bfloat16 else out

def ragged_dot(
    lhs,
    rhs,
    group_sizes,
):
  """Reference ragged dot implementation."""
  m, lk = lhs.shape
  group_count, rk, n = rhs.shape
  assert lk == rk
  assert group_count == group_sizes.shape[0]
  assert lhs.dtype == rhs.dtype

  out = np.zeros((m, n), dtype=lhs.dtype)
  result_iota = np.expand_dims(np.arange(out.shape[0]), tuple(range(1, out.ndim)))
  result_iota = result_iota.astype(group_sizes.dtype)
  start = np.asarray(0, dtype=group_sizes.dtype)
  for i, size in enumerate(group_sizes):
    out += np.where(
        np.logical_and(start <= result_iota, result_iota < (start + size)),
        np.einsum(
          "nk,km->nm",
          lhs,
          rhs[i, :, :],
          dtype=np.float32 if lhs.dtype == dtypes.bfloat16 else None,
        ),
        np.zeros(out.shape, dtype=out.dtype),
    )
    start += size
  return out.astype(dtypes.bfloat16) if lhs.dtype == dtypes.bfloat16 else out

def broadcast(operand, sizes):
  return np.broadcast_to(operand, sizes + np.shape(operand))

def broadcast_in_dim(operand, shape, broadcast_dimensions):
  in_reshape = np.ones(len(shape), dtype=np.int32)
  for i, bd in enumerate(broadcast_dimensions):
    in_reshape[bd] = operand.shape[i]
  return np.broadcast_to(np.reshape(operand, in_reshape), shape)

sum = np.sum

squeeze = np.squeeze

def reshape(operand, new_sizes, dimensions=None):
  if dimensions is None:
    dimensions = range(len(np.shape(operand)))
  return np.reshape(np.transpose(operand, dimensions), new_sizes)

def pad(operand, padding_value, padding_config):
  # https://www.openxla.org/xla/operation_semantics#pad
  lo, hi, interior = util.unzip3(padding_config)
  # Handle first the positive edge padding and interior
  lo_pos, hi_pos = np.clip(lo, 0, None), np.clip(hi, 0, None)
  outshape = np.add(np.add(np.add(lo_pos, hi_pos), operand.shape),
                     np.multiply(interior, np.subtract(operand.shape, 1)))
  out = np.full(outshape, padding_value, operand.dtype)
  lhs_slices = tuple(_slice(l if l > 0 else 0, -h if h > 0 else None, step)
                     for l, h, step in zip(lo_pos, hi_pos, np.add(1, interior)))
  out[lhs_slices] = operand
  trim_slices = tuple(_slice(-l if l < 0 else 0, h if h < 0 else None)
                     for l, h in zip(lo, hi))
  return out[trim_slices]

def rev(operand, dimensions):
  dimensions = frozenset(dimensions)
  indexer = (_slice(None, None, -1) if d in dimensions else _slice(None)
             for d in range(np.ndim(operand)))
  return operand[tuple(indexer)]

select = np.where

def slice(operand, start_indices, limit_indices, strides=None):
  if strides is None:
    strides = np.ones(len(start_indices)).astype(int)
  slices = tuple(_map(_slice, start_indices, limit_indices, strides))
  return operand[slices]

def dynamic_slice(operand, start_indices, slice_sizes):
  out = np.zeros(slice_sizes, dtype=operand.dtype)
  idx = tuple(_slice(start, start+size)
              for start, size in zip(start_indices, slice_sizes))
  section = operand[idx]
  out[tuple(_slice(None, stop) for stop in section.shape)] = section
  return out

def dynamic_update_slice(operand, update, start_indices):
  slices = tuple(_map(_slice, start_indices, np.add(start_indices, update.shape)))
  updated_operand = np.copy(operand)
  updated_operand[slices] = update
  return updated_operand

transpose = np.transpose

def reduce(operand, init_value, computation, dimensions):
  reducer = _make_reducer(computation, init_value)
  return reducer(operand, tuple(dimensions)).astype(np.asarray(operand).dtype)

def reduce_window(operand, init_value, computation, window_dimensions,
                  window_strides, padding, base_dilation):
  op, dims, strides = operand, window_dimensions, window_strides
  if isinstance(padding, str):
    pads = padtype_to_pads(op.shape, dims, strides, padding)
  else:
    pads = padding
  op = op.reshape((1, 1) + op.shape)
  if base_dilation:
    op = _dilate(op, base_dilation, init_value)
  view = _conv_view(op, (1, 1) + dims, strides, pads,
                    pad_value=init_value)[0]
  view = view.reshape(view.shape[1:1+len(dims)] + (-1,))
  reducer = _make_reducer(computation, init_value)
  return reducer(view, axis=-1)

# TODO(mattjj): select_and_scatter

sort = np.sort

def sort_key_val(keys, values, dimension=-1):
  idxs = list(np.ix_(*[np.arange(d) for d in keys.shape]))
  idxs[dimension] = np.argsort(keys, axis=dimension)
  return keys[tuple(idxs)], values[tuple(idxs)]

### conv util

def _conv(lhs, rhs, window_strides, pads):
  view, view_axes, rhs_axes, out_axes = _conv_view(
      lhs, rhs.shape, window_strides, pads, 0.)
  return opt_einsum.contract(
      view, view_axes, rhs, rhs_axes, out_axes, use_blas=True)

def padtype_to_pads(in_shape, filter_shape, window_strides, padding):
  if padding.upper() == 'SAME' or padding.upper() == 'SAME_LOWER':
    out_shape = np.ceil(np.true_divide(in_shape, window_strides)).astype(int)
    pad_sizes = [_max((out_size - 1) * stride + filter_size - in_size, 0)
                 for out_size, stride, filter_size, in_size
                 in zip(out_shape, window_strides, filter_shape, in_shape)]
    if padding.upper() == 'SAME':
      return [
          (pad_size // 2, pad_size - pad_size // 2) for pad_size in pad_sizes
      ]
    else:
      return [
          (pad_size - pad_size // 2, pad_size // 2) for pad_size in pad_sizes
      ]
  else:
    return [(0, 0)] * len(in_shape)

def _conv_view(lhs, rhs_shape, window_strides, pads, pad_value):
  """Compute the view (and its axes) of a convolution or window reduction."""
  if (_min(lhs.ndim, len(rhs_shape)) < 2 or lhs.ndim != len(rhs_shape)
      or lhs.shape[1] != rhs_shape[1]):
    raise ValueError('Dimension mismatch')
  if len(window_strides) != len(rhs_shape) - 2:
    raise ValueError('Wrong number of strides for spatial dimensions')
  if len(pads) != len(rhs_shape) - 2:
    raise ValueError('Wrong number of pads for spatial dimensions')

  lhs = _pad(lhs, [(0, 0)] * 2 + list(pads), pad_value)
  in_shape = lhs.shape[2:]
  filter_shape = rhs_shape[2:]
  dim = len(filter_shape)  # number of 'spatial' dimensions in convolution

  out_strides = np.multiply(window_strides, lhs.strides[2:])
  view_strides = lhs.strides[:1] + tuple(out_strides) + lhs.strides[1:]

  out_shape = np.floor_divide(
      np.subtract(in_shape, filter_shape), window_strides) + 1
  view_shape = lhs.shape[:1] + tuple(out_shape) + rhs_shape[1:]

  view = np.lib.stride_tricks.as_strided(lhs, view_shape, view_strides)

  view_axes = list(range(view.ndim))
  sum_axes = view_axes[-dim-1:]
  rhs_axes = [view.ndim] + sum_axes
  out_axes = [0, view.ndim] + list(range(1, dim+1))

  return view, view_axes, rhs_axes, out_axes

def _pad(arr, pads, pad_value):
  out = np.pad(arr, np.maximum(0, pads), mode='constant',
                constant_values=pad_value).astype(arr.dtype)
  slices = tuple(_slice(abs(lo) if lo < 0 else 0, hi % dim if hi < 0 else None)
                 for (lo, hi), dim in zip(pads, np.shape(arr)))
  return out[slices]

def _dilate(operand, factors, fill_value=0):
  # this logic is like lax.pad, but with two leading dimensions, no edge
  # padding, and factors are at least 1 (interior padding is at least 0)
  outspace = np.add(operand.shape[2:],
                     np.multiply(np.subtract(factors, 1),
                                  np.subtract(operand.shape[2:], 1)))
  out = np.full(operand.shape[:2] + tuple(outspace), fill_value, operand.dtype)
  lhs_slices = tuple(_slice(None, None, step) for step in factors)
  out[(_slice(None),) * 2 + lhs_slices] = operand
  return out

def _conv_general_permutations(dimension_numbers):
  lhs_spec, rhs_spec, out_spec = dimension_numbers
  rhs_perm = ((rhs_spec.index('O'), rhs_spec.index('I'))
              + tuple(i for i, c in enumerate(rhs_spec) if c not in {'O', 'I'}))
  lhs_perm = ((lhs_spec.index('N'), lhs_spec.index('C'))
              + tuple(sorted((i for i, c in enumerate(lhs_spec)
                              if c not in {'N', 'C'}),
                             key=lambda i: rhs_spec.index(lhs_spec[i]))))
  out_perm = ((out_spec.index('N'), out_spec.index('C'))
              + tuple(sorted((i for i, c in enumerate(out_spec)
                              if c not in {'N', 'C'}),
                             key=lambda i: rhs_spec.index(out_spec[i]))))
  return lhs_perm, rhs_perm, out_perm

### reduce util

def _make_reducer(py_binop, init_val):
  """Make a reducer function given a Python binop and an initial value."""
  # It's tempting to use np.ufunc.reduce (even with a ufunc generated by
  # np.frompyfunc(py_binop)), but this may not agree with custom init_val.
  # We make an attempt to uncover an underlying numpy ufunc (which might be
  # wrapped by autograd or lax) and check its identity against init_val.
  monoid_record = _monoids.get(getattr(py_binop, '__name__'))
  if monoid_record:
    reducer, monoid_identity = monoid_record
    if init_val == monoid_identity(dtypes.result_type(init_val)):
      return reducer
  return _reducer_from_pyfunc(py_binop, init_val)

def _get_max_identity(dt):
  return -np.inf if dtypes.issubdtype(dt, np.floating) else np.iinfo(dt).min

def _get_min_identity(dt):
  return np.inf if dtypes.issubdtype(dt, np.floating) else np.iinfo(dt).max

def _identity_getter(op):
  return lambda dtype: np.asarray(op.identity, dtype=dtype)

MonoidRecord = collections.namedtuple('MonoidRecord', ['reducer', 'identity'])
_monoids = {
    'max': MonoidRecord(np.maximum.reduce, _get_max_identity),
    'min': MonoidRecord(np.minimum.reduce, _get_min_identity),
    'add': MonoidRecord(np.add.reduce, _identity_getter(np.add)),
    'mul': MonoidRecord(np.multiply.reduce, _identity_getter(np.multiply)),
    'multiply': MonoidRecord(np.multiply.reduce,
                             _identity_getter(np.multiply)),
    'logical_and': MonoidRecord(np.logical_and.reduce,
                                _identity_getter(np.logical_and)),
    'logical_or': MonoidRecord(np.logical_or.reduce,
                               _identity_getter(np.logical_or)),
}

def _reducer_from_pyfunc(py_binop, init_val):
  def reducer(operand, axis=0):
    axis = range(np.ndim(operand)) if axis is None else axis
    result = np.full(np.delete(np.shape(operand), axis), init_val,
                      dtype=np.asarray(operand).dtype)
    for idx, _ in np.ndenumerate(operand):
      out_idx = tuple(np.delete(idx, axis))
      result[out_idx] = py_binop(result[out_idx], operand[idx])
    return result
  return reducer

def top_k(operand, k, axis=-1, *, is_stable=True):
  if axis < 0:
    axis = operand.ndim + axis
  assert 0 <= axis < operand.ndim
  operand_flipped = np.flip(operand, axis)
  sort_kind = "stable" if is_stable else "quicksort"
  indices_flipped = np.argsort(operand_flipped, axis=axis, kind=sort_kind)
  indices_all = (operand.shape[axis] - 1 - np.flip(indices_flipped, axis)).astype(np.int32)
  indices = indices_all[(_slice(None),) * axis + (_slice(k),)]
  values = np.take_along_axis(operand, indices, axis=axis)
  return values, indices
