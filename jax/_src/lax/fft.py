# Copyright 2019 The JAX Authors.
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

from collections.abc import Sequence
import enum
import math

import numpy as np

from jax._src import dispatch
from jax._src import dtypes
from jax._src.api import jit
from jax._src.core import Primitive, is_constant_shape
from jax._src.interpreters import ad
from jax._src.interpreters import batching
from jax._src.interpreters import mlir
from jax._src.lax import lax
from jax._src.lax import slicing
from jax._src.lib.mlir.dialects import hlo

__all__ = [
  "fft",
  "fft_p",
]

class FftType(enum.IntEnum):
  "Describes which FFT operation to perform."

  FFT = 0
  "Forward complex-to-complex FFT."

  IFFT = 1
  "Inverse complex-to-complex FFT."

  RFFT = 2
  "Forward real-to-complex FFT."

  IRFFT = 3
  "Inverse real-to-complex FFT."


def _str_to_fft_type(s: str) -> FftType:
  if s in ("fft", "FFT"):
    return FftType.FFT
  elif s in ("ifft", "IFFT"):
    return FftType.IFFT
  elif s in ("rfft", "RFFT"):
    return FftType.RFFT
  elif s in ("irfft", "IRFFT"):
    return FftType.IRFFT
  else:
    raise ValueError(f"Unknown FFT type '{s}'")

@jit(static_argnums=(1, 2))
def fft(x, fft_type: FftType | str, fft_lengths: Sequence[int]):
  if isinstance(fft_type, str):
    typ = _str_to_fft_type(fft_type)
  elif isinstance(fft_type, FftType):
    typ = fft_type
  else:
    raise TypeError(f"Unknown FFT type value '{fft_type}'")

  if typ == FftType.RFFT:
    if dtypes.issubdtype(dtypes.dtype(x), np.complexfloating):
      raise ValueError("only real valued inputs supported for rfft")
    x = lax.convert_element_type(x, dtypes.to_inexact_dtype(dtypes.dtype(x)))
  else:
    x = lax.convert_element_type(x, dtypes.to_complex_dtype(dtypes.dtype(x)))
  if len(fft_lengths) == 0:
    # XLA FFT doesn't support 0-rank.
    if typ == FftType.RFFT:
      return lax.convert_element_type(x, dtypes.to_complex_dtype(x.dtype))
    elif typ == FftType.IRFFT:
      return lax.real(x)
    return x
  fft_lengths = tuple(fft_lengths)
  return fft_p.bind(x, fft_type=typ, fft_lengths=fft_lengths)

def _fft_impl(x, fft_type, fft_lengths):
  return dispatch.apply_primitive(fft_p, x, fft_type=fft_type, fft_lengths=fft_lengths)

_complex_dtype = lambda dtype: (np.zeros((), dtype) + np.zeros((), np.complex64)).dtype
_real_dtype = lambda dtype: dtypes.finfo(dtype).dtype

def fft_abstract_eval(x, fft_type, fft_lengths):
  if len(fft_lengths) > x.ndim:
    raise ValueError(f"FFT input shape {x.shape} must have at least as many "
                    f"input dimensions as fft_lengths {fft_lengths}.")
  if fft_type == FftType.RFFT:
    if x.dtype not in (np.float32, np.float64):
      raise ValueError(f"RFFT input must be float32 or float64, got {x.dtype}")
    if x.shape[-len(fft_lengths):] != fft_lengths:
      raise ValueError(f"RFFT input shape {x.shape} minor dimensions must "
                      f"be equal to fft_lengths {fft_lengths}")
    shape = (x.shape[:-len(fft_lengths)] + fft_lengths[:-1]
             + (fft_lengths[-1] // 2 + 1,))
    dtype = _complex_dtype(x.dtype)
  elif fft_type == FftType.IRFFT:
    if x.dtype not in (np.complex64, np.complex128):
      raise ValueError("IRFFT input must be complex64 or complex128, got "
                       f"{x.dtype}")
    if x.shape[-len(fft_lengths):-1] != fft_lengths[:-1]:
      raise ValueError(f"IRFFT input shape {x.shape} minor dimensions must "
                      "be equal to all except the last fft_length, got "
                      f"{fft_lengths=}")
    shape = x.shape[:-len(fft_lengths)] + fft_lengths
    dtype = _real_dtype(x.dtype)
  else:
    if x.dtype not in (np.complex64, np.complex128):
      raise ValueError("FFT input must be complex64 or complex128, got "
                       f"{x.dtype}")
    if x.shape[-len(fft_lengths):] != fft_lengths:
      raise ValueError(f"FFT input shape {x.shape} minor dimensions must "
                      f"be equal to fft_lengths {fft_lengths}")
    shape = x.shape
    dtype = x.dtype
  if x.mat.unreduced or x.mat.reduced:
    raise NotImplementedError
  out_aval = x.update(shape=shape, dtype=dtype)
  out_layout = lax.lax_utils.call_layout_rule(
      fft_p, None, [x], [out_aval], fft_type=fft_type, fft_lengths=fft_lengths)
  return out_aval.update(layout=out_layout)

def _fft_lowering(ctx, x, *, fft_type, fft_lengths):
  if not is_constant_shape(fft_lengths):
    # TODO: https://github.com/openxla/stablehlo/issues/1366
    raise NotImplementedError("Shape polymorphism for FFT with non-constant fft_length is not implemented for TPU and GPU")
  return [
      hlo.fft(
          x,
          hlo.FftTypeAttr.get(fft_type.name),
          mlir.dense_int_array(fft_lengths),
      )
  ]


def _symmetrize_irfft_input(x, *, fft_lengths):
  """Makes the input of a multi-dimensional IRFFT a valid Hermitian half-spectrum.

  An array in RFFT layout is the RFFT of some real array iff its slices at
  index 0 and, for an even last length n, at index n // 2 along the last FFT
  axis are themselves Hermitian-symmetric along the outer FFT axes; the
  other entries are unconstrained. NumPy's irfftn (an IFFT over the outer axes
  followed by a 1-D IRFFT, which reads only the real part of the DC and
  Nyquist bins) depends on those two slices only through their
  Hermitian-symmetric part, so replacing each by that part leaves the result
  under NumPy's convention unchanged, and yields an input on which a
  multi-dimensional C2R transform that assumes Hermitian symmetry on every
  axis computes the same result.
  """
  ndim = x.ndim
  n, m = fft_lengths[-1], x.shape[-1]
  outer_axes = range(ndim - len(fft_lengths), ndim - 1)

  def hermitian_part(k):
    s = slicing.slice_in_dim(x, k, k + 1, axis=ndim - 1)
    r = s
    for ax in outer_axes:
      # r[..., i, ...] = s[..., -i mod size, ...]
      size = x.shape[ax]
      if size > 1:
        r = lax.concatenate(
            [slicing.slice_in_dim(r, 0, 1, axis=ax),
             lax.rev(slicing.slice_in_dim(r, 1, size, axis=ax), (ax,))], ax)
    return 0.5 * (s + lax.conj(r))

  # A single concatenate lowers to one fusion over the input, which is cheaper
  # than updating the slices in place (XLA copies the operand to do so).
  nyquist = n // 2 if n % 2 == 0 and 0 < n // 2 < m else None
  parts = [hermitian_part(0)]
  if nyquist is None:
    parts.append(slicing.slice_in_dim(x, 1, m, axis=ndim - 1))
  else:
    parts.extend([slicing.slice_in_dim(x, 1, nyquist, axis=ndim - 1),
                  hermitian_part(nyquist),
                  slicing.slice_in_dim(x, nyquist + 1, m, axis=ndim - 1)])
  return lax.concatenate(parts, ndim - 1)


def _fft_lowering_1d_real(ctx, x, *, fft_type, fft_lengths):
  """Lowers a multi-dimensional real transform as 1-D real plus complex."""
  def move_axis(x, src, dst):
    perm = list(range(len(ctx.avals_in[0].shape)))
    perm.insert(dst, perm.pop(src))
    return hlo.transpose(x, mlir.dense_int_array(perm))

  def outer_transform(x, outer_fft_type):
    # Park the real axis so the outer FFT axes are minormost, then put it back.
    pos = len(ctx.avals_in[0].shape) - len(fft_lengths)
    x = move_axis(x, -1, pos)
    x = hlo.fft(x, hlo.FftTypeAttr.get(outer_fft_type.name),
                mlir.dense_int_array(fft_lengths[:-1]))
    return move_axis(x, pos, len(ctx.avals_in[0].shape))

  def real_transform(x):
    return hlo.fft(x, hlo.FftTypeAttr.get(fft_type.name),
                   mlir.dense_int_array(fft_lengths[-1:]))

  if fft_type == FftType.RFFT:
    return [outer_transform(real_transform(x), FftType.FFT)]
  return [real_transform(outer_transform(x, FftType.IFFT))]


def _fft_lowering_gpu(ctx, x, *, fft_type, fft_lengths):
  multi_dim_real = (fft_type in (FftType.RFFT, FftType.IRFFT)
                    and len(fft_lengths) > 1
                    and is_constant_shape(fft_lengths))

  # Workaround: rocFFT's 2D twiddle table cache is keyed without the
  # attach_halfN flags that select the table a fused real pre/post-processing
  # kernel needs, so a multi-dimensional R2C or C2R silently reuses a plain
  # complex kernel's table and returns wrong results. Its 1D cache is keyed
  # correctly, so keep the real transform 1-D to stay off the broken path.
  # TODO(magaonka-amd): gate this on the ROCm version once the rocFFT fix ships.
  if (multi_dim_real
      and "rocm" in (ctx.platforms or ctx.module_context.platforms)):
    return _fft_lowering_1d_real(ctx, x, fft_type=fft_type,
                                 fft_lengths=fft_lengths)

  # cuFFT and hipFFT assume Hermitian symmetry on all dimensions of a
  # multi-dimensional C2R transform, whereas our other implementations and
  # NumPy only require symmetry on the final dimension. Rather than
  # decomposing the transform into an IFFT over the outer axes and a 1-D IRFFT
  # (two FFT launches plus two transposes, measured at ~1.7x the cost of a
  # single multi-dimensional C2R transform), make the input satisfy the
  # stronger assumption, which does not change its IRFFT under NumPy's
  # convention (see _symmetrize_irfft_input), and emit one C2R transform.
  if multi_dim_real and fft_type == FftType.IRFFT:
    x, = mlir.lower_fun(_symmetrize_irfft_input, multiple_results=False)(
        ctx, x, fft_lengths=fft_lengths)
  return _fft_lowering(ctx, x, fft_type=fft_type, fft_lengths=fft_lengths)


@jit(static_argnums=1)
def _rfft_transpose(t, fft_lengths):
  # The transpose can be computed directly using irfft with a mask to account
  # for Hermitian redundancy. Mask values are 1 for DC and Nyquist, 2 for others.
  n = fft_lengths[-1]
  is_odd = n % 2
  m = t.shape[-1]
  mask = lax.full_like(t, 2.0, shape=(m,))
  mask = slicing.dynamic_update_slice(
      mask, lax.full_like(t, 1.0, shape=(1,)), (0,)
  )
  if not is_odd:
    mask = slicing.dynamic_update_slice(
        mask, lax.full_like(t, 1.0, shape=(1,)), (m - 1,)
    )

  N = math.prod(fft_lengths)
  # The mask is along the last dimension.
  mask = lax.expand_dims(mask, range(t.ndim - 1))
  out = N * fft(lax.conj(t) / mask, FftType.IRFFT, fft_lengths)
  assert out.dtype == _real_dtype(t.dtype), (out.dtype, t.dtype)
  return out

def _irfft_transpose(t, fft_lengths):
  # The transpose of IRFFT is the RFFT of the cotangent times a scaling
  # factor and a mask. The mask scales the cotangent for the Hermitian
  # symmetric components of the RFFT by a factor of two, since these components
  # are de-duplicated in the RFFT.
  x = fft(t, FftType.RFFT, fft_lengths)
  n = x.shape[-1]
  is_odd = fft_lengths[-1] % 2
  mask = lax.full_like(t, 2.0, shape=(n,), dtype=x.dtype)
  mask = slicing.dynamic_update_slice(
      mask, lax.full_like(t, 1.0, shape=(1,), dtype=x.dtype), (0,)
  )
  if not is_odd:
    mask = slicing.dynamic_update_slice(
        mask, lax.full_like(t, 1.0, shape=(1,), dtype=x.dtype), (n - 1,)
    )

  scale = 1 / math.prod(fft_lengths)
  out = scale * lax.expand_dims(mask, range(x.ndim - 1)) * x
  assert out.dtype == _complex_dtype(t.dtype), (out.dtype, t.dtype)
  # Use JAX's convention for complex gradients
  # https://github.com/jax-ml/jax/issues/6223#issuecomment-807740707
  return lax.conj(out)

def _fft_transpose_rule(t, operand, fft_type, fft_lengths):
  if fft_type == FftType.RFFT:
    result = _rfft_transpose(t, fft_lengths)
  elif fft_type == FftType.IRFFT:
    result = _irfft_transpose(t, fft_lengths)
  else:
    result = fft(t, fft_type, fft_lengths)
  return result,

def _fft_batching_rule(batched_args, batch_dims, fft_type, fft_lengths):
  x, = batched_args
  bd, = batch_dims
  x = batching.moveaxis(x, bd, 0)
  return fft(x, fft_type, fft_lengths), 0

fft_p = Primitive('fft')
fft_p.def_impl(_fft_impl)
fft_p.def_abstract_eval(fft_abstract_eval)
mlir.register_lowering(fft_p, _fft_lowering)
mlir.register_lowering(fft_p, _fft_lowering_gpu, platform="cuda")
mlir.register_lowering(fft_p, _fft_lowering_gpu, platform="rocm")
ad.deflinear2(fft_p, _fft_transpose_rule)
batching.primitive_batchers[fft_p] = _fft_batching_rule
