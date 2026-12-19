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


import numpy as np

from jax._src import dtypes
from jax._src.numpy.util import promote_args_inexact
from jax._src.typing import Array, ArrayLike


def promote_narrow_floats(
    name: str, *args: ArrayLike, reject_complex: bool = False
) -> tuple[list[Array], np.dtype]:
  """Promotes arguments, widening low-precision floats to float32.

  Returns a list of promoted arrays and the original promoted dtype,
  before widening, so callers can cast their results back to that dtype.
  """
  promoted = promote_args_inexact(name, *args)
  dtype = promoted[0].dtype
  if dtypes.issubdtype(dtype, np.complexfloating):
    if reject_complex:
      raise TypeError(
          f"{name.rsplit('.', 1)[-1]} does not support complex-valued inputs.")
  elif dtypes.finfo(dtype).bits < 32:
    promoted = [v.astype(np.float32) for v in promoted]
  return promoted, dtype
