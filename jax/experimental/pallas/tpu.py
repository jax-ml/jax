# Copyright 2023 The JAX Authors.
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

"""Mosaic-specific Pallas APIs.

This module is an alias of :mod:`jax.pallas.tpu`, which is the preferred import
path.
"""
import typing

# Deprecated APIs not exported from jax.pallas.tpu.
from jax._src.pallas.mosaic.pipeline import BufferedRefBase as _deprecated_BufferedRefBase
import jax.pallas.tpu as _tpu


_deprecations = {
    # Added October 13, 2026
    "BufferedRefBase": (
        "pltpu.BufferedRefBase is deprecated. It is internal to the pipeline"
        " implementation and should not be used.",
        _deprecated_BufferedRefBase,
    ),
    # Finalized in JAX v0.13.0
    # TODO(slebedev): remove these for JAX v0.14.0.
    "create_tensorcore_mesh": (
        "pltpu.create_tensorcore_mesh is deprecated, use pltpu.TensorCoreMesh"
        " instead.",
        None,
    ),
    # Finalized in JAX v0.12.0
    # TODO(slebedev): remove these for JAX v0.13.0.
    "HOST": (
        "pltpu.HOST was deprecated in JAX v0.10.0, and removed in JAX v0.12.0."
        " Use pl.HOST instead.",
        None,
    ),
}

if typing.TYPE_CHECKING:
  from jax.pallas.tpu import *  # noqa: F403
  BufferedRefBase = _deprecated_BufferedRefBase
else:
  from jax.experimental.pallas._deprecated_alias import deprecated_alias as _deprecated_alias
  __getattr__, __dir__, __all__ = _deprecated_alias(
      __name__, _tpu, _deprecations
  )
  del _deprecated_alias
del _tpu, typing
