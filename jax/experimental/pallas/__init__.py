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

"""Module for Pallas, a JAX kernel language.

This module is an alias of :mod:`jax.pallas`, which is the preferred import
path.

See the Pallas documentation at
https://docs.jax.dev/en/latest/pallas/index.html.
"""

from jax.pallas import *  # noqa: F403

import jax.pallas as _pallas
_deprecations = {
    **_pallas._deprecations,

    # Finalized in JAX v0.13.0
    # TODO(jakevdp): remove these for JAX v0.14.0.
    "DeviceIdType": (
        (
            "jax.experimental.pallas.DeviceIdType was deprecated in JAX v0.12.0"
            " and removed in JAX v0.13.0."
        ),
        None,
    ),
    "reciprocal": (
        (
            "jax.experimental.pallas.reciprocal was deprecated in JAX v0.11.2"
            " and removed in JAX v0.13.0. Use jax.pallas.tpu.reciprocal"
            " instead."
        ),
        None,
    ),
    "core_map": (
        (
            "jax.experimental.pallas.core_map was deprecated in JAX v0.11.1"
            " and removed in JAX v0.13.0. Use jax.pallas.kernel instead."
        ),
        None,
    ),
}
del _pallas

import typing
if not typing.TYPE_CHECKING:
  from jax._src.deprecations import deprecation_getattr as _deprecation_getattr
  __getattr__ = _deprecation_getattr(__name__, _deprecations)
  del _deprecation_getattr
del typing
