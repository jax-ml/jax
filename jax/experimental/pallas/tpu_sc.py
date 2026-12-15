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
"""TPU SparseCore Extensions to Pallas.

This module is an alias of :mod:`jax.pallas.tpu_sc`, which is the preferred
import path.
"""
import typing

import jax.pallas.tpu_sc as _tpu_sc

if typing.TYPE_CHECKING:
  from jax.pallas.tpu_sc import *  # noqa: F403
else:
  from jax.experimental.pallas._deprecated_alias import deprecated_alias as _deprecated_alias
  __getattr__, __dir__, __all__ = _deprecated_alias(__name__, _tpu_sc)
  del _deprecated_alias
del _tpu_sc, typing
