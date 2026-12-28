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

"""Experimental dtype extensions.

``bytes_dtype`` is an experimental variable-length raw bytes NumPy dtype
(no UTF-8 validation) backed by IFRT ``DType::kBytes``. It is not part of the
public JAX API and offers no compatibility guarantee across releases. It will
be deprecated once NumPy NEP 58
(https://numpy.org/neps/nep-0058-bytestring-dtype.html) lands.
"""

# Note: import <name> as <name> is required for names to be exported.
# See PEP 484 & https://github.com/jax-ml/jax/issues/7570

from jax._src.dtypes import bytes_dtype as bytes_dtype
