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

from collections.abc import Callable
from types import ModuleType
from typing import Any

from jax._src import deprecations


def deprecated_alias(
    module: str,
    target: ModuleType,
    extra_deprecations: dict[str, tuple[str, Any]] | None = None,
) -> tuple[Callable[[str], Any], Callable[[], list[str]], list[str]]:
  if extra_deprecations is None:
    extra_deprecations = {}
  public = {
      name: value
      for name, value in vars(target).items()
      if not name.startswith("_") and not isinstance(value, ModuleType)
  }
  fallback = deprecations.deprecation_getattr(module, extra_deprecations)
  message = f"{module} is deprecated; use {target.__name__} instead."
  all_names = sorted(public)

  def __getattr__(name: str) -> Any:
    if name in extra_deprecations:
      return fallback(name)
    if name in public:
      # TODO(slebedev): Warn unconditionally once the deprecation period begins.
      if deprecations.is_accelerated("jax-experimental-pallas"):
        deprecations.warn(
            "jax-experimental-pallas",
            message,
            stacklevel=2,
            error_class=AttributeError,
        )
      return public[name]
    return fallback(name)

  def __dir__() -> list[str]:
    return all_names

  return __getattr__, __dir__, all_names
