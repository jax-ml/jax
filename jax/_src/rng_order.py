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
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import operator
from typing import Any, Literal

import numpy as np


def _as_int(x: Any) -> int:
  if isinstance(x, (bool, np.bool_)):
    raise TypeError(f"Expected int, got {x!r}")
  return operator.index(x)


@dataclass(frozen=True)
class Tiled:
  """Trace-time block-reseeded, loop-ordered schedule for tiled PRNG streams."""

  block: tuple[int, ...]
  fold_axes: tuple[int, ...] = ()
  loops: tuple[tuple[int, int], ...] | None = None

  def __post_init__(self) -> None:
    blk = tuple(_as_int(b) for b in self.block)
    fa = tuple(_as_int(a) for a in self.fold_axes)
    lps = (
        None if self.loops is None
        else tuple((_as_int(a), _as_int(t)) for a, t in self.loops)
    )
    object.__setattr__(self, "block", blk)
    object.__setattr__(self, "fold_axes", fa)
    object.__setattr__(self, "loops", lps)

  def valid_for_shape(self, shape: Sequence[int]) -> bool:
    dims = tuple(_as_int(d) for d in shape)
    if any(d < 0 for d in dims):
      raise ValueError(f"Expected non-negative shape, got {dims!r}")
    rank = len(dims)
    if len(self.block) != rank or any(b <= 0 for b in self.block):
      return False
    if len(set(self.fold_axes)) != len(self.fold_axes):
      return False
    if not all(0 <= ax < rank for ax in self.fold_axes):
      return False
    if any(d > b and ax not in self.fold_axes
           for ax, (d, b) in enumerate(zip(dims, self.block))):
      return False
    return self.loops is None or all(
        0 <= ax < rank and trip > 0 for ax, trip in self.loops
    )


tiled = Tiled

Order = Tiled | Literal["unordered"] | None


def normalize_order(order: Any) -> Order:
  if order is None or isinstance(order, Tiled):
    return order
  if isinstance(order, str) and order == "unordered":
    return "unordered"
  raise ValueError(f"Invalid rng order: {order!r}")
