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

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import operator
from typing import Any, Literal

import numpy as np


def _as_int(x: Any) -> int:
  if isinstance(x, (bool, np.bool_)):
    raise TypeError(f"Expected int, got {x!r}")
  return operator.index(x)


def _ceil_div(a: int, b: int) -> int:
  return (a + b - 1) // b


def _as_tile_shape(tile_shape: Sequence[int]) -> tuple[int, ...]:
  ts = tuple(_as_int(d) for d in tile_shape)
  if not ts or any(d <= 0 for d in ts):
    raise ValueError(
        f"tile_shape must be non-empty with positive dims, got {ts!r}")
  return ts


def tile_span(rank: int, axis: int, tile_shape: Sequence[int]) -> int:
  """Returns the tile extent on ``axis`` when ``tile_shape`` spans trailing axes."""
  ts = _as_tile_shape(tile_shape)
  offset = axis - (rank - len(ts))
  return ts[offset] if 0 <= axis < rank and 0 <= offset < len(ts) else 1


@dataclass(frozen=True)
class Tiled:
  """Block-reseeded, loop-ordered schedule for tile-based random streams."""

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

  def resolve_loops(
      self, tile_shape: Sequence[int]
  ) -> tuple[tuple[int, int], ...]:
    ts = _as_tile_shape(tile_shape)
    if self.loops is not None:
      return self.loops
    rank = len(self.block)
    return tuple(
        (ax, _ceil_div(b, tile_span(rank, ax, ts)))
        for ax, b in enumerate(self.block)
    )

  def valid_for(
      self, shape: Sequence[int], tile_shape: Sequence[int]
  ) -> bool:
    dims = tuple(_as_int(d) for d in shape)
    if any(d < 0 for d in dims):
      raise ValueError(f"Expected non-negative shape, got {dims!r}")
    ts = _as_tile_shape(tile_shape)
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
    loops = self.resolve_loops(ts)
    if not all(0 <= ax < rank and trip > 0 for ax, trip in loops):
      return False
    return all(
        math.prod(trip for a, trip in loops if a == ax)
        == _ceil_div(b, tile_span(rank, ax, ts))
        for ax, b in enumerate(self.block)
    )


tiled = Tiled


@dataclass(frozen=True)
class StreamSpec:
  """Opaque 32-bit tiled random stream specification for a PRNG backend."""

  tile_shape: tuple[int, ...]
  fold_in: Callable[[Any, Any], Any]
  seed: Callable[[Any], Any]
  step: Callable[[Any], tuple[Any, Any]]

  def __post_init__(self) -> None:
    object.__setattr__(self, "tile_shape", _as_tile_shape(self.tile_shape))


Order = Tiled | Literal["unordered"] | None
_STREAM_SPECS: dict[str, StreamSpec] = {}


def register_stream(name: str, spec: StreamSpec) -> None:
  if not isinstance(name, str) or not name:
    raise ValueError(f"Stream name must be a non-empty str, got {name!r}")
  if not isinstance(spec, StreamSpec):
    raise TypeError(f"Expected StreamSpec, got {type(spec).__name__}")
  _STREAM_SPECS[name] = spec


def get_stream(name: str) -> StreamSpec | None:
  return _STREAM_SPECS.get(name)


def normalize_order(order: Any) -> Order:
  if order is None or isinstance(order, Tiled):
    return order
  if isinstance(order, str) and order == "unordered":
    return "unordered"
  raise ValueError(f"Invalid rng order: {order!r}")
