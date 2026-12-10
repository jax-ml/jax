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

from dataclasses import dataclass
import enum
from typing import Any, Literal

import numpy as np

from jax._src.typing import DTypeLike


### Enums & leaf orders

class _NamedEnum(enum.Enum):
  def __repr__(self) -> str:
    return self.name


class ReductionOrder(_NamedEnum):
  unordered = enum.auto()
  linear = enum.auto()
  unreduced = enum.auto()


class Split(_NamedEnum):
  block = enum.auto()
  strided = enum.auto()


class PadVal(_NamedEnum):
  zero = enum.auto()
  absent = enum.auto()


class RingDir(_NamedEnum):
  asc = enum.auto()
  desc = enum.auto()
  bidir = enum.auto()


@dataclass(frozen=True)
class Intrinsic:
  name: str

  def __post_init__(self):
    if not isinstance(self.name, str) or not self.name:
      raise ValueError(
          f"Intrinsic.name must be a non-empty str, got {self.name!r}")


LeafOrder = ReductionOrder | Intrinsic | None
SplitKind = Split | Literal["block", "strided"]
PadMode = PadVal | Literal["zero", "absent"] | None
RingDirection = RingDir | Literal["asc", "desc", "bidir"]


### Composite order combinators

@dataclass(frozen=True)
class Tile:
  tile: int
  inner: OrderLike = ReductionOrder.linear
  outer: OrderLike = ReductionOrder.linear
  split: SplitKind = Split.block
  pad: PadMode = PadVal.zero

  def __post_init__(self):
    sp = _coerce_enum(self.split, Split, "split")
    pv = (
        None if self.pad is None
        else _coerce_enum(self.pad, PadVal, "pad")
    )
    object.__setattr__(self, "split", sp)
    object.__setattr__(self, "pad", pv)
    object.__setattr__(self, "inner", normalize_order(self.inner))
    object.__setattr__(self, "outer", normalize_order(self.outer))


@dataclass(frozen=True)
class Pad:
  multiple: int
  order: OrderLike = ReductionOrder.linear
  pad: PadVal | Literal["zero", "absent"] = PadVal.zero

  def __post_init__(self):
    pad = _coerce_enum(self.pad, PadVal, "pad")
    object.__setattr__(self, "pad", pad)
    object.__setattr__(self, "order", normalize_order(self.order))


@dataclass(frozen=True)
class Cast:
  dtype: DTypeLike
  order: OrderLike = ReductionOrder.linear

  def __post_init__(self):
    object.__setattr__(self, "dtype", np.dtype(self.dtype))
    object.__setattr__(self, "order", normalize_order(self.order))


@dataclass(frozen=True)
class Ring:
  direction: RingDirection = RingDir.bidir
  split_axis: int | None = None

  def __post_init__(self):
    direction = _coerce_enum(self.direction, RingDir, "direction")
    object.__setattr__(self, "direction", direction)


@dataclass(frozen=True)
class Coord:
  axis: int
  stride: int
  size: int


@dataclass(frozen=True)
class Cut:
  dom: Coord
  thresh: int
  lo: OrderLike = ReductionOrder.linear
  hi: OrderLike = ReductionOrder.linear

  def __post_init__(self):
    object.__setattr__(self, "lo", normalize_order(self.lo))
    object.__setattr__(self, "hi", normalize_order(self.hi))


@dataclass(frozen=True)
class Rot:
  in_stride: int
  dest: Coord
  walk: RingDirection | tuple[int, ...] = RingDir.asc
  offset: int = 1
  order: OrderLike = ReductionOrder.linear

  def __post_init__(self):
    if not isinstance(self.walk, tuple):
      walk = _coerce_enum(self.walk, RingDir, "walk")
      object.__setattr__(self, "walk", walk)
    object.__setattr__(self, "order", normalize_order(self.order))


@dataclass(frozen=True)
class Swap:
  in_stride: int
  a: int
  b: int
  order: OrderLike = ReductionOrder.linear

  def __post_init__(self):
    object.__setattr__(self, "order", normalize_order(self.order))


Order = LeafOrder | Tile | Pad | Cast | Ring | Cut | Rot | Swap
OrderLike = Order | Literal["unordered", "linear", "unreduced"]

### Normalization & validation helpers

def is_leaf_order(order: Any) -> bool:
  return (
      order is None
      or order in (ReductionOrder.unordered, ReductionOrder.linear)
      or isinstance(order, Intrinsic)
  )


def check_xla_lowering(name: str, order: Any) -> None:
  if order is not None and order is not ReductionOrder.unordered:
    raise NotImplementedError(
        f"{name} has no XLA lowering for reduction_order={order!r}.")


def normalize_order(order: Any) -> Order:
  if order is None or isinstance(
      order, (ReductionOrder, Intrinsic, Tile, Pad, Cast, Ring, Cut, Rot, Swap)
  ):
    return order
  if isinstance(order, str) and (res := ReductionOrder.__members__.get(order)):
    return res
  raise ValueError(f"Invalid reduction order: {order!r}")


def _coerce_enum(val: Any, cls: type[enum.Enum], field: str):
  if isinstance(val, cls):
    return val
  if isinstance(val, str) and (res := cls.__members__.get(val)) is not None:
    return res
  raise ValueError(f"Invalid {field}={val!r}.")


def shift_order_for_vmap(
    order: Order, out_bdim: int, old_out_ndim: int, shift_inner: bool = True
) -> Order:
  rec = lambda o, b=out_bdim, n=old_out_ndim: shift_order_for_vmap(
      o, b, n, shift_inner)
  def shift_ax(ax: int) -> int:
    if ax < 0:
      ax += old_out_ndim
    return ax + int(out_bdim <= ax)
  def shift_coord(c: Coord) -> Coord:
    return Coord(shift_ax(c.axis), c.stride, c.size)
  match order:
    case Ring(d, ax) if ax is not None:
      return Ring(d, shift_ax(ax))
    case Cast(dt, body):
      return Cast(dt, rec(body))
    case Pad(mult, body, pad):
      return Pad(mult, rec(body), pad)
    case Tile(t, inner, outer, sp, pad):
      in_ord = rec(inner, out_bdim + int(shift_inner), old_out_ndim + 1)
      return Tile(t, in_ord, rec(outer), sp, pad)
    case Cut(dom, thresh, lo, hi):
      return Cut(shift_coord(dom), thresh, rec(lo), rec(hi))
    case Rot(m, dest, walk, offset, body):
      return Rot(m, shift_coord(dest), walk, offset, rec(body))
    case Swap(m, a, b, body):
      return Swap(m, a, b, rec(body))
    case _:
      return order
