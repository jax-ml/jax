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

import builtins
import collections
from collections.abc import Hashable
import dataclasses
import functools
import json
import pickle
import re
import sys

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import flatten_util
from jax import tree_util
from jax._src import flattree as ft
from jax._src import test_util as jtu
from jax._src.lib import jaxlib_extension_version
from jax._src.tree_util import (
    prefix_errors, broadcast_flattened_prefix_with_treedef,
    default_registry, dispatch_registry)
import jax.numpy as jnp

# Easier to read.
SequenceKey = tree_util.SequenceKey
DictKey = tree_util.DictKey
GetAttrKey = tree_util.GetAttrKey
FlattenedIndexKey = tree_util.FlattenedIndexKey


def _dummy_func(*args, **kwargs):
  return

ATuple = collections.namedtuple("ATuple", ("foo", "bar"))

class ANamedTupleSubclass(ATuple):
  pass

ATuple2 = collections.namedtuple("ATuple2", ("foo", "bar"))
tree_util.register_pytree_node(ATuple2, lambda o: ((o.foo,), o.bar),
                               lambda bar, foo: ATuple2(foo[0], bar))

BadFlattenNonTuple = collections.namedtuple("ATuple2", ("foo", "bar"))
tree_util.register_pytree_node(BadFlattenNonTuple, lambda o: "hello",
                               lambda bar, foo: ATuple2(foo[0], bar))

BadFlattenBadArityTuple = collections.namedtuple("ATuple2", ("foo", "bar"))
tree_util.register_pytree_node(BadFlattenBadArityTuple, lambda o: (2, 3, 4),
                               lambda bar, foo: ATuple2(foo[0], bar))

BadFlattenNonIterableLeaves = collections.namedtuple("ATuple2", ("foo", "bar"))
tree_util.register_pytree_node(BadFlattenNonIterableLeaves, lambda o: (7, 7),
                               lambda bar, foo: ATuple2(foo[0], bar))


class AnObject:

  def __init__(self, x, y, z):
    self.x = x
    self.y = y
    self.z = z

  def __eq__(self, other):
    return self.x == other.x and self.y == other.y and self.z == other.z

  def __hash__(self):
    return hash((self.x, self.y, self.z))

  def __repr__(self):
    return f"AnObject({self.x},{self.y},{self.z})"

tree_util.register_pytree_node(AnObject, lambda o: ((o.x, o.y), o.z),
                               lambda z, xy: AnObject(xy[0], xy[1], z))

class ArrayMetadataBox:
  # A pytree whose metadata (aux_data) is an array, hence unhashable and not
  # comparable with plain `==` semantics. Used to test that pytree equality
  # errors name the offending registered type. See issue #13027.

  def __init__(self, x):
    self.x = x

tree_util.register_pytree_node(
    ArrayMetadataBox,
    lambda obj: ((), (obj.x,)),
    lambda aux_data, children: ArrayMetadataBox(aux_data[0]))

class AnObject2(AnObject): pass

tree_util.register_pytree_with_keys(
    AnObject2,
    lambda o: ((("x", o.x), ("y", o.y)), o.z),  # flatten_with_keys
    lambda z, xy: AnObject2(xy[0], xy[1], z),    # unflatten (no key involved)
)

@tree_util.register_pytree_node_class
class Special:
  def __init__(self, x, y):
    self.x = x
    self.y = y

  def __repr__(self):
    return f"Special(x={self.x}, y={self.y})"

  def tree_flatten(self):
    return ((self.x, self.y), None)

  @classmethod
  def tree_unflatten(cls, aux_data, children):
    return cls(*children)

  def __eq__(self, other):
    return type(self) is type(other) and (self.x, self.y) == (other.x, other.y)


@tree_util.register_pytree_with_keys_class
class SpecialWithKeys(Special):
  def tree_flatten_with_keys(self):
    return (((tree_util.GetAttrKey('x'), self.x),
             (tree_util.GetAttrKey('y'), self.y)), None)


@tree_util.register_pytree_node_class
class FlatCache:
  def __init__(self, structured, *, leaves=None, treedef=None):
    if treedef is None:
      leaves, treedef = tree_util.tree_flatten(structured)
    self._structured = structured
    self.treedef = treedef
    self.leaves = leaves

  def __hash__(self):
    return hash(self.structured)

  def __eq__(self, other):
    return self.structured == other.structured

  def __repr__(self):
    return f"FlatCache({self.structured!r})"

  @property
  def structured(self):
    if self._structured is None:
      self._structured = tree_util.tree_unflatten(self.treedef, self.leaves)
    return self._structured

  def tree_flatten(self):
    return self.leaves, self.treedef

  @classmethod
  def tree_unflatten(cls, meta, data):
    if not tree_util.all_leaves(data):
      data, meta = tree_util.tree_flatten(tree_util.tree_unflatten(meta, data))
    return FlatCache(None, leaves=data, treedef=meta)


@tree_util.register_static
class StaticInt(int):
  pass


@tree_util.register_static
class StaticTuple(tuple):
  pass


@tree_util.register_static
class StaticDict(dict):
  pass


@tree_util.register_static
@dataclasses.dataclass
class BlackBox:
  """Stores a value but pretends to be equal to every other black box."""

  value: int

  def __hash__(self):
    return 0

  def __eq__(self, other):
    return isinstance(other, BlackBox)


TREES = (
    (None,),
    ((None,),),
    ((),),
    (([()]),),
    ((1, 2),),
    (((1, "foo"), ["bar", (3, None, 7)]),),
    ([3],),
    ([3, ATuple(foo=(3, ATuple(foo=3, bar=None)), bar={"baz": 34})],),
    ([AnObject(3, None, [4, "foo"])],),
    ([AnObject2(3, None, [4, "foo"])],),
    (Special(2, 3.0),),
    ({"a": 1, "b": 2},),
    (StaticInt(1),),
    (StaticTuple((2, 3)),),
    (StaticDict(foo=4, bar=5),),
)


TREE_STRINGS = (
    "PyTreeDef(None)",
    "PyTreeDef((None,))",
    "PyTreeDef(())",
    "PyTreeDef([()])",
    "PyTreeDef((*, *))",
    "PyTreeDef(((*, *), [*, (*, None, *)]))",
    "PyTreeDef([*])",
    ("PyTreeDef([*, CustomNode(namedtuple[ATuple], [(*, "
     "CustomNode(namedtuple[ATuple], [*, None])), {'baz': *}])])"),
    "PyTreeDef([CustomNode(AnObject[[4, 'foo']], [*, None])])",
    "PyTreeDef([CustomNode(AnObject2[[4, 'foo']], [*, None])])",
    "PyTreeDef(CustomNode(Special[None], [*, *]))",
    "PyTreeDef({'a': *, 'b': *})",
    "PyTreeDef(CustomNode(StaticInt[1], []))",
    "PyTreeDef(CustomNode(StaticTuple[(2, 3)], []))",
    "PyTreeDef(CustomNode(StaticDict[{'foo': 4, 'bar': 5}], []))",
)

@jax.tree_util.register_dataclass
@dataclasses.dataclass
class ADataclass:
  x: tuple[int, int]
  y: int

@jax.tree_util.register_dataclass
@dataclasses.dataclass
class ADataclassWithMeta:
  x: tuple[int, int]
  y: int
  z: int = dataclasses.field(metadata={"static": True})

TREES += (
    (ADataclass(x=(1, 2), y=3),),
    (ADataclassWithMeta(x=(1, 2), y=3, z=4),),
)
TREE_STRINGS += (
    "PyTreeDef(CustomNode(ADataclass[()], [(*, *), *]))",
    "PyTreeDef(CustomNode(ADataclassWithMeta[(4,)], [(*, *), *]))",
)


TREES += (
    (collections.OrderedDict([("foo", 34), ("baz", 101), ("something", -42)]),),
    (
        collections.defaultdict(
            dict, [("foo", 34), ("baz", 101), ("something", -42)]
        ),
    ),
    (ANamedTupleSubclass(foo="hello", bar=3.5),),
    (FlatCache(None),),
    (FlatCache(1),),
    (FlatCache({"a": [1, 2]}),),
    (BlackBox(value=2),),
)


# pytest expects "tree_util_test.ATuple"
STRS = []
for tree_str in TREE_STRINGS:
  tree_str = re.escape(tree_str)
  tree_str = tree_str.replace("__main__", ".*")
  STRS.append(tree_str)
TREE_STRINGS = STRS

LEAVES = (
    ("foo",),
    (0.1,),
    (1,),
    (object(),),
)

# All except those decorated by register_pytree_node_class
TREES_WITH_KEYPATH = (
    (None,),
    ((None,),),
    ((),),
    (([()]),),
    ((1, 0),),
    (((1, "foo"), ["bar", (3, None, 7)]),),
    ([3],),
    ([3, ATuple(foo=(3, ATuple(foo=3, bar=None)), bar={"baz": 34})],),
    ([AnObject2(3, None, [4, "foo"])],),
    (SpecialWithKeys(2, 3.),),
    ({"a": 1, "b": 0},),
    (collections.OrderedDict([("foo", 34), ("baz", 101), ("something", -42)]),),
    (collections.defaultdict(dict,
                             [("foo", 34), ("baz", 101), ("something", -42)]),),
    (ANamedTupleSubclass(foo="hello", bar=3.5),),
    (StaticInt(1),),
    (StaticTuple((2, 3)),),
    (StaticDict(foo=4, bar=5),),
    (BlackBox(value=2),),
)


class TreeTest(jtu.JaxTestCase):

  @parameterized.parameters(*(TREES + LEAVES))
  def testRoundtrip(self, inputs):
    xs, tree = tree_util.tree_flatten(inputs)
    actual = tree_util.tree_unflatten(tree, xs)
    self.assertEqual(actual, inputs)

  def testIsTreeNode(self):
    self.assertTrue(tree_util.is_tree_node(list))
    self.assertTrue(tree_util.is_tree_node(dict))
    if sys.version_info >= (3, 15):
      self.assertTrue(tree_util.is_tree_node(getattr(builtins, "frozendict")))
    self.assertTrue(tree_util.is_tree_node(tuple))
    self.assertTrue(tree_util.is_tree_node(type(None)))

    # Custom registered type
    self.assertTrue(tree_util.is_tree_node(AnObject))

    # Namedtuple
    self.assertTrue(tree_util.is_tree_node(ATuple))
    self.assertTrue(tree_util.is_tree_node(ANamedTupleSubclass))

    # Non-node types
    self.assertFalse(tree_util.is_tree_node(int))
    self.assertFalse(tree_util.is_tree_node(str))
    self.assertFalse(tree_util.is_tree_node(float))

  def testFrozenDict(self):
    if sys.version_info < (3, 15):
      self.skipTest("frozendict requires Python 3.15+")
    frozendict = getattr(builtins, "frozendict")
    fd = frozendict({"b": 2, "a": 1})
    leaves, treedef = tree_util.tree_flatten(fd)
    self.assertEqual(leaves, [1, 2])
    self.assertEqual(tree_util.tree_unflatten(treedef, leaves), fd)
    self.assertIsInstance(tree_util.tree_unflatten(treedef, leaves), frozendict)

    mapped = tree_util.tree_map(lambda x: x * 10, fd)
    self.assertEqual(mapped, frozendict({"b": 20, "a": 10}))
    self.assertIsInstance(mapped, frozendict)

    key_leaves, treedef2 = tree_util.tree_flatten_with_path(fd)
    self.assertEqual(treedef, treedef2)
    self.assertEqual(
        key_leaves,
        [((DictKey("a"),), 1), ((DictKey("b"),), 2)],
    )

    one_level_leaves, aux = tree_util.flatten_one_level(fd)
    self.assertEqual(list(one_level_leaves), [1, 2])
    self.assertEqual(aux, ("a", "b"))

  @parameterized.parameters(*(TREES + LEAVES))
  def testRoundtripWithFlattenUpTo(self, inputs):
    _, tree = tree_util.tree_flatten(inputs)
    xs = tree.flatten_up_to(inputs)
    actual = tree_util.tree_unflatten(tree, xs)
    self.assertEqual(actual, inputs)

  @parameterized.parameters(
      (tree_util.Partial(_dummy_func),),
      (tree_util.Partial(_dummy_func, 1, 2),),
      (tree_util.Partial(_dummy_func, x="a"),),
      (tree_util.Partial(_dummy_func, 1, 2, 3, x=4, y=5),),
  )
  def testRoundtripPartial(self, inputs):
    xs, tree = tree_util.tree_flatten(inputs)
    actual = tree_util.tree_unflatten(tree, xs)
    # functools.partial does not support equality comparisons:
    # https://stackoverflow.com/a/32786109/809705
    self.assertEqual(actual.func, inputs.func)
    self.assertEqual(actual.args, inputs.args)
    self.assertEqual(actual.keywords, inputs.keywords)

  def testPartialDoesNotMergeWithOtherPartials(self):
    def f(a, b, c): pass
    g = functools.partial(f, 2)
    h = tree_util.Partial(g, 3)
    self.assertEqual(h.args, (3,))

  def testPartialFuncAttributeHasStableHash(self):
    # https://github.com/jax-ml/jax/issues/9429
    fun = functools.partial(print, 1)
    p1 = tree_util.Partial(fun, 2)
    p2 = tree_util.Partial(fun, 2)
    self.assertEqual(fun, p1.func)
    self.assertEqual(p1.func, fun)
    self.assertEqual(p1.func, p2.func)
    self.assertEqual(hash(p1.func), hash(p2.func))

  def testChildren(self):
    _, tree = tree_util.tree_flatten(((1, 2, 3), (4,)))
    _, c0 = tree_util.tree_flatten((0, 0, 0))
    _, c1 = tree_util.tree_flatten((7,))
    self.assertEqual([c0, c1], tree.children())

  def testTreedefTupleFromChildren(self):
    # https://github.com/jax-ml/jax/issues/7377
    tree = ((1, 2, (3, 4)), (5,))
    leaves, treedef1 = tree_util.tree_flatten(tree)
    treedef2 = tree_util.treedef_tuple(treedef1.children())
    self.assertEqual(treedef1.num_leaves, len(leaves))
    self.assertEqual(treedef1.num_leaves, treedef2.num_leaves)
    self.assertEqual(treedef1.num_nodes, treedef2.num_nodes)

  def testTreedefTupleComparesEqual(self):
    # https://github.com/jax-ml/jax/issues/9066
    self.assertEqual(tree_util.tree_structure((3,)),
                     tree_util.treedef_tuple((tree_util.tree_structure(3),)))

  def testFlattenOrder(self):
    flat1, _ = tree_util.tree_flatten([0, ((1, 2), 3, (4, (5, 6, 7))), 8, 9])
    flat2, _ = tree_util.tree_flatten([0, ((1, 2), 3, (4, (5, 6, 7))), 8, 9])
    flat3, _ = tree_util.tree_flatten([0, ((1, (2, 3)), (4, (5, 6, 7))), 8, 9])
    self.assertEqual(flat1, list(range(10)))
    self.assertEqual(flat2, list(range(10)))
    self.assertEqual(flat3, list(range(10)))

  @parameterized.parameters(
      (
          [(1, 2), None, ATuple(foo=3, bar=7)],
          [({"foo": 7}, (3, 4)), None, ATuple(foo=(11, 9), bar=None)],
          [{"foo": 7}, (3, 4), (11, 9), None],
      ),
      ([1], [{"a": 7}], [{"a": 7}]),
      ([1], [[7]], [[7]]),
      ([1], [(7,)], [(7,)]),
      ((1, 2), ({"a": 7}, {"a": 8}), [{"a": 7}, {"a": 8}]),
      ((1,), ([7],), [[7]]),
      ((1,), ((7,),), [(7,)]),
      ({"a": 1, "b": (2, 3)}, {"a": [7], "b": ([8], (9,))}, [[7], [8], (9,)]),
      ({"a": 1}, {"a": (7,)}, [(7,)]),
      ({"a": 1}, {"a": {"a": 7}}, [{"a": 7}]),
      (None, None, [])
  )
  def testFlattenUpTo(self, tree, xs, expected):
    _, tree_def = tree_util.tree_flatten(tree)
    out = tree_def.flatten_up_to(xs)
    self.assertEqual(out, expected)

  @parameterized.parameters(
      ([1, 2], [7], re.escape("List arity mismatch: 1 != 2; list: [7].")),
      ((1,), (7, 8), re.escape("Tuple arity mismatch: 2 != 1; tuple: (7, 8).")),
      (
          {"a": 1},
          {"a": 7, "b": 8},
          re.escape("Dict key mismatch; expected keys: ['a'];"),
      ),
      (
          {"a": 1},
          {"b": 7},
          re.escape("Dict key mismatch; expected keys: ['a'];"),
      ),
      ([1], {"a": 7}, re.escape("Expected list, got {'a': 7}.")),
      ([1], (7,), re.escape("Expected list, got (7,).")),
      ((1,), [7], re.escape("Expected tuple, got [7].")),
      ((1,), {"b": 7}, re.escape("Expected tuple, got {'b': 7}.")),
      ({"a": 1}, (7,), re.escape("Expected dict, got (7,).")),
      ({"a": 1}, [7], re.escape("Expected dict, got [7].")),
      ([[1]], [7], re.escape("Expected list, got 7.")),
      ([[1]], [(7,)], re.escape("Expected list, got (7,).")),
      ([[1]], [{"a": 7}], re.escape("Expected list, got {'a': 7}.")),
      ([(1,)], [7], re.escape("Expected tuple, got 7.")),
      ([(1,)], [[7]], re.escape("Expected tuple, got [7].")),
      ([(1,)], [{"a": 7}], re.escape("Expected tuple, got {'a': 7}.")),
      ([{"a": 1}], [7], re.escape("Expected dict, got 7.")),
      ([{"a": 1}], [[7]], re.escape("Expected dict, got [7].")),
      ([{"a": 1}], [(7,)], re.escape("Expected dict, got (7,).")),
      (
          [{"a": 1}],
          [{"b": 7}],
          re.escape("Dict key mismatch; expected keys: ['a'];"),
      ),
      (([1],), (7,), re.escape("Expected list, got 7.")),
      (([1],), ((7,),), re.escape("Expected list, got (7,).")),
      (([1],), ({"a": 7},), re.escape("Expected list, got {'a': 7}.")),
      (((1,),), (7,), re.escape("Expected tuple, got 7.")),
      (((1,),), ([7],), re.escape("Expected tuple, got [7].")),
      (((1,),), ({"a": 7},), re.escape("Expected tuple, got {'a': 7}.")),
      (({"a": 1},), (7,), re.escape("Expected dict, got 7.")),
      (({"a": 1},), ([7],), re.escape("Expected dict, got [7].")),
      (({"a": 1},), ((7,),), re.escape("Expected dict, got (7,).")),
      (
          ({"a": 1},),
          ({"b": 7},),
          re.escape("Dict key mismatch; expected keys: ['a'];"),
      ),
      ({"a": [1]}, {"a": 7}, re.escape("Expected list, got 7.")),
      ({"a": [1]}, {"a": (7,)}, re.escape("Expected list, got (7,).")),
      ({"a": [1]}, {"a": {"a": 7}}, re.escape("Expected list, got {'a': 7}.")),
      ({"a": (1,)}, {"a": 7}, re.escape("Expected tuple, got 7.")),
      ({"a": (1,)}, {"a": [7]}, re.escape("Expected tuple, got [7].")),
      (
          {"a": (1,)},
          {"a": {"a": 7}},
          re.escape("Expected tuple, got {'a': 7}."),
      ),
      ({"a": {"a": 1}}, {"a": 7}, re.escape("Expected dict, got 7.")),
      ({"a": {"a": 1}}, {"a": [7]}, re.escape("Expected dict, got [7].")),
      ({"a": {"a": 1}}, {"a": (7,)}, re.escape("Expected dict, got (7,).")),
      (
          {"a": {"a": 1}},
          {"a": {"b": 7}},
          re.escape("Dict key mismatch; expected keys: ['a'];"),
      ),
      (
          [ATuple(foo=1, bar=2)],
          [(1, 2)],
          re.escape("Expected named tuple, got (1, 2)."),
      ),
      (
          [ATuple(foo=1, bar=2)],
          [ATuple2(foo=1, bar=2)],
          re.escape("Named tuple type mismatch"),
      ),
      (
          [AnObject(x=[1], y=(2,), z={"a": [1]})],
          [([1], (2,), {"a": [1]})],
          re.escape("Custom node type mismatch"),
      ),
      ((None, [2], re.escape("Expected None, got [2]."))),
  )
  def testFlattenUpToErrors(self, tree, xs, error):
    _, tree_def = tree_util.tree_flatten(tree)
    with self.assertRaisesRegex(ValueError, error):
      tree_def.flatten_up_to(xs)

  def testTreeMap(self):
    x = ((1, 2), (3, 4, 5))
    y = (([3], None), ({"foo": "bar"}, 7, [5, 6]))
    out = tree_util.tree_map(lambda *xs: tuple(xs), x, y)
    self.assertEqual(out, (((1, [3]), (2, None)),
                           ((3, {"foo": "bar"}), (4, 7), (5, [5, 6]))))

  def testTreeMapWithIsLeafArgument(self):
    x = ((1, 2), [3, 4, 5])
    y = (([3], None), ({"foo": "bar"}, 7, [5, 6]))
    out = tree_util.tree_map(lambda *xs: tuple(xs), x, y,
                             is_leaf=lambda n: isinstance(n, list))
    self.assertEqual(out, (((1, [3]), (2, None)),
                           (([3, 4, 5], ({"foo": "bar"}, 7, [5, 6])))))

  def testTreeReduceWithIsLeafArgument(self):
    out = tree_util.tree_reduce(lambda x, y: x + y, [(1, 2), [(3, 4), (5, 6)]],
                                is_leaf=lambda l: isinstance(l, tuple))
    self.assertEqual(out, (1, 2, 3, 4, 5, 6))

  def testTreeReduceAssociativeWithIsLeafArgument(self):
    out = tree_util.tree_reduce_associative(
        lambda x, y: x + y, [(1, 2), [(3, 4), (5, 6)]],
        is_leaf=lambda l: isinstance(l, tuple),
    )
    self.assertEqual(out, (1, 2, 3, 4, 5, 6))

  @parameterized.parameters(
      tree_util.tree_leaves,
      lambda tree, is_leaf: tree_util.tree_flatten(tree, is_leaf)[0])
  def testFlattenIsLeaf(self, leaf_fn):
    x = [(1, 2), (3, 4), (5, 6)]
    leaves = leaf_fn(x, is_leaf=lambda t: False)
    self.assertEqual(leaves, [1, 2, 3, 4, 5, 6])
    leaves = leaf_fn(x, is_leaf=lambda t: isinstance(t, tuple))
    self.assertEqual(leaves, x)
    leaves = leaf_fn(x, is_leaf=lambda t: isinstance(t, list))
    self.assertEqual(leaves, [x])
    leaves = leaf_fn(x, is_leaf=lambda t: True)
    self.assertEqual(leaves, [x])

    y = [[[(1,)], [[(2,)], {"a": (3,)}]]]
    leaves = leaf_fn(y, is_leaf=lambda t: isinstance(t, tuple))
    self.assertEqual(leaves, [(1,), (2,), (3,)])

  @parameterized.parameters(
      tree_util.tree_structure,
      lambda tree, is_leaf: tree_util.tree_flatten(tree, is_leaf)[1])
  def testStructureIsLeaf(self, structure_fn):
    x = [(1, 2), (3, 4), (5, 6)]
    treedef = structure_fn(x, is_leaf=lambda t: False)
    self.assertEqual(treedef.num_leaves, 6)
    treedef = structure_fn(x, is_leaf=lambda t: isinstance(t, tuple))
    self.assertEqual(treedef.num_leaves, 3)
    treedef = structure_fn(x, is_leaf=lambda t: isinstance(t, list))
    self.assertEqual(treedef.num_leaves, 1)
    treedef = structure_fn(x, is_leaf=lambda t: True)
    self.assertEqual(treedef.num_leaves, 1)

    y = [[[(1,)], [[(2,)], {"a": (3,)}]]]
    treedef = structure_fn(y, is_leaf=lambda t: isinstance(t, tuple))
    self.assertEqual(treedef.num_leaves, 3)

  @parameterized.parameters(*TREES)
  def testRoundtripIsLeaf(self, tree):
    xs, treedef = tree_util.tree_flatten(
        tree, is_leaf=lambda t: isinstance(t, tuple))
    recon_tree = tree_util.tree_unflatten(treedef, xs)
    self.assertEqual(recon_tree, tree)

  @parameterized.parameters(*TREES)
  def testAllLeavesWithTrees(self, tree):
    leaves = tree_util.tree_leaves(tree)
    self.assertTrue(tree_util.all_leaves(leaves))
    self.assertFalse(tree_util.all_leaves([tree]))

  @parameterized.parameters(*LEAVES)
  def testAllLeavesWithLeaves(self, leaf):
    self.assertTrue(tree_util.all_leaves([leaf]))

  @parameterized.parameters(*TREES)
  def testAllLeavesWithTreesAndCustomIsLeaf(self, tree):
    def is_leaf(t):
      return tree_util.all_leaves([t])
    self.assertFalse(tree_util.all_leaves([tree], is_leaf=is_leaf))

  @parameterized.parameters(*LEAVES)
  def testAllLeavesWithLeavesAndCustomIsLeaf(self, leaf):
    def is_leaf(t):
      return tree_util.all_leaves([t])
    self.assertTrue(tree_util.all_leaves([leaf], is_leaf=is_leaf))

  @parameterized.parameters(*TREES)
  def testCompose(self, tree):
    treedef = tree_util.tree_structure(tree)
    inner_treedef = tree_util.tree_structure(["*", "*", "*"])
    composed_treedef = treedef.compose(inner_treedef)
    expected_leaves = treedef.num_leaves * inner_treedef.num_leaves
    self.assertEqual(composed_treedef.num_leaves, expected_leaves)
    expected_nodes = ((treedef.num_nodes - treedef.num_leaves) +
                      (inner_treedef.num_nodes * treedef.num_leaves))
    self.assertEqual(composed_treedef.num_nodes, expected_nodes)
    leaves = [1] * expected_leaves
    composed = tree_util.tree_unflatten(composed_treedef, leaves)
    self.assertEqual(leaves, tree_util.tree_leaves(composed))

  @parameterized.parameters(*TREES)
  def testTranspose(self, tree):
    outer_treedef = tree_util.tree_structure(tree)
    def make_inner(x):
      return [x, x, x]
    inner_treedef = tree_util.tree_structure(make_inner(1))
    nested = tree_util.tree_map(make_inner, tree)
    actual = tree_util.tree_transpose(outer_treedef, inner_treedef, nested)
    self.assertEqual(actual, make_inner(tree))

  def testTransposeEmptyOuter(self):
    # Regression test for https://github.com/jax-ml/jax/issues/42956
    outer_treedef = tree_util.tree_structure([])
    inner_treedef = tree_util.tree_structure((0, 0))
    actual = tree_util.tree_transpose(outer_treedef, inner_treedef, [])
    self.assertEqual(actual, ([], []))
    self.assertIsNot(actual[0], actual[1])

    empty_inner = tree_util.tree_structure({})
    self.assertEqual(
        tree_util.tree_transpose(outer_treedef, empty_inner, []), {}
    )

    with self.assertRaisesRegex(
        ValueError, "Cannot infer inner_treedef when outer_treedef has no leaves"
    ):
      tree_util.tree_transpose(outer_treedef, None, [])

  @parameterized.parameters(*TREES)
  def testTransposeInferInnerTreedef(self, tree):
    if isinstance(tree, FlatCache):
      # The tree_map construction below fails for FlatCache, because
      # the cached metadata becomes out of sync.
      self.skipTest("Test does not work properly for FlatCache.")
    outer_treedef = tree_util.tree_structure(tree)
    if not outer_treedef.num_leaves:
      self.skipTest("Skipping empty tree")
    def make_inner(x):
      return [x, {'a': x}, (x,)]
    nested = tree_util.tree_map(make_inner, tree)
    actual = tree_util.tree_transpose(outer_treedef, None, nested)
    self.assertEqual(actual, make_inner(tree))

  def testTransposeMismatchOuter(self):
    tree = {"a": [1, 2], "b": [3, 4]}
    outer_treedef = tree_util.tree_structure({"a": 1, "b": 2, "c": 3})
    inner_treedef = tree_util.tree_structure([1, 2])
    with self.assertRaisesRegex(TypeError, "Mismatch"):
      tree_util.tree_transpose(outer_treedef, inner_treedef, tree)

  def testTransposeMismatchInner(self):
    tree = {"a": [1, 2], "b": [3, 4]}
    outer_treedef = tree_util.tree_structure({"a": 1, "b": 2})
    inner_treedef = tree_util.tree_structure([1, 2, 3])
    with self.assertRaisesRegex(TypeError, "Mismatch"):
      tree_util.tree_transpose(outer_treedef, inner_treedef, tree)

  def testTransposeWithCustomObject(self):
    outer_treedef = tree_util.tree_structure(FlatCache({"a": 1, "b": 2}))
    inner_treedef = tree_util.tree_structure([1, 2])
    expected = [FlatCache({"a": 3, "b": 5}), FlatCache({"a": 4, "b": 6})]
    actual = tree_util.tree_transpose(outer_treedef, inner_treedef,
                                      FlatCache({"a": [3, 4], "b": [5, 6]}))
    self.assertEqual(expected, actual)

  @parameterized.parameters(*TREES)
  def testBroadcast(self, tree):
    if isinstance(tree, FlatCache):
      # The tree_map construction below fails for FlatCache, because
      # the cached metadata becomes out of sync.
      self.skipTest("Test does not work properly for FlatCache.")
    def make_inner(x):
      return [x, x, x]
    nested = tree_util.tree_map(make_inner, tree)
    actual = tree_util.tree_broadcast(tree, nested)
    self.assertEqual(actual, nested)

    actual_flat = broadcast_flattened_prefix_with_treedef(
        *tree_util.tree_flatten(tree), tree_util.tree_structure(nested))
    actual = tree_util.tree_structure(nested).unflatten(actual_flat)
    self.assertEqual(actual, nested)

  def testBroadcastSimple(self):
    prefix = (1, 2, 3)
    full = (0, {'a': 0, 'b': 0}, (0, 0))
    actual = tree_util.tree_broadcast(prefix, full)
    expected = (1, {'a': 2, 'b': 2}, (3, 3))
    self.assertEqual(actual, expected)

  def testBroadcastError(self):
    prefix = (1, 2, 3)
    full = (0, {'a': 0, 'b': 0})
    with self.assertRaisesRegex(ValueError, "pytree structure error"):
      tree_util.tree_broadcast(prefix, full)
    with self.assertRaises(Exception):
      broadcast_flattened_prefix_with_treedef(
          *tree_util.tree_flatten(prefix), tree_util.tree_structure(full))
    prefix = (1, 2)
    full = (0, {'a': 0, 'b': 0}, (0, 0))
    with self.assertRaisesRegex(ValueError, "pytree structure error"):
      tree_util.tree_broadcast(prefix, full)
    with self.assertRaises(Exception):
      broadcast_flattened_prefix_with_treedef(
          *tree_util.tree_flatten(prefix), tree_util.tree_structure(full))
    prefix = (1, {'a': 0})
    full = (0, {'a': 0, 'b': 0})
    with self.assertRaisesRegex(ValueError, "pytree structure error"):
      tree_util.tree_broadcast(prefix, full)
    with self.assertRaises(Exception):
      broadcast_flattened_prefix_with_treedef(
          *tree_util.tree_flatten(prefix), tree_util.tree_structure(full))

  @parameterized.parameters([(*t, s) for t, s in zip(TREES, TREE_STRINGS)])
  def testStringRepresentation(self, tree, correct_string):
    """Checks that the string representation of a tree works."""
    treedef = tree_util.tree_structure(tree)
    self.assertRegex(str(treedef), correct_string)

  def testTreeDefWithEmptyDictStringRepresentation(self):
    self.assertEqual(str(tree_util.tree_structure({})), "PyTreeDef({})")

  @parameterized.parameters(*TREES)
  def testPickleRoundTrip(self, tree):
    leaves, treedef = tree_util.tree_flatten(tree)
    treedef_restored = pickle.loads(pickle.dumps(treedef))
    self.assertEqual(treedef, treedef_restored)
    reconstituted = treedef_restored.unflatten(leaves)
    self.assertEqual(tree, reconstituted)

  def testDictKeysSortable(self):
    d = {"a": 1, 2: "b"}
    with self.assertRaisesRegex(
        (TypeError, ValueError),
        "('<' not supported|Comparator raised exception).*"):
      _, _ = tree_util.tree_flatten(d)

  def testFlattenDictKeyOrder(self):
    d = {"b": 2, "a": 1, "c": {"b": 2, "a": 1}}
    leaves, treedef = tree_util.tree_flatten(d)
    self.assertEqual(leaves, [1, 2, 1, 2])
    self.assertEqual(
        str(treedef), "PyTreeDef({'a': *, 'b': *, 'c': {'a': *, 'b': *}})"
    )
    restored_d = tree_util.tree_unflatten(treedef, leaves)
    self.assertEqual(list(restored_d.keys()), ["a", "b", "c"])

  def testFlattenDefaultDictKeyOrder(self):
    d = collections.defaultdict(int,
                                {"b": 2, "a": 1, "c": {"b": 2, "a": 1}})
    leaves, treedef = tree_util.tree_flatten(d)
    self.assertEqual(leaves, [1, 2, 1, 2])
    restored_d = tree_util.tree_unflatten(treedef, leaves)
    self.assertEqual(list(restored_d.keys()), ["a", "b", "c"])

  def testWalk(self):
    d = {"b": 2, "a": 1, "c": {"b": 2, "a": 1}}
    leaves, treedef = tree_util.tree_flatten(d)

    nodes_visited = []
    node_data_visited = []
    leaves_visited = []

    def f_node(node, node_data):
      nodes_visited.append(node)
      node_data_visited.append(node_data)

    def f_leaf(leaf):
      leaves_visited.append(leaf)

    treedef.walk(f_node, f_leaf, leaves)
    self.assertEqual(leaves_visited, [1, 2, 1, 2])
    self.assertEqual(nodes_visited, [(None, None), (None, None, None)])
    self.assertEqual(node_data_visited, [["a", "b"], ["a", "b", "c"]])

  @parameterized.parameters(*(TREES_WITH_KEYPATH + LEAVES))
  def testRoundtripWithPath(self, inputs):
    key_leaves, treedef = tree_util.tree_flatten_with_path(inputs)
    actual = tree_util.tree_unflatten(treedef, [leaf for _, leaf in key_leaves])
    self.assertEqual(actual, inputs)

  def testTreeMapWithPath(self):
    tree = [{i: i for i in range(10)}]
    all_zeros = tree_util.tree_map_with_path(
        lambda kp, val: val - kp[1].key + kp[0].idx, tree
    )
    self.assertEqual(all_zeros, [{i: 0 for i in range(10)}])

  def testTreeMapWithPathMultipleTrees(self):
    tree1 = [AnObject2(x=12,
                       y={'cin': [1, 4, 10], 'bar': None},
                       z='constantdef'),
              5]
    tree2 = [AnObject2(x=2,
                       y={'cin': [2, 2, 2], 'bar': None},
                       z='constantdef'),
              2]
    from_two_trees = tree_util.tree_map_with_path(
        lambda kp, a, b: a + b, tree1, tree2
    )
    from_one_tree = tree_util.tree_map(lambda a: a + 2, tree1)
    self.assertEqual(from_two_trees, from_one_tree)

  def testTreeLeavesWithPath(self):
    tree = [{i: i for i in range(10)}]
    actual = tree_util.tree_leaves_with_path(tree)
    expected = [((tree_util.SequenceKey(0), tree_util.DictKey(i)), i)
                for i in range(10)]
    self.assertEqual(actual, expected)

  def testKeyStr(self):
    tree1 = [ATuple(12, {'cin': [1, 4, 10], 'bar': None}), jnp.arange(5)]
    flattened, _ = tree_util.tree_flatten_with_path(tree1)
    strs = [f"{tree_util.keystr(kp)}: {x}" for kp, x in flattened]
    self.assertEqual(
        strs,
        [
            "[0].foo: 12",
            "[0].bar['cin'][0]: 1",
            "[0].bar['cin'][1]: 4",
            "[0].bar['cin'][2]: 10",
            "[1]: [0 1 2 3 4]",
        ],
    )

    strs = [f"{tree_util.keystr(kp, simple=True, separator='/')}: {x}"
            for kp, x in flattened]
    self.assertEqual(
        strs,
        [
            "0/foo: 12",
            "0/bar/cin/0: 1",
            "0/bar/cin/1: 4",
            "0/bar/cin/2: 10",
            "1: [0 1 2 3 4]",
        ],
    )

  def testTreeMapWithPathWithIsLeafArgument(self):
    x = ((1, 2), [3, 4, 5])
    y = (([3], jnp.array(0)), ([0], 7, [5, 6]))
    out = tree_util.tree_map_with_path(
        lambda kp, *xs: (kp[0].idx, *xs), x, y,
        is_leaf=lambda _, n: isinstance(n, list), is_leaf_takes_path=True)
    self.assertEqual(out, (((0, 1, [3]),
                            (0, 2, jnp.array(0))),
                           (1, [3, 4, 5], ([0], 7, [5, 6]))))

  def testFlattenWithPathWithIsLeafArgument(self):
    def is_empty(x):
      try:
        children, _ = tree_util.flatten_one_level(x)
      except ValueError:
        return True  # Cannot flatten x; means it must be a leaf
      return len(children) == 0

    EmptyTuple = collections.namedtuple("EmptyTuple", ())
    tree1 = {'a': 1,
             'sub': [jnp.array((1, 2)), ATuple(foo=(), bar=[None])],
             'obj': AnObject2(x=EmptyTuple(), y=0, z='constantdef')}

    is_empty_new = lambda kp, x: is_empty(x)
    flattened, _ = tree_util.tree_flatten_with_path(
        tree1, is_empty_new, is_leaf_takes_path=True
    )
    strs = [f"{tree_util.keystr(kp)}: {x}" for kp, x in flattened]
    self.assertEqual(
        strs,
        [
            "['a']: 1",
            "['obj']x: EmptyTuple()",
            "['obj']y: 0",
            "['sub'][0]: [1 2]",
            "['sub'][1].foo: ()",
            "['sub'][1].bar[0]: None",
        ],
    )

  def testTreeFlattenWithPathWithIsLeafWithPathArgument(self):
    x = ((1, 2), [3, {4: 4, 5: 5}])
    check_max_depth = lambda kp, _: len(kp) >= 2
    flattened, _ = tree_util.tree_flatten_with_path(
        x, is_leaf=check_max_depth, is_leaf_takes_path=True
    )
    self.assertEqual(
        flattened,
        [
            ((SequenceKey(0), SequenceKey(0),), 1),
            ((SequenceKey(0), SequenceKey(1),), 2),
            ((SequenceKey(1), SequenceKey(0),), 3),
            ((SequenceKey(1), SequenceKey(1)), {4: 4, 5: 5}),
        ],
    )

  def testTreeMapWithPathWithIsLeafWithPathArgument(self):
    x = ((1, 2), [3, 4, 5])
    y = (([3], jnp.array(0)), ([0], 7, [5, 6]))
    out = tree_util.tree_map_with_path(
        lambda kp, *xs: (kp[0].idx, *xs), x, y,
        is_leaf=lambda kp, n: isinstance(n, list), is_leaf_takes_path=True)
    self.assertEqual(out, (((0, 1, [3]),
                            (0, 2, jnp.array(0))),
                           (1, [3, 4, 5], ([0], 7, [5, 6]))))

  def testTreeFlattenWithPathBuiltin(self):
    x = (1, {"a": 2, "b": 3})
    flattened = tree_util.tree_flatten_with_path(x)
    _, tdef = tree_util.tree_flatten(x)
    self.assertEqual(
        flattened[0],
        [
            ((SequenceKey(0),), 1),
            ((SequenceKey(1), DictKey("a")), 2),
            ((SequenceKey(1), DictKey("b")), 3),
        ],
    )
    self.assertEqual(flattened[1], tdef)

  def testTreeFlattenWithPathCustom(self):
    x = [
        AnObject2(
            x=12,
            y={"foo": SpecialWithKeys(x=2, y=3), "bar": None},
            z="constantdef",
        ),
        5,
    ]
    flattened, _ = tree_util.tree_flatten_with_path(x)
    self.assertEqual(
        flattened,
        [
            ((SequenceKey(0), "x"), 12),
            ((SequenceKey(0), "y", DictKey("foo"), GetAttrKey("x")), 2),
            ((SequenceKey(0), "y", DictKey("foo"), GetAttrKey("y")), 3),
            ((SequenceKey(1),), 5),
        ],
    )

  def testFlattenWithPathDefaultDict(self):
    d = collections.defaultdict(int, {"b": 2, "a": 1, "c": {"b": 2, "a": 1}})
    leaves, treedef = tree_util.tree_flatten_with_path(d)
    self.assertEqual(
        leaves,
        [
            ((DictKey("a"),), 1),
            ((DictKey("b"),), 2),
            ((DictKey("c"), DictKey("a")), 1),
            ((DictKey("c"), DictKey("b")), 2),
        ],
    )
    restored_d = tree_util.tree_unflatten(treedef, [l for _, l in leaves])
    self.assertEqual(list(restored_d.keys()), ["a", "b", "c"])
    _, from_flatten = tree_util.tree_flatten(d)
    self.assertEqual(treedef, from_flatten)

  def testFlattenWithPathOrderedDict(self):
    d = collections.OrderedDict({"b": 2, "a": 1, "c": {"b": 2, "a": 1}})
    leaves, treedef = tree_util.tree_flatten_with_path(d)
    self.assertEqual(
        leaves,
        [
            ((DictKey("b"),), 2),
            ((DictKey("a"),), 1),
            ((DictKey("c"), DictKey("a")), 1),
            ((DictKey("c"), DictKey("b")), 2),
        ],
    )
    restored_d = tree_util.tree_unflatten(treedef, [l for _, l in leaves])
    self.assertEqual(list(restored_d.keys()), ["b", "a", "c"])
    _, from_flatten = tree_util.tree_flatten(d)
    self.assertEqual(treedef, from_flatten)

  def testFlattenOneLevel(self):
    EmptyTuple = collections.namedtuple("EmptyTuple", ())
    tree1 = {'a': 1,
             'sub': [jnp.array((1, 2)), ATuple(foo=(), bar=[None])],
             'obj': AnObject2(x=EmptyTuple(), y=0, z='constantdef')}
    self.assertEqual(tree_util.flatten_one_level(tree1["sub"])[0],
                     tree1["sub"])
    self.assertEqual(tree_util.flatten_one_level(tree1["sub"][1])[0],
                     [(), [None]])
    self.assertEqual(tree_util.flatten_one_level(tree1["obj"])[0],
                     [EmptyTuple(), 0])
    with self.assertRaisesRegex(ValueError, "can't tree-flatten type"):
      tree_util.flatten_one_level(1)
    with self.assertRaisesRegex(ValueError, "can't tree-flatten type"):
      tree_util.flatten_one_level(jnp.array((1, 2)))

  def testFlattenOneLevelWithKeys(self):
    EmptyTuple = collections.namedtuple("EmptyTuple", ())
    tree1 = {'a': 1,
             'sub': [jnp.array((1, 2)), ATuple(foo=(), bar=[None])],
             'obj': AnObject2(x=EmptyTuple(), y=0, z='constantdef')}

    # Dict
    children, meta = tree_util.flatten_one_level_with_keys(tree1)
    self.assertEqual(list(children), [(DictKey('a'), 1),
                                       (DictKey('obj'), tree1['obj']),
                                       (DictKey('sub'), tree1['sub'])])
    self.assertEqual(meta, ('a', 'obj', 'sub'))

    # List
    children, meta = tree_util.flatten_one_level_with_keys(tree1["sub"])
    self.assertEqual(list(children), [(SequenceKey(0), tree1["sub"][0]),
                                       (SequenceKey(1), tree1["sub"][1])])
    self.assertIsNone(meta)

    children, meta = tree_util.flatten_one_level_with_keys(tree1["sub"][1])
    self.assertEqual(list(children), [(GetAttrKey("foo"), ()),
                                      (GetAttrKey("bar"), [None])])
    self.assertEqual(meta, ATuple)

    # Custom object with keys
    children, meta = tree_util.flatten_one_level_with_keys(tree1["obj"])
    self.assertEqual(list(children), [("x", EmptyTuple()), ("y", 0)])
    self.assertEqual(meta, 'constantdef')

    with self.assertRaisesRegex(ValueError, "can't tree-flatten type"):
      tree_util.flatten_one_level_with_keys(1)

  def testOptionalFlatten(self):
    @tree_util.register_pytree_with_keys_class
    class FooClass:
      def __init__(self, x, y):
        self.x = x
        self.y = y
      def tree_flatten(self):
        return ((self.x, self.y), 'treedef')
      def tree_flatten_with_keys(self):
        return (((tree_util.GetAttrKey('x'), self.x),
                 (tree_util.GetAttrKey('x'), self.y)), 'treedef')
      @classmethod
      def tree_unflatten(cls, _, children):
        return cls(*children)

    tree = FooClass(x=1, y=2)
    self.assertEqual(
        str(tree_util.tree_flatten(tree)[1]),
        "PyTreeDef(CustomNode(FooClass[treedef], [*, *]))",
    )
    self.assertEqual(
        str(tree_util.tree_flatten_with_path(tree)[1]),
        "PyTreeDef(CustomNode(FooClass[treedef], [*, *]))",
    )
    self.assertEqual(tree_util.tree_flatten(tree)[0],
                     [l for _, l in tree_util.tree_flatten_with_path(tree)[0]])

  def testPyTreeWithoutKeysIsntTreatedAsLeaf(self):
    leaves, _ = tree_util.tree_flatten_with_path(Special([1, 2], [3, 4]))
    self.assertLen(leaves, 4)

  def testNamedTupleRegisteredWithoutKeysIsntTreatedAsLeaf(self):
    leaves, _ = tree_util.tree_flatten_with_path(ATuple2(1, 'hi'))
    self.assertLen(leaves, 1)

  def testFromNodeDataAndChildren(self):
    leaf_td = tree_util.tree_structure(0)

    # 1. @register_dataclass with list aux_data (e.g. from json.loads).
    @tree_util.register_dataclass
    @dataclasses.dataclass
    class DataNode:
      x: int
      y: int
      tag: str = jax.tree.static()

    dc = DataNode(x=10, y=20, tag="meta")
    children, aux = tree_util.flatten_one_level(dc)
    json_aux = json.loads(json.dumps(aux))
    self.assertIsInstance(json_aux, list)
    dc_td = tree_util.PyTreeDef.from_node_data_and_children(
        tree_util.default_registry,
        (DataNode, json_aux),
        [leaf_td] * len(children),
    )
    self.assertEqual(dc_td, tree_util.tree_structure(dc))
    self.assertEqual(dc_td.unflatten(children), dc)

    # 2. NamedTuple subclass explicitly registered via register_pytree_node.
    nt_custom = ATuple2(1, "hi")
    nt_children, nt_aux = tree_util.flatten_one_level(nt_custom)
    nt_custom_td = tree_util.PyTreeDef.from_node_data_and_children(
        tree_util.default_registry,
        (ATuple2, nt_aux),
        [leaf_td] * len(nt_children),
    )
    self.assertEqual(nt_custom_td, tree_util.tree_structure(nt_custom))
    self.assertEqual(nt_custom_td.unflatten(nt_children), nt_custom)

    # 3. Plain unregistered NamedTuple (aux_data=None).
    nt_plain = ATuple(3, 4)
    nt_plain_td = tree_util.PyTreeDef.from_node_data_and_children(
        tree_util.default_registry,
        (ATuple, None),
        [leaf_td, leaf_td],
    )
    self.assertEqual(nt_plain_td, tree_util.tree_structure(nt_plain))
    self.assertEqual(nt_plain_td.unflatten([3, 4]), nt_plain)

    # 4. @register_static.
    @tree_util.register_static
    @dataclasses.dataclass(frozen=True)
    class StaticCfg:
      name: str

    cfg = StaticCfg("v1")
    cfg_td = tree_util.PyTreeDef.from_node_data_and_children(
        tree_util.default_registry, (StaticCfg, cfg), ()
    )
    self.assertEqual(cfg_td, tree_util.tree_structure(cfg))
    self.assertEqual(cfg_td.unflatten(()), cfg)

    # 5. Unregistered class raises ValueError.
    class Unregistered:
      pass

    with self.assertRaisesRegex(ValueError, "Could not find type"):
      tree_util.PyTreeDef.from_node_data_and_children(
          tree_util.default_registry, (Unregistered, None), ()
      )

  def testBadFlattenNonTuple(self):
    t = BadFlattenNonTuple(3, 4)
    with self.assertRaisesRegex(
        ValueError,
        "The to_iterable function for a custom PyTree node should return a"
        r" \(children, aux_data\) tuple, got 'hello'",
    ):
      tree_util.tree_flatten(t)

  def testBadFlattenBadArityTuple(self):
    t = BadFlattenBadArityTuple(3, 4)
    with self.assertRaisesRegex(
        ValueError,
        "The to_iterable function for a custom PyTree node should return a"
        r" \(children, aux_data\) tuple, got \(2, 3, 4\)",
    ):
      tree_util.tree_flatten(t)

  def testBadFlattenNonIterableLeaves(self):
    t = BadFlattenNonIterableLeaves(3, 4)
    with self.assertRaisesRegex(
        ValueError,
        "The to_iterable function for a custom PyTree node should return a"
        r" \(children, aux_data\) tuple where 'children' is iterable, got "
        r"\(7, 7\)",
    ):
      tree_util.tree_flatten(t)


class TreeKeyTest(absltest.TestCase):

  def testBasic(self):
    def assert_equal_and_hash_equal(a, b):
      self.assertEqual(a, b)
      self.assertEqual(hash(a), hash(b))

    key = SequenceKey(idx=1)
    self.assertEqual(str(key), "[1]")
    self.assertEqual(key.idx, 1)
    assert_equal_and_hash_equal(key, SequenceKey(1))

    class DictKeyEntry(Hashable):

      def __init__(self, s: str):
        self.s = s

      def __hash__(self):
        return hash(self.s)

      def __eq__(self, other):
        return self.s == other.s

    key = DictKey(key="foo")
    self.assertEqual(str(key), "['foo']")
    self.assertEqual(key.key, "foo")
    assert_equal_and_hash_equal(key, DictKey("foo"))
    assert_equal_and_hash_equal(
        DictKey(DictKeyEntry("foo")), DictKey(DictKeyEntry("foo"))
    )

    key = GetAttrKey(name="bar")
    self.assertEqual(str(key), ".bar")
    self.assertEqual(key.name, "bar")
    assert_equal_and_hash_equal(key, GetAttrKey("bar"))

    key = FlattenedIndexKey(1)
    self.assertEqual(str(key), "[<flat index 1>]")
    self.assertEqual(key.key, 1)
    assert_equal_and_hash_equal(key, FlattenedIndexKey(1))
    self.assertNotEqual(hash(key), hash(SequenceKey(1)))

  def testPatternMatching(self):
    keys = [
        SequenceKey(1),
        DictKey("foo"),
        GetAttrKey("bar"),
        FlattenedIndexKey(1),
    ]
    for key in keys:
      match key:
        case jax.tree_util.SequenceKey(idx=idx):
          self.assertEqual(idx, 1)
        case jax.tree_util.DictKey(key=key):
          self.assertEqual(key, "foo")
        case jax.tree_util.GetAttrKey(name=name):
          self.assertEqual(name, "bar")
        case jax.tree_util.FlattenedIndexKey(key=idx_key):
          self.assertEqual(idx_key, 1)
        case _:
          raise ValueError(f"key not matched: {key}")
    match [
        DictKey("foo"),
    ]:
      case [DictKey("foo"), *_]:
        pass
      case _:
        raise ValueError(f"keys are not matched: {keys}")

  def testPickle(self):
    keys = [
        SequenceKey(1),
        DictKey("foo"),
        GetAttrKey("bar"),
        FlattenedIndexKey(1),
    ]
    for key in keys:
      unpickled = pickle.loads(pickle.dumps(key))
      self.assertEqual(key, unpickled)

  def testEqualityErrorWithArrayAsStaticArg(self):
    # Regression test for https://github.com/jax-ml/jax/issues/28659
    @tree_util.register_dataclass
    @dataclasses.dataclass
    class Tree:
      x : jnp.ndarray = dataclasses.field(metadata={'static': True})

    f = jax.jit(lambda x: x)

    msg = "Exception raised while checking equality of metadata fields of pytree."

    # First call succeeds, because there is no equality check.
    f(Tree(jnp.arange(4)))

    # Second fall fails, because arrays are marked static and compared for equality.
    with self.assertRaisesRegex(ValueError, msg):
      f(Tree(jnp.arange(4)))

  def testEqualityErrorNamesOffendingType(self):
    # Regression test for https://github.com/jax-ml/jax/issues/13027
    a = ArrayMetadataBox(jnp.arange(3))
    b = ArrayMetadataBox(jnp.arange(3))
    _, treedef_a = tree_util.tree_flatten(a)
    _, treedef_b = tree_util.tree_flatten(b)

    # hash succeeds despite unhashable metadata (metadata isn't actually
    # hashed); the error only appears once equality is checked.
    hash(treedef_a)
    hash(treedef_b)

    with self.assertRaisesRegex(ValueError, "ArrayMetadataBox"):
      treedef_a == treedef_b

    # The same error, reached through jax.jit's dispatch cache, should also
    # name the offending type.
    f = jax.jit(lambda x: x)
    f(a)
    with self.assertRaisesRegex(ValueError, "ArrayMetadataBox"):
      f(b)


class StaticTest(parameterized.TestCase):

  @parameterized.parameters(
      (StaticInt(2),),
      (StaticTuple((2, None)),),
      (StaticDict(foo=2),),
  )
  def test_trace_just_once_with_same_static(self, y):
    num_called = 0

    @jax.jit
    def fn(x: int, static_y: StaticInt):
      nonlocal num_called
      num_called += 1
      unstatic_y = type(static_y).__base__(static_y)
      [y] = tree_util.tree_leaves(unstatic_y)
      return x + y

    fn(1, y)
    fn(3, y)
    self.assertEqual(num_called, 1)

  def test_name(self):
    self.assertEqual(StaticInt.__name__, "StaticInt")
    self.assertEqual(BlackBox.__name__, "BlackBox")

  @parameterized.parameters(
      (StaticInt(2), StaticInt(4)),
      (StaticTuple((2, None)), StaticTuple((4, None))),
      (StaticDict(foo=2), StaticDict(foo=4)),
  )
  def test_trace_twice_with_different_static(self, y1, y2):
    num_called = 0

    @jax.jit
    def fn(x: int, static_y: StaticInt):
      nonlocal num_called
      num_called += 1
      unstatic_y = type(static_y).__base__(static_y)
      [y] = tree_util.tree_leaves(unstatic_y)
      return x + y

    fn(1, y1)
    fn(3, y2)
    self.assertEqual(num_called, 2)

  def test_trace_just_once_if_static_looks_constant(self):
    num_called = 0

    @jax.jit
    def fn(x: int, static_y: BlackBox):
      nonlocal num_called
      num_called += 1
      return x + static_y.value

    self.assertEqual(fn(1, BlackBox(2)), 3)
    self.assertEqual(fn(3, BlackBox(1)), 5)
    self.assertEqual(num_called, 1)

  def test_serialize_treedef(self):
    tree_structure = jax.tree_util.tree_structure([1, [2], (3,), {'a': 4, 'b': 5}])
    serialized = tree_structure.serialize_using_proto()
    new_structure = jax.tree_util.PyTreeDef.deserialize_using_proto(
      jax.tree_util.default_registry,
      serialized
    )
    self.assertEqual(tree_structure, new_structure)

  def test_deserialize_malformed_treedef(self):
    # A single list node claiming a child that no earlier node supplies.
    # This used to segfault rather than raise.
    with self.assertRaisesRegex(ValueError, "Malformed PyTreeDef"):
      jax.tree_util.PyTreeDef.deserialize_using_proto(
        jax.tree_util.default_registry,
        bytes.fromhex("0a0408011002")
      )

  def test_unpickle_malformed_treedef(self):
    registry = jax.tree_util.default_registry

    def unpickle_treedef(state):
      t = jax.tree_util.PyTreeDef.__new__(jax.tree_util.PyTreeDef)
      t.__setstate__(state)
      return t

    # Failing mid-traversal after >1 nodes used to leak the partially
    # constructed PyTreeDef under LeakSanitizer.
    with self.assertRaises(RuntimeError):
      unpickle_treedef((
          registry,
          [
              (0, 0, None, None, 1, 1),
              (0, 0, None, None, 1, 1),
              (0,),
          ],
      ))

    @dataclasses.dataclass
    class DcNode:
      x: int
      tag: int = 0

    tree_util.register_dataclass(DcNode, data_fields=["x"], meta_fields=["tag"])

    malformed_traversals = [
        [(99, 0, None, None, 0, 1)],  # invalid PyTreeKind
        [(0, -1, None, None, 1, 1)],  # negative arity
        [(0, 0, None, None, 1, 1), (0, 0, None, None, 1, 1)],  # forest
        [(2, 1, None, None, 0, 1)],  # arity exceeds preceding subtrees
        # Inconsistent num_nodes used to abort/segfault in Children().
        [(0, 0, None, None, 1, -1), (2, 1, None, None, 1, 2)],
        # Dict arity mismatch with sorted_dict_keys length used to abort in
        # MakeNode().
        [(0, 0, None, None, 1, 1), (5, 1, [], None, 1, 2)],
        # Registration kind mismatch (kCustom pointing at non-kCustom, and
        # kDataclass pointing at kCustom).
        [(6, 0, None, tuple, 0, 1)],
        [(0, 0, None, None, 1, 1), (7, 1, (1,), ATuple2, 1, 2)],
        # kDataclass arity / meta_fields tuple mismatches.
        [(7, 0, (7,), DcNode, 0, 1)],
        [(0, 0, None, None, 1, 1), (7, 1, (), DcNode, 1, 2)],
        [(0, 0, None, None, 1, 1), (7, 1, None, DcNode, 1, 2)],
    ]
    for traversal in malformed_traversals:
      with self.assertRaises(ValueError):
        unpickle_treedef((registry, traversal))

  def test_compare_pytreedef_with_registries(self):
    class MyCustomType:
      def __init__(self, x):
        self.x = x

    tree_util.register_pytree_node(
        MyCustomType,
        lambda o: ((o.x,), None),
        lambda _, xs: MyCustomType(xs[0])
    )

    obj = MyCustomType(1)

    leaves1, treedef1 = default_registry.flatten(obj)
    leaves2, treedef2 = dispatch_registry.flatten(obj)

    self.assertEqual(treedef1, treedef2)
    self.assertEqual(leaves1, leaves2)

class RavelUtilTest(jtu.JaxTestCase):

  def testFloats(self):
    tree = [
        jnp.array([3.0], jnp.float32),
        jnp.array([[1.0, 2.0], [3.0, 4.0]], jnp.float32),
    ]
    raveled, unravel = flatten_util.ravel_pytree(tree)
    self.assertEqual(raveled.dtype, jnp.float32)
    tree_ = unravel(raveled)
    self.assertAllClose(tree, tree_, atol=0., rtol=0.)

  def testInts(self):
    tree = [jnp.array([3], jnp.int32),
            jnp.array([[1, 2], [3, 4]], jnp.int32)]
    raveled, unravel = flatten_util.ravel_pytree(tree)
    self.assertEqual(raveled.dtype, jnp.int32)
    tree_ = unravel(raveled)
    self.assertAllClose(tree, tree_, atol=0., rtol=0.)

  @jax.numpy_dtype_promotion('standard')  # Explicitly exercises implicit dtype promotion.
  def testMixedFloatInt(self):
    tree = [jnp.array([3], jnp.int32),
            jnp.array([[1., 2.], [3., 4.]], jnp.float32)]
    raveled, unravel = flatten_util.ravel_pytree(tree)
    self.assertEqual(raveled.dtype, jnp.promote_types(jnp.float32, jnp.int32))
    tree_ = unravel(raveled)
    self.assertAllClose(tree, tree_, atol=0., rtol=0.)

  @jax.numpy_dtype_promotion('standard')  # Explicitly exercises implicit dtype promotion.
  def testMixedIntBool(self):
    tree = [jnp.array([0], jnp.bool_),
            jnp.array([[1, 2], [3, 4]], jnp.int32)]
    raveled, unravel = flatten_util.ravel_pytree(tree)
    self.assertEqual(raveled.dtype, jnp.promote_types(jnp.bool_, jnp.int32))
    tree_ = unravel(raveled)
    self.assertAllClose(tree, tree_, atol=0., rtol=0.)

  @jax.numpy_dtype_promotion('standard')  # Explicitly exercises implicit dtype promotion.
  def testMixedFloatComplex(self):
    tree = [jnp.array([1.], jnp.float32),
            jnp.array([[1, 2 + 3j], [3, 4]], jnp.complex64)]
    raveled, unravel = flatten_util.ravel_pytree(tree)
    self.assertEqual(raveled.dtype, jnp.promote_types(jnp.float32, jnp.complex64))
    tree_ = unravel(raveled)
    self.assertAllClose(tree, tree_, atol=0., rtol=0.)

  def testEmpty(self):
    tree = []
    raveled, unravel = flatten_util.ravel_pytree(tree)
    self.assertEqual(raveled.dtype, jnp.float32)  # convention
    tree_ = unravel(raveled)
    self.assertAllClose(tree, tree_, atol=0., rtol=0.)

  def testDtypePolymorphicUnravel(self):
    # https://github.com/jax-ml/jax/issues/7809
    x = jnp.arange(10, dtype=jnp.float32)
    x_flat, unravel = flatten_util.ravel_pytree(x)
    y = x_flat < 5.3
    x_ = unravel(y)
    self.assertEqual(x_.dtype, y.dtype)

  @jax.numpy_dtype_promotion('standard')  # Explicitly exercises implicit dtype promotion.
  def testDtypeMonomorphicUnravel(self):
    # https://github.com/jax-ml/jax/issues/7809
    x1 = jnp.arange(10, dtype=jnp.float32)
    x2 = jnp.arange(10, dtype=jnp.int32)
    x_flat, unravel = flatten_util.ravel_pytree((x1, x2))
    y = x_flat < 5.3
    with self.assertRaisesRegex(TypeError, 'but expected dtype'):
      _ = unravel(y)

  def test_no_recompile(self):
    x1 = jnp.array([1, 2])
    x2 = jnp.array([3, 4])
    x_flat1, unravel1 = flatten_util.ravel_pytree((x1, x2))
    x_flat2, unravel2 = flatten_util.ravel_pytree((x1, x2))
    num_traces = 0

    def run(flat, unravel):
      nonlocal num_traces
      num_traces += 1
      flat = flat + 1
      return unravel(flat)

    run = jax.jit(run, static_argnums=1)

    run(x_flat1, unravel1)
    run(x_flat2, unravel2)
    self.assertEqual(num_traces, 1)


class TreePrefixErrorsTest(jtu.JaxTestCase):

  def test_different_types(self):
    e, = prefix_errors((1, 2), [1, 2])
    expected = ("pytree structure error: different types at key path\n"
                "    in_axes")
    with self.assertRaisesRegex(ValueError, expected):
      raise e('in_axes')

  def test_different_types_nested(self):
    e, = prefix_errors(((1,), (2,)), ([3], (4,)))
    expected = ("pytree structure error: different types at key path\n"
                r"    in_axes\[0\]")
    with self.assertRaisesRegex(ValueError, expected):
      raise e('in_axes')

  def test_different_types_multiple(self):
    e1, e2 = prefix_errors(((1,), (2,)), ([3], [4]))
    expected = ("pytree structure error: different types at key path\n"
                r"    in_axes\[0\]")
    with self.assertRaisesRegex(ValueError, expected):
      raise e1('in_axes')
    expected = ("pytree structure error: different types at key path\n"
                r"    in_axes\[1\]")
    with self.assertRaisesRegex(ValueError, expected):
      raise e2('in_axes')

  def test_different_num_children_tuple(self):
    e, = prefix_errors((1,), (2, 3))
    expected = ("pytree structure error: different lengths of tuple "
                "at key path\n"
                "    in_axes")
    with self.assertRaisesRegex(ValueError, expected):
      raise e('in_axes')

  def test_different_num_children_list(self):
    e, = prefix_errors([1], [2, 3])
    expected = ("pytree structure error: different lengths of list "
                "at key path\n"
                "    in_axes")
    with self.assertRaisesRegex(ValueError, expected):
      raise e('in_axes')


  def test_different_num_children_generic(self):
    e, = prefix_errors({'hi': 1}, {'hi': 2, 'bye': 3})
    expected = ("pytree structure error: different numbers of pytree children "
                "at key path\n"
                "    in_axes")
    with self.assertRaisesRegex(ValueError, expected):
      raise e('in_axes')

  def test_different_num_children_nested(self):
    e, = prefix_errors([[1]], [[2, 3]])
    expected = ("pytree structure error: different lengths of list "
                "at key path\n"
                r"    in_axes\[0\]")
    with self.assertRaisesRegex(ValueError, expected):
      raise e('in_axes')

  def test_different_num_children_multiple(self):
    e1, e2 = prefix_errors([[1], [2]], [[3, 4], [5, 6]])
    expected = ("pytree structure error: different lengths of list "
                "at key path\n"
                r"    in_axes\[0\]")
    with self.assertRaisesRegex(ValueError, expected):
      raise e1('in_axes')
    expected = ("pytree structure error: different lengths of list "
                "at key path\n"
                r"    in_axes\[1\]")
    with self.assertRaisesRegex(ValueError, expected):
      raise e2('in_axes')

  def test_different_num_children_print_key_diff(self):
    e, = prefix_errors({'a': 1}, {'a': 2, 'b': 3})
    expected = ("so the symmetric difference on key sets is\n"
                r"    \['b'\]")
    with self.assertRaisesRegex(ValueError, expected):
      raise e('in_axes')

  def test_different_num_children_custom_node_with_keys(self):
    # https://github.com/jax-ml/jax/issues/25659
    @tree_util.register_pytree_with_keys_class
    class Foo:
      def __init__(self, fields):
        self.fields = dict(fields)

      def tree_flatten_with_keys(self):
        return ([(tree_util.GetAttrKey(k), v) for k, v in self.fields.items()],
                tuple(self.fields))

      @classmethod
      def tree_unflatten(cls, keys, children):
        return cls(zip(keys, children))

    e, = prefix_errors(Foo({'a': 1}), Foo({'a': 2, 'b': 3}))
    expected = ("(?s)pytree structure error: different numbers of pytree "
                "children at key path\n"
                "    in_axes\n"
                ".*so the symmetric difference on key sets is\n"
                r"    \.b")
    with self.assertRaisesRegex(ValueError, expected):
      raise e('in_axes')

  def test_different_metadata(self):
    e, = prefix_errors({1: 2}, {3: 4})
    expected = ("pytree structure error: different pytree metadata "
                "at key path\n"
                "    in_axes")
    with self.assertRaisesRegex(ValueError, expected):
      raise e('in_axes')

  def test_different_metadata_nested(self):
    e, = prefix_errors([{1: 2}], [{3: 4}])
    expected = ("pytree structure error: different pytree metadata "
                "at key path\n"
                r"    in_axes\[0\]")
    with self.assertRaisesRegex(ValueError, expected):
      raise e('in_axes')

  def test_different_metadata_multiple(self):
    e1, e2 = prefix_errors([{1: 2}, {3: 4}], [{3: 4}, {5: 6}])
    expected = ("pytree structure error: different pytree metadata "
                "at key path\n"
                r"    in_axes\[0\]")
    with self.assertRaisesRegex(ValueError, expected):
      raise e1('in_axes')
    expected = ("pytree structure error: different pytree metadata "
                "at key path\n"
                r"    in_axes\[1\]")
    with self.assertRaisesRegex(ValueError, expected):
      raise e2('in_axes')

  def test_fallback_keypath(self):
    e, = prefix_errors(Special(1, [2]), Special(3, 4))
    expected = ("pytree structure error: different types at key path\n"
                r"    in_axes\[<flat index 1>\]")
    with self.assertRaisesRegex(ValueError, expected):
      raise e('in_axes')

  def test_no_errors(self):
    () = prefix_errors((1, 2), ((11, 12, 13), 2))

  def test_different_structure_no_children(self):
    e, = prefix_errors({}, {'a': []})
    expected = ("pytree structure error: different numbers of pytree children "
                "at key path\n"
                "    in_axes")
    with self.assertRaisesRegex(ValueError, expected):
      raise e('in_axes')

  def test_curly_braces_in_keys_no_children(self):
    e, = prefix_errors({"{oops}": {}}, {})
    expected = ("pytree structure error: different numbers of pytree children "
                "at key path\n"
                "    in_axes")
    with self.assertRaisesRegex(ValueError, expected):
      raise e('in_axes')

  def test_curly_braces_in_keys_list_length(self):
    e, = prefix_errors({"{oops}": []}, {"{oops}": [{}]})
    expected = ("pytree structure error: different lengths of list "
                "at key path\n"
                r"    in_axes\['{oops}'\]")
    with self.assertRaisesRegex(ValueError, expected):
      raise e('in_axes')

  def test_curly_braces_in_keys_different_lengths(self):
    e, = prefix_errors({"{oops}": {}}, {"{oops}": 1})
    expected = ("pytree structure error: different types at key path\n"
                r"    in_axes\['{oops}'\]")
    with self.assertRaisesRegex(ValueError, expected):
      raise e('in_axes')

  def test_curly_braces_in_keys_different_metadata(self):
    e, = prefix_errors({"{oops}": {"{a}": 1}}, {"{oops}": {"{b}": 1}})
    expected = ("pytree structure error: different pytree metadata "
                "at key path\n"
                r"    in_axes\['{oops}'\]")
    with self.assertRaisesRegex(ValueError, expected):
      raise e('in_axes')


class TreeAliasTest(jtu.JaxTestCase):
  """Simple smoke-tests for tree_util aliases under jax.tree"""

  def test_tree_all(self):
    obj = [True, True, (True, False)]
    self.assertEqual(
      jax.tree.all(obj),
      tree_util.tree_all(obj),
    )

  def test_tree_all_is_leaf(self):
    obj = [True, True, (True, False)]
    is_leaf = lambda x: isinstance(x, tuple)
    self.assertEqual(
      jax.tree.all(obj, is_leaf=is_leaf),
      tree_util.tree_all(obj, is_leaf=is_leaf),
    )

  def test_tree_flatten(self):
    obj = [1, 2, (3, 4)]
    self.assertEqual(
      jax.tree.flatten(obj),
      tree_util.tree_flatten(obj),
    )

  def test_tree_flatten_is_leaf(self):
    obj = [1, 2, (3, 4)]
    is_leaf = lambda x: isinstance(x, tuple)
    self.assertEqual(
      jax.tree.flatten(obj, is_leaf=is_leaf),
      tree_util.tree_flatten(obj, is_leaf=is_leaf),
    )

  def test_tree_leaves(self):
    obj = [1, 2, (3, 4)]
    self.assertEqual(
      jax.tree.leaves(obj),
      tree_util.tree_leaves(obj),
    )

  def test_tree_leaves_is_leaf(self):
    obj = [1, 2, (3, 4)]
    is_leaf = lambda x: isinstance(x, tuple)
    self.assertEqual(
      jax.tree.leaves(obj, is_leaf=is_leaf),
      tree_util.tree_leaves(obj, is_leaf=is_leaf),
    )

  def test_tree_map(self):
    func = lambda x: x * 2
    obj = [1, 2, (3, 4)]
    self.assertEqual(
      jax.tree.map(func, obj),
      tree_util.tree_map(func, obj),
    )

  def test_tree_map_is_leaf(self):
    func = lambda x: x * 2
    obj = [1, 2, (3, 4)]
    is_leaf = lambda x: isinstance(x, tuple)
    self.assertEqual(
      jax.tree.map(func, obj, is_leaf=is_leaf),
      tree_util.tree_map(func, obj, is_leaf=is_leaf),
    )

  def test_tree_reduce(self):
    func = lambda a, b: a + b
    obj = [1, 2, (3, 4)]
    self.assertEqual(
      jax.tree.reduce(func, obj),
      tree_util.tree_reduce(func, obj),
    )

  def test_tree_reduce_is_leaf(self):
    func = lambda a, b: a + b
    obj = [(1, 2), (3, 4)]
    is_leaf = lambda x: isinstance(x, tuple)
    self.assertEqual(
      jax.tree.reduce(func, obj, is_leaf=is_leaf),
      tree_util.tree_reduce(func, obj, is_leaf=is_leaf),
    )

  def test_tree_reduce_associative(self):
    func = lambda a, b: a + b
    obj = [1, 2, (3, 4)]
    self.assertEqual(
      jax.tree.reduce_associative(func, obj),
      tree_util.tree_reduce_associative(func, obj),
    )

  def test_tree_reduce_associative_is_leaf(self):
    func = lambda a, b: a + b
    obj = [(1, 2), (3, 4)]
    is_leaf = lambda x: isinstance(x, tuple)
    self.assertEqual(
      jax.tree.reduce_associative(func, obj, is_leaf=is_leaf),
      tree_util.tree_reduce_associative(func, obj, is_leaf=is_leaf),
    )

  def test_tree_structure(self):
    obj = [1, 2, (3, 4)]
    self.assertEqual(
      jax.tree.structure(obj),
      tree_util.tree_structure(obj),
    )

  def test_tree_structure_is_leaf(self):
    obj = [1, 2, (3, 4)]
    is_leaf = lambda x: isinstance(x, tuple)
    self.assertEqual(
      jax.tree.structure(obj, is_leaf=is_leaf),
      tree_util.tree_structure(obj, is_leaf=is_leaf),
    )

  def test_tree_transpose(self):
    obj = [(1, 2), (3, 4), (5, 6)]
    outer_treedef = tree_util.tree_structure(['*', '*', '*'])
    inner_treedef = tree_util.tree_structure(('*', '*'))
    self.assertEqual(
      jax.tree.transpose(outer_treedef, inner_treedef, obj),
      tree_util.tree_transpose(outer_treedef, inner_treedef, obj)
    )

  def test_tree_broadcast(self):
    prefix = (1, 2, 3)
    full = (0, {'a': 0, 'b': 0}, (0, 0))
    actual = jax.tree.broadcast(prefix, full)
    expected = (1, {'a': 2, 'b': 2}, (3, 3))
    self.assertEqual(actual, expected)

  def test_tree_unflatten(self):
    leaves, treedef = jax.tree.flatten([1, 2, (3, 4)])
    self.assertEqual(
      jax.tree.unflatten(treedef, leaves),
      tree_util.tree_unflatten(treedef, leaves)
    )

  def test_tree_flatten_with_path(self):
    obj = [1, 2, (3, 4)]
    self.assertEqual(
        jax.tree.flatten_with_path(obj),
        tree_util.tree_flatten_with_path(obj),
    )

  def test_tree_flatten_with_path_is_leaf(self):
    obj = [1, 2, (3, 4)]
    is_leaf = lambda x: isinstance(x, tuple)
    is_leaf = lambda kp, x: isinstance(x, tuple)
    self.assertEqual(
        jax.tree.flatten_with_path(obj, is_leaf, is_leaf_takes_path=True),
        tree_util.tree_flatten_with_path(obj, is_leaf, is_leaf_takes_path=True),
    )

  def test_tree_leaves_with_path(self):
    obj = [1, 2, (3, 4)]
    self.assertEqual(
        jax.tree.leaves_with_path(obj),
        tree_util.tree_leaves_with_path(obj),
    )

  def test_tree_leaves_with_path_is_leaf(self):
    obj = [1, 2, (3, 4)]
    is_leaf = lambda x: isinstance(x, tuple)
    is_leaf = lambda kp, x: isinstance(x, tuple)
    self.assertEqual(
        jax.tree.leaves_with_path(
            obj, is_leaf=is_leaf, is_leaf_takes_path=True
        ),
        tree_util.tree_leaves_with_path(
            obj, is_leaf=is_leaf, is_leaf_takes_path=True
        ),
    )

  def test_tree_map_with_path(self):
    func = lambda kp, x, y: (sum(k.idx for k in kp), x + y)
    obj = [1, 2, (3, 4)]
    obj2 = [5, 6, (7, 8)]
    self.assertEqual(
        jax.tree.map_with_path(func, obj, obj2),
        tree_util.tree_map_with_path(func, obj, obj2),
    )

  def test_tree_map_with_path_is_leaf(self):
    func = lambda kp, x, y: (sum(k.idx for k in kp), x + y)
    obj = [1, 2, (3, 4)]
    obj2 = [5, 6, (7, 8)]
    is_leaf = lambda x: isinstance(x, tuple)
    is_leaf = lambda kp, x: isinstance(x, tuple)
    self.assertEqual(
        jax.tree.map_with_path(
            func, obj, obj2, is_leaf=is_leaf, is_leaf_takes_path=True
        ),
        tree_util.tree_map_with_path(
            func, obj, obj2, is_leaf=is_leaf, is_leaf_takes_path=True
        ),
    )


class RegistrationTest(jtu.JaxTestCase):

  def test_register_dataclass_with_field_specifier(self):
    @tree_util.register_dataclass
    @dataclasses.dataclass
    class Foo:
      x: int
      y: int = jax.tree.static()

    f = Foo(2, 3)
    self.assertLen(jax.tree.leaves(f), 1)

  def test_register_dataclass_field_errors(self):
    class Foo:  # not a dataclass
      x: int
      y: int

    msg = ("register_dataclass: data_fields and meta_fields are required"
           " when nodetype is not a dataclass. Got nodetype=<class '.*Foo'>")
    with self.assertRaisesRegex(TypeError, msg):
      tree_util.register_dataclass(Foo)

    msg = ("register_dataclass: data_fields and meta_fields must both be specified"\
           r" when either is specified. Got data_fields=\['x'\] meta_fields=None.")
    with self.assertRaisesRegex(TypeError, msg):
      tree_util.register_dataclass(Foo, data_fields=['x'])

    msg = ("register_dataclass: data_fields and meta_fields must both be specified"\
           r" when either is specified. Got data_fields=None meta_fields=\['y'\].")
    with self.assertRaisesRegex(TypeError, msg):
      tree_util.register_dataclass(Foo, meta_fields=['y'])

  def test_register_dataclass_missing_fields(self):
    @dataclasses.dataclass
    class Foo:
      x: int
      y: int
      z: float = dataclasses.field(init=False)

    with self.assertRaisesRegex(
        ValueError,
        "data_fields and meta_fields must include all dataclass fields.*"
        "Missing fields: {'y'}",
    ):
      tree_util.register_dataclass(Foo, data_fields=["x"], meta_fields=[])

    # ``z`` is not required, because it's not included in ``__init__``.
    tree_util.register_dataclass(Foo, data_fields=["x"], meta_fields=["y"])

  def test_register_dataclass_unexpected_fields(self):
    @dataclasses.dataclass
    class Foo:
      x: int
      y: float

    with self.assertRaisesRegex(
        ValueError,
        "data_fields and meta_fields must include all dataclass fields.*"
        "Unexpected fields: {'z'}",
    ):
      tree_util.register_dataclass(
          Foo, data_fields=["x"], meta_fields=["y", "z"]
      )

  def test_register_dataclass_overlapping_fields(self):
    @dataclasses.dataclass
    class Foo:
      x: int
      y: float

    with self.assertRaisesRegex(
        ValueError,
        "data_fields and meta_fields must not overlap.*"
        "Overlapping fields: {'x'}",
    ):
      tree_util.register_dataclass(
          Foo, data_fields=["x", "y"], meta_fields=["x"]
      )

  def test_register_dataclass_drop_fields(self):
    @dataclasses.dataclass
    class Foo:
      x: int
      y: int = dataclasses.field(default=42)
      z: int = dataclasses.field(default=42)

    # ``y`` and ``z`` are explicitly excluded.
    tree_util.register_dataclass(
        Foo, data_fields=["x"], meta_fields=[], drop_fields=["y", "z"]
    )

  def test_register_dataclass_init_false(self):
    @dataclasses.dataclass
    class Foo:
      x: int
      y: int = dataclasses.field(default=42)
      z: int = dataclasses.field(default=42, init=False)

    with self.assertRaises(ValueError):
      # Requires explicit drop_fields
      tree_util.register_dataclass(Foo)

    tree_util.register_dataclass(Foo, drop_fields="z")

  def test_register_dataclass_invalid_plain_class(self):
    class Foo:
      x: int
      y: int

      def __init__(self, x, y):
        self.x = x
        self.y = y

    # ``y`` is missing, but no validation is done for plain classes.
    tree_util.register_dataclass(Foo, data_fields=["x"], meta_fields=[])

  def test_register_dataclass_distinct_types_jit(self):
    if jaxlib_extension_version < 542:
      self.skipTest("Requires jaxlib_extension_version >= 542")
    @tree_util.register_dataclass
    @dataclasses.dataclass(frozen=True)
    class LossAndGrad:
      loss: jax.Array
      grad: jax.Array

    @tree_util.register_dataclass
    @dataclasses.dataclass(frozen=True)
    class GradAndLoss:
      grad: jax.Array
      loss: jax.Array

    x = jnp.zeros((), dtype=jnp.int32)
    _, td1 = tree_util.tree_flatten(LossAndGrad(x, x))
    _, td2 = tree_util.tree_flatten(GradAndLoss(x, x))
    self.assertNotEqual(td1, td2)

    @jax.jit
    def get_loss(obj):
      return obj.loss

    self.assertEqual(int(get_loss(LossAndGrad(loss=jnp.int32(1), grad=jnp.int32(10)))), 1)
    self.assertEqual(int(get_loss(GradAndLoss(grad=jnp.int32(1), loss=jnp.int32(10)))), 10)

  def test_static(self):
    with self.subTest("simple static"):
      static = jax.tree.static()
      self.assertEqual(static.default, dataclasses.MISSING)
      self.assertEqual(static.metadata, {"static": True})

    with self.subTest("with default"):
      static = jax.tree.static(default="abc")
      self.assertEqual(static.default, "abc")
      self.assertEqual(static.metadata, {"static": True})

    with self.subTest("with extra metadata"):
      static = jax.tree.static(metadata={"somekey": "someval"})
      self.assertEqual(static.metadata, {"static": True, "somekey": "someval"})

    with self.subTest("with static False"):
      static = jax.tree.static(metadata={"static": False})
      self.assertEqual(static.metadata, {"static": False})


class FlatTreeTest(jtu.JaxTestCase):

  def test_filter_and_tupling_commute(self):
    xs = ft.flatten({'a': 0, 'b': 1})
    ys = ft.flatten({'c': 2, 'd': 3, 'e': 4})
    x_mask = [True, False]
    y_mask = [False, True, True]
    xs_f1 = xs.filter_with_mask(x_mask)
    ys_f1 = ys.filter_with_mask(y_mask)

    zs = ft.pack((xs, ys))
    zs_f = zs.filter_with_mask(x_mask + y_mask)
    xs_f2, ys_f2 = zs_f.unpack()
    print(xs_f2)
    print(ys_f2)
    self.assertEqual((xs_f1, ys_f1), (xs_f2, ys_f2))

if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
