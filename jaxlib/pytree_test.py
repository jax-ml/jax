# Copyright 2023 The JAX Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import builtins
import collections
import dataclasses
import gc
import sys
import warnings

from absl.testing import absltest, parameterized
from jax.jaxlib import _jax

pytree = _jax.pytree


ExampleType = collections.namedtuple("ExampleType", "field0 field1")

registry = pytree.PyTreeRegistry()


class ExampleType2:

  def __init__(self, field0, field1):
    self.field0 = field0
    self.field1 = field1

  def to_iterable(self):
    return [self.field0, self.field1], (None,)


def from_iterable(state, values):
  del state
  return ExampleType2(field0=values[0], field1=values[1])


registry.register_node(ExampleType2, ExampleType2.to_iterable, from_iterable)


@dataclasses.dataclass
class Custom:
  a: int
  b: str


registry.register_dataclass_node(Custom, ["a"], ["b"])


# Hand-built PyTreeDefProto payloads, for structures the serializer itself
# cannot produce. See jaxlib/pytree.proto for the field numbers.
_LEAF, _LIST, _DICT = 1, 2, 5  # PyTreeNodeType values


def _varint(value):
  out = bytearray()
  while True:
    byte = value & 0x7F
    value >>= 7
    out.append(byte | (0x80 if value else 0))
    if not value:
      return bytes(out)


def _proto_node(arity, kind, dict_key_ids=None):
  body = b"\x08" + _varint(arity) + b"\x10" + _varint(kind)
  if dict_key_ids is not None:
    packed = b"".join(_varint(i) for i in dict_key_ids)
    keys = b"\x0a" + _varint(len(packed)) + packed
    body += b"\x1a" + _varint(len(keys)) + keys
  return b"\x0a" + _varint(len(body)) + body


def _proto_treedef(nodes, interned_strings=()):
  out = b"".join(nodes)
  for s in interned_strings:
    out += b"\x12" + _varint(len(s)) + s.encode()
  return out


_LEAF_NODE = _proto_node(0, _LEAF)


class PyTreeTest(parameterized.TestCase):

  def roundtrip_proto(self, example):
    original = registry.flatten(example)[1]
    self.assertEqual(
        pytree.PyTreeDef.deserialize_using_proto(
            registry, original.serialize_using_proto()
        ),
        original,
    )

  def testSerializeDeserializeNoPickle(self):
    o = object()
    self.roundtrip_proto(({"a": o, "b": o}, [o, (o, o), None]))

  def testSerializeWithFallback(self):
    o = object()
    with self.assertRaises(ValueError):
      self.roundtrip_proto({"a": ExampleType(field0=o, field1=o)})

  def testRegisteredType(self):
    o = object()
    with self.assertRaises(ValueError):
      self.roundtrip_proto({"a": ExampleType2(field0=o, field1=o)})

  def testDeserializeHandBuiltProto(self):
    # Control for the malformed payloads below: same construction, valid data.
    o = object()
    self.assertEqual(
        pytree.PyTreeDef.deserialize_using_proto(
            registry,
            _proto_treedef([_LEAF_NODE, _LEAF_NODE, _proto_node(2, _LIST)]),
        ),
        registry.flatten([o, o])[1],
    )

  @parameterized.named_parameters(
      ("root_arity_1", [_proto_node(1, _LIST)]),
      ("root_arity_2", [_proto_node(2, _LIST)]),
      (
          "arity_exceeds_subtrees",
          [_LEAF_NODE, _LEAF_NODE, _proto_node(3, _LIST)],
      ),
      ("arity_int_min", [_proto_node(0x80000000, _LIST)]),
      ("arity_uint32_max", [_proto_node(0xFFFFFFFF, _LIST)]),
  )
  def testDeserializeProtoRejectsBadArity(self, nodes):
    with self.assertRaisesRegex(ValueError, "Malformed PyTreeDef"):
      pytree.PyTreeDef.deserialize_using_proto(registry, _proto_treedef(nodes))

  @parameterized.named_parameters(
      (
          "arity_exceeds_keys",
          [_LEAF_NODE, _LEAF_NODE, _proto_node(2, _DICT, [0])],
          ["a"],
      ),
      (
          "keys_exceed_arity",
          [_LEAF_NODE, _proto_node(1, _DICT, [0, 1])],
          ["a", "b"],
      ),
  )
  def testDeserializeProtoRejectsDictKeyMismatch(self, nodes, interned_strings):
    with self.assertRaisesRegex(ValueError, "dict node"):
      pytree.PyTreeDef.deserialize_using_proto(
          registry, _proto_treedef(nodes, interned_strings)
      )

  def testComposeRejectsBadArity(self):
    # compose() recomputes the cached counts, so it must reject a traversal
    # restored from a pickle whose root claims children it does not have.
    with self.assertRaisesRegex(ValueError, "Malformed PyTreeDef"):
      poisoned = pytree.PyTreeDef.__new__(pytree.PyTreeDef)
      poisoned.__setstate__((registry, [(4, 1, None, None, 1, 1)]))
      poisoned.compose(registry.flatten(0)[1])

  def roundtrip_node_data(self, example):
    original = registry.flatten(example)[1]
    restored = pytree.PyTreeDef.from_node_data_and_children(
        registry, original.node_data(), original.children()
    )
    self.assertEqual(restored, original)

  def testRoundtripNodeData(self):
    o = object()
    self.roundtrip_node_data([o, o, o])
    self.roundtrip_node_data((o, o, o))
    self.roundtrip_node_data({"a": o, "b": o})
    self.roundtrip_node_data({22: o, 88: o})
    self.roundtrip_node_data(None)
    self.roundtrip_node_data(o)
    self.roundtrip_node_data(ExampleType(field0=o, field1=o))
    self.roundtrip_node_data(ExampleType2(field0=o, field1=o))

  def testCompose(self):
    x = registry.flatten(0)[1]
    y = registry.flatten((0, 0))[1]
    self.assertEqual((x.compose(y)).num_leaves, 2)

  def testDataclassMakeFromNodeData(self):
    c = Custom(1, "a")
    c_leafs, c_tree = registry.flatten(c)
    c_tree2 = pytree.PyTreeDef.from_node_data_and_children(
        registry, c_tree.node_data(), c_tree.children()
    )
    self.assertEqual(c_tree2.unflatten(c_leafs), c)
    self.assertEqual(str(c_tree2), str(c_tree))

    leaf_td = registry.flatten(0)[1]

    # JSON-deserialized metadata arrives as a list rather than a tuple.
    c_tree_from_list = pytree.PyTreeDef.from_node_data_and_children(
        registry, (Custom, ["a"]), c_tree.children()
    )
    self.assertEqual(c_tree_from_list, c_tree)
    self.assertEqual(c_tree_from_list.node_data(), (Custom, ("a",)))
    self.assertEqual(c_tree_from_list.unflatten(c_leafs), c)
    self.assertEqual(str(c_tree_from_list), str(c_tree))

    # Dataclass meta_fields and data_fields arity mismatches (too few & too many).
    for bad_meta in ([], (), ["a", "extra"], ("a", "extra")):
      with self.assertRaisesRegex(ValueError, "Dataclass meta_fields arity"):
        pytree.PyTreeDef.from_node_data_and_children(
            registry, (Custom, bad_meta), c_tree.children()
        )
    for bad_children in ([], [leaf_td, leaf_td]):
      with self.assertRaisesRegex(ValueError, "Dataclass data_fields arity"):
        pytree.PyTreeDef.from_node_data_and_children(
            registry, (Custom, ("a",)), bad_children
        )

    # Non-tuple/list aux_data must be rejected (not coerced via PySequence_Tuple).
    for bad_aux in ("a", b"a", {"a"}, {"a": 1}, None, (x for x in ("a",))):
      with self.assertRaisesRegex(ValueError, "must be a tuple or list"):
        pytree.PyTreeDef.from_node_data_and_children(
            registry, (Custom, bad_aux), c_tree.children()
        )

    # Dataclass with 0 meta_fields.
    @dataclasses.dataclass
    class NoMeta:
      x: int

    local_reg = pytree.PyTreeRegistry()
    local_reg.register_dataclass_node(NoMeta, ["x"], [])
    local_leaf = local_reg.flatten(0)[1]
    nm = NoMeta(7)
    nm_leaves, nm_tree = local_reg.flatten(nm)
    for valid_meta in ((), []):
      restored = pytree.PyTreeDef.from_node_data_and_children(
          local_reg, (NoMeta, valid_meta), [local_leaf]
      )
      self.assertEqual(restored, nm_tree)
      self.assertEqual(restored.node_data(), (NoMeta, ()))
      self.assertEqual(restored.unflatten(nm_leaves), nm)
    with self.assertRaisesRegex(ValueError, "Dataclass meta_fields arity"):
      pytree.PyTreeDef.from_node_data_and_children(
          local_reg, (NoMeta, ("extra",)), [local_leaf]
      )
    for bad_empty_aux in ("", b"", set(), {}, None, (x for x in ())):
      with self.assertRaisesRegex(ValueError, "must be a tuple or list"):
        pytree.PyTreeDef.from_node_data_and_children(
            local_reg, (NoMeta, bad_empty_aux), [local_leaf]
        )

  def testRegisteredNamedTupleAndEnableNamedTuple(self):
    RegisteredNT = collections.namedtuple("RegisteredNT", ["x", "meta"])
    enabled_reg = pytree.PyTreeRegistry(enable_namedtuple=True)
    disabled_reg = pytree.PyTreeRegistry(enable_namedtuple=False)
    self.assertFalse(disabled_reg.is_node(ExampleType))
    nt_example = ExampleType(1, 2)
    self.assertIsNone(disabled_reg.flatten_one_level(nt_example))
    leaves_disabled, td_disabled = disabled_reg.flatten(nt_example)
    self.assertEqual(leaves_disabled, [nt_example])
    self.assertEqual(
        pytree.PyTreeDef.from_node_data_and_children(
            disabled_reg, td_disabled.node_data(), td_disabled.children()
        ),
        td_disabled,
    )
    with self.assertRaisesRegex(ValueError, "Could not find type"):
      pytree.PyTreeDef.from_node_data_and_children(
          disabled_reg, (ExampleType, None), []
      )

    for reg in (enabled_reg, disabled_reg):
      reg.register_node(
          RegisteredNT,
          lambda o: ([o.x], o.meta),
          lambda meta, children: RegisteredNT(children[0], meta),
      )
      self.assertTrue(reg.is_node(RegisteredNT))
      nt = RegisteredNT(42, "tag")
      leaves, td = reg.flatten(nt)
      self.assertEqual(leaves, [42])
      restored = pytree.PyTreeDef.from_node_data_and_children(
          reg, td.node_data(), td.children()
      )
      self.assertEqual(restored, td)
      self.assertEqual(restored.unflatten(leaves), nt)

  def testFromNodeDataValidation(self):
    class Unregistered:
      pass

    leaf_td = registry.flatten(0)[1]
    with self.assertRaisesRegex(ValueError, "Could not find type"):
      pytree.PyTreeDef.from_node_data_and_children(
          registry, (Unregistered, None), []
      )
    # Non-type object in node_data[0] raises ValueError (not TypeError).
    with self.assertRaisesRegex(ValueError, "Could not find type"):
      pytree.PyTreeDef.from_node_data_and_children(
          registry, (123, None), []  # pyrefly: ignore[bad-argument-type]
      )
    with self.assertRaisesRegex(ValueError, "Leaf PyTreeDef cannot have"):
      pytree.PyTreeDef.from_node_data_and_children(registry, None, [leaf_td])
    with self.assertRaisesRegex(ValueError, "None PyTreeDef cannot have"):
      pytree.PyTreeDef.from_node_data_and_children(
          registry, (type(None), None), [leaf_td]
      )
    # Dict arity mismatch: both more keys than children and fewer keys than children.
    with self.assertRaisesRegex(ValueError, "Dict keys and values"):
      pytree.PyTreeDef.from_node_data_and_children(
          registry, (dict, ["a", "b"]), [leaf_td]
      )
    with self.assertRaisesRegex(ValueError, "Dict keys and values"):
      pytree.PyTreeDef.from_node_data_and_children(
          registry, (dict, ["a"]), [leaf_td, leaf_td]
      )
    # Non-list/tuple aux_data for dict must be rejected.
    for bad_keys in (
        "ab",
        b"ab",
        {"a", "b"},
        {"a": 1, "b": 2},
        None,
        (k for k in ("a", "b")),
    ):
      with self.assertRaises(RuntimeError):
        pytree.PyTreeDef.from_node_data_and_children(
            registry, (dict, bad_keys), [leaf_td, leaf_td]
        )
    dict_td = pytree.PyTreeDef.from_node_data_and_children(
        registry, (dict, ("a", "b")), [leaf_td, leaf_td]
    )
    self.assertEqual(dict_td.unflatten([1, 2]), {"a": 1, "b": 2})

    # Cross-registry child PyTreeDef must be rejected.
    other_reg = pytree.PyTreeRegistry()
    other_leaf = other_reg.flatten(0)[1]
    with self.assertRaisesRegex(
        ValueError, "PyTree registries of PyTreeDefs.*must match"
    ):
      pytree.PyTreeDef.from_node_data_and_children(
          registry, (tuple, None), [other_leaf]
      )

    # Empty child PyTreeDef traversal must be rejected.
    empty_td = pytree.PyTreeDef.__new__(pytree.PyTreeDef)
    empty_td.__setstate__((registry, []))
    with self.assertRaisesRegex(ValueError, "Malformed child PyTreeDef"):
      pytree.PyTreeDef.from_node_data_and_children(
          registry, (tuple, None), [empty_td]
      )

  def testTpTraverse(self):
    self.assertContainsSubset(
        [
            pytree.PyTreeRegistry,
            ExampleType2,
            ExampleType2.to_iterable,
            from_iterable,
        ],
        gc.get_referents(registry),
    )
    k1 = "k1"
    k2 = "k2"

    t = ExampleType("a", "b")
    _, treedef = registry.flatten([1, {k1: 2, k2: t}, 5, t])

    self.assertContainsSubset(
        [
            pytree.PyTreeDef,
            registry,
            k1,
            k2,
            ExampleType,
        ],
        gc.get_referents(treedef),
    )

  # TODO(rdyro): Remove this test when iterators throw an error.
  @parameterized.named_parameters(
      ("zip", zip([], [])),
      ("list_iter", iter([])),
      ("set_iter", iter(set())),
      ("generator", (x for x in [])),
      ("map", map(lambda x: x, [])),
      ("filter", filter(lambda x: True, [])),
      ("enumerate", enumerate([])),
      ("reversed", reversed(())),
      ("tuple_iter", iter(())),
      ("dict_key_iter", iter({}.keys())),
      ("dict_value_iter", iter({}.values())),
      ("dict_item_iter", iter({}.items())),
      ("dict_values", {}.values()),
  )
  def testIterableWarning(self, iterator):
    with self.assertWarnsRegex(
        DeprecationWarning,
        "Python iterable type '.*' is treated as a leaf in PyTree.",
    ):
      registry.flatten(iterator)

  def testDictValuesWithLeafPredicate(self):
    d = {"a": 1, "b": 2}
    v = d.values()
    dict_values_type = type(v)
    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      leaves, _ = registry.flatten(v, lambda x: isinstance(x, dict_values_type))
      self.assertEmpty(w)
    self.assertEqual(leaves, [v])

  def testFrozenDict(self):
    if sys.version_info < (3, 15):
      self.skipTest("frozendict requires Python 3.15+")
    frozendict = getattr(builtins, "frozendict")
    fd = frozendict({"b": 2, "a": 1})
    leaves, treedef = registry.flatten(fd)
    self.assertEqual(leaves, [1, 2])
    self.assertEqual(treedef.unflatten(leaves), fd)
    self.assertIsInstance(treedef.unflatten(leaves), frozendict)

    # Different from dict treedef
    _, dict_treedef = registry.flatten({"b": 2, "a": 1})
    self.assertNotEqual(treedef, dict_treedef)

    # Repr
    self.assertEqual(repr(treedef), "PyTreeDef(frozendict({'a': *, 'b': *}))")

    # Flatten up to: flattens up to the frozendict treedef, leaving subtrees as leaves
    nested = frozendict({"a": [1, 2], "b": (3, 4)})
    self.assertEqual(treedef.flatten_up_to(nested), [[1, 2], (3, 4)])

    # Type and key mismatch errors in flatten_up_to
    with self.assertRaisesRegex(ValueError, "Expected frozendict"):
      treedef.flatten_up_to({"a": 1, "b": 2})
    with self.assertRaisesRegex(ValueError, "frozendict key mismatch"):
      treedef.flatten_up_to(frozendict({"a": 1, "c": 2}))

    # Node data roundtrip
    node_data = treedef.node_data()
    self.assertIsNotNone(node_data)
    self.assertEqual(node_data[0], frozendict)
    reconstructed = pytree.PyTreeDef.from_node_data_and_children(
        registry, node_data, treedef.children()
    )
    self.assertEqual(reconstructed, treedef)
    self.assertEqual(reconstructed.unflatten(leaves), fd)

  @parameterized.named_parameters(
      ("pytree_registry", pytree.PyTreeRegistry),
      ("pytree_def", pytree.PyTreeDef),
      ("dict_key", pytree.DictKey),
  )
  def testUninitializedGcTraverseAndClear(self, cls):
    obj = cls.__new__(cls)
    cycle = [obj]
    cycle.append(cycle)
    del obj, cycle
    gc.collect()

  def testDataclassDistinctTypesNotEqual(self):
    @dataclasses.dataclass
    class A:
      x: int
      y: int

    @dataclasses.dataclass
    class B:
      y: int
      x: int

    reg = pytree.PyTreeRegistry()
    reg.register_dataclass_node(A, ["x", "y"], [])
    reg.register_dataclass_node(B, ["y", "x"], [])

    _, td_a = reg.flatten(A(1, 2))
    _, td_b = reg.flatten(B(1, 2))
    self.assertNotEqual(td_a, td_b)
    self.assertNotEqual(td_b, td_a)
    self.assertEqual(td_a, td_a)
    with self.assertRaises(ValueError):
      td_a.flatten_up_to(B(1, 2))

    # Same dataclass registered in a different registry compares equal and
    # hashes equal.
    reg2 = pytree.PyTreeRegistry()
    reg2.register_dataclass_node(A, ["x", "y"], [])
    _, td_a2 = reg2.flatten(A(1, 2))
    self.assertEqual(td_a, td_a2)
    self.assertEqual(hash(td_a), hash(td_a2))

    reg3 = pytree.PyTreeRegistry()
    reg3.register_dataclass_node(A, ["y", "x"], [])
    _, td_a3 = reg3.flatten(A(1, 2))
    self.assertNotEqual(td_a, td_a3)


if __name__ == "__main__":
  absltest.main()
