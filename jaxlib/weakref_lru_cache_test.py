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

import gc
import itertools
import random
import threading
import time
import weakref

from absl.testing import absltest
from absl.testing import parameterized
from jax.jaxlib import _jax
from jax.jaxlib import weakref_lru_cache


def _dummy_context_fn():
  return None


def _dummy_target_fn(x):
  return x * 2


def _counter():
  it = itertools.count(1)
  return lambda *_, **__: next(it)


class _WRKey:
  pass


class _EqKey:
  """Weakrefable key with configurable hash and equality."""

  def __init__(self, val=0, *, h=None, eq=None):
    self.val, self._h, self._eq = val, h, eq

  def __hash__(self):
    return hash(self.val) if self._h is None else self._h

  def __eq__(self, other):
    if self._eq is not None:
      return self._eq(self, other)
    return isinstance(other, _EqKey) and self.val == other.val


class _WeakEqKey(_EqKey):
  pass


def _raise_eq(*_):
  raise RuntimeError("eq failed")


class _SlotEqCallable:
  __slots__ = ()

  def __hash__(self):
    return 42

  def __eq__(self, other):
    return True

  def __call__(self):
    return None


class _WeakEqCallable(_SlotEqCallable):
  pass


def _multi_cache(fn, weak_types):
  reg = _jax.pytree.PyTreeRegistry(
      enable_none=False,
      enable_tuple=True,
      enable_namedtuple=False,
      enable_list=False,
      enable_dict=True,
  )
  return weakref_lru_cache.multi_weakref_lru_cache(
      lambda: None, fn, registry=reg, weak_types=set(weak_types)
  )


class WeakrefLRUCacheTest(parameterized.TestCase):

  def testMultiThreaded(self):
    insert_evs = [threading.Event() for _ in range(2)]
    insert_evs_i = 0

    class WRKey:
      pass

    class ClashingKey:

      def __eq__(self, other):
        return False

      def __hash__(self):
        return 333  # induce maximal caching problems.

    class GilReleasingCacheKey:

      def __eq__(self, other):
        nonlocal insert_evs_i
        if isinstance(other, GilReleasingCacheKey) and insert_evs_i < len(
            insert_evs
        ):
          insert_evs[insert_evs_i].set()
          insert_evs_i += 1
          time.sleep(0.01)
        return False

      def __hash__(self):
        return 333  # induce maximal caching problems.

    def CacheFn(obj, gil_releasing_cache_key):
      del obj
      del gil_releasing_cache_key
      return None

    cache = weakref_lru_cache.weakref_lru_cache(lambda: None, CacheFn, 2048)

    wrkey = WRKey()

    def Body():
      for insert_ev in insert_evs:
        insert_ev.wait()
        for _ in range(20):
          cache(wrkey, ClashingKey())

    t = threading.Thread(target=Body)
    t.start()
    for _ in range(3):
      cache(wrkey, GilReleasingCacheKey())
    t.join()

  def testAnotherMultiThreaded(self):
    num_workers = 5
    barrier = threading.Barrier(num_workers)

    def f(x, y):
      time.sleep(0.01)
      return y

    cache = weakref_lru_cache.weakref_lru_cache(lambda: None, f, 2048)

    class WRKey:

      def __init__(self, x):
        self.x = x

      def __eq__(self, other):
        return self.x == other.x

      def __hash__(self):
        return self.x

    def WorkerAddToCache():
      barrier.wait()
      for i in range(1000):
        cache(WRKey(i), i)

    def WorkerCleanCache():
      barrier.wait()
      for _ in range(10000):
        cache.cache_info()

    workers = [
        threading.Thread(target=WorkerAddToCache)
        for _ in range(num_workers - 1)
    ] + [threading.Thread(target=WorkerCleanCache)]

    for t in workers:
      t.start()

    for t in workers:
      t.join()

  def testKwargsDictOrder(self):
    miss_id = 0

    class WRKey:
      pass

    def CacheFn(obj, kwkey1, kwkey2):
      del obj, kwkey1, kwkey2
      nonlocal miss_id
      miss_id += 1
      return miss_id

    cache = weakref_lru_cache.weakref_lru_cache(lambda: None, CacheFn, 4)

    wrkey = WRKey()

    self.assertEqual(cache(wrkey, kwkey1="a", kwkey2="b"), 1)
    self.assertEqual(cache(wrkey, kwkey1="b", kwkey2="a"), 2)
    self.assertEqual(cache(wrkey, kwkey2="b", kwkey1="a"), 1)

  def testGetKeys(self):
    def CacheFn(obj, arg):
      del obj
      return arg + "extra"

    cache = weakref_lru_cache.weakref_lru_cache(lambda: None, CacheFn, 4)

    class WRKey:
      pass

    wrkey = WRKey()

    self.assertEmpty(cache.cache_keys())
    cache(wrkey, "arg1")
    cache(wrkey, "arg2")
    self.assertLen(cache.cache_keys(), 2)

  def testNonWeakreferenceableKey(self):
    class NonWRKey:
      __slots__ = ()

    non_wr_key = NonWRKey()
    with self.assertRaises(TypeError):
      weakref.ref(non_wr_key)

    cache = weakref_lru_cache.weakref_lru_cache(lambda: None, lambda x: 2048)
    for _ in range(100):
      with self.assertRaises(TypeError):
        cache(non_wr_key)

  def testCrashingKey(self):
    class WRKey:
      pass

    class CrashingKey:
      # A key that raises exceptions if eq or hash is called.

      def __eq__(self, other):
        raise ValueError("eq")

      def __hash__(self):
        raise ValueError("hash")

    cache = weakref_lru_cache.weakref_lru_cache(
        lambda: None, lambda x, y: y, 2048
    )
    wrkey = WRKey()
    with self.assertRaises(ValueError):
      for _ in range(100):
        cache(wrkey, CrashingKey())

  def testFailingEqKey(self):
    class BadEqKey:

      def __eq__(self, other):
        raise RuntimeError("eq failed")

      def __hash__(self):
        return 42

    cache = weakref_lru_cache.weakref_lru_cache(
        lambda: None, lambda x, y: y, 2048
    )

    k1 = BadEqKey()
    k2 = BadEqKey()
    cache(k1, 1)
    with self.assertRaisesRegex(
        ValueError, r"(?s)should be comparable using __eq__.*eq failed"
    ):
      cache(k2, 1)

    class WRKey:
      pass

    wrkey = WRKey()
    s1 = BadEqKey()
    s2 = BadEqKey()
    cache(wrkey, s1)
    with self.assertRaisesRegex(
        ValueError, r"(?s)should be comparable using __eq__.*eq failed"
    ):
      cache(wrkey, s2)

  def testPrintingStats(self):
    class WRKey:
      pass

    cache = weakref_lru_cache.weakref_lru_cache(
        lambda: None, lambda x, y: y, 2048
    )
    wrkey = WRKey()
    for i in range(10):
      cache(wrkey, i)
    for i in range(5):
      cache(wrkey, i)

    self.assertEqual(
        repr(cache.cache_info()),
        "WeakrefLRUCache(hits=5, misses=10, maxsize=2048, currsize=10)",
    )

  def testGCKeys(self):
    class WRKey:

      def __init__(self, x):
        self.x = x

      def __eq__(self, other):
        return self.x == other.x

      def __hash__(self):
        return hash(self.x)

    cache = weakref_lru_cache.weakref_lru_cache(
        lambda: None, lambda x, y: y, 2048
    )
    keys = [WRKey(i) for i in range(10)]
    for i in range(10):
      cache(keys[i], i)

    # Delete some keys, to exercise the weakref callback behavior.
    del keys[::2]

    for key in keys:
      cache(key, 7)

  def testTpTraverse(self):
    class WRKey:
      pass

    def CacheContextFn():
      return None

    def CallFn(x, y, *args, **kwargs):
      del x, args, kwargs
      return y

    cache = weakref_lru_cache.weakref_lru_cache(CacheContextFn, CallFn, 2048)

    keys = [WRKey() for _ in range(10)]
    values = [str(i) for i in range(10)]
    args = [str(i) for i in range(10)]
    kwargs = {"a": "b"}

    for key, value in zip(keys, values):
      cache(key, value, *args, **kwargs)

    expected_refs = (
        [
            CacheContextFn,
            CallFn,
            weakref_lru_cache.WeakrefLRUCache,
        ]
        + list(kwargs.keys())
        + list(kwargs.values())
        + [weakref.getweakrefs(key)[0] for key in keys]
        + values
        + args
    )

    # Can't use assertContainsSubset because it doesn't support kwargs since
    # dicts aren't hashable.
    for ref in expected_refs:
      self.assertIn(ref, gc.get_referents(cache))

  def testReentrantKey(self):
    cache = weakref_lru_cache.weakref_lru_cache(
        lambda: None, lambda x, y: y, 2048
    )

    class WRKey:
      pass

    class ReentrantKey:

      def __eq__(self, other):
        cache(WRKey(), None)
        return False

      def __hash__(self):
        return 42

    wrkey = WRKey()
    for _ in range(100):
      cache(wrkey, ReentrantKey())

  def testRecursiveFunction(self):
    class WRKey:
      pass

    wrkey = WRKey()

    def recursive_fn(x, y):
      return cache(x, y)

    cache = weakref_lru_cache.weakref_lru_cache(
        lambda: None, recursive_fn, 2048
    )

    with self.assertRaisesRegex(RecursionError, "Recursively calling"):
      cache(wrkey, 1)

  def testStressMultiThreaded(self):
    class WeakKey:

      def __init__(self, x):
        self.x = x

      def __eq__(self, other):
        time.sleep(1e-4)  # Encourage a GIL release
        return isinstance(other, WeakKey) and self.x == other.x

      def __hash__(self):
        return 42

    class StrongKey:

      def __init__(self, y):
        self.y = y

      def __eq__(self, other):
        time.sleep(1e-4)  # Encourage a GIL release
        return isinstance(other, StrongKey) and self.y == other.y

      def __hash__(self):
        return 43

    cache = weakref_lru_cache.weakref_lru_cache(
        lambda: None, lambda x, y: (x, y), 50
    )

    num_threads = 10
    actions_per_thread = 1000

    weak_keys = [WeakKey(i) for i in range(10)]
    strong_keys = [StrongKey(i) for i in range(10)]

    def worker():
      for _ in range(actions_per_thread):
        r = random.random()
        if r < 0.9:
          # Lookup
          wk = random.choice(weak_keys)
          sk = random.choice(strong_keys)
          # Occasionally use a new object that compares equal
          if random.random() < 0.1:
            wk = WeakKey(wk.x)
          if random.random() < 0.1:
            sk = StrongKey(sk.y)
          cache(wk, sk)
        elif r < 0.95:
          cache.cache_info()
        else:
          cache.cache_clear()

    threads = [threading.Thread(target=worker) for _ in range(num_threads)]
    for t in threads:
      t.start()
    for t in threads:
      t.join()

  def testEvictWeakref(self):
    dtor_list = []

    class NoisyDestructor:

      def __init__(self, v):
        self.v = v

      def __del__(self):
        dtor_list.append(self.v)

    cache = weakref_lru_cache.weakref_lru_cache(
        lambda: None, lambda x, y: NoisyDestructor(y)
    )

    class WRKey:
      pass

    N = 100
    expected_deletes = []
    plan = list(range(N)) * 2
    random.shuffle(plan)
    keys = [None] * N
    for i in plan:
      if keys[i] is None:
        keys[i] = WRKey()
        cache(keys[i], i)
      else:
        cache.evict_weakref(keys[i])
        expected_deletes.append(i)
        self.assertEqual(dtor_list, expected_deletes)

  def testExplain(self):

    def explain(keys, x):
      self.assertLen(keys, num_keys_should_be)

    cache = weakref_lru_cache.weakref_lru_cache(
        lambda: None, lambda x: None, explain=lambda: explain
    )

    class A:
      ...

    a = A()

    num_keys_should_be = 0
    cache(a)

    num_keys_should_be = 1
    b = A()
    cache(b)

  def testExplainException(self):
    should_raise = True

    def raising_explain_factory():
      if should_raise:
        raise RuntimeError("explain factory error")
      return None

    cache = weakref_lru_cache.weakref_lru_cache(
        lambda: None, lambda x: 42, explain=raising_explain_factory
    )

    class A:
      pass

    a = A()
    with self.assertRaisesRegex(RuntimeError, "explain factory error"):
      cache(a)

    # Subsequent calls with the same key on the same thread or another thread
    # must not raise RecursionError or deadlock.
    should_raise = False
    self.assertEqual(cache(a), 42)


  def testEvictionIsLRU(self):
    cache = weakref_lru_cache.weakref_lru_cache(lambda: None, lambda x, y: y, 2)

    class WRKey:
      pass

    wrkey = WRKey()

    cache(wrkey, 1)
    cache(wrkey, 2)

    cache(wrkey, 3)  # should evict 1

    info = cache.cache_info()
    self.assertEqual(info.misses, 3)
    self.assertEqual(info.hits, 0)

    cache(wrkey, 2)  # should hit
    info = cache.cache_info()
    self.assertEqual(info.misses, 3)
    self.assertEqual(info.hits, 1)

    cache(wrkey, 1)  # should miss
    info = cache.cache_info()
    self.assertEqual(info.misses, 4)
    self.assertEqual(info.hits, 1)

  def testMultiWeakref(self):
    class WRKey:
      pass

    cache = weakref_lru_cache.weakref_lru_cache(
        lambda: None, lambda x, y, z: z, 2048, num_weakrefs=2
    )

    k1 = WRKey()
    k2 = WRKey()

    cache(k1, k2, 1)

    info = cache.cache_info()
    self.assertEqual(info.misses, 1)
    self.assertEqual(info.hits, 0)

    cache(k1, k2, 1)
    info = cache.cache_info()
    self.assertEqual(info.misses, 1)
    self.assertEqual(info.hits, 1)

    # Delete k1, the entry should be evicted
    del k1

    k1 = WRKey()
    cache(k1, k2, 1)

    info = cache.cache_info()
    self.assertEqual(info.misses, 2)
    self.assertEqual(info.hits, 1)

  def testMemoryLeakWithMultipleStrongKeys(self):
    class WRKey:
      pass

    cache = weakref_lru_cache.weakref_lru_cache(
        lambda: None, lambda x, y: y, 2048, num_weakrefs=1
    )

    wk = WRKey()

    class ObjectWithDestructor:

      def __init__(self, val, l):
        self.val = val
        self.l = l

      def __del__(self):
        self.l.append(self.val)

    deleted_strong_keys = []

    # Insert multiple strong keys with the same weak key.
    for i in range(10):
      cache(wk, ObjectWithDestructor(i, deleted_strong_keys))

    info = cache.cache_info()
    self.assertEqual(info.misses, 10)
    self.assertEqual(len(deleted_strong_keys), 0)

    # Delete the weak key. All cache entries associated with it should be
    # dropped.
    del wk
    self.assertEqual(len(deleted_strong_keys), 10)
    self.assertEqual(set(deleted_strong_keys), set(range(10)))

  @parameterized.named_parameters(
      ("strong_lru_cache", weakref_lru_cache.StrongLRUCache),
      ("weakref_lru_cache", weakref_lru_cache.WeakrefLRUCache),
      ("multi_weakref_lru_cache", weakref_lru_cache.MultiWeakrefLRUCache),
      ("weak_value_interner", weakref_lru_cache.WeakValueInterner),
      ("weak_key_weak_value_cache", weakref_lru_cache.WeakKeyWeakValueCache),
  )
  def testCallUninitialized(self, cls):
    cache = cls.__new__(cls)
    with self.assertRaises(TypeError):
      cache(object())

    cycle = [cache]
    cycle.append(cycle)
    del cache, cycle
    gc.collect()

  def _run_with_brc_hook(self, on_del, worker_fn):
    # Queues `on_del` on this thread's BRC merge queue so the first cross-thread
    # Py_DECREF in `worker_fn` drains it synchronously under free-threading.
    class OnDel:

      def __del__(self):
        on_del()

    box = [OnDel()]
    attached = []
    go = threading.Lock()
    go.acquire()
    done = threading.Lock()
    done.acquire()
    pad = (0,) * 100000

    def worker():
      try:
        go.release()
        while not attached:
          pass
        box.clear()
        time.sleep(0.02)
        worker_fn()
      finally:
        done.release()

    t = threading.Thread(target=worker)
    t.start()
    go.acquire()
    attached.append(True)
    _ = 1 in pad
    done.acquire()
    t.join()

  def testMultiThreadedEvictWeakref(self):
    class Key:
      pass

    def worker_owned_key():
      box = []
      t = threading.Thread(target=lambda: box.append(Key()))
      t.start()
      t.join()
      return box

    # Rehash of `entries_` triggered by inner StrongKey decref in EvictWeakref.
    cache = weakref_lru_cache.weakref_lru_cache(
        lambda: None, lambda wk, sk: None, 2048
    )
    pinned = [Key() for _ in range(32)]
    wk = worker_owned_key()
    cache(wk[0], Key())
    self._run_with_brc_hook(lambda: [cache(k, 0) for k in pinned], wk.clear)

    # Clear triggered by inner StrongKey decref in EvictWeakKey (evict_weakref).
    cache = weakref_lru_cache.weakref_lru_cache(
        lambda: None, lambda wk, sk: None, 2048
    )
    k = Key()
    cache(k, Key())
    self._run_with_brc_hook(cache.cache_clear, lambda: cache.evict_weakref(k))

    # Freeing an in-flight LRU-evicted entry mid-loop in EvictWeakref when
    # dropping the outer WeakKey triggers a cross-thread weakref decref.
    class EqKey:

      def __hash__(self):
        return 0

      def __eq__(self, other):
        return isinstance(other, EqKey)

    k2, k3 = Key(), Key()
    for _ in range(8):
      entered = []
      release = threading.Lock()
      release.acquire()
      pad = (0,) * 100000

      def slow_fn(_a, _b, sk, ent=entered, rel=release, p=pad):
        if sk == 0:
          ent.append(True)
          _ = 1 in p
          rel.acquire()

      mcache = weakref_lru_cache.weakref_lru_cache(
          lambda: None, slow_fn, 2, num_weakrefs=2
      )
      wk = [EqKey()]
      hook = []
      released = []

      class OnDel:

        def __del__(self):
          released.append(True)
          release.release()
          t_slow.join()

      def owner():
        mcache(wk[0], k2, 1)
        hook.append(OnDel())
        mcache(EqKey(), k2, 0)  # Shares wr(wk[0]) without pinning wk[0].

      t_slow = threading.Thread(target=owner)
      t_slow.start()
      while not entered:
        pass
      hook.clear()
      time.sleep(0.02)
      mcache(wk[0], k2, 1)  # Refresh sk=1 so sk=0 is least recently used.
      mcache(k3, k3, 2)  # LRU-evict sk=0 while t_slow still holds it.
      wk.clear()
      if not released:
        release.release()
      t_slow.join()

  def testNonWeakrefableKeyRejection(self):
    # Cached weakrefable callable must not let non-weakrefable callable hit.
    wc = _WeakEqCallable()
    c1 = weakref_lru_cache.weakref_lru_cache(lambda: None, lambda x: 1, 2048)
    self.assertEqual(c1(wc), 1)
    with self.assertRaises(TypeError):
      c1(_SlotEqCallable())
    mc = _multi_cache(_counter(), weak_types=[])
    self.assertEqual((mc(wc, 1), mc(wc, 1)), (1, 1))
    for args in [
        (_SlotEqCallable(), 1),
        ((1, _SlotEqCallable()),),
        ({"f": _SlotEqCallable()},),
    ]:
      with self.assertRaisesRegex(TypeError, "cannot create weak reference"):
        mc(*args)
    i = mc.cache_info()
    self.assertEqual((i.hits, i.misses, i.currsize), (1, 1, 1))

  def testTupleAndSubclassFastPath(self):
    class UnequalTuple(tuple):
      __eq__ = lambda self, other: False  # pylint: disable=unnecessary-lambda-assignment
      __hash__ = tuple.__hash__

    ctx_elem, wk, elem = object(), _WRKey(), object()
    cache = weakref_lru_cache.weakref_lru_cache(
        lambda: (ctx_elem, True, 7), _counter(), 4
    )
    dyn_kw = "".join(["k", "w"])
    sub = UnequalTuple((elem, 1))
    got = [cache(wk, (elem, 1)), cache(wk, (elem, 1))]
    got += [cache(wk, (elem, 1), kw=2), cache(wk, (elem, 1), **{dyn_kw: 2})]
    got += [cache(wk, (_EqKey(3),)), cache(wk, (_EqKey(3),))]
    got += [cache(wk, sub), cache(wk, sub), cache(wk, UnequalTuple((elem, 1)))]
    self.assertEqual(got, [1, 1, 2, 2, 3, 3, 4, 4, 5])
    self.assertEqual(cache.cache_info().hits, 4)

  def testFailedCallAndReentrantWeakKeyEqClear(self):
    wk = _WRKey()
    for make in (
        lambda fn: weakref_lru_cache.weakref_lru_cache(lambda: None, fn, 16),
        lambda fn: _multi_cache(fn, weak_types=[_WRKey]),
    ):
      fail = True

      def fn(w, x, f=lambda: fail):
        del w
        if f():
          raise RuntimeError("boom")
        return x + 1

      cache = make(fn)
      with self.assertRaisesRegex(RuntimeError, "boom"):
        cache(wk, 10)
      fail = False
      self.assertEqual(cache(wk, 10), 11)

    rc = weakref_lru_cache.weakref_lru_cache(lambda: None, lambda w, x: x, 16)
    ceq = lambda *_: (rc.cache_clear(), False)[1]
    k1, k2 = _EqKey(h=99, eq=ceq), _EqKey(h=99, eq=ceq)
    self.assertEqual((rc(k1, 1), rc(k2, 2)), (1, 2))

  def testIdenticalWeakKeySkipsEqOnFastAndSlowPaths(self):
    cache = weakref_lru_cache.weakref_lru_cache(lambda: None, _counter(), 16)
    k1 = _EqKey(h=42, eq=_raise_eq)
    got = [cache(k1, 1), cache(k1, 1), cache(k1, 2)]
    got += [cache(k1, _EqKey(3)), cache(k1, _EqKey(3))]
    self.assertEqual(got, [1, 1, 2, 3, 3])
    info = cache.cache_info()
    self.assertEqual((info.hits, info.misses), (2, 3))
    with self.assertRaisesRegex(
        ValueError, r"(?s)should be comparable using __eq__.*eq failed"
    ):
      cache(_EqKey(h=42, eq=_raise_eq), 1)
    mc = weakref_lru_cache.weakref_lru_cache(
        lambda: None, _counter(), 16, num_weakrefs=2
    )
    nr1, nr2 = _EqKey(h=77, eq=lambda *_: False), _EqKey(
        h=77, eq=lambda *_: False
    )
    self.assertEqual((mc(nr1, nr2, 1), mc(nr1, nr2, 1)), (1, 1))
    self.assertEqual((mc.cache_info().hits, mc.cache_info().misses), (1, 1))

  @parameterized.parameters(1, 2)
  def testFastWeakKeyViewSafeEqualBrcReentrancy(self, num_weakrefs):
    box = []
    t = threading.Thread(target=lambda: box.append(_WRKey()))
    t.start()
    t.join()
    wargs = lambda last: (box[0],) * (num_weakrefs - 1) + (last,)
    mk = lambda: _EqKey(h=0, eq=lambda a, b: a is b)
    pinned = [mk() for _ in range(32)]
    for on_del_kind, probe_kind in itertools.product(
        ("clear", "rehash", "evict"), ("miss", "hit")
    ):
      with self.subTest(on_del=on_del_kind, probe=probe_kind):
        cache = weakref_lru_cache.weakref_lru_cache(
            lambda: None, lambda *a: a[-1], 2048, num_weakrefs=num_weakrefs
        )
        victims, keeper, miss_key = [mk()], mk(), mk()
        self.assertEqual(cache(*wargs(victims[0]), 2), 2)
        self.assertEqual(cache(*wargs(keeper), 0), 0)
        on_del = {
            "clear": cache.cache_clear,
            "rehash": lambda c=cache: [
                c(*wargs(k), i + 100) for i, k in enumerate(pinned)
            ],
            "evict": victims.clear,
        }[on_del_kind]
        target, exp = (miss_key, 1) if probe_kind == "miss" else (keeper, 0)
        out = []
        self._run_with_brc_hook(
            on_del,
            lambda c=cache, a=wargs(target), v=exp, o=out: o.append(c(*a, v)),
        )
        self.assertEqual(out, [exp])
        self.assertEqual(cache(*wargs(miss_key), 1), 1)
        self.assertEqual(cache(*wargs(keeper), 0), 0)
        gc.collect()
        self.assertLessEqual(cache.cache_info().currsize, 3 + len(pinned))

  def testMultiWeakrefLRUCacheFastPath(self):
    # Identical weak-typed leaves skip __eq__; strong leaves compare by value.
    mc1 = _multi_cache(_counter(), weak_types=[_WeakEqKey])
    k = _WeakEqKey(h=42, eq=_raise_eq)
    got1 = [mc1(k, 1), mc1(k, 1), mc1((k, 1), {"a": k, "b": 2})]
    got1 += [
        mc1((k, 1), {"a": k, "b": 2}),
        mc1(k, _EqKey(3)),
        mc1(k, _EqKey(3)),
    ]
    got1 += [mc1(k, x=_EqKey(4)), mc1(k, x=_EqKey(4))]
    self.assertEqual(got1, [1, 1, 2, 2, 3, 3, 4, 4])
    self.assertEqual((mc1.cache_info().hits, mc1.cache_info().misses), (4, 4))

    # Hash-colliding strong leaves, different treedefs, kwnames, and arity.
    mc2 = _multi_cache(_counter(), weak_types=[_WRKey])
    wk, cv = _WRKey(), lambda v: _EqKey(v, h=7)
    got2 = [mc2(wk, cv(1)), mc2(wk, cv(2)), mc2(wk, cv(1)), mc2(wk, cv(2))]
    got2 += [mc2(wk, (cv(1),)), mc2(wk, {"a": cv(1)}), mc2(wk, a=cv(1))]
    got2 += [mc2(wk, b=cv(1)), mc2(wk, cv(1), cv(1)), mc2(wk, (cv(1),))]
    got2.append(mc2(wk, a=cv(1)))
    self.assertEqual(got2, [1, 2, 1, 2, 3, 4, 5, 6, 7, 3, 5])
    self.assertEqual((mc2.cache_info().hits, mc2.cache_info().misses), (4, 7))

  @parameterized.parameters(False, True)
  def testMultiWeakrefLRUCacheReentrantStrongKeyEqClear(self, eq_result):
    cache = _multi_cache(_counter(), weak_types=[_WRKey])
    wk = _WRKey()
    rk = lambda: _EqKey(h=99, eq=lambda *_: (cache.cache_clear(), eq_result)[1])
    got = [cache(wk, rk()), cache(wk, rk())]
    got += [cache(wk, (rk(),)), cache(wk, (rk(),))]
    self.assertEqual(got, [1, 2, 3, 4])
    self.assertLessEqual(cache.cache_info().currsize, 1)


class WeakKeyWeakValueCacheTest(absltest.TestCase):

  def testBasic(self):
    class WRKey:
      pass

    class WRValue:
      pass

    call_count = 0

    def compute(x):
      nonlocal call_count
      call_count += 1
      return WRValue()

    cache = weakref_lru_cache.weak_key_weak_value_cache(compute)

    k1 = WRKey()
    v1 = cache(k1)
    self.assertEqual(call_count, 1)

    v2 = cache(k1)
    self.assertEqual(call_count, 1)
    self.assertIs(v1, v2)

    k2 = WRKey()
    _ = cache(k2)
    self.assertEqual(call_count, 2)

    del k1
    gc.collect()

    k1 = WRKey()
    v3 = cache(k1)
    self.assertEqual(call_count, 3)
    self.assertIsNot(v3, v1)

  def testTraversal(self):
    class WRKey:
      pass

    def compute(x):
      return x

    cache = weakref_lru_cache.weak_key_weak_value_cache(compute)

    k1 = WRKey()
    cache(k1)

    expected_refs = [
        compute,
        weakref.getweakrefs(k1)[0],
    ]
    referents = gc.get_referents(cache)
    for ref in expected_refs:
      self.assertIn(ref, referents)

  def testMultiThreaded(self):
    class WeakKey:
      pass

    class WeakValue:
      pass

    def compute(x):
      return WeakValue()

    cache = weakref_lru_cache.weak_key_weak_value_cache(compute)

    num_threads = 10
    actions_per_thread = 1000

    keys = [WeakKey() for _ in range(10)]
    values = []
    lock = threading.Lock()

    def worker():
      for _ in range(actions_per_thread):
        choice = random.random()
        if choice < 0.4:
          with lock:
            if keys:
              k = random.choice(keys)
            else:
              k = WeakKey()
              keys.append(k)
          v = cache(k)
          with lock:
            values.append(v)
        elif choice < 0.6:
          k = WeakKey()
          v = cache(k)
          with lock:
            keys.append(k)
            values.append(v)
        elif choice < 0.8:
          with lock:
            if keys:
              keys.pop(random.randrange(len(keys)))
        elif choice < 0.95:
          with lock:
            if values:
              values.pop(random.randrange(len(values)))
        else:
          gc.collect()

    threads = [threading.Thread(target=worker) for _ in range(num_threads)]
    for t in threads:
      t.start()
    for t in threads:
      t.join()

  def testMultiThreadedCrossThreadEviction(self):
    # Under free-threaded Python, Py_DECREF on an object created by another
    # thread queues it onto the owning thread's biased-reference-counting (BRC)
    # bucket, acquiring a bucket lock that suspends active critical sections if
    # contended. If the cache decrefs weakrefs inside its critical section,
    # eviction and insertion can interleave mid-update and corrupt the maps.
    class WeakObj:
      pass

    keys = [WeakObj() for _ in range(32)]
    val_slots: list[object] = [None] * len(keys)
    cache = weakref_lru_cache.weak_key_weak_value_cache(lambda _: WeakObj())
    stop = threading.Event()
    hammer_lists: list[list[object]] = [[] for _ in range(8)]
    barrier = threading.Barrier(1 + len(hammer_lists) + 4)

    def producer():
      # Allocate dummy objects on this thread so hammer threads contend this
      # thread's BRC bucket lock when they drop them below.
      for i in range(len(hammer_lists)):
        hammer_lists[i] = [object() for _ in range(100000)]
      barrier.wait()
      for _ in range(4000):
        for i, k in enumerate(keys):
          val_slots[i] = cache(k)
      stop.set()

    def hammer(idx):
      # Drop producer-owned objects in a tight loop to keep producer's BRC
      # bucket lock contended.
      barrier.wait()
      objs = hammer_lists[idx]
      hammer_lists[idx] = []
      while objs and not stop.is_set():
        del objs[-64:]

    def worker(idx):
      # Evict and re-populate cache entries from non-producer threads so
      # producer-owned weakrefs are decref'd against the contended bucket lock.
      barrier.wait()
      while not stop.is_set():
        slot = idx % len(keys)
        idx += 1
        val_slots[slot] = None
        _ = cache(keys[slot])

    threads = [
        threading.Thread(target=producer),
        *(
            threading.Thread(target=hammer, args=(i,))
            for i in range(len(hammer_lists))
        ),
        *(threading.Thread(target=worker, args=(i,)) for i in range(4)),
    ]
    for t in threads:
      t.start()
    for t in threads:
      t.join()


class StrongLRUCacheTest(absltest.TestCase):

  def testBasic(self):
    call_count = 0
    def f(x, y):
      nonlocal call_count
      call_count += 1
      return x + y

    cache = weakref_lru_cache.strong_lru_cache(f, lambda: None, 2048)

    self.assertEqual(cache(1, 2), 3)
    self.assertEqual(call_count, 1)

    # Hit
    self.assertEqual(cache(1, 2), 3)
    self.assertEqual(call_count, 1)

    # Miss
    self.assertEqual(cache(2, 3), 5)
    self.assertEqual(call_count, 2)

    self.assertEqual(len(cache.cache_keys()), 2)
    cache.cache_clear()
    self.assertEqual(len(cache.cache_keys()), 0)

  def testEvictionIsLRU(self):
    cache = weakref_lru_cache.strong_lru_cache(
        lambda x: x, lambda: None, 2, num_shards=1
    )

    cache(1)
    cache(2)
    cache(3)  # evicts 1

    info = cache.cache_info()
    self.assertEqual(info.misses, 3)
    self.assertEqual(info.hits, 0)

    cache(2)  # hit
    info = cache.cache_info()
    self.assertEqual(info.hits, 1)

    cache(1)  # miss (evicted)
    info = cache.cache_info()
    self.assertEqual(info.misses, 4)

  def testRecursiveFunction(self):
    def recursive_fn(x):
      return cache(x)

    cache = weakref_lru_cache.strong_lru_cache(
        recursive_fn, lambda: None, 2048
    )

    with self.assertRaisesRegex(RecursionError, "Recursively calling"):
      cache(1)

  def testMultiThreaded(self):
    cache = weakref_lru_cache.strong_lru_cache(
        lambda x: x, lambda: None, 2048
    )
    num_threads = 10
    actions_per_thread = 100

    def worker():
      for i in range(actions_per_thread):
        cache(i % 10)
        cache.cache_info()

    threads = [threading.Thread(target=worker) for _ in range(num_threads)]
    for t in threads:
      t.start()
    for t in threads:
      t.join()

  def testShardedCache(self):
    cache = weakref_lru_cache.strong_lru_cache(
        lambda x: x, lambda: None, maxsize=12, num_shards=4
    )
    # Each shard has max size (12 + 3) / 4 = 3. Total max size is 12.
    for i in range(20):
      cache(i)

    info = cache.cache_info()
    self.assertLessEqual(info.currsize, 12)

    cache.cache_clear()
    info = cache.cache_info()
    self.assertEqual(info.currsize, 0)

  def testPickle(self):
    import pickle

    cache = weakref_lru_cache.strong_lru_cache(
        _dummy_target_fn, _dummy_context_fn, maxsize=10, num_shards=2
    )
    self.assertEqual(cache(3), 6)
    self.assertEqual(cache.cache_info().currsize, 1)

    # Serialize and deserialize
    serialized = pickle.dumps(cache)
    cache_2 = pickle.loads(serialized)

    # Verify the unpickled cache has the same config but is empty
    self.assertEqual(cache_2.cache_info().maxsize, 10)
    self.assertEqual(cache_2.cache_info().currsize, 0)

    # Verify it still functions correctly
    self.assertEqual(cache_2(3), 6)
    self.assertEqual(cache_2.cache_info().currsize, 1)

  def testInvalidNumShards(self):
    for num_shards in (0, -1):
      with self.assertRaisesRegex(ValueError, "num_shards must be positive"):
        cache = weakref_lru_cache.StrongLRUCache.__new__(
            weakref_lru_cache.StrongLRUCache
        )
        cache.__setstate__({
            "version": 1,
            "fn": _dummy_target_fn,
            "cache_context_fn": _dummy_context_fn,
            "maxsize": 10,
            "explain": None,
            "num_shards": num_shards,
        })
      with self.assertRaisesRegex(ValueError, "num_shards must be positive"):
        weakref_lru_cache.strong_lru_cache(
            _dummy_target_fn, _dummy_context_fn, num_shards=num_shards
        )


if __name__ == "__main__":
  absltest.main()
