/* Copyright 2026 The JAX Authors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "jaxlib/weak_key_weak_value_cache.h"

#include <Python.h>

#include <exception>
#include <functional>
#include <utility>

#include "absl/container/flat_hash_map.h"
#include "absl/log/check.h"
#include "nanobind/nanobind.h"
#include "jaxlib/free_threading.h"
#include "jaxlib/nb_class_ptr.h"

namespace nb = nanobind;

namespace jax {

namespace {

// Dereferences a weakref without calling into Python or decref'ing any objects.
// Returns an invalid (null) nb::object if the referent is dead.
nb::object TryGetWeakref(const nb::weakref& wr) {
#if PY_VERSION_HEX >= 0x030D0000
  PyObject* obj = nullptr;
  int res = PyWeakref_GetRef(wr.ptr(), &obj);
  if (res < 0) {
    throw nb::python_error();
  }
  return nb::steal<nb::object>(obj);
#else
  PyObject* obj = PyWeakref_GetObject(wr.ptr());
  if (obj == nullptr) {
    throw nb::python_error();
  }
  if (obj == Py_None) {
    return nb::object();
  }
  return nb::borrow<nb::object>(obj);
#endif
}

}  // namespace

void WeakKeyWeakValueCache::OnWeakrefDestroyed(PyObject* weakref_obj) {
  // Move the erased weakrefs out before destroying them so that Py_DECREF
  // (which under free-threading may queue/merge biased refcounts and invoke
  // arbitrary destructors or acquire detaching locks) runs outside mu_.
  nb::object erased_first;
  nb::object erased_second;
  {
    ft_lock_guard lock(mu_);
    auto it = weakref_to_key_.find(weakref_obj);
    if (it != weakref_to_key_.end()) {
      PyObject* x_id = it->second;
      auto entry_it = entries_.find(x_id);
      CHECK(entry_it != entries_.end());
      erased_first = std::move(entry_it->second.first);
      erased_second = std::move(entry_it->second.second);
      PyObject* first = erased_first.ptr();
      PyObject* second = erased_second.ptr();
      weakref_to_key_.erase(it);
      weakref_to_key_.erase(first == weakref_obj ? second : first);
      entries_.erase(entry_it);
    }
  }
}

nb_class_ptr<WeakKeyWeakValueCache> WeakKeyWeakValueCache::Create(
    std::function<nb::object(nb::handle)> fn) {
  auto self = make_nb_class<WeakKeyWeakValueCache>(std::move(fn));
  self->weakref_callback_ = nb::cast<nb::callable>(nb::cpp_function(
      [this_weak = nb::weakref(self)](nb::handle dying_weakref) {
        nb::object py_cache = this_weak();
        if (py_cache.is_none()) return;
        nb::cast<WeakKeyWeakValueCache*>(py_cache)->OnWeakrefDestroyed(
            dying_weakref.ptr());
      }));
  return self;
}

nb_class_ptr<WeakKeyWeakValueCache> WeakKeyWeakValueCache::Create(
    nb::callable fn) {
  nb::callable fn_copy = fn;
  auto self = Create([fn = std::move(fn)](nb::handle x) -> nb::object {
    return fn(x);
  });
  self->py_fn_ = std::move(fn_copy);
  return self;
}

nanobind::object WeakKeyWeakValueCache::Call(nanobind::handle x) {
  {
    nb::object x_ref;
    nb::object ans;
    {
      ft_lock_guard lock(mu_);
      auto it = entries_.find(x.ptr());
      if (it != entries_.end()) {
        x_ref = TryGetWeakref(it->second.first);
        ans = TryGetWeakref(it->second.second);
      }
    }
    // Another thread might have freed one or both of the weakrefs, so
    // check they are valid.
    if (ans.is_valid() && x_ref.ptr() == x.ptr()) {
      return ans;
    }
  }

  nb::object result = fn_(x);
  if (!result) return nb::object();

  nb::weakref xref(x, weakref_callback_);
  nb::weakref ansref(result, weakref_callback_);
  nb::object existing_x;
  nb::object existing_ans;
  nb::object old_xref;
  nb::object old_ansref;
  {
    ft_lock_guard lock(mu_);
    auto [it, inserted] =
        entries_.try_emplace(x.ptr(), std::move(xref), std::move(ansref));
    if (inserted) {
      weakref_to_key_[it->second.first.ptr()] = x.ptr();
      weakref_to_key_[it->second.second.ptr()] = x.ptr();
    } else {
      existing_x = TryGetWeakref(it->second.first);
      existing_ans = TryGetWeakref(it->second.second);
      if (!existing_ans.is_valid() || existing_x.ptr() != x.ptr()) {
        // There is already an entry, but its key or value is dead (its weakref
        // callback has not yet run). Replace the dead weakref(s) and defer
        // decref of the old weakref(s) until after mu_ is released.
        if (existing_x.ptr() != x.ptr()) {
          old_xref = std::move(it->second.first);
          weakref_to_key_.erase(old_xref.ptr());
          it->second.first = std::move(xref);
          weakref_to_key_[it->second.first.ptr()] = x.ptr();
        }
        old_ansref = std::move(it->second.second);
        weakref_to_key_.erase(old_ansref.ptr());
        it->second.second = std::move(ansref);
        weakref_to_key_[it->second.second.ptr()] = x.ptr();
      }
    }
  }

  if (existing_ans.is_valid() && existing_x.ptr() == x.ptr()) {
    return existing_ans;
  }
  return result;
}

PyObject* WeakKeyWeakValueCache::VectorCall(PyObject* self_obj,
                                            PyObject* const* args,
                                            Py_ssize_t nargs) {
  try {
    if (!nb::inst_ready(self_obj)) {
      PyErr_SetString(PyExc_TypeError, "Uninitialized WeakKeyWeakValueCache");
      return nullptr;
    }
    WeakKeyWeakValueCache* self = nb::inst_ptr<WeakKeyWeakValueCache>(self_obj);

    if (nargs != 1) {
      PyErr_SetString(
          PyExc_TypeError,
          "WeakKeyWeakValueCache expects exactly one positional argument");
      return nullptr;
    }

    return self->Call(args[0]).release().ptr();
  } catch (nb::python_error& e) {
    e.restore();
    return nullptr;
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
}

/*static*/ int WeakKeyWeakValueCache::tp_traverse(PyObject* self_obj,
                                                  visitproc visit, void* arg) {
  Py_VISIT(Py_TYPE(self_obj));
  if (!nb::inst_ready(self_obj)) {
    return 0;
  }
  WeakKeyWeakValueCache* self = nb::inst_ptr<WeakKeyWeakValueCache>(self_obj);
  // Do not lock mu_ (an ft_mutex / PyMutex) here. Python GC is stop-the-world
  // even under free-threading, so no attached Python thread can mutate entries_
  // concurrently. Moreover, acquiring a PyMutex during tp_traverse deadlocks if
  // another thread was unparked on that PyMutex while detached and is waiting
  // in tstate_wait_attach for GC to finish.
  Py_VISIT(self->py_fn_.ptr());
  Py_VISIT(self->weakref_callback_.ptr());
  for (const auto& kv : self->entries_) {
    Py_VISIT(kv.second.first.ptr());
    Py_VISIT(kv.second.second.ptr());
  }
  return 0;
}

/*static*/ int WeakKeyWeakValueCache::tp_clear(PyObject* self_obj) {
  if (!nb::inst_ready(self_obj)) {
    return 0;
  }
  WeakKeyWeakValueCache* self = nb::inst_ptr<WeakKeyWeakValueCache>(self_obj);
  std::function<nb::object(nb::handle)> fn;
  nb::callable py_fn;
  nb::callable weakref_callback;
  absl::flat_hash_map<PyObject*, std::pair<nb::weakref, nb::weakref>> entries;
  {
    ft_lock_guard lock(self->mu_);
    fn = std::move(self->fn_);
    py_fn = std::move(self->py_fn_);
    weakref_callback = std::move(self->weakref_callback_);
    entries = std::move(self->entries_);
    self->entries_.clear();
    self->weakref_to_key_.clear();
  }
  return 0;
}

/*static*/ PyType_Slot WeakKeyWeakValueCache::slots_[] = {
    {Py_tp_traverse, (void*)WeakKeyWeakValueCache::tp_traverse},
    {Py_tp_clear, (void*)WeakKeyWeakValueCache::tp_clear},
    {0, nullptr},
};

void WeakKeyWeakValueCache::Register(nb::module_& m) {
  static PyMethodDef call_def = {
      "__call__",
      reinterpret_cast<PyCFunction>(WeakKeyWeakValueCache::VectorCall),
      METH_FASTCALL, "Calls the weak key weak value cache."};

  nb::class_<WeakKeyWeakValueCache> weak_key_weak_value_cache(
      m, "WeakKeyWeakValueCache", nb::is_weak_referenceable(),
      nb::type_slots(WeakKeyWeakValueCache::slots_));

  weak_key_weak_value_cache.attr("__call__") =
      nb::steal<nb::object>(PyDescr_NewMethod(
          reinterpret_cast<PyTypeObject*>(weak_key_weak_value_cache.ptr()),
          &call_def));

  m.def(
      "weak_key_weak_value_cache",
      [](nb::callable fn) {
        return WeakKeyWeakValueCache::Create(std::move(fn));
      },
      nb::arg("fn"));
}

}  // namespace jax
