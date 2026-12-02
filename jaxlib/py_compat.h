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

#ifndef JAXLIB_PY_COMPAT_H_
#define JAXLIB_PY_COMPAT_H_

#include <Python.h>

#include "nanobind/nanobind.h"

namespace jax {

// Compatibility wrapper around PyWeakref_GetRef (added in Python 3.13).
// Returns a new strong reference to the referenced object, or an invalid
// nanobind::object if the weakref is dead. Throws nanobind::python_error on
// error.
inline nanobind::object WeakrefGetRef(const nanobind::weakref& ref) {
#if PY_VERSION_HEX >= 0x030D0000
  PyObject* obj = nullptr;
  if (PyWeakref_GetRef(ref.ptr(), &obj) < 0) {
    throw nanobind::python_error();
  }
  return nanobind::steal<nanobind::object>(obj);
#else
  PyObject* obj = PyWeakref_GetObject(ref.ptr());
  if (!obj) {
    throw nanobind::python_error();
  }
  if (obj == Py_None) {
    return nanobind::object();
  }
  return nanobind::borrow<nanobind::object>(obj);
#endif
}

}  // namespace jax

#endif  // JAXLIB_PY_COMPAT_H_
