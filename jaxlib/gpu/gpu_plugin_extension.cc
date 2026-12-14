/* Copyright 2024 The JAX Authors.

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

#include "jaxlib/gpu/gpu_plugin_extension.h"

#include <Python.h>

#include <cstddef>
#include <exception>
#include <string>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "nanobind/nanobind.h"
#include "nanobind/stl/string.h"  // IWYU pragma: keep
#include "nanobind/stl/string_view.h"  // IWYU pragma: keep
#include "jaxlib/kernel_nanobind_helpers.h"
#include "xla/ffi/api/c_api.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_ffi_extension.h"
#include "xla/pjrt/c/pjrt_c_api_gpu_extension.h"
#include "xla/pjrt/c/pjrt_c_api_helpers.h"
#include "xla/pjrt/c/pjrt_c_api_status_utils.h"
#include "xla/pjrt/exceptions.h"
#include "xla/pjrt/status_casters.h"
#include "xla/tsl/python/lib/core/numpy.h"
#include "xla/util.h"

namespace nb = nanobind;

namespace jax {

namespace {

absl::Status RegisterCustomCallTarget(const PJRT_Api* c_api,
                                      const char* fn_name_c_str,
                                      size_t fn_name_size, nb::object fn,
                                      int api_version,
                                      XLA_FFI_Handler_Traits traits) {
  const PJRT_Gpu_Custom_Call* custom_call_ext =
      pjrt::FindExtension<PJRT_Gpu_Custom_Call>(
          c_api, PJRT_Extension_Type::PJRT_Extension_Type_Gpu_Custom_Call);
  if (custom_call_ext == nullptr) {
    return xla::Unimplemented(
        "The plugin does not have a custom call extension.");
  }
  PJRT_Gpu_Register_Custom_Call* register_custom_call =
      custom_call_ext->custom_call;

  bool handles_traits =
      custom_call_ext->base.struct_size >=
          PJRT_STRUCT_SIZE(PJRT_Gpu_Custom_Call, custom_call_handles_traits) &&
      custom_call_ext->custom_call_handles_traits;

  if (traits != 0 && !handles_traits) {
    return xla::Unimplemented(
        "The plugin does not support custom call traits.");
  }

  PJRT_Gpu_Register_Custom_Call_Args args = {};
  args.struct_size = PJRT_Gpu_Register_Custom_Call_Args_STRUCT_SIZE;
  args.function_name = fn_name_c_str;
  args.function_name_size = fn_name_size;

#if PJRT_API_GPU_EXTENSION_VERSION >= 1
  args.api_version = api_version;
#endif
#if PJRT_API_GPU_EXTENSION_VERSION >= 3
  args.traits = traits;
#endif

  auto as_capsule = [](nb::object obj) -> absl::StatusOr<nb::capsule> {
    nb::capsule capsule;
    if (!nb::try_cast<nb::capsule>(obj, capsule)) {
      return absl::InvalidArgumentError(
          "Custom call target registration requires handlers as PyCapsules");
    }
    return capsule;
  };

#if PJRT_API_GPU_EXTENSION_VERSION <= 1
  ABSL_ASSIGN_OR_RETURN(nb::capsule fn_execute, as_capsule(fn));
  args.custom_call_function = fn_execute.data();
  RETURN_STATUS_IF_PJRT_ERROR(register_custom_call(&args), c_api);
  return absl::OkStatus();
#else
  args.handler_instantiate = nullptr;
  args.handler_prepare = nullptr;
  args.handler_initialize = nullptr;
  args.handler_execute = nullptr;

  // Register legacy custom call target (untyped void* API).
  if (api_version == 0) {
    ABSL_ASSIGN_OR_RETURN(nb::capsule capsule_execute, as_capsule(fn));
    args.handler_execute = capsule_execute.data();
    RETURN_STATUS_IF_PJRT_ERROR(register_custom_call(&args), c_api);
    return absl::OkStatus();
  }

  // Register XLA FFI handler (typed API with explicit function signatures).
  if (api_version == 1) {
    auto capsule_execute = as_capsule(fn);
    if (capsule_execute.ok()) {
      args.handler_execute = capsule_execute->data();
      RETURN_STATUS_IF_PJRT_ERROR(register_custom_call(&args), c_api);
      return absl::OkStatus();
    }

    nb::dict bundle;
    if (nb::try_cast<nb::dict>(fn, bundle)) {
      auto handler = [&](const char* name) -> absl::StatusOr<void*> {
        if (!bundle.contains(name)) return nullptr;
        ABSL_ASSIGN_OR_RETURN(nb::capsule capsule, as_capsule(bundle[name]));
        return capsule.data();
      };

      ABSL_ASSIGN_OR_RETURN(args.handler_instantiate, handler("instantiate"));
      ABSL_ASSIGN_OR_RETURN(args.handler_prepare, handler("prepare"));
      ABSL_ASSIGN_OR_RETURN(args.handler_initialize, handler("initialize"));
      ABSL_ASSIGN_OR_RETURN(args.handler_execute, handler("execute"));
#if PJRT_API_GPU_EXTENSION_VERSION >= 4
      ABSL_ASSIGN_OR_RETURN(args.handler_record, handler("record"));
#endif
      RETURN_STATUS_IF_PJRT_ERROR(register_custom_call(&args), c_api);
      return absl::OkStatus();
    }

    return absl::InvalidArgumentError(
        "Unsupported custom call target type for api_version=1");
  }

  return absl::UnimplementedError(absl::StrFormat(
      "API version %d is not supported by RegisterCustomCallTarget. "
      "Supported versions are 0 and 1.",
      api_version));
#endif
}

absl::Status RegisterCustomType(const PJRT_Api* c_api,
                                const char* type_name_c_str,
                                size_t type_name_size, nb::object type) {
  const PJRT_FFI_Extension* ffi_ext = pjrt::FindExtension<PJRT_FFI_Extension>(
      c_api, PJRT_Extension_Type::PJRT_Extension_Type_FFI);
  if (ffi_ext == nullptr) {
    return xla::Unimplemented("The plugin does not have the FFI extension.");
  }

  XLA_FFI_TypeId* type_id = nullptr;
  XLA_FFI_TypeInfo* type_info = nullptr;

  auto as_capsule = [](nb::object obj) -> absl::StatusOr<nb::capsule> {
    nb::capsule capsule;
    if (!nb::try_cast<nb::capsule>(obj, capsule)) {
      return absl::InvalidArgumentError(
          "Custom type registration requires handlers as PyCapsules");
    }
    return capsule;
  };

  // Extract XLA_FFI_TypeId and optional XLA_FFI_TypeInfo from the type dict.
  nb::dict type_dict;
  if (!nb::try_cast<nb::dict>(type, type_dict) ||
      !type_dict.contains("type_id")) {
    return absl::InvalidArgumentError(
        "The type_id argument to register_custom_call_type must be a "
        "dictionary holding a pointer to a XLA_FFI_TypeId in `type_id` and "
        "optional pointer to a XLA_FFI_TypeInfo in `type_info` fields.");
  }

  ABSL_ASSIGN_OR_RETURN(auto type_id_capsule, as_capsule(type_dict["type_id"]));
  type_id = static_cast<XLA_FFI_TypeId*>(type_id_capsule.data());

  if (type_dict.contains("type_info")) {
    ABSL_ASSIGN_OR_RETURN(auto type_info_capsule,
                          as_capsule(type_dict["type_info"]));
    type_info = static_cast<XLA_FFI_TypeInfo*>(type_info_capsule.data());
  }

  PJRT_FFI_Type_Info pjrt_type_info{
      .deleter = type_info ? type_info->deleter : nullptr,
  };

  PJRT_FFI_Type_Register_Args args{
      .struct_size = PJRT_FFI_Type_Register_Args_STRUCT_SIZE,
      .type_name = type_name_c_str,
      .type_name_size = type_name_size,
      .type_id = type_id->type_id,
      .type_info = &pjrt_type_info,
  };
  RETURN_STATUS_IF_PJRT_ERROR(ffi_ext->type_register(&args), c_api);

  // Return registered type id to the caller.
  type_id->type_id = args.type_id;
  return absl::OkStatus();
}

// Translates xla::XlaRuntimeError into _jax.JaxRuntimeError locally within the
// GPU plugin extension. When each extension statically links libc++ and uses
// isolated nanobind internals, _jax's translator is not visible here and
// nanobind's default translator would otherwise downgrade XlaRuntimeError to a
// plain RuntimeError.
void TranslateXlaRuntimeError(const std::exception_ptr& p, void*) {
  try {
    if (p) {
      std::rethrow_exception(p);
    }
  } catch (const xla::XlaRuntimeError& e) {
    int code = static_cast<int>(absl::StatusCode::kUnknown);
    std::string msg(e.what());
    if (e.status().has_value()) {
      code = static_cast<int>(e.status()->code());
    }
    try {
      // Lazily import the canonical Python JaxRuntimeError class so no C++
      // nanobind state is shared across .so / libc++ boundaries.
#ifdef PLATFORM_GOOGLE
      nb::object exc_type =
          nb::module_::import_("jax.jaxlib._jax").attr("JaxRuntimeError");
#else
      nb::object exc_type =
          nb::module_::import_("jaxlib._jax").attr("JaxRuntimeError");
#endif
      nb::object exc_inst = exc_type(msg, code);
      PyErr_SetObject(exc_type.ptr(), exc_inst.ptr());
    } catch (nb::python_error&) {
      PyErr_SetString(PyExc_RuntimeError, msg.c_str());
    }
  }
}

}  //  namespace

void BuildGpuPluginExtension(nanobind::module_& m) {
  tsl::ImportNumpy();
  // Register a local XlaRuntimeError translator for this extension's
  // nanobind internals.
  nb::register_exception_translator(TranslateXlaRuntimeError);

  m.def(
      "register_custom_call_target",
      [](nb::capsule c_api, nb::object fn_name_py, nb::object fn,
         nb::str xla_platform_name, int api_version,
         XLA_FFI_Handler_Traits traits) {
        const char* fn_name_c_str;
        size_t fn_name_size;
        nb::str fn_name_bn_str;
        if (nb::try_cast<nb::str>(fn_name_py, fn_name_bn_str)) {
          fn_name_c_str = fn_name_bn_str.c_str();
          fn_name_size = nb::len(fn_name_bn_str);
        } else {
          nb::bytes bytes = nb::cast<nb::bytes>(fn_name_py);
          fn_name_c_str = bytes.c_str();
          fn_name_size = bytes.size();
        }
        xla::ThrowIfError(RegisterCustomCallTarget(
            static_cast<const PJRT_Api*>(c_api.data()), fn_name_c_str,
            fn_name_size, std::move(fn), api_version, traits));
      },
      nb::arg("c_api"), nb::arg("fn_name"), nb::arg("fn"),
      nb::arg("xla_platform_name"), nb::arg("api_version") = 0,
      nb::arg("traits") = 0);
  m.def(
      "register_custom_type",
      [](nb::capsule c_api, nb::str type_name_py, nb::object type) {
        const char* type_name_c_str = type_name_py.c_str();
        size_t type_name_size = nb::len(type_name_py);
        xla::ThrowIfError(RegisterCustomType(
            static_cast<const PJRT_Api*>(c_api.data()), type_name_c_str,
            type_name_size, std::move(type)));
      },
      nb::arg("c_api"), nb::arg("type_name"), nb::arg("type_id"));
}

}  // namespace jax
