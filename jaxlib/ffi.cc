/* Copyright 2025 The JAX Authors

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

#include "jaxlib/ffi.h"

#include <Python.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "include/dlpack/dlpack.h"
#include "nanobind/nanobind.h"
#include "nanobind/stl/optional.h"  // IWYU pragma: keep
#include "nanobind/stl/pair.h"  // IWYU pragma: keep
#include "nanobind/stl/string.h"  // IWYU pragma: keep
#include "nanobind/stl/string_view.h"  // IWYU pragma: keep
#include "nanobind/stl/vector.h"  // IWYU pragma: keep
#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/ffi.h"
#include "xla/ffi/ffi_interop.h"
#include "xla/ffi/ffi_registry.h"
#include "xla/pjrt/host_callback.h"
#include "xla/pjrt/status_casters.h"
#include "xla/python/dlpack_types.h"
#include "xla/python/nb_numpy.h"
#include "xla/python/types.h"
#include "xla/service/custom_call_target_registry.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/xla_data.pb.h"

namespace jax {

namespace ffi = xla::ffi;
namespace nb = nanobind;

namespace {
const char* const kDlTensorCapsuleName = "dltensor";
const char* const kDlTensorVersionedCapsuleName = "dltensor_versioned";

template <typename ManagedTensor>
struct DLPackTensor {
  std::vector<int64_t> shape;
  ManagedTensor tensor;
};

template <typename ManagedTensor>
void DLPackTensorDeleter(ManagedTensor* t) {
  if (t) {
    delete static_cast<DLPackTensor<ManagedTensor>*>(t->manager_ctx);
  }
}

xla::PrimitiveType PrimitiveTypeForFfiDataType(ffi::DataType dtype) {
  using enum xla::PrimitiveType;
  switch (dtype) {
    case ffi::DataType::INVALID:
      return PRIMITIVE_TYPE_INVALID;
    case ffi::PRED:
      return PRED;
    case ffi::S1:
      return S1;
    case ffi::S2:
      return S2;
    case ffi::S4:
      return S4;
    case ffi::S8:
      return S8;
    case ffi::S16:
      return S16;
    case ffi::S32:
      return S32;
    case ffi::S64:
      return S64;
    case ffi::U1:
      return U1;
    case ffi::U2:
      return U2;
    case ffi::U4:
      return U4;
    case ffi::U8:
      return U8;
    case ffi::U16:
      return U16;
    case ffi::U32:
      return U32;
    case ffi::U64:
      return U64;
    case ffi::F16:
      return F16;
    case ffi::F32:
      return F32;
    case ffi::F64:
      return F64;
    case ffi::BF16:
      return BF16;
    case ffi::C64:
      return C64;
    case ffi::C128:
      return C128;
    case ffi::TOKEN:
      return TOKEN;
    case ffi::F8E5M2:
      return F8E5M2;
    case ffi::F8E4M3:
      return F8E4M3;
    case ffi::F8E4M3FN:
      return F8E4M3FN;
    case ffi::F8E4M3B11FNUZ:
      return F8E4M3B11FNUZ;
    case ffi::F8E5M2FNUZ:
      return F8E5M2FNUZ;
    case ffi::F8E4M3FNUZ:
      return F8E4M3FNUZ;
    case ffi::F8E3M4:
      return F8E3M4;
    case ffi::F4E2M1FN:
      return F4E2M1FN;
    case ffi::F8E8M0FNU:
      return F8E8M0FNU;
    case ffi::F8E5M3FNU:
      return F8E5M3FNU;
  }
}
// Registers a 'fn' as a custom call target.
//
// `fn` must be a custom call implementation function pointer (XLA_FFI_Handler*
// when implemented as FFI handler) encapsulated in a PyCapsule object or a
// a dictionary of function pointers (also encapsulated in a PyCapsule).
//
// See XLA_FFI_ExecutionStage documentation for more details about the
// custom execution stages.
absl::Status PyRegisterCustomCallTarget(const std::string& fn_name,
                                        nb::object fn,
                                        const std::string& platform,
                                        int api_version,
                                        XLA_FFI_Handler_Traits traits) {
  // Register legacy custom call target (untyped void* API).
  if (api_version == 0) {
    if (traits != 0) {
      return absl::InvalidArgumentError(
          "Custom call target registration with traits is not supported for "
          "api_version=0");
    }

    nb::capsule capsule;
    if (!nb::try_cast<nb::capsule>(fn, capsule)) {
      return absl::InvalidArgumentError(
          "Custom call target registration with api_version=0 requires a "
          "PyCapsule fn object");
    }

    xla::CustomCallTargetRegistry::Global()->Register(
        fn_name, static_cast<void*>(capsule.data()), platform);
    return absl::OkStatus();
  }

  // Register XLA FFI handler (typed API with explicit function signatures).
  if (api_version == 1) {
    nb::capsule capsule;
    if (nb::try_cast<nb::capsule>(fn, capsule)) {
      return ffi::TakeStatus(ffi::Ffi::RegisterStaticHandler(
          xla::ffi::GetXlaFfiApi(), fn_name, platform,
          reinterpret_cast<XLA_FFI_Handler*>(
              static_cast<void*>(capsule.data()))));
    }

    nb::dict bundle;
    if (nb::try_cast<nb::dict>(fn, bundle)) {
      auto handler = [&](const char* name) -> absl::StatusOr<XLA_FFI_Handler*> {
        if (!bundle.contains(name)) return nullptr;

        nb::capsule capsule;
        if (!nb::try_cast<nb::capsule>(bundle[name], capsule)) {
          return absl::InvalidArgumentError(
              "Custom call target registration with api_version=1 requires a "
              "PyCapsule fn object for all dict keys");
        }

        return reinterpret_cast<XLA_FFI_Handler*>(capsule.data());
      };

      XLA_FFI_Handler_Bundle bundle = {};
      ABSL_ASSIGN_OR_RETURN(bundle.instantiate, handler("instantiate"));
      ABSL_ASSIGN_OR_RETURN(bundle.prepare, handler("prepare"));
      ABSL_ASSIGN_OR_RETURN(bundle.initialize, handler("initialize"));
      ABSL_ASSIGN_OR_RETURN(bundle.execute, handler("execute"));
      ABSL_ASSIGN_OR_RETURN(bundle.record, handler("record"));

      return ffi::TakeStatus(ffi::Ffi::RegisterStaticHandler(
          xla::ffi::GetXlaFfiApi(), fn_name, platform, bundle, traits));
    }

    return absl::InvalidArgumentError(
        "Unsupported custom call target type for api_version=1");
  }

  return absl::UnimplementedError(absl::StrFormat(
      "API version %d is not supported by RegisterCustomCallTarget. "
      "Supported versions are 0 and 1.",
      api_version));
}

absl::Status PyRegisterCustomType(std::string_view type_name, nb::object type) {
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

  return ffi::TakeStatus(
      ffi::Ffi::RegisterTypeId(xla::ffi::GetXlaFfiApi(), type_name, type_id,
                               type_info ? *type_info : XLA_FFI_TypeInfo{}));
}
}  // namespace

PyFfiContext::PyFfiContext(const XLA_FFI_Api* api,
                           XLA_FFI_ExecutionContext* ctx,
                           XLA_FFI_ExecutionStage stage)
    : api_(api), ctx_(ctx), stage_(stage) {}

PyFfiContext::Stage PyFfiContext::stage() const {
  return static_cast<PyFfiContext::Stage>(stage_);
}

absl::StatusOr<uintptr_t> PyFfiContext::stream() const {
  XLA_FFI_Stream_Get_Args args{
      .struct_size = XLA_FFI_Stream_Get_Args_STRUCT_SIZE,
      .ctx = ctx_,
  };
  if (XLA_FFI_Error* error = api_->XLA_FFI_Stream_Get(&args)) {
    return ffi::TakeStatus(error);
  }
  return std::bit_cast<uintptr_t>(args.stream);
}

absl::StatusOr<int32_t> PyFfiContext::device_ordinal() const {
  XLA_FFI_DeviceOrdinal_Get_Args args{
      .struct_size = XLA_FFI_DeviceOrdinal_Get_Args_STRUCT_SIZE,
      .ctx = ctx_,
  };
  if (XLA_FFI_Error* error = api_->XLA_FFI_DeviceOrdinal_Get(&args)) {
    return ffi::TakeStatus(error);
  }
  return args.device_ordinal;
}

PyFfiAnyBuffer::PyFfiAnyBuffer(DLDeviceType device_type, int32_t device_ordinal,
                               void* data, ffi::Span<int64_t const> dimensions,
                               ffi::DataType element_type, bool writeable)
    : device_type_(device_type),
      device_ordinal_(device_type == kDLCPU ? 0 : device_ordinal),
      data_(data),
      dimensions_(dimensions.begin(), dimensions.size()),
      element_type_(PrimitiveTypeForFfiDataType(element_type)),
      writeable_(writeable) {}

PyFfiAnyBuffer::PyFfiAnyBuffer(DLDeviceType device_type, int32_t device_ordinal,
                               ffi::AnyBuffer buf)
    : PyFfiAnyBuffer(device_type, device_ordinal, buf.untyped_data(),
                     buf.dimensions(), buf.element_type(),
                     /*writeable=*/false) {}

PyFfiAnyBuffer::PyFfiAnyBuffer(DLDeviceType device_type, int32_t device_ordinal,
                               ffi::Result<ffi::AnyBuffer> buf)
    : PyFfiAnyBuffer(device_type, device_ordinal, buf->untyped_data(),
                     buf->dimensions(), buf->element_type(),
                     /*writeable=*/true) {}

absl::StatusOr<xla::nb_dtype> PyFfiAnyBuffer::dtype() const {
  return xla::PrimitiveTypeToNbDtype(element_type_);
}

size_t PyFfiAnyBuffer::ndim() const { return dimensions_.size(); }

nb::tuple PyFfiAnyBuffer::shape() const {
  return xla::SpanToNbTuple(dimensions_);
}

bool PyFfiAnyBuffer::writeable() const { return writeable_; }

absl::StatusOr<xla::nb_numpy_ndarray> PyFfiAnyBuffer::NumpyArray() const {
  if (device_type_ != kDLCPU) {
    return absl::UnimplementedError(
        "Buffer.__array__ is only supported on CPU.");
  }

  ABSL_ASSIGN_OR_RETURN(auto dtype, this->dtype());
  xla::nb_numpy_ndarray array(dtype, dimensions_, /* strides= */ std::nullopt,
                              data_, nb::cast(this));

  // TODO(danfm): We don't seem to be allowed to set this flag like this
  // because the array doesn't own its data.
  // array.attr("flags").attr("writeable") = nb::bool_(writeable_);

  return array;
}

absl::StatusOr<nb::dict> PyFfiAnyBuffer::CudaArrayInterface() const {
  if (device_type_ != kDLCUDA && device_type_ != kDLROCM) {
    return absl::UnimplementedError(
        "Buffer.__cuda_array_interface__ is only supported on CUDA and ROCm.");
  }

  nb::dict result;
  result["shape"] = xla::SpanToNbTuple(dimensions_);
  ABSL_ASSIGN_OR_RETURN(result["typestr"],
                        TypeDescriptorForPrimitiveType(element_type_));
  result["data"] = nb::make_tuple(
      nb::int_(std::bit_cast<std::uintptr_t>(data_)), !writeable_);
  result["version"] = nb::int_(2);
  return result;
}

absl::StatusOr<nb::capsule> PyFfiAnyBuffer::DLPack() const {
  auto pack = std::make_unique<DLPackTensor<DLManagedTensor>>();
  pack->tensor.manager_ctx = pack.get();
  pack->tensor.deleter = DLPackTensorDeleter;

  DLTensor& dt = pack->tensor.dl_tensor;
  dt.data = data_;
  dt.device = DLDevice{device_type_, device_ordinal_};
  dt.ndim = dimensions_.size();
  ABSL_ASSIGN_OR_RETURN(dt.dtype,
                        xla::PrimitiveTypeToDLDataType(element_type_));
  pack->shape = std::vector<int64_t>(dimensions_.begin(), dimensions_.end());
  dt.shape = reinterpret_cast<std::int64_t*>(pack->shape.data());
  dt.strides = nullptr;
  dt.byte_offset = 0;

  // We cannot use nanobind's capsule object constructor because we need to
  // detect if the capsule name has been changed in the deleter, but nanobind
  // hides the underlying Python object from the deleter.
  nb::capsule capsule = nb::steal<nb::capsule>(
      PyCapsule_New(&pack.release()->tensor, kDlTensorCapsuleName,
                    [](PyObject* obj) noexcept {
                      DLManagedTensor* dlmt = static_cast<DLManagedTensor*>(
                          PyCapsule_GetPointer(obj, kDlTensorCapsuleName));
                      if (dlmt) {
                        DLPackTensorDeleter(dlmt);
                      } else {
                        // The tensor has been deleted. Clear any error from
                        // PyCapsule_GetPointer.
                        PyErr_Clear();
                      }
                    }));
  if (!capsule.ptr()) {
    throw nb::python_error();
  }

  return capsule;
}

absl::StatusOr<nb::capsule> PyFfiAnyBuffer::DLPackVersioned() const {
  auto pack = std::make_unique<DLPackTensor<DLManagedTensorVersioned>>();
  pack->tensor.version =
      DLPackVersion{DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
  pack->tensor.manager_ctx = pack.get();
  pack->tensor.deleter = DLPackTensorDeleter;
  pack->tensor.flags = writeable_ ? 0 : DLPACK_FLAG_BITMASK_READ_ONLY;

  DLTensor& dt = pack->tensor.dl_tensor;
  dt.data = data_;
  dt.device = DLDevice{device_type_, device_ordinal_};
  dt.ndim = dimensions_.size();
  ABSL_ASSIGN_OR_RETURN(dt.dtype,
                        xla::PrimitiveTypeToDLDataType(element_type_));
  pack->shape = std::vector<int64_t>(dimensions_.begin(), dimensions_.end());
  dt.shape = reinterpret_cast<std::int64_t*>(pack->shape.data());
  dt.strides = nullptr;
  dt.byte_offset = 0;

  // We cannot use nanobind's capsule object constructor because we need to
  // detect if the capsule name has been changed in the deleter, but nanobind
  // hides the underlying Python object from the deleter.
  nb::capsule capsule = nb::steal<nb::capsule>(PyCapsule_New(
      &pack.release()->tensor, kDlTensorVersionedCapsuleName,
      [](PyObject* obj) noexcept {
        DLManagedTensorVersioned* dlmt = static_cast<DLManagedTensorVersioned*>(
            PyCapsule_GetPointer(obj, kDlTensorVersionedCapsuleName));
        if (dlmt) {
          DLPackTensorDeleter(dlmt);
        } else {
          // The tensor has been deleted. Clear any error from
          // PyCapsule_GetPointer.
          PyErr_Clear();
        }
      }));
  if (!capsule.ptr()) {
    throw nb::python_error();
  }

  return capsule;
}

nb::tuple PyFfiAnyBuffer::DLPackDevice() const {
  return nb::make_tuple(static_cast<int32_t>(device_type_), device_ordinal_);
}

// GPU buffer callback FFI handlers live in _jax (rather than the GPU plugin
// extensions) so they execute in the same .so and nanobind internals where
// PyFfiContext and PyFfiAnyBuffer are registered. They only depend on DLPack
// device enums and the C XLA_FFI_Api.
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    kXlaBufferPythonCudaCallback, (XlaBufferCallback<kDLCUDA>),
    ffi::Ffi::Bind()
        .Ctx<ffi::Context>()
        .Ctx<ffi::DeviceOrdinal>()
        .Ctx<ffi::UserData<xla::FfiLoadedHostCallbacks>>()
        .Attr<uint64_t>("index")
        .RemainingArgs()
        .RemainingRets());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    kXlaBufferPythonCudaCallbackCmdBuffer, (XlaBufferCallback<kDLCUDA>),
    ffi::Ffi::Bind()
        .Ctx<ffi::Context>()
        .Ctx<ffi::DeviceOrdinal>()
        .Ctx<ffi::UserData<xla::FfiLoadedHostCallbacks>>()
        .Attr<uint64_t>("index")
        .RemainingArgs()
        .RemainingRets(),
    {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    kXlaBufferPythonRocmCallback, (XlaBufferCallback<kDLROCM>),
    ffi::Ffi::Bind()
        .Ctx<ffi::Context>()
        .Ctx<ffi::DeviceOrdinal>()
        .Ctx<ffi::UserData<xla::FfiLoadedHostCallbacks>>()
        .Attr<uint64_t>("index")
        .RemainingArgs()
        .RemainingRets());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    kXlaBufferPythonRocmCallbackCmdBuffer, (XlaBufferCallback<kDLROCM>),
    ffi::Ffi::Bind()
        .Ctx<ffi::Context>()
        .Ctx<ffi::DeviceOrdinal>()
        .Ctx<ffi::UserData<xla::FfiLoadedHostCallbacks>>()
        .Attr<uint64_t>("index")
        .RemainingArgs()
        .RemainingRets(),
    {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    kXlaBufferPythonOneapiCallback, (XlaBufferCallback<kDLOneAPI>),
    ffi::Ffi::Bind()
        .Ctx<ffi::Context>()
        .Ctx<ffi::DeviceOrdinal>()
        .Ctx<ffi::UserData<xla::FfiLoadedHostCallbacks>>()
        .Attr<uint64_t>("index")
        .RemainingArgs()
        .RemainingRets());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    kXlaBufferPythonOneapiCallbackCmdBuffer, (XlaBufferCallback<kDLOneAPI>),
    ffi::Ffi::Bind()
        .Ctx<ffi::Context>()
        .Ctx<ffi::DeviceOrdinal>()
        .Ctx<ffi::UserData<xla::FfiLoadedHostCallbacks>>()
        .Attr<uint64_t>("index")
        .RemainingArgs()
        .RemainingRets(),
    {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "xla_buffer_python_gpu_callback",
                         "CUDA", kXlaBufferPythonCudaCallback);
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "xla_buffer_python_gpu_callback_cmd_buffer", "CUDA",
                         kXlaBufferPythonCudaCallbackCmdBuffer);
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "xla_buffer_python_gpu_callback",
                         "ROCM", kXlaBufferPythonRocmCallback);
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "xla_buffer_python_gpu_callback_cmd_buffer", "ROCM",
                         kXlaBufferPythonRocmCallbackCmdBuffer);
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(), "xla_buffer_python_gpu_callback",
                         "ONEAPI", kXlaBufferPythonOneapiCallback);
XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "xla_buffer_python_gpu_callback_cmd_buffer", "ONEAPI",
                         kXlaBufferPythonOneapiCallbackCmdBuffer);

void RegisterFfiApis(nb::module_& m) {
  nb::module_ ffi_module =
      m.def_submodule("ffi", "Python bindings for the XLA FFI.");

  nb::class_<PyFfiAnyBuffer> buffer(ffi_module, "Buffer");
  buffer.def_prop_ro("dtype", xla::ValueOrThrowWrapper(&PyFfiAnyBuffer::dtype));
  buffer.def_prop_ro("ndim", &PyFfiAnyBuffer::ndim);
  buffer.def_prop_ro("shape", &PyFfiAnyBuffer::shape);
  buffer.def_prop_ro("writeable", &PyFfiAnyBuffer::writeable);
  buffer.def(
      "__array__",
      [](PyFfiAnyBuffer self, nb::object dtype, nb::object copy) {
        if (!dtype.is_none()) {
          throw nb::value_error(
              "dtype parameter is not supported by Buffer.__array__.");
        }
        if (!copy.is_none() && nb::cast<bool>(copy)) {
          throw nb::value_error(
              "Buffer.__array__ with copy=True is not supported.");
        }
        return xla::ValueOrThrow(self.NumpyArray());
      },
      nb::arg("dtype") = nb::none(), nb::arg("copy") = nb::none());
  buffer.def_prop_ro(
      "__cuda_array_interface__",
      xla::ValueOrThrowWrapper(&PyFfiAnyBuffer::CudaArrayInterface));
  buffer.def(
      "__dlpack__",
      [](PyFfiAnyBuffer self, nb::object stream, nb::object max_version,
         nb::object dl_device, nb::object copy) {
        if (!copy.is_none() && nb::cast<bool>(copy)) {
          throw nb::value_error(
              "Buffer.__dlpack__ with copy=True is not supported.");
        }

        // Fall back on the non-versioned API if unsupported by the requested
        // max_version.
        nb::tuple max_version_tuple;
        int64_t max_version_major;
        if (!nb::try_cast<nb::tuple>(max_version, max_version_tuple) ||
            max_version_tuple.size() < 2 ||
            !nb::try_cast<int64_t>(max_version_tuple[0], max_version_major) ||
            max_version_major < 1) {
          return xla::ValueOrThrow(self.DLPack());
        }

        // TODO(danfm): Handle other optional inputs.
        return xla::ValueOrThrow(self.DLPackVersioned());
      },
      nb::arg("stream") = nb::none(), nb::arg("max_version") = nb::none(),
      nb::arg("dl_device") = nb::none(), nb::arg("copy") = nb::none());
  buffer.def("__dlpack_device__", &PyFfiAnyBuffer::DLPackDevice);

  nb::enum_<PyFfiContext::Stage>(ffi_module, "ExecutionStage")
      .value("INSTANTIATE", PyFfiContext::Stage::kInstantiate)
      .value("PREPARE", PyFfiContext::Stage::kPrepare)
      .value("INITIALIZE", PyFfiContext::Stage::kInitialize)
      .value("EXECUTE", PyFfiContext::Stage::kExecute);

  nb::class_<PyFfiContext> context(ffi_module, "ExecutionContext");
  context.def_prop_ro("stage", &PyFfiContext::stage);
  context.def_prop_ro("stream",
                      xla::ValueOrThrowWrapper(&PyFfiContext::stream));
  context.def_prop_ro("device_ordinal",
                      xla::ValueOrThrowWrapper(&PyFfiContext::device_ordinal));

  // Exposes the _jax-owned GPU buffer callback FFI handlers as capsules so
  // PJRT GPU plugins can register them across the C ABI without cross-.so
  // nanobind type lookups.
  ffi_module.def(
      "buffer_callback_handlers",
      [](std::string_view platform) -> nb::dict {
        nb::dict dict;
        if (platform == "CUDA") {
          dict["xla_buffer_python_gpu_callback"] =
              nb::capsule(std::bit_cast<void*>(&kXlaBufferPythonCudaCallback));
          dict["xla_buffer_python_gpu_callback_cmd_buffer"] = nb::capsule(
              std::bit_cast<void*>(&kXlaBufferPythonCudaCallbackCmdBuffer));
        } else if (platform == "ROCM") {
          dict["xla_buffer_python_gpu_callback"] =
              nb::capsule(std::bit_cast<void*>(&kXlaBufferPythonRocmCallback));
          dict["xla_buffer_python_gpu_callback_cmd_buffer"] = nb::capsule(
              std::bit_cast<void*>(&kXlaBufferPythonRocmCallbackCmdBuffer));
        } else if (platform == "ONEAPI" || platform == "SYCL") {
          dict["xla_buffer_python_gpu_callback"] = nb::capsule(
              std::bit_cast<void*>(&kXlaBufferPythonOneapiCallback));
          dict["xla_buffer_python_gpu_callback_cmd_buffer"] = nb::capsule(
              std::bit_cast<void*>(&kXlaBufferPythonOneapiCallbackCmdBuffer));
        } else {
          throw nb::value_error(
              absl::StrFormat(
                  "Unsupported platform for buffer callback handlers: %s",
                  platform)
                  .c_str());
        }
        return dict;
      },
      nb::arg("platform"));

  // Custom-call targets.
  m.def(
      "register_custom_call_target",
      [](nb::object fn_name_py, nb::object fn, const std::string& platform,
         int api_version, XLA_FFI_Handler_Traits traits) {
        std::string fn_name;
        if (!nb::try_cast<std::string>(fn_name_py, fn_name)) {
          nb::bytes bytes = nb::cast<nb::bytes>(fn_name_py);
          fn_name = std::string(bytes.c_str(), bytes.size());
        }
        xla::ThrowIfError(PyRegisterCustomCallTarget(
            fn_name, std::move(fn), platform, api_version, traits));
      },
      nb::arg("fn_name"), nb::arg("fn"), nb::arg("platform"),
      nb::arg("api_version") = 0, nb::arg("traits") = 0);

  m.def(
      "custom_call_targets",
      [](const std::string& platform) -> nb::dict {
        nb::dict targets;
        for (const auto& [name, target] :
             xla::CustomCallTargetRegistry::Global()->registered_symbols(
                 platform)) {
          targets[nb::str(name.data(), name.size())] = nb::capsule(target);
        }

        auto ffi_handlers = ffi::StaticRegisteredHandlers(platform);
        if (!ffi_handlers.ok()) return targets;

        for (const auto& [name, registration] : *ffi_handlers) {
          nb::dict bundle;
          auto export_handler = [&](std::string_view name, XLA_FFI_Handler* h) {
            if (h != nullptr) {
              bundle[nb::str(name.data(), name.size())] =
                  nb::capsule(reinterpret_cast<void*>(h));
            }
          };
          export_handler("prepare", registration.bundle.prepare);
          export_handler("initialize", registration.bundle.initialize);
          export_handler("execute", registration.bundle.execute);
          export_handler("record", registration.bundle.record);
          targets[nb::str(name.data(), name.size())] = std::move(bundle);
        }
        return targets;
      },
      nb::arg("platform"));

  m.def(
      "register_custom_type",
      [](std::string_view type_name, nb::object type) {
        xla::ThrowIfError(PyRegisterCustomType(type_name, type));
      },
      nb::arg("type_name"), nb::arg("type_id"));
}

}  // namespace jax
