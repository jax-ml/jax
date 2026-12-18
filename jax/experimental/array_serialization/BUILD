# Copyright 2025 The JAX Authors.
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

load(
    "//jaxlib:jax.bzl",
    "jax_generate_backend_suites",
    "jax_multiplatform_test",
    "py_deps",
    "py_library",
)

licenses(["notice"])

package(
    default_applicable_licenses = [],
)

jax_generate_backend_suites()

py_library(
    name = "serialization",
    srcs = [
        "__init__.py",
        "serialization.py",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":tensorstore_impl",
        "//jax",
        "//jax/_src:api",
        "//jax/_src:layout",
        "//jax/_src:sharding",
        "//jax/_src:typing",
        "//jax/_src:util",
        "//jax/_src:xla_bridge",
        "//jax/_src/lib",
    ] + py_deps([
        "absl/logging",
        "numpy",
    ]),
)

py_library(
    name = "pytree_serialization",
    srcs = ["pytree_serialization.py"],
    visibility = ["//visibility:public"],
    deps = [
        ":pytree_serialization_utils",
        ":tensorstore_impl",
        "//jax",
        "//jax/_src:api_util",
        "//jax/_src:layout",
        "//jax/_src:path",
        "//jax/_src:xla_bridge",
    ] + py_deps([
        "absl/logging",
        "numpy",
    ]),
)

py_library(
    name = "pytree_serialization_utils",
    srcs = ["pytree_serialization_utils.py"],
    deps = [
        "//jax",
        "//jax/_src:export",
    ] + py_deps([
        "absl/logging",
        "numpy",
    ]),
)

jax_multiplatform_test(
    name = "serialization_test",
    srcs = ["serialization_test.py"],
    enable_configs = [
        "tpu_v3_x4",
    ],
    deps = [
        "//jax/experimental/array_serialization:pytree_serialization",
        "//jax/experimental/array_serialization:serialization",
    ],
)

py_library(
    name = "tensorstore_impl",
    srcs = ["tensorstore_impl.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//jax",
        "//jax/_src:api",
        "//jax/_src:layout",
        "//jax/_src:sharding_impls",
        "//jax/_src:typing",
    ] + py_deps([
        "numpy",
    ]),
)
