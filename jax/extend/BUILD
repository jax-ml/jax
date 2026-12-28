# Copyright 2023 The JAX Authors.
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
    "py_library",
    "py_library_providing_imports_info",
)

package(
    default_applicable_licenses = [],
    default_visibility = ["//jax:jax_extend_users"],
)

py_library(
    name = "extend",
    srcs = ["__init__.py"],
    deps = [
        ":backend",
        ":core",
        ":dtypes",
        ":linear_util",
        ":lowering",
        ":pallas",
        ":random",
        ":sharding",
        ":source_info_util",
        ":xla",
        "//jax/extend/mlir",
    ],
)

py_library_providing_imports_info(
    name = "core",
    srcs = glob(["core/**/*.py"]),
    strict_deps = True,
    type_checking = True,
    deps = [
        "//jax",
        "//jax/_src:abstract_arrays",
        "//jax/_src:ad",
        "//jax/_src:ad_util",
        "//jax/_src:api",
        "//jax/_src:core",
        "//jax/_src:custom_derivatives",
        "//jax/_src:lax",
        "//jax/_src:random",
    ],
)

py_library(
    name = "lowering",
    srcs = ["lowering.py"],
    deps = [
        "//jax/_src:mlir",
    ],
)

py_library(
    name = "pallas",
    srcs = ["pallas.py"],
    deps = [
        "//jax/_src/pallas",
    ],
)

py_library(
    name = "linear_util",
    srcs = ["linear_util.py"],
    deps = ["//jax/_src:core"],
)

py_library(
    name = "backend",
    srcs = ["backend.py"],
    deps = [
        "//jax/_src:api",
        "//jax/_src:compiler",
        "//jax/_src:util",
        "//jax/_src:xla_bridge",
        "//jax/_src/lib",
    ],
)

py_library(
    name = "random",
    srcs = ["random.py"],
    deps = [
        "//jax",
        "//jax/_src:extend_src",
        "//jax/_src:random",
    ],
)

py_library(
    name = "sharding",
    srcs = ["sharding.py"],
    deps = [
        "//jax/_src:sharding_impls",
        "//jax/_src/lib",
    ],
)

py_library(
    name = "source_info_util",
    srcs = ["source_info_util.py"],
    deps = ["//jax/_src:source_info_util"],
)

py_library(
    name = "ifrt_programs",
    srcs = ["ifrt_programs.py"],
    deps = ["//jax/_src/lib"],
)

py_library(
    name = "dtypes",
    srcs = ["dtypes.py"],
    deps = ["//jax/_src:dtypes"],
)

py_library(
    name = "xla",
    srcs = ["xla.py"],
    deps = [
        "//jax/_src:xla_transform",
    ],
)
