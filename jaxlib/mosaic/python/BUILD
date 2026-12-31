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

# Mosaic Python bindings

load("@llvm-project//mlir:tblgen.bzl", "gentbl_filegroup")
load("//jaxlib:jax.bzl", "py_library")

package(
    default_applicable_licenses = [],
)

py_library(
    name = "gpu_dialect",
    srcs = [
        "mosaic_gpu.py",
        "//jaxlib/mosaic/dialect/gpu:_mosaic_gpu_gen_enums.py",
        "//jaxlib/mosaic/dialect/gpu:_mosaic_gpu_gen_ops.py",
    ],
    # mlir-tblgen generated dialect bindings fail type checking.
    type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//jaxlib/mlir",
        "//jaxlib/mlir:core",
        "//jaxlib/mlir:ir",
        "//jaxlib/mlir/_mlir_libs:_mosaic_gpu_ext",
    ],
)

gentbl_filegroup(
    name = "tpu_python_gen_raw",
    tbl_outs = [
        (
            [
                "-gen-python-op-bindings",
                "-bind-dialect=tpu",
            ],
            "_tpu_ops_gen_raw.py",
        ),
        (
            [
                "-gen-python-enum-bindings",
                "-bind-dialect=tpu",
            ],
            "_tpu_enum_gen_raw.py",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = ":tpu_python.td",
    deps = [
        "@llvm-project//mlir:OpBaseTdFiles",
        "@xla//xla/mosaic:tpu_td_files",
    ],
)

genrule(
    name = "tpu_python_ops_gen",
    srcs = ["_tpu_ops_gen_raw.py"],
    outs = ["_tpu_ops_gen.py"],
    cmd = "cat $(location _tpu_ops_gen_raw.py) | sed -e 's/^from \\./from jaxlib\\.mlir\\.dialects\\./g' > $@",
)

genrule(
    name = "tpu_python_enum_gen",
    srcs = ["_tpu_enum_gen_raw.py"],
    outs = ["_tpu_enum_gen.py"],
    cmd = "cat $(location _tpu_enum_gen_raw.py) | sed -e 's/^from \\.\\./from jaxlib\\.mlir\\./g;s/^from \\./from jaxlib\\.mlir\\.dialects\\./g' > $@",
)

py_library(
    name = "tpu_dialect",
    srcs = [
        "_tpu_enum_gen.py",
        "_tpu_ops_gen.py",
        "tpu.py",
    ],
    # mlir-tblgen generated dialect bindings fail type checking.
    type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//jaxlib/mlir",
        "//jaxlib/mlir:arithmetic_dialect",
        "//jaxlib/mlir:core",
        "//jaxlib/mlir/_mlir_libs:_tpu_ext_lib",
    ],
)

py_library(
    name = "layout_defs",
    srcs = [
        "layout_defs.py",
    ],
    visibility = [
        "//visibility:public",
    ],
)
