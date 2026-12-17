# Copyright 2026 The JAX Authors.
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

# Untrusted C++ components:
# - `generated_base_inl.h`: machine-extracted from `untrusted/*.lean`.

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//jaxlib:jax.bzl", "jax_visibility")

licenses(["notice"])

package(
    default_applicable_licenses = [],
    default_visibility = ["//tests/numerics/verified:__pkg__"],
)

# Exported for Lean C++ codegen golden tests.
exports_files(
    ["generated_base_inl.h"],
    visibility = jax_visibility("verified_numerics"),
)

filegroup(
    name = "all_generated_headers",
    srcs = glob(["generated_*_inl.h"]),
    visibility = jax_visibility("verified_numerics"),
)

cc_library(
    name = "generated_base",
    testonly = True,
    textual_hdrs = ["generated_base_inl.h"],
)
