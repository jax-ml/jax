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

# Trusted Computing Base (TCB) for Lean-extracted verified numerics kernels.
# Hand-written C++ code in this package MUST be audited for soundness and MUST
# NOT depend on `//tests/numerics/verified/untrusted/...`.

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//jaxlib:jax.bzl", "jax_visibility")

licenses(["notice"])

package(
    default_applicable_licenses = [],
    default_visibility = [
        "//tests/numerics/verified:__subpackages__",
    ] + jax_visibility("verified_numerics"),
)

cc_library(
    name = "tuple",
    testonly = True,
    hdrs = ["tuple.h"],
)

cc_library(
    name = "lane",
    testonly = True,
    hdrs = ["lane.h"],
    deps = ["@tsl//tsl/platform:denormal"],
)

cc_library(
    name = "hwy_lane",
    testonly = True,
    textual_hdrs = ["hwy_lane_inl.h"],
    deps = [
        ":lane",
        "@highway//:hwy",
    ],
)
