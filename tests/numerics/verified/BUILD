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

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("//jaxlib:jax.bzl", "jax_visibility")

licenses(["notice"])

package(
    default_applicable_licenses = [],
    default_visibility = ["//visibility:private"],
)

cc_library(
    name = "tuple",
    testonly = True,
    hdrs = ["tuple.h"],
    visibility = jax_visibility("verified_numerics"),
)

cc_library(
    name = "lane",
    testonly = True,
    hdrs = ["lane.h"],
    visibility = [
        "//tests/numerics/verified:__subpackages__",
    ] + jax_visibility("verified_numerics"),
    deps = [
        "@com_google_absl//absl/status",
        "@tsl//tsl/platform:denormal",
    ],
)

cc_library(
    name = "hwy_lane",
    testonly = True,
    textual_hdrs = ["hwy_lane_inl.h"],
    visibility = jax_visibility("verified_numerics"),
    deps = [
        ":lane",
        "@highway//:hwy",
    ],
)

cc_test(
    name = "tuple_test",
    srcs = ["tests/tuple_test.cc"],
    deps = [
        ":hwy_lane",
        ":tuple",
        "@highway//:hwy",
        "@xla//xla/tsl/platform:test",
        "@xla//xla/tsl/platform:test_main",
    ],
)

cc_test(
    name = "lane_test",
    srcs = ["tests/lane_test.cc"],
    copts = ["-ffp-contract=off"],
    deps = [
        ":hwy_lane",
        ":lane",
        "@com_google_absl//absl/numeric:int128",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/types:span",
        "@highway//:hwy",
        "@tsl//tsl/platform:denormal",
        "@xla//xla/tsl/platform:test",
        "@xla//xla/tsl/platform:test_main",
    ],
)

cc_test(
    name = "bigint_test",
    srcs = ["tests/bigint_test.cc"],
    deps = [
        ":hwy_lane",
        ":lane",
        ":tuple",
        "//tests/numerics/verified/untrusted:generated_base",
        "@com_google_absl//absl/numeric:int128",
        "@highway//:hwy",
        "@xla//xla/tsl/platform:test",
        "@xla//xla/tsl/platform:test_main",
    ],
)
