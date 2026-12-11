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

licenses(["notice"])

package(
    default_applicable_licenses = [],
    default_visibility = ["//visibility:private"],
)

cc_library(
    name = "constants",
    testonly = True,
    hdrs = ["constants.h"],
    deps = [
        "//tests/numerics/verified/trusted:lane",
        "//tests/numerics/verified/trusted:tuple",
        "//tests/numerics/verified/untrusted:generated_base",
    ],
)

cc_test(
    name = "tuple_test",
    srcs = ["tuple_test.cc"],
    deps = [
        "//tests/numerics/verified/trusted:hwy_lane",
        "//tests/numerics/verified/trusted:tuple",
        "@highway//:hwy",
        "@xla//xla/tsl/platform:test",
        "@xla//xla/tsl/platform:test_main",
    ],
)

cc_test(
    name = "lane_test",
    srcs = ["lane_test.cc"],
    copts = ["-ffp-contract=off"],
    deps = [
        "//tests/numerics/verified/trusted:hwy_lane",
        "//tests/numerics/verified/trusted:lane",
        "@com_google_absl//absl/numeric:int128",
        "@com_google_absl//absl/types:span",
        "@highway//:hwy",
        "@xla//xla/tsl/platform:test",
        "@xla//xla/tsl/platform:test_main",
    ],
)

cc_test(
    name = "bigint_test",
    srcs = ["bigint_test.cc"],
    deps = [
        "//tests/numerics/verified/trusted:hwy_lane",
        "//tests/numerics/verified/trusted:lane",
        "//tests/numerics/verified/trusted:tuple",
        "//tests/numerics/verified/untrusted:generated_base",
        "@com_google_absl//absl/numeric:int128",
        "@highway//:hwy",
        "@xla//xla/tsl/platform:test",
        "@xla//xla/tsl/platform:test_main",
    ],
)

cc_test(
    name = "ball_test",
    srcs = ["ball_test.cc"],
    copts = ["-ffp-contract=off"],
    deps = [
        ":constants",
        "//tests/numerics/verified/trusted:hwy_lane",
        "//tests/numerics/verified/trusted:lane",
        "//tests/numerics/verified/trusted:tuple",
        "//tests/numerics/verified/untrusted:generated_base",
        "@highway//:hwy",
        "@highway//:hwy_test_util",
        "@xla//xla/tsl/platform:test",
        "@xla//xla/tsl/platform:test_main",
    ],
)
