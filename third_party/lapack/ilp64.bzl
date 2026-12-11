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

"""Helpers for compiling Netlib LAPACK Fortran sources in ILP64 mode."""

load("@rules_fortran//:defs.bzl", "fortran_library")

# Level 3 BLAS GEMMTR routines and LA_XISNAN module are omitted upstream from
# SRC/lapack_64.h in LAPACK 3.12.1.
LAPACK_64_MISSING_DEFINES = [
    "CGEMMTR=CGEMMTR_64",
    "DGEMMTR=DGEMMTR_64",
    "LA_XISNAN=LA_XISNAN_64",
    "SGEMMTR=SGEMMTR_64",
    "ZGEMMTR=ZGEMMTR_64",
]

def _ilp64_fortran_srcs_impl(ctx):
    # Copy lapack_64.h alongside the generated uppercase sources with an .inc
    # extension because rules_fortran only enables preprocessing for uppercase
    # extensions and restricts hdrs to .inc/.mod.
    header_out = ctx.actions.declare_file(ctx.label.name + "/lapack_64.inc")
    args = ctx.actions.args()
    args.use_param_file("%s", use_always = True)
    args.set_param_file_format("multiline")
    args.add(ctx.file.header.path)
    args.add(header_out.path)

    outs = []
    for src in ctx.files.srcs:
        ext = ".F90" if src.extension in ("f90", "F90") else ".F"
        stem = src.basename[:-(len(src.extension) + 1)]
        out = ctx.actions.declare_file("{}/{}{}".format(ctx.label.name, stem, ext))
        outs.append(out)
        args.add(src.path)
        args.add(out.path)

    ctx.actions.run_shell(
        inputs = [ctx.file.header] + ctx.files.srcs,
        outputs = [header_out] + outs,
        arguments = [args],
        command = """set -e
{
  IFS= read -r header_in
  IFS= read -r header_out
  cp "$header_in" "$header_out"
  while IFS= read -r src && IFS= read -r out; do
    {
      printf '#include "lapack_64.inc"\\n'
      cat "$src"
    } > "$out"
  done
} < "$1"
""",
        mnemonic = "LapackIlp64Srcs",
        progress_message = "Preparing ILP64 Fortran sources for %{label}",
    )
    return [
        DefaultInfo(files = depset(outs)),
        OutputGroupInfo(header = depset([header_out])),
    ]

_ilp64_fortran_srcs = rule(
    implementation = _ilp64_fortran_srcs_impl,
    attrs = {
        "header": attr.label(
            allow_single_file = [".h"],
            mandatory = True,
        ),
        "srcs": attr.label_list(
            allow_files = [".f", ".F", ".f90", ".F90"],
            mandatory = True,
        ),
    },
)

def ilp64_fortran_library(name, srcs, header, copts = [], defines = [], deps = [], **kwargs):
    """Compiles Fortran sources with 64-bit default integers and _64 symbol suffixes."""
    srcs_name = name + "_ilp64_srcs"
    hdr_name = name + "_ilp64_hdr"
    _ilp64_fortran_srcs(
        name = srcs_name,
        srcs = srcs,
        header = header,
        visibility = ["//visibility:private"],
    )
    native.filegroup(
        name = hdr_name,
        srcs = [":" + srcs_name],
        output_group = "header",
        visibility = ["//visibility:private"],
    )
    fortran_library(
        name = name,
        srcs = [":" + srcs_name],
        hdrs = [":" + hdr_name],
        copts = [
            "-fdefault-integer-8",
            "-ffixed-line-length-none",
        ] + copts,
        defines = ["LAPACK_64"] + LAPACK_64_MISSING_DEFINES + defines,
        deps = deps,
        **kwargs
    )
