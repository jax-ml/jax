#!/bin/bash
# Copyright 2026 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
#
# The environment the ROCm pytest runs share. Sourced by
# ci/utilities/prepare_rocm_tests.sh, and on its own by anything that needs to
# reproduce the environment of a run without starting one. Requires
# ci/envs/default.env to have been sourced already.

# ==============================================================================
# Set up the generic test environment variables
# ==============================================================================
export PY_COLORS=1
export JAX_SKIP_SLOW_TESTS=true
export NCCL_DEBUG=WARN
export TF_CPP_MIN_LOG_LEVEL=0
export JAX_ENABLE_X64="$JAXCI_ENABLE_X64"

# ==============================================================================
# Pytest workers: 2 per device in DPX, 4 otherwise. amd-smi reports the
# partition mode.
# ==============================================================================

export gpu_count=$(rocminfo | egrep -c "Device Type:\s+GPU")
echo "Number of GPUs detected: $gpu_count"

# accelerator_type is SPX/DPX/TPX/QPX/CPX; all devices share one mode.
partition_mode="UNKNOWN"
if command -v amd-smi >/dev/null 2>&1; then
  detected_mode=$(amd-smi partition -c --csv 2>/dev/null \
    | awk -F, 'NR==2 {print toupper($3); exit}')
  [[ -n "$detected_mode" ]] && partition_mode="$detected_mode"
fi

if [[ "$partition_mode" == "DPX" ]]; then
  workers_per_gpu=2
else
  workers_per_gpu=4
fi

export num_processes=$((gpu_count * workers_per_gpu))
echo "Partition mode: $partition_mode, processes: $num_processes"

export JAX_ENABLE_ROCM_XDIST="$gpu_count"
export XLA_PYTHON_CLIENT_ALLOCATOR=address
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# amd-smi fails on the non-zero DPX partitions of the VF runners, so processes on
# different partitions report different bandwidth and jax.distributed.initialize
# fails the topology fingerprint check. Remove once amd-smi is fixed.
export XLA_PJRT_GPU_VALIDATE_TOPOLOGY=0
# First-time RCCL clique init on gfx950 DPX VF runners can spike past 60s when
# comm splitting is disabled, so skewed sub-clique init can trip
# GpuExecutable's default 10s+30s rendezvous abort (SIGABRT). Raise the
# terminate timeout to 120s (130s total with the 10s warning), staying well
# below faulthandler_timeout=300 so real deadlocks still fail promptly.
export XLA_FLAGS="--xla_gpu_force_compilation_parallelism=1 --xla_gpu_enable_nccl_comm_splitting=false --xla_gpu_enable_command_buffer= --xla_gpu_blas_max_algorithms=8 --xla_gpu_executable_terminate_timeout=120"

# Deselected by both subsets, listed here so the two runs cannot drift apart.
# Expanded unquoted by the callers, which is why no entry may contain a space.
export rocm_pytest_deselect="\
--deselect=tests/multi_device_test.py::MultiDeviceTest::test_computation_follows_data \
--deselect=tests/multiprocess_gpu_test.py::MultiProcessGpuTest::test_distributed_jax_visible_devices \
--deselect=tests/compilation_cache_test.py::CompilationCacheTest::test_task_using_cache_metric"
