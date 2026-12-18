#!/bin/bash
# Copyright 2024 The JAX Authors.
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
# Runs Pyest CUDA tests. Requires the jaxlib, jax-cuda-plugin, and jax-cuda-pjrt
# wheels to be present inside $JAXCI_OUTPUT_DIR (../dist)
#
# -e: abort script if one command fails
# -u: error if undefined variable used
# -x: log all commands
# -o history: record shell history
# -o allexport: export all functions and variables to be available to subscripts
set -exu -o history -o allexport

# Source default JAXCI environment variables.
source ci/envs/default.env

# Install jaxlib, jax-cuda-plugin, and jax-cuda-pjrt wheels inside the
# $JAXCI_OUTPUT_DIR directory on the system.
echo "Installing wheels locally..."
source ./ci/utilities/install_wheels_locally.sh

# Set up the build environment.
source "ci/utilities/setup_build_environment.sh"

# Print all the installed packages
echo "Installed packages:"
"$JAXCI_PYTHON" -m uv pip freeze

"$JAXCI_PYTHON" -c "import jax; print(jax.default_backend()); print(jax.devices()); print(len(jax.devices()))"

nvidia-smi

# ==============================================================================
# Set up the generic test environment variables
# ==============================================================================
export PY_COLORS=1
export JAX_SKIP_SLOW_TESTS=true
export NCCL_DEBUG=WARN
export TF_CPP_MIN_LOG_LEVEL=0
export JAX_ENABLE_X64="$JAXCI_ENABLE_X64"

# ==============================================================================
# Calculate the optimal number of parallel processes for pytest
# This will be the minimum of: GPU capacity (with a per-GPU cap), CPU core
# count, a system RAM limit, and an overall worker cap.
# ==============================================================================

export gpu_count=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
echo "Number of GPUs detected: $gpu_count"

echo "Assuming all GPUs are the same model and have the same amount of memory"
export gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader --id=0)
echo "Detected GPU type: $gpu_name"

export memory_per_gpu_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits --id=0)
echo "Reported memory per GPU: $memory_per_gpu_mib MiB"

# Convert effective memory from MiB to GiB.
export memory_per_gpu_gib=$((memory_per_gpu_mib / 1024))
echo "Effective memory per GPU: $memory_per_gpu_gib GiB"

# Allow 3 GiB of GPU RAM per test, capped per GPU to avoid excessive GPU and
# allocator contention on high-VRAM single-GPU slices (e.g. 1xB200 with 180 GiB
# VRAM on a 1/8-host runner slice).
export max_tests_per_gpu=$((memory_per_gpu_gib / 3))
if [[ $max_tests_per_gpu -lt 1 ]]; then
  max_tests_per_gpu=1
fi
echo "Initial max tests per GPU (assuming 3GiB/test): $max_tests_per_gpu"

max_tests_per_gpu_cap="${JAXCI_PYTEST_MAX_TESTS_PER_GPU:-28}"
if [[ $max_tests_per_gpu_cap -gt 0 && $max_tests_per_gpu_cap -lt $max_tests_per_gpu ]]; then
  max_tests_per_gpu=$max_tests_per_gpu_cap
  echo "Capping max tests per GPU to: $max_tests_per_gpu"
fi

export num_processes=$((gpu_count * max_tests_per_gpu))
echo "Initial number of processes based on GPU capacity: $num_processes"

export num_cpu_cores=$(nproc)
echo "Number of CPU cores available: $num_cpu_cores"

# Reads total memory from /proc/meminfo (in KiB) and converts to GiB.
export total_ram_gib=$(awk '/MemTotal/ {printf "%.0f", $2/1048576}' /proc/meminfo)
echo "Total system RAM: $total_ram_gib GiB"

# Set a safety limit for system RAM usage, e.g., 1/6th of total.
export host_memory_limit=$((total_ram_gib / 6))
if [[ $host_memory_limit -lt 1 ]]; then
  host_memory_limit=1
fi
echo "Host memory process limit (1/6th of total RAM): $host_memory_limit"

if [[ $num_cpu_cores -lt $num_processes ]]; then
  num_processes=$num_cpu_cores
  echo "Adjusting num_processes to match CPU core count: $num_processes"
fi

if [[ $host_memory_limit -lt $num_processes ]]; then
  num_processes=$host_memory_limit
  echo "Adjusting num_processes to match host memory limit: $num_processes"
fi

# Cap total pytest-xdist workers to avoid severe collection, controller, and
# per-GPU allocator contention on large multi-GPU hosts (e.g. 8xH100 running
# -n 208 with 26 workers/GPU).
max_processes_cap="${JAXCI_PYTEST_MAX_PROCESSES:-64}"
if [[ $max_processes_cap -gt 0 && $max_processes_cap -lt $num_processes ]]; then
  num_processes=$max_processes_cap
  echo "Capping num_processes to overall worker limit: $num_processes"
fi

if [[ $num_processes -lt 1 ]]; then
  num_processes=1
fi

echo "Final number of processes to run: $num_processes"

export JAX_ENABLE_CUDA_XDIST="$gpu_count"
export XLA_PYTHON_CLIENT_ALLOCATOR=platform
export XLA_FLAGS=--xla_gpu_force_compilation_parallelism=1

# ==============================================================================
# Run tests
# ==============================================================================

echo "Running CUDA tests..."
mkdir -p test-artifacts
# Use work-stealing scheduling so idle workers rebalance long-running test
# modules (e.g. Mosaic GPU / SciPy linalg) instead of straggling behind
# --dist=load's static initial chunks.
"$JAXCI_PYTHON" -m pytest -n "$num_processes" --dist=worksteal --tb=short --maxfail=20 \
-o faulthandler_timeout=1800 --durations=20 \
--junitxml=test-artifacts/junit.xml \
tests examples \
--deselect=tests/multi_device_test.py::MultiDeviceTest::test_computation_follows_data \
--deselect=tests/multiprocess_gpu_test.py::MultiProcessGpuTest::test_distributed_jax_visible_devices \
--deselect=tests/compilation_cache_test.py::CompilationCacheTest::test_task_using_cache_metric
