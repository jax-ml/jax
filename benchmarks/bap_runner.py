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
"""Runs a google_benchmark script and emits BAP TensorBoard/metadata outputs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
import json
import os
import pathlib
import platform
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

from tensorboard.compat.proto import event_pb2  # pyrefly: ignore[missing-import]
from tensorboard.compat.proto import summary_pb2  # pyrefly: ignore[missing-import]

try:
  from tensorboard.summary.writer.event_file_writer import EventFileWriter  # pyrefly: ignore[missing-import]
except ImportError:
  EventFileWriter = None

_UNIT_TO_MICROSECONDS: dict[str, float] = {
    "ns": 1e-3,
    "us": 1.0,
    "ms": 1e3,
    "s": 1e6,
}

# Precomputed Castagnoli CRC32C lookup table (polynomial 0x82F63B78).
_CRC32C_POLY = 0x82F63B78
_CRC32C_TABLE: list[int] = []
for _i in range(256):
  _crc = _i
  for _ in range(8):
    _crc = (_crc >> 1) ^ _CRC32C_POLY if (_crc & 1) else (_crc >> 1)
  _CRC32C_TABLE.append(_crc)

_tfevents_seq = 0


def _masked_crc32c(data: bytes) -> int:
  crc = 0xFFFFFFFF
  for b in data:
    crc = _CRC32C_TABLE[(crc ^ b) & 0xFF] ^ (crc >> 8)
  crc ^= 0xFFFFFFFF
  return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def _to_microseconds(value: float, time_unit: str) -> float:
  scale = _UNIT_TO_MICROSECONDS.get(time_unit)
  if scale is None:
    raise ValueError(f"Unsupported Google Benchmark time_unit: {time_unit!r}")
  return float(value) * scale


def extract_benchmark_series(
    report: Mapping[str, Any],
    metric_prefix: str = "api_benchmark",
) -> dict[str, list[float]]:
  """Extracts per-benchmark latency series (in microseconds) from GB JSON."""
  raw_entries = report.get("benchmarks", [])
  valid_entries = [
      entry
      for entry in raw_entries
      if not entry.get("error_occurred", False)
      and entry.get("run_type", "iteration") == "iteration"
  ]

  # Google Benchmark allows duplicate benchmark names when parameter arguments
  # share a display label (e.g., jit_simple_many_args). Track distinct
  # per_family_instance_index values per name so repetitions group together
  # without conflating separate benchmark instances.
  instances_by_name: dict[str, set[int]] = defaultdict(set)
  for entry in valid_entries:
    instances_by_name[str(entry["name"])].add(
        int(entry.get("per_family_instance_index", 0))
    )

  series: dict[str, list[float]] = defaultdict(list)
  for entry in valid_entries:
    name = str(entry["name"])
    instance_idx = int(entry.get("per_family_instance_index", 0))
    bench_id = (
        f"{name}/instance:{instance_idx}"
        if len(instances_by_name[name]) > 1
        else name
    )
    time_unit = str(entry.get("time_unit", "ns"))
    prefix = f"{metric_prefix}/{bench_id}" if metric_prefix else bench_id
    series[f"{prefix}/real_time_us"].append(
        _to_microseconds(float(entry["real_time"]), time_unit)
    )
    series[f"{prefix}/cpu_time_us"].append(
        _to_microseconds(float(entry["cpu_time"]), time_unit)
    )

  if not series:
    raise RuntimeError(
        "No valid benchmark iteration entries found in Google Benchmark output."
    )
  return dict(series)


def _write_tfrecord_events(
    tblog_dir: str, scalars: Mapping[str, Sequence[float]]
) -> pathlib.Path:
  """Fallback TFRecord V1 writer when tensorboard.EventFileWriter is absent."""
  global _tfevents_seq
  _tfevents_seq += 1
  os.makedirs(tblog_dir, exist_ok=True)
  path = pathlib.Path(tblog_dir) / (
      f"events.out.tfevents.{int(time.time())}.{socket.gethostname()}"
      f".{os.getpid()}.{_tfevents_seq}"
  )
  with path.open("wb") as f:
    for tag, values in scalars.items():
      for step, value in enumerate(values):
        payload = event_pb2.Event(
            step=step,
            wall_time=time.time(),
            summary=summary_pb2.Summary(
                value=[
                    summary_pb2.Summary.Value(
                        tag=tag, simple_value=float(value)
                    )
                ]
            ),
        ).SerializeToString()
        header = struct.pack("<Q", len(payload))
        f.write(header)
        f.write(struct.pack("<I", _masked_crc32c(header)))
        f.write(payload)
        f.write(struct.pack("<I", _masked_crc32c(payload)))
  return path


def write_tensorboard_scalars(
    tblog_dir: str, scalars: Mapping[str, Sequence[float]]
) -> None:
  """Writes V1 scalar TensorBoard events into tblog_dir."""
  os.makedirs(tblog_dir, exist_ok=True)
  if EventFileWriter is not None:
    writer = EventFileWriter(tblog_dir)
    try:
      for tag, values in scalars.items():
        for step, value in enumerate(values):
          event = event_pb2.Event(
              step=step,
              wall_time=time.time(),
              summary=summary_pb2.Summary(
                  value=[
                      summary_pb2.Summary.Value(
                          tag=tag, simple_value=float(value)
                      )
                  ]
              ),
          )
          writer.add_event(event)
      writer.flush()
    finally:
      writer.close()
  else:
    _write_tfrecord_events(tblog_dir, scalars)


def is_coordinator() -> bool:
  """Returns True when running on the coordinator pod/process."""
  if os.environ.get("JOB_COMPLETION_INDEX", "0") != "0":
    return False
  try:
    import jax  # pylint: disable=g-import-not-at-top

    return jax.process_index() == 0
  except Exception:  # pylint: disable=broad-exception-caught
    return True


def collect_runtime_metadata(report: Mapping[str, Any]) -> dict[str, str]:
  """Collects string-valued runtime and hardware metadata for BAP."""
  entries = report.get("benchmarks", [])
  ok_count = sum(
      1
      for e in entries
      if not e.get("error_occurred", False)
      and e.get("run_type", "iteration") == "iteration"
  )
  skipped_count = sum(1 for e in entries if e.get("error_occurred", False))

  context = report.get("context", {})
  metadata: dict[str, str] = {
      "python_version": platform.python_version(),
      "benchmarks_ok": str(ok_count),
      "benchmarks_skipped": str(skipped_count),
  }
  if "num_cpus" in context:
    metadata["num_cpus"] = str(context["num_cpus"])
  if "mhz_per_cpu" in context:
    metadata["mhz_per_cpu"] = str(context["mhz_per_cpu"])

  try:
    import jax  # pylint: disable=g-import-not-at-top

    devices = jax.devices()
    metadata["jax_version"] = str(jax.__version__)
    metadata["backend"] = str(jax.default_backend())
    metadata["device_count"] = str(len(devices))
    if devices:
      metadata["device_kind"] = str(devices[0].device_kind)
  except Exception:  # pylint: disable=broad-exception-caught
    pass

  try:
    import jaxlib  # pylint: disable=g-import-not-at-top

    metadata["jaxlib_version"] = str(jaxlib.__version__)
  except Exception:  # pylint: disable=broad-exception-caught
    pass
  return metadata


def run_benchmark(
    benchmark_script: str,
    metric_prefix: str = "api_benchmark",
    repetitions: int = 5,
    min_time: str = "",
    benchmark_filter: str = "",
    extra_args: Sequence[str] = (),
) -> dict[str, list[float]]:
  """Runs benchmark_script, writes BAP outputs, and returns extracted series."""
  with tempfile.TemporaryDirectory() as tmp_dir:
    out_json = os.path.join(tmp_dir, "benchmark_results.json")
    cmd = (
        [sys.executable, benchmark_script]
        if benchmark_script.endswith(".py")
        else [benchmark_script]
    )
    cmd.extend([
        "--benchmark_format=json",
        f"--benchmark_out={out_json}",
    ])
    if repetitions > 0:
      cmd.append(f"--benchmark_repetitions={repetitions}")
    if min_time:
      cmd.append(f"--benchmark_min_time={min_time}")
    if benchmark_filter:
      cmd.append(f"--benchmark_filter={benchmark_filter}")
    cmd.extend(extra_args)

    subprocess.run(cmd, check=True)
    with open(out_json, encoding="utf-8") as f:
      report = json.load(f)

    series = extract_benchmark_series(report, metric_prefix=metric_prefix)
    if is_coordinator():
      tblog_dir = os.environ.get("TENSORBOARD_OUTPUT_DIR")
      if tblog_dir:
        write_tensorboard_scalars(tblog_dir, series)
      else:
        print(
            "TENSORBOARD_OUTPUT_DIR not set; skipping TensorBoard emission.",
            file=sys.stderr,
        )

      artifacts_dir = os.environ.get("WORKLOAD_ARTIFACTS_DIR")
      if artifacts_dir:
        os.makedirs(artifacts_dir, exist_ok=True)
        shutil.copyfile(
            out_json, os.path.join(artifacts_dir, "benchmark_results.json")
        )

      metadata_dir = os.environ.get("WORKLOAD_METADATA_DIR")
      if metadata_dir:
        os.makedirs(metadata_dir, exist_ok=True)
        info_path = os.path.join(metadata_dir, "workload_info.json")
        with open(info_path, "w", encoding="utf-8") as f:
          json.dump(collect_runtime_metadata(report), f, indent=2)

    return series


def main(argv: Sequence[str] | None = None) -> None:
  parser = argparse.ArgumentParser(
      description="Run a google_benchmark script and emit BAP outputs."
  )
  parser.add_argument(
      "--benchmark_script",
      required=True,
      help="Path to the google_benchmark Python script.",
  )
  parser.add_argument(
      "--metric_prefix",
      default="api_benchmark",
      help="Prefix for emitted TensorBoard scalar tags.",
  )
  parser.add_argument(
      "--repetitions",
      type=int,
      default=5,
      help="Number of Google Benchmark repetitions.",
  )
  parser.add_argument(
      "--min_time",
      default="",
      help="Value for --benchmark_min_time (e.g., 0.05s).",
  )
  parser.add_argument(
      "--benchmark_filter",
      default="",
      help="Regex filter forwarded to --benchmark_filter.",
  )
  args, extra_args = parser.parse_known_args(argv)
  if extra_args and extra_args[0] == "--":
    extra_args = extra_args[1:]

  run_benchmark(
      benchmark_script=args.benchmark_script,
      metric_prefix=args.metric_prefix,
      repetitions=args.repetitions,
      min_time=args.min_time,
      benchmark_filter=args.benchmark_filter,
      extra_args=extra_args,
  )


if __name__ == "__main__":
  main()
