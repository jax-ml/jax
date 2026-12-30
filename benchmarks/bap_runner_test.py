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
"""Tests for BAP benchmark runner."""

from __future__ import annotations

import json
import os
import tempfile
from unittest import mock

from absl.testing import absltest
from benchmarks import bap_runner  # pyrefly: ignore[missing-import]

from tensorboard.backend.event_processing.event_accumulator import (  # pyrefly: ignore[missing-import]
    EventAccumulator,
)


class BapRunnerTest(absltest.TestCase):

  def test_extract_benchmark_series_converts_units_and_skips_errors(self):
    report = {
        "benchmarks": [
            {
                "name": "bench_ns",
                "run_type": "iteration",
                "real_time": 1500.0,
                "cpu_time": 1200.0,
                "time_unit": "ns",
            },
            {
                "name": "bench_ns",
                "run_type": "iteration",
                "real_time": 2500.0,
                "cpu_time": 2200.0,
                "time_unit": "ns",
            },
            {
                "name": "bench_ns",
                "run_type": "aggregate",
                "aggregate_name": "median",
                "real_time": 2000.0,
                "cpu_time": 1700.0,
                "time_unit": "ns",
            },
            {
                "name": "bench_ms",
                "run_type": "iteration",
                "real_time": 0.25,
                "cpu_time": 0.2,
                "time_unit": "ms",
            },
            {
                "name": "bench_skipped",
                "run_type": "iteration",
                "error_occurred": True,
                "real_time": 0.0,
                "cpu_time": 0.0,
                "time_unit": "ns",
            },
        ]
    }
    series = bap_runner.extract_benchmark_series(
        report, metric_prefix="api_benchmark"
    )
    self.assertEqual(series["api_benchmark/bench_ns/real_time_us"], [1.5, 2.5])
    self.assertEqual(series["api_benchmark/bench_ns/cpu_time_us"], [1.2, 2.2])
    self.assertEqual(series["api_benchmark/bench_ms/real_time_us"], [250.0])
    self.assertEqual(series["api_benchmark/bench_ms/cpu_time_us"], [200.0])
    self.assertNotIn("api_benchmark/bench_skipped/real_time_us", series)

  def test_extract_benchmark_series_disambiguates_duplicate_names(self):
    report = {
        "benchmarks": [
            {
                "name": "dup_bench/num_args:10",
                "per_family_instance_index": 0,
                "run_type": "iteration",
                "real_time": 100.0,
                "cpu_time": 90.0,
                "time_unit": "us",
            },
            {
                "name": "dup_bench/num_args:10",
                "per_family_instance_index": 1,
                "run_type": "iteration",
                "real_time": 200.0,
                "cpu_time": 180.0,
                "time_unit": "us",
            },
            {
                "name": "dup_bench/num_args:10",
                "per_family_instance_index": 0,
                "run_type": "iteration",
                "real_time": 110.0,
                "cpu_time": 95.0,
                "time_unit": "us",
            },
        ]
    }
    series = bap_runner.extract_benchmark_series(report, metric_prefix="api")
    self.assertEqual(
        series["api/dup_bench/num_args:10/instance:0/real_time_us"],
        [100.0, 110.0],
    )
    self.assertEqual(
        series["api/dup_bench/num_args:10/instance:1/real_time_us"],
        [200.0],
    )

  def test_extract_benchmark_series_raises_when_empty(self):
    with self.assertRaises(RuntimeError):
      bap_runner.extract_benchmark_series(
          {"benchmarks": [{"name": "skipped", "error_occurred": True}]}
      )

  def test_tfrecord_writer_roundtrips_with_event_accumulator(self):
    scalars = {
        "api_benchmark/foo/real_time_us": [10.5, 12.25],
        "api_benchmark/foo/cpu_time_us": [9.0, 11.0],
    }
    with tempfile.TemporaryDirectory() as tmp_dir:
      bap_runner._write_tfrecord_events(tmp_dir, scalars)
      acc = EventAccumulator(tmp_dir, size_guidance={"scalars": 0})
      acc.Reload()
      tags = set(acc.Tags().get("scalars", []))
      self.assertEqual(tags, set(scalars.keys()))
      self.assertEqual(
          [e.value for e in acc.Scalars("api_benchmark/foo/real_time_us")],
          [10.5, 12.25],
      )
      self.assertEqual(
          [e.value for e in acc.Scalars("api_benchmark/foo/cpu_time_us")],
          [9.0, 11.0],
      )

  def test_run_benchmark_end_to_end_api_benchmark(self):
    compiled_bin = os.path.join(os.path.dirname(__file__), "api_benchmark_cpu")
    benchmark_target = (
        compiled_bin
        if os.path.isfile(compiled_bin) and os.access(compiled_bin, os.X_OK)
        else os.path.join(os.path.dirname(__file__), "api_benchmark.py")
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
      tb_dir = os.path.join(tmp_dir, "tb")
      artifacts_dir = os.path.join(tmp_dir, "artifacts")
      metadata_dir = os.path.join(tmp_dir, "metadata")
      env = {
          "TENSORBOARD_OUTPUT_DIR": tb_dir,
          "WORKLOAD_ARTIFACTS_DIR": artifacts_dir,
          "WORKLOAD_METADATA_DIR": metadata_dir,
      }
      with mock.patch.dict(os.environ, env):
        series = bap_runner.run_benchmark(
            benchmark_script=benchmark_target,
            metric_prefix="api_benchmark",
            repetitions=2,
            min_time="0.01s",
            benchmark_filter="^eager_unary_dispatch$",
        )

      self.assertIn("api_benchmark/eager_unary_dispatch/real_time_us", series)
      self.assertLen(
          series["api_benchmark/eager_unary_dispatch/real_time_us"], 2
      )

      acc = EventAccumulator(tb_dir, size_guidance={"scalars": 0})
      acc.Reload()
      self.assertIn(
          "api_benchmark/eager_unary_dispatch/real_time_us",
          acc.Tags().get("scalars", []),
      )
      self.assertLen(
          acc.Scalars("api_benchmark/eager_unary_dispatch/real_time_us"), 2
      )

      raw_json = os.path.join(artifacts_dir, "benchmark_results.json")
      self.assertTrue(os.path.exists(raw_json))

      info_json = os.path.join(metadata_dir, "workload_info.json")
      self.assertTrue(os.path.exists(info_json))
      with open(info_json, encoding="utf-8") as f:
        metadata = json.load(f)
      self.assertTrue(all(isinstance(v, str) for v in metadata.values()))
      self.assertIn("jax_version", metadata)


if __name__ == "__main__":
  absltest.main()
