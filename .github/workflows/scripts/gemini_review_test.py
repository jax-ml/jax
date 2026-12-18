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

"""Unit tests for `.github/workflows/scripts/gemini_review.py`."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

_SCRIPT_PATH = Path(__file__).resolve().with_name("gemini_review.py")
_SPEC = importlib.util.spec_from_file_location("gemini_review", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
gemini_review = importlib.util.module_from_spec(_SPEC)
sys.modules["gemini_review"] = gemini_review
_SPEC.loader.exec_module(gemini_review)

_VALID_SHA = "a" * 40


class InlineCommentAndPayloadTest(unittest.TestCase):

  def test_rejects_invalid_and_whitespace_padded_paths(self):
    for bad in (
        "",
        " /foo.py",
        " ../foo.py",
        "jax/../secret.py",
        "jax/`evil`.py",
        "jax\\win.py",
        "jax/a\nb.py",
    ):
      self.assertIsNone(
          gemini_review.InlineComment.from_raw(
              {"path": bad, "line": 1, "body": "note"}
          )
      )

  def test_preserves_null_start_side_and_null_comments(self):
    comment = gemini_review.InlineComment.from_raw({
        "path": "  jax/foo.py  ",
        "line": 10,
        "side": "LEFT",
        "start_line": 8,
        "start_side": None,
        "body": "Fix me",
    })
    assert comment is not None
    self.assertEqual(comment.path, "jax/foo.py")
    self.assertEqual(comment.start_side, "LEFT")

    payload = gemini_review.ReviewPayload.from_dict(
        {"body": "Clean PR", "comments": None, "event": "APPROVE"}
    )
    self.assertEqual(payload.comments, ())
    self.assertNotIn("APPROVE", payload.to_json())

  def test_filters_invalid_comments_before_capping(self):
    raw_comments = [{"path": "../bad", "line": 1, "body": "x"}] * 12 + [
        {"path": "jax/good.py", "line": 7, "body": "Valid"}
    ]
    payload = gemini_review.ReviewPayload.from_dict(
        {"body": "Summary", "comments": raw_comments}
    )
    self.assertEqual(len(payload.comments), 1)
    self.assertEqual(payload.comments[0].path, "jax/good.py")


class CliSubcommandsTest(unittest.TestCase):

  def test_extract_reads_stdout_log_json_response(self):
    summary = (
        "```json jax-review\r\n"
        + json.dumps({"body": "## Review Summary\nLGTM", "comments": []})
        + "\r\n```"
    )
    with tempfile.TemporaryDirectory() as td:
      log_path = Path(td) / "stdout.log"
      out_path = Path(td) / "payload.json"
      log_path.write_text(json.dumps({"response": summary}), encoding="utf-8")
      rc = gemini_review.main(
          ["extract", "--stdout-log", str(log_path), "--output", str(out_path)]
      )
      self.assertEqual(rc, 0)
      loaded = gemini_review.ReviewPayload.from_json(
          out_path.read_text(encoding="utf-8")
      )
      self.assertIn("Review Summary", loaded.body)

  def test_prepare_command_boundary_and_context_output(self):
    template_path = Path(__file__).resolve().parent / "jax-review.toml"
    with tempfile.TemporaryDirectory() as td:
      ctx_path = Path(td) / "context.json"
      cmd_out = Path(td) / "commands" / "jax-review.toml"
      gh_out = Path(td) / "github_output.txt"
      base_env = {
          "REPOSITORY": "jax-ml/jax",
          "PULL_REQUEST_NUMBER": "42",
          "GITHUB_OUTPUT": str(gh_out),
      }
      with mock.patch.dict(
          os.environ, {**base_env, "COMMENT_BODY": "/gemini-review-foo"}
      ):
        self.assertEqual(
            gemini_review.main([
                "prepare",
                "--output",
                str(ctx_path),
                "--command-template",
                str(template_path),
                "--command-output",
                str(cmd_out),
            ]),
            0,
        )
      self.assertIn("should_run=false\n", gh_out.read_text(encoding="utf-8"))
      self.assertFalse(ctx_path.exists())
      self.assertFalse(cmd_out.exists())

      gh_out.write_text("", encoding="utf-8")
      with (
          mock.patch.dict(
              os.environ, {**base_env, "COMMENT_BODY": "/gemini-review"}
          ),
          mock.patch.object(
              gemini_review.subprocess,
              "check_output",
              return_value=f"{_VALID_SHA}\n",
          ),
      ):
        self.assertEqual(
            gemini_review.main([
                "prepare",
                "--output",
                str(ctx_path),
                "--command-template",
                str(template_path),
                "--command-output",
                str(cmd_out),
            ]),
            0,
        )
      gh_text = gh_out.read_text(encoding="utf-8")
      self.assertIn("should_run=true\n", gh_text)
      self.assertIn(f"head_sha={_VALID_SHA}\n", gh_text)
      ctx = json.loads(ctx_path.read_text(encoding="utf-8"))
      self.assertEqual(ctx["head_sha"], _VALID_SHA)
      self.assertEqual(
          cmd_out.read_text(encoding="utf-8"),
          template_path.read_text(encoding="utf-8"),
      )

  def test_post_422_fallback_omits_commit_id_and_includes_line_range(self):
    payload = gemini_review.ReviewPayload(
        body="Summary",
        comments=(
            gemini_review.InlineComment(
                path="jax/a.py", line=12, start_line=10, body="Note"
            ),
        ),
    )
    with tempfile.TemporaryDirectory() as td:
      p = Path(td) / "payload.json"
      p.write_text(payload.to_json(), encoding="utf-8")
      calls: list[dict[str, object]] = []

      def fake_run(cmd, input=None, **_):
        calls.append(json.loads(input))
        rc = 1 if len(calls) == 1 else 0
        return subprocess.CompletedProcess(cmd, rc, "", "gh: HTTP 422 invalid")

      with (
          mock.patch.dict(
              os.environ,
              {
                  "REPOSITORY": "jax-ml/jax",
                  "PULL_REQUEST_NUMBER": "99",
                  "HEAD_SHA": _VALID_SHA,
              },
          ),
          mock.patch.object(
              gemini_review.subprocess, "run", side_effect=fake_run
          ),
      ):
        self.assertEqual(gemini_review.main(["post", "--input", str(p)]), 0)

      self.assertEqual(len(calls), 2)
      self.assertEqual(calls[0]["commit_id"], _VALID_SHA)
      self.assertNotIn("commit_id", calls[1])
      self.assertIn(_VALID_SHA[:12], str(calls[1]["body"]))
      self.assertIn("`jax/a.py:10-12`", str(calls[1]["body"]))

  def test_post_fails_fast_on_non_422_errors(self):
    payload = gemini_review.ReviewPayload(body="Summary", comments=())
    with tempfile.TemporaryDirectory() as td:
      p = Path(td) / "payload.json"
      p.write_text(payload.to_json(), encoding="utf-8")
      calls: list[dict[str, object]] = []

      def fake_run(cmd, input=None, **_):
        calls.append(json.loads(input))
        return subprocess.CompletedProcess(
            cmd, 1, "", "gh: HTTP 502 bad gateway"
        )

      with (
          mock.patch.dict(
              os.environ,
              {
                  "REPOSITORY": "jax-ml/jax",
                  "PULL_REQUEST_NUMBER": "99",
                  "HEAD_SHA": _VALID_SHA,
              },
          ),
          mock.patch.object(
              gemini_review.subprocess, "run", side_effect=fake_run
          ),
      ):
        self.assertEqual(gemini_review.main(["post", "--input", str(p)]), 1)

      self.assertEqual(len(calls), 1)
      self.assertEqual(calls[0]["commit_id"], _VALID_SHA)


if __name__ == "__main__":
  unittest.main()
