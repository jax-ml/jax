#!/usr/bin/env python3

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

"""Prepare, validate, and post on-demand Gemini PR reviews for jax-ml/jax."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

MAX_BODY_CHARS = 60_000
MAX_FALLBACK_BODY_CHARS = 65_000
MAX_COMMENT_BODY_CHARS = 8_000
MAX_INLINE_COMMENTS = 10

_COMMAND_RE = re.compile(r"^/gemini-review(?:\s|$)")
_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_TAGGED_JSON_BLOCK_RE = re.compile(
    r"```json\s+jax-review\s*\n(.*?)\n```", flags=re.DOTALL
)
_GENERIC_JSON_BLOCK_RE = re.compile(r"```json\s*\n(.*?)\n```", flags=re.DOTALL)


@dataclass(frozen=True)
class ReviewContext:
  """Trusted trigger context written to `.gemini/context.json`."""

  repository: str
  pull_request_number: int
  head_sha: str
  additional_context: str

  def to_json(self) -> str:
    return json.dumps(
        {
            "repository": self.repository,
            "pull_request_number": self.pull_request_number,
            "head_sha": self.head_sha,
            "additional_context": self.additional_context,
        },
        indent=2,
    )


@dataclass(frozen=True)
class InlineComment:
  """Validated inline PR review comment targeting a diff line."""

  path: str
  line: int
  body: str
  side: str = "RIGHT"
  start_line: int | None = None
  start_side: str | None = None

  @classmethod
  def from_raw(cls, raw: Any) -> InlineComment | None:
    """Validates and normalizes a raw comment dict; returns None if invalid."""
    if not isinstance(raw, dict):
      return None
    raw_path = raw.get("path")
    line = raw.get("line")
    raw_body = raw.get("body")
    side = raw.get("side")
    if side is None:
      side = "RIGHT"
    if not isinstance(raw_path, str) or not isinstance(raw_body, str):
      return None
    if any(ch in raw_path for ch in ("\\", "`", "\n", "\r", "\0")):
      return None
    path = raw_path.strip()
    body = raw_body.strip()
    if (
        not path
        or path.startswith("/")
        or ".." in path.split("/")
        or not isinstance(line, int)
        or isinstance(line, bool)
        or line < 1
        or side not in ("LEFT", "RIGHT")
        or not body
    ):
      return None

    start_line: int | None = None
    start_side: str | None = None
    raw_start_line = raw.get("start_line")
    if (
        isinstance(raw_start_line, int)
        and not isinstance(raw_start_line, bool)
        and 1 <= raw_start_line < line
    ):
      start_line = raw_start_line
      raw_start_side = raw.get("start_side")
      if raw_start_side is None:
        raw_start_side = side
      if raw_start_side in ("LEFT", "RIGHT"):
        start_side = raw_start_side

    return cls(
        path=path,
        line=line,
        side=side,
        body=body[:MAX_COMMENT_BODY_CHARS],
        start_line=start_line,
        start_side=start_side,
    )

  def to_dict(self) -> dict[str, Any]:
    """Serializes to the GitHub Pull Request Review comment schema."""
    out: dict[str, Any] = {
        "path": self.path,
        "line": self.line,
        "side": self.side,
        "body": self.body,
    }
    if self.start_line is not None:
      out["start_line"] = self.start_line
      if self.start_side is not None:
        out["start_side"] = self.start_side
    return out


@dataclass(frozen=True)
class ReviewPayload:
  """Validated review payload transferred from `review` to `post_review`.

  Intentionally excludes `event`, `commit_id`, `repository`, and
  `pull_request_number` so those fields are always hardcoded from trusted
  workflow context in `post_review`.
  """

  body: str
  comments: tuple[InlineComment, ...] = ()

  @classmethod
  def from_dict(cls, data: Any) -> ReviewPayload:
    """Validates a decoded JSON object into a ReviewPayload."""
    if not isinstance(data, dict):
      raise ValueError("Review JSON root must be an object.")
    body = data.get("body")
    if not isinstance(body, str) or not body.strip():
      raise ValueError("Review JSON must include a non-empty string 'body'.")
    raw_comments = data.get("comments")
    if raw_comments is None:
      raw_comments = []
    if not isinstance(raw_comments, list):
      raise ValueError("Review JSON 'comments' must be a list.")
    validated = tuple(
        item
        for entry in raw_comments
        if (item := InlineComment.from_raw(entry)) is not None
    )[:MAX_INLINE_COMMENTS]
    return cls(
        body=body.strip()[:MAX_BODY_CHARS],
        comments=validated,
    )

  @classmethod
  def from_gemini_summary(cls, raw_summary: str) -> ReviewPayload:
    """Extracts and validates the review JSON from Gemini CLI's summary text."""
    text = raw_summary.replace("\r", "").strip()
    if not text:
      raise ValueError("Gemini review produced empty output.")
    matches = _TAGGED_JSON_BLOCK_RE.findall(text)
    if not matches:
      matches = _GENERIC_JSON_BLOCK_RE.findall(text)
    candidate = matches[-1].strip() if matches else text
    return cls.from_dict(json.loads(candidate))

  @classmethod
  def from_json(cls, raw_json: str) -> ReviewPayload:
    """Deserializes and re-validates a serialized ReviewPayload JSON string."""
    return cls.from_dict(json.loads(raw_json))

  def to_json(self) -> str:
    """Serializes the payload to canonical JSON."""
    return json.dumps(
        {
            "body": self.body,
            "comments": [c.to_dict() for c in self.comments],
        },
        indent=2,
    )


def _validate_head_sha(sha: str) -> str:
  cleaned = sha.strip()
  if not _SHA40_RE.fullmatch(cleaned):
    raise ValueError(f"Expected 40-char hex commit SHA, got {sha!r}.")
  return cleaned


def _write_github_output(values: dict[str, str]) -> None:
  output_path = os.environ.get("GITHUB_OUTPUT")
  if not output_path:
    return
  with open(output_path, "a", encoding="utf-8") as f:
    for key, value in values.items():
      if any(ch in key or ch in value for ch in ("\n", "\r")):
        raise ValueError(f"Refusing multiline GITHUB_OUTPUT entry for {key!r}.")
      f.write(f"{key}={value}\n")


def _extract_additional_context(comment_body: str) -> str:
  raw = comment_body.replace("\r", "")
  return re.sub(r"^/gemini-review\s*", "", raw, count=1).strip()


def cmd_prepare(args: argparse.Namespace) -> int:
  """Validates the trigger comment and writes `.gemini/context.json`."""
  comment_body = os.environ["COMMENT_BODY"]
  if not _COMMAND_RE.match(comment_body):
    _write_github_output({"should_run": "false"})
    return 0

  repo = os.environ["REPOSITORY"]
  pr_num = int(os.environ["PULL_REQUEST_NUMBER"])
  head_sha = _validate_head_sha(
      subprocess.check_output(
          ["gh", "api", f"repos/{repo}/pulls/{pr_num}", "--jq", ".head.sha"],
          text=True,
      )
  )

  ctx = ReviewContext(
      repository=repo,
      pull_request_number=pr_num,
      head_sha=head_sha,
      additional_context=_extract_additional_context(comment_body),
  )
  out_path = Path(args.output)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  out_path.write_text(ctx.to_json() + "\n", encoding="utf-8")
  if args.command_template:
    cmd_out = Path(args.command_output)
    cmd_out.parent.mkdir(parents=True, exist_ok=True)
    cmd_out.write_text(
        Path(args.command_template).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
  _write_github_output({"head_sha": head_sha, "should_run": "true"})
  return 0


def _load_summary_text(stdout_log: str | None) -> str:
  """Loads Gemini CLI's response from stdout.log, falling back to env."""
  if stdout_log:
    log_path = Path(stdout_log)
    if log_path.is_file():
      raw = log_path.read_text(encoding="utf-8").strip()
      if raw:
        try:
          parsed = json.loads(raw)
        except json.JSONDecodeError:
          return raw
        if isinstance(parsed, dict) and isinstance(parsed.get("response"), str):
          return parsed["response"]
        return raw
  return os.environ.get("GEMINI_SUMMARY", "")


def cmd_extract(args: argparse.Namespace) -> int:
  """Extracts and validates ReviewPayload JSON from Gemini CLI output."""
  payload = ReviewPayload.from_gemini_summary(
      _load_summary_text(args.stdout_log)
  )
  out_path = Path(args.output)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  out_path.write_text(payload.to_json() + "\n", encoding="utf-8")
  print(
      f"Validated review payload: body={len(payload.body)} chars,"
      f" comments={len(payload.comments)}"
  )
  return 0


def _post_review_api(
    endpoint: str,
    head_sha: str | None,
    body: str,
    comments: Sequence[InlineComment],
) -> subprocess.CompletedProcess[str]:
  req: dict[str, Any] = {
      "event": "COMMENT",
      "body": body,
      "comments": [c.to_dict() for c in comments],
  }
  if head_sha:
    req["commit_id"] = head_sha
  return subprocess.run(
      ["gh", "api", "--method", "POST", endpoint, "--input", "-"],
      input=json.dumps(req),
      text=True,
      capture_output=True,
      check=False,
  )


def _format_comment_location(c: InlineComment) -> str:
  if c.start_line is not None:
    return f"`{c.path}:{c.start_line}-{c.line}`"
  return f"`{c.path}:{c.line}`"


def cmd_post(args: argparse.Namespace) -> int:
  """Posts a validated ReviewPayload as a comment-only PR review."""
  payload = ReviewPayload.from_json(
      Path(args.input).read_text(encoding="utf-8")
  )
  repo = os.environ["REPOSITORY"]
  pr_num = int(os.environ["PULL_REQUEST_NUMBER"])
  head_sha = _validate_head_sha(os.environ["HEAD_SHA"])
  endpoint = f"repos/{repo}/pulls/{pr_num}/reviews"

  res = _post_review_api(endpoint, head_sha, payload.body, payload.comments)
  if res.returncode == 0:
    print("Posted PR review.")
    return 0

  print(
      f"Initial review post failed (rc={res.returncode}): {res.stderr}",
      file=sys.stderr,
  )
  # Only fall back on HTTP 422 (e.g., off-diff line or force-push invalidating
  # `head_sha`); fail fast on transient 5xx or auth errors.
  if "HTTP 422" not in res.stderr:
    return res.returncode

  fallback_parts = [
      payload.body,
      (
          f"\n\n*Note: reviewed commit `{head_sha[:12]}`; posted without"
          " `commit_id` after HTTP 422.*"
      ),
  ]
  if payload.comments:
    fallback_parts.append("\n\n### Inline Notes\n")
    for c in payload.comments:
      fallback_parts.append(
          f"\n#### {_format_comment_location(c)}\n\n{c.body}\n"
      )
  fallback_body = "".join(fallback_parts)[:MAX_FALLBACK_BODY_CHARS]
  res2 = _post_review_api(endpoint, None, fallback_body, ())
  if res2.returncode == 0:
    print("Posted fallback summary-only PR review.")
    return 0
  print(res2.stderr, file=sys.stderr)
  return res2.returncode


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  sub = parser.add_subparsers(dest="command", required=True)

  p_prepare = sub.add_parser(
      "prepare", help="Validate trigger comment and write context JSON."
  )
  p_prepare.add_argument(
      "--output",
      default=".gemini/context.json",
      help="Path to write ReviewContext JSON.",
  )
  p_prepare.add_argument(
      "--command-template",
      default=None,
      help="Optional Gemini CLI command TOML template to stage at runtime.",
  )
  p_prepare.add_argument(
      "--command-output",
      default=".gemini/commands/jax-review.toml",
      help="Destination path for staged Gemini CLI command TOML.",
  )
  p_prepare.set_defaults(func=cmd_prepare)

  p_extract = sub.add_parser(
      "extract", help="Extract and validate ReviewPayload JSON from summary."
  )
  p_extract.add_argument(
      "--stdout-log",
      default=None,
      help=(
          "Optional path to Gemini CLI stdout.log (falls back to"
          " GEMINI_SUMMARY)."
      ),
  )
  p_extract.add_argument(
      "--output", required=True, help="Path to write ReviewPayload JSON."
  )
  p_extract.set_defaults(func=cmd_extract)

  p_post = sub.add_parser(
      "post", help="Post a validated ReviewPayload as a comment-only PR review."
  )
  p_post.add_argument(
      "--input", required=True, help="Path to serialized ReviewPayload JSON."
  )
  p_post.set_defaults(func=cmd_post)

  args = parser.parse_args(argv)
  return args.func(args)


if __name__ == "__main__":
  sys.exit(main())
