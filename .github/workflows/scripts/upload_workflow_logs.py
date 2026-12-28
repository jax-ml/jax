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

"""Download GitHub Actions workflow run metadata and per-job gzipped logs."""

from __future__ import annotations

import concurrent.futures
import gzip
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

TIMEOUT_S = 30
MAX_WORKERS = 4
MAX_PAGES = 50
RATE_LIMIT_RETRIES = 3


def _api_base() -> str:
  return os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")


def _make_session(token: str) -> requests.Session:
  session = requests.Session()
  session.headers.update({
      "Authorization": f"Bearer {token}",
      "Accept": "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28",
      "User-Agent": "jax-upload-workflow-logs",
  })
  retry = Retry(
      total=3,
      backoff_factor=1.0,
      status_forcelist=(429, 500, 502, 503, 504),
      allowed_methods=("GET",),
      respect_retry_after_header=True,
  )
  adapter = HTTPAdapter(max_retries=retry)
  session.mount("https://", adapter)
  if _api_base().startswith("http://"):
    session.mount("http://", adapter)
  return session


def _is_rate_limit_403(resp: requests.Response) -> bool:
  if resp.status_code != 403:
    return False
  return (
      "Retry-After" in resp.headers
      or resp.headers.get("X-RateLimit-Remaining") == "0"
      or "rate limit" in resp.text.lower()
  )


def _retry_delay_s(resp: requests.Response, default_s: float) -> float:
  raw = resp.headers.get("Retry-After")
  if raw:
    try:
      return min(max(float(raw), 0.0), 60.0)
    except ValueError:
      pass
  return default_s


def _get_with_rate_limit(
    session: requests.Session, url: str, *, params: dict[str, Any] | None = None
) -> requests.Response:
  """GETs `url`, retrying GitHub secondary rate limits that return HTTP 403."""
  delay = 2.0
  for attempt in range(1, RATE_LIMIT_RETRIES + 1):
    resp = session.get(url, params=params, timeout=TIMEOUT_S)
    if not _is_rate_limit_403(resp) or attempt == RATE_LIMIT_RETRIES:
      return resp
    time.sleep(_retry_delay_s(resp, delay))
    delay = min(delay * 2.0, 60.0)
  raise AssertionError("unreachable")


def fetch_all_jobs(
    session: requests.Session, repo: str, run_id: str, run_attempt: str
) -> list[dict[str, Any]]:
  """Fetches all paginated job records for a specific workflow run attempt."""
  api_base = _api_base()
  jobs: list[dict[str, Any]] = []
  total_count: int | None = None
  for page in range(1, MAX_PAGES + 1):
    resp = _get_with_rate_limit(
        session,
        f"{api_base}/repos/{repo}/actions/runs/{run_id}"
        f"/attempts/{run_attempt}/jobs",
        params={"per_page": 100, "page": page},
    )
    resp.raise_for_status()
    data = resp.json()
    if total_count is None:
      total_count = int(data.get("total_count", 0))
    page_jobs = data.get("jobs", [])
    if not page_jobs:
      break
    jobs.extend(page_jobs)
    if len(page_jobs) < 100 or len(jobs) >= total_count:
      break
  if total_count is not None and len(jobs) < total_count:
    print(
        f"Warning: fetched {len(jobs)}/{total_count} jobs for run {run_id} "
        f"attempt {run_attempt} (hit MAX_PAGES={MAX_PAGES}).",
        file=sys.stderr,
    )
  return jobs


def _download_job_log_to_file(
    session: requests.Session, repo: str, job_id: int, logs_dir: Path
) -> str:
  """Streams one job log directly to `<logs_dir>/<job_id>.txt.gz`."""
  url = f"{_api_base()}/repos/{repo}/actions/jobs/{job_id}/logs"
  try:
    resp = _get_with_rate_limit(session, url)
    if resp.status_code in (404, 410):
      return "missing"
    resp.raise_for_status()
    (logs_dir / f"{job_id}.txt.gz").write_bytes(
        gzip.compress(resp.content, compresslevel=6)
    )
    return "ok"
  except requests.RequestException as exc:
    print(
        f"Warning: failed to download logs for job {job_id}: {exc}",
        file=sys.stderr,
    )
    return "failed"


def _download_logs(
    repo: str, token: str, job_ids: list[int], logs_dir: Path
) -> dict[str, int]:
  """Downloads per-job logs concurrently into `logs_dir` without buffering."""
  logs_dir.mkdir(parents=True, exist_ok=True)
  local = threading.local()
  sessions: list[requests.Session] = []
  lock = threading.Lock()
  counts = {"ok": 0, "missing": 0, "failed": 0}

  def _worker(job_id: int) -> str:
    session = getattr(local, "session", None)
    if session is None:
      session = _make_session(token)
      local.session = session
      with lock:
        sessions.append(session)
    return _download_job_log_to_file(session, repo, job_id, logs_dir)

  try:
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
      for status in pool.map(_worker, job_ids):
        counts[status] += 1
  finally:
    for session in sessions:
      session.close()
  return counts


def main() -> None:
  token = os.environ["GITHUB_TOKEN"]
  if not token:
    raise ValueError("GITHUB_TOKEN must be non-empty")
  repo = os.environ["REPO"]
  run_id = os.environ["WORKFLOW_RUN_ID"]
  run_attempt = os.environ["WORKFLOW_RUN_ATTEMPT"]
  if not run_attempt:
    raise ValueError("WORKFLOW_RUN_ATTEMPT must be non-empty")
  out_dir = Path(os.environ.get("OUTPUT_DIR", "."))
  out_dir.mkdir(parents=True, exist_ok=True)

  with _make_session(token) as session:
    run_resp = _get_with_rate_limit(
        session,
        f"{_api_base()}/repos/{repo}/actions/runs/{run_id}"
        f"/attempts/{run_attempt}",
    )
    run_resp.raise_for_status()
    (out_dir / "workflow_run.json").write_bytes(run_resp.content)

    jobs = fetch_all_jobs(session, repo, run_id, run_attempt)
    (out_dir / "jobs.json").write_text(
        json.dumps({"total_count": len(jobs), "jobs": jobs}), encoding="utf-8"
    )

  job_ids = sorted(
      int(j["id"])
      for j in jobs
      if j.get("id") is not None and j.get("conclusion") != "skipped"
  )
  counts = (
      _download_logs(repo, token, job_ids, out_dir / "logs")
      if job_ids
      else {"ok": 0, "missing": 0, "failed": 0}
  )
  print(
      f"Archived {counts['ok']}/{len(job_ids)} non-skipped job logs to "
      f"{out_dir / 'logs'} (missing={counts['missing']}, "
      f"failed={counts['failed']})."
  )
  if counts["failed"]:
    print(
        f"::warning::Failed to download logs for {counts['failed']}/"
        f"{len(job_ids)} jobs in run {run_id} attempt {run_attempt}.",
        file=sys.stderr,
    )


if __name__ == "__main__":
  main()
