#!/usr/bin/env python3
# Copyright 2025 The JAX Authors.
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
# Bazel credential helper for the rocm_rbe_internal RBE backend.
#
# Implements the Bazel/EngFlow credential helper protocol
# (https://github.com/EngFlow/credential-helper-spec/blob/main/spec.md):
# Bazel invokes `<this> get`, feeding `{"uri": "..."}` on stdin, and expects
# `{"headers": {"Authorization": ["Bearer <token>"]}}` on stdout.
#
# Instead of the mTLS client certs used by rocm_rbe_dev, this backend
# authenticates to the Buildbarn cluster at bb-rbe.amd.com with a 3h-lived
# JWS bearer token minted by an internal token service. Both the Buildbarn
# cluster and the token service are only reachable from the AMD internal
# network -- this helper, and the rocm_rbe_internal config it backs, do not
# work outside of it. The token service does not require any authentication
# of its own, since network reachability is the only gate. Bazel caches the
# headers this helper returns for 30 min by default (comfortably inside the
# token's 3h validity, so rocm.bazelrc doesn't override it), or per the
# "expires" field in the token response when present, rather than calling
# this helper on every request. The token endpoint is overridable via
# BB_RBE_TOKEN_URL.

import datetime
import json
import os
import sys
import urllib.error
import urllib.request

DEFAULT_TOKEN_URL = "https://token.bb-rbe.amd.com/token"


def _is_rfc3339(value: str) -> bool:
  """Returns whether value parses as an RFC 3339 timestamp.

  datetime.fromisoformat() only gained support for the "Z" UTC suffix and
  arbitrary sub-second precision in Python 3.11; normalize "Z" by hand so
  this also works on the older Python 3.8/3.9 some dev machines may have.
  """
  try:
    datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    return True
  except ValueError:
    return False


def main() -> int:
  if sys.argv[1:2] != ["get"]:
    print(  # DISABLE_DEBUG_PRINT_CHECK: usage message, not a debug print
        "usage: bb_rbe_credential_helper.py get", file=sys.stderr
    )
    return 1

  # Drain the {"uri": ...} request payload; unused since this helper is only
  # ever registered for the *.bb-rbe.amd.com scope in the bazelrc, and the
  # same token authorizes cas/exec/bes on that cluster.
  sys.stdin.read()

  token_url = os.environ.get("BB_RBE_TOKEN_URL", DEFAULT_TOKEN_URL)

  try:
    with urllib.request.urlopen(token_url) as resp:
      data = json.load(resp)
  except (urllib.error.URLError, json.JSONDecodeError) as e:
    print(
        f"bb_rbe_credential_helper: failed to fetch token from"
        f" {token_url}: {e}",
        file=sys.stderr,
    )
    return 1

  token = data.get("token")
  if not token:
    print(
        f"bb_rbe_credential_helper: no token in response from {token_url}",
        file=sys.stderr,
    )
    return 1

  out = {"headers": {"Authorization": [f"Bearer {token}"]}}
  expires = data.get("expires")
  if expires:
    if _is_rfc3339(expires):
      out["expires"] = expires
    else:
      # Bazel requires "expires" to be RFC 3339; a malformed value would be
      # silently mishandled or rejected by Bazel itself with a less
      # actionable error. The token is still valid, so fall back to the
      # bazelrc's default cache duration instead of failing the build.
      print(
          f"bb_rbe_credential_helper: ignoring non-RFC-3339 'expires' value"
          f" from {token_url}: {expires!r}",
          file=sys.stderr,
      )

  json.dump(out, sys.stdout)
  return 0


if __name__ == "__main__":
  sys.exit(main())
