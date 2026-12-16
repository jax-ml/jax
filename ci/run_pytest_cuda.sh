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
# DO NOT SUBMIT: Temporary L4 diagnostic Run #3 (2x2x2 predicate-tearing truth table + step trace).
set -exu -o history -o allexport

source ci/envs/default.env
echo "Installing wheels locally..."
source ./ci/utilities/install_wheels_locally.sh
source "ci/utilities/setup_build_environment.sh"

set +x
mkdir -p test-artifacts /tmp/run1_artifacts

CLOUDSDK_AUTH_DISABLE_CREDENTIALS=1 gcloud storage cp \
  "gs://general-ml-ci-transient/jax-github-actions/jax/CI - Wheel Tests (Nightly-Release)/952/1/pytest-test-artifacts-linux-x86-g2-48-l4-4gpu-py3.12-cuda13-x64_0-attempt001-153740937362/test-artifacts.zip" \
  /tmp/run1_artifacts/test-artifacts.zip
unzip -q -o /tmp/run1_artifacts/test-artifacts.zip -d /tmp/run1_artifacts/unzipped

cat << 'EOF' > /tmp/repro_ode3.py
import json
import os
import sys
import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental.ode import odeint

def dx_dt(x, *args):
  return 0.1 * x

def f(x, y):
  y0 = jnp.array([x, y])
  t = jnp.array([0., 5.])
  y = odeint(dx_dt, y0, t)
  return y[-1].sum()

def g(x):
  y0_arr = jnp.array([[x, 0.1], [x, 0.2]])
  t = jnp.array([0., 5.])
  y = jax.vmap(lambda y0: odeint(dx_dt, y0, t))(y0_arr)
  return y[:, -1].sum()

mode = sys.argv[1] if len(sys.argv) > 1 else "full"

if mode == "full":
  ans = jax.grad(g)(2.)
  df1 = jax.grad(f, 0)(2., 0.1)
  df2 = jax.grad(f, 0)(2., 0.2)
  expected = df1 + df2
  out = {
      "ans": float(ans),
      "df1": float(df1),
      "df2": float(df2),
      "expected": float(expected),
      "ok": bool(np.allclose(ans, expected, rtol=1e-5, atol=1e-5)),
  }
  print("RESULT_JSON=" + json.dumps(out), flush=True)

elif mode == "step_trace":
  # Trace backward odeint state at mxstep=1..15 using exact ys2_from_FAIL!
  ys2_fail = np.array([0x40000000, 0x3e4ccccd, 0x4053094c, 0x3ea8d439], dtype=np.uint32).view(np.float32).reshape(2, 2)
  def f_mx(x, y, mx):
    y0 = jnp.array([x, y])
    t = jnp.array([0., 5.])
    return odeint(dx_dt, y0, t, mxstep=mx)[-1].sum()

  # Use vjp with ys2_fail overridden and mxstep varied in _odeint_rev via f_mx:
  trace = []
  for mx in range(1, 14):
    _, vjp_fn = jax.vjp(lambda a, b: f_mx(a, b, mx), 2., 0.2)
    leaves, treedef = jax.tree_util.tree_flatten(vjp_fn)
    for idx, lf in enumerate(leaves):
      if hasattr(lf, "shape") and lf.shape == (2, 2) and lf.dtype == jnp.float32:
        leaves[idx] = jnp.asarray(ys2_fail)
        break
    dx, dy = jax.tree_util.tree_unflatten(treedef, leaves)(jnp.float32(1.0))
    trace.append({"mx": mx, "dx": float(dx), "dy": float(dy)})
  print("RESULT_JSON=" + json.dumps(trace), flush=True)
EOF

cat << 'EOF' > /tmp/run_diag3.py
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import tempfile
import time

PY = os.environ["JAXCI_PYTHON"]
ART = os.path.abspath("test-artifacts")
RUN1 = "/tmp/run1_artifacts/unzipped"
TMP_BASE = tempfile.mkdtemp(prefix="ode_diag3_")

FAIL_CACHE = os.path.join(RUN1, "saved_fail_exp1", "autotune_cache.textproto")
BLE_CACHE = os.path.join(RUN1, "sample_ble_0", "autotune_cache.textproto")
NAT_CACHE = os.path.join(RUN1, "sample_native_0", "autotune_cache.textproto")

FP_MAX_SEL = "92a1239642833083da7cb873a22e3d90"  # %loop_maximum_select_fusion (t, dt, last_t)
FP_SELECT  = "9af357de34af8b93c80ffec8e77bbf67"  # %loop_select_fusion (y, f)
FP_CONCAT  = "b800f7d72df4efa07c5e3cd0103ba698"  # %loop_concatenate_fusion (interp_coeff)

def parse_cache(path):
  with open(path) as f: text = f.read()
  entries = []
  i, n = 0, len(text)
  while i < n:
    m = re.search(r'(?m)^entries\s*\{', text[i:])
    if not m: break
    start, j = i + m.start(), i + m.end()
    d, ins, esc = 1, False, False
    while j < n and d > 0:
      c = text[j]
      if ins:
        if esc: esc = False
        elif c == "\\": esc = True
        elif c == '"': ins = False
      else:
        if c == '"': ins = True
        elif c == "{": d += 1
        elif c == "}": d -= 1
      j += 1
    blk = text[start:j]
    fp = re.search(r'hlo_fingerprint:\s*"([^"]+)"', blk).group(1)
    be = re.search(r'backend:\s*([A-Z0-9_]+)', blk).group(1)
    entries.append({"fp": fp, "backend": be, "block": blk})
    i = j
  return entries

fail_entries = parse_cache(FAIL_CACHE)
ble_by_fp = {e["fp"]: e for e in parse_cache(BLE_CACHE)}
nat_by_fp = {e["fp"]: e for e in parse_cache(NAT_CACHE)}

def make_cache(max_sel_be, sel_be, concat_be, name):
  pick = {
      FP_MAX_SEL: ble_by_fp[FP_MAX_SEL] if max_sel_be == "TRITON" else nat_by_fp[FP_MAX_SEL],
      FP_SELECT:  ble_by_fp[FP_SELECT]  if sel_be == "TRITON"     else nat_by_fp[FP_SELECT],
      FP_CONCAT:  ble_by_fp[FP_CONCAT]  if concat_be == "TRITON"  else nat_by_fp[FP_CONCAT],
  }
  hyb = [pick.get(e["fp"], e) for e in fail_entries]
  p = os.path.join(TMP_BASE, f"{name}.textproto")
  with open(p, "w") as f:
    f.write("\n".join(e["block"] for e in hyb) + "\n")
  return p

def run_one(tag, cache_path, mode="full", gpu=0):
  env = os.environ.copy()
  env["CUDA_VISIBLE_DEVICES"] = str(gpu)
  env["JAX_ENABLE_X64"] = "0"
  env["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
  env["XLA_FLAGS"] = f"--xla_gpu_force_compilation_parallelism=1 --xla_load_autotune_cache_from={cache_path}"
  p = subprocess.run([PY, "/tmp/repro_ode3.py", mode], env=env, capture_output=True, text=True)
  res = None
  for ln in p.stdout.splitlines():
    if ln.startswith("RESULT_JSON="):
      res = json.loads(ln[len("RESULT_JSON="):])
  return p.returncode, res, p.stderr[-400:]

summary = []
def log(m):
  print(m, flush=True)
  summary.append(m)

log("=== 2x2x2 TRUTH TABLE on FAIL_CACHE (ys2=ys2_from_FAIL, DUS=TRITON) ===")
combos = [
    (m, s, c)
    for m in ("NATIVE", "TRITON")
    for s in ("NATIVE", "TRITON")
    for c in ("NATIVE", "TRITON")
]
def run_combo(idx_combo):
  idx, (m, s, c) = idx_combo
  cp = make_cache(m, s, c, f"tt_{m}_{s}_{c}")
  rc, res, err = run_one(f"tt_{idx}", cp, "full", gpu=(idx % 4))
  return (m, s, c), rc, res, err

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
  for (m, s, c), rc, res, err in ex.map(run_combo, enumerate(combos)):
    if res:
      st = "PASS" if res["ok"] else "FAIL"
      log(f"  max_sel(t,dt)={m:6s} | select(y,f)={s:6s} | concat(ic)={c:6s} -> {st:4s} df1={res['df1']:.6f} df2={res['df2']:.6f} exp={res['expected']:.6f}")
    else:
      log(f"  max_sel(t,dt)={m:6s} | select(y,f)={s:6s} | concat(ic)={c:6s} -> CRASH rc={rc} {err!r}")

log("\n=== MXSTEP TRACE (mxstep=1..13) on FAIL (N,T,T) vs PASS (T,T,T) vs OPPOSITE (T,N,N) ===")
for label, (m, s, c), gpu in [
    ("FAIL_NTT", ("NATIVE", "TRITON", "TRITON"), 0),
    ("PASS_TTT", ("TRITON", "TRITON", "TRITON"), 1),
    ("OPP_TNN",  ("TRITON", "NATIVE", "NATIVE"), 2),
]:
  cp = make_cache(m, s, c, f"tr_{label}")
  rc, res, err = run_one(f"tr_{label}", cp, "step_trace", gpu=gpu)
  log(f"  [{label}] rc={rc} trace={json.dumps(res)}")
  if rc != 0:
    log(f"    stderr={err}")

with open(os.path.join(ART, "diag3_summary.txt"), "w") as f:
  f.write("\n".join(summary) + "\n")
shutil.rmtree(TMP_BASE, ignore_errors=True)
print("=== DIAGNOSTIC 3 COMPLETE ===", flush=True)
EOF

"$JAXCI_PYTHON" /tmp/run_diag3.py
