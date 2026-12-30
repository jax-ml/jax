# Copyright 2020 The JAX Authors.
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

"""Utilities for the Jaxpr IR."""

from __future__ import annotations

import base64
from collections import Counter
from collections import defaultdict
from collections.abc import Callable, Iterator
import gzip
import itertools
import json
import logging
import re
import types
from typing import Any

from jax._src import config
from jax._src import core
from jax._src import path
from jax._src import pretty_printer as pp
from jax._src import source_info_util
from jax._src import util
from jax._src.lib import _jax
from jax._src.lib import xla_client


map, unsafe_map = util.safe_map, map
zip, unsafe_zip = util.safe_zip, zip

logger = logging.getLogger(__name__)


def _all_eqns(
    jaxpr: core.Jaxpr, visited: set[core.Jaxpr] | None,
) -> Iterator[tuple[core.Jaxpr, core.JaxprEqn]]:
  for eqn in jaxpr.eqns:
    yield (jaxpr, eqn)
  for subjaxpr in core.subjaxprs(jaxpr):
    if visited is None:
      yield from _all_eqns(subjaxpr, visited)
    elif subjaxpr not in visited:
      visited.add(subjaxpr)
      yield from _all_eqns(subjaxpr, visited)

def all_eqns(
    jaxpr: core.Jaxpr, revisit_inner_jaxprs: bool = True
) -> Iterator[tuple[core.Jaxpr, core.JaxprEqn]]:
  yield from _all_eqns(jaxpr, None if revisit_inner_jaxprs else set())


def _all_eqns_with_traceback(
    jaxpr: core.Jaxpr, caller_tb: xla_client.Traceback | None,
    visited: set[core.Jaxpr]
) -> Iterator[tuple[xla_client.Traceback | None, core.JaxprEqn]]:
  for eqn in jaxpr.eqns:
    tb = eqn.source_info.traceback
    if caller_tb is not None:
      tb = caller_tb if tb is None else tb + caller_tb
    yield tb, eqn

    for subjaxpr in core.jaxprs_in_params(eqn.params):
      if subjaxpr not in visited:
        visited.add(subjaxpr)
        yield from _all_eqns_with_traceback(subjaxpr, tb, visited)


def collect_eqns(jaxpr: core.Jaxpr, key: Callable):
  d = defaultdict(list)
  for _, eqn in all_eqns(jaxpr):
    d[key(eqn)].append(eqn)
  return dict(d)

@util.weakref_lru_cache
def count_eqns(
    jaxpr: core.Jaxpr, revisit_inner_jaxprs: bool = True
) -> int:
  return sum(1 for _ in all_eqns(jaxpr, revisit_inner_jaxprs=revisit_inner_jaxprs))

def histogram(jaxpr: core.Jaxpr, key: Callable,
              key_fmt: Callable = lambda x: x):
  d = collect_eqns(jaxpr, key)
  return {key_fmt(k): len(v) for k, v in d.items()}

def primitives(jaxpr: core.Jaxpr):
  return histogram(jaxpr, lambda eqn: eqn.primitive.name)

def primitives_by_source(jaxpr: core.Jaxpr):
  def key(eqn):
    src = source_info_util.summarize(eqn.source_info)
    return (eqn.primitive.name, src)
  return histogram(jaxpr, key, ' @ '.join)

def primitives_by_shape(jaxpr: core.Jaxpr):
  def shape_fmt(var):
    return '*' if isinstance(var, core.DropVar) else var.aval.str_short()
  def key(eqn):
    return (eqn.primitive.name, ' '.join(map(shape_fmt, eqn.outvars)))
  return histogram(jaxpr, key, ' :: '.join)

def source_locations(jaxpr: core.Jaxpr):
  def key(eqn):
    return source_info_util.summarize(eqn.source_info)
  return histogram(jaxpr, key)

MaybeEqn = core.JaxprEqn | None

def var_defs_and_refs(jaxpr: core.Jaxpr):
  defs: dict[core.Var, MaybeEqn] = {}
  refs: dict[core.Var, list[MaybeEqn]] = {}

  def read(a: core.Atom, eqn: MaybeEqn):
    if not isinstance(a, core.Literal):
      assert a in defs, a
      assert a in refs, a
      refs[a].append(eqn)

  def write(v: core.Var, eqn: MaybeEqn):
    assert v not in defs, v
    assert v not in refs, v
    if not isinstance(v, core.DropVar):
      defs[v] = eqn
      refs[v] = []

  for v in jaxpr.constvars:
    write(v, None)
  for v in jaxpr.invars:
    write(v, None)

  for eqn in jaxpr.eqns:
    for a in eqn.invars:
      read(a, eqn)
    for v in eqn.outvars:
      write(v, eqn)

  for a in jaxpr.outvars:
    read(a, None)

  res = [(v, defs[v], refs[v]) for v in defs]
  subs = map(var_defs_and_refs, core.subjaxprs(jaxpr))
  return [(jaxpr, res), *subs] if subs else (jaxpr, res)


def _strip_workspace_root(filename: str, workspace_root: str) -> str:
  i = filename.rfind(workspace_root)
  return filename[i+len(workspace_root):] if i >= 0 else filename


def _pprof_profile(
    profile: dict[tuple[xla_client.Traceback | None, core.Primitive], int],
    workspace_root: str | None = None,
    *,
    sample_type: str,
    sample_unit: str,
    comment: str = "",
) -> bytes:
  """Converts a profile into a compressed pprof protocol buffer.

  The input profile is a map from (traceback, primitive) pairs to counts.
  """
  s: defaultdict[str, int]
  func: defaultdict[types.CodeType, int]
  loc: defaultdict[tuple[types.CodeType, int], int]

  s = defaultdict(itertools.count(1).__next__)
  func = defaultdict(itertools.count(1).__next__)
  loc = defaultdict(itertools.count(1).__next__)
  s[""] = 0
  primitive_key = s["primitive"]
  samples = []
  for (tb, primitive), count in profile.items():
    if tb is None:
      frames = []
    else:
      raw_frames = zip(*tb.raw_frames())
      frames = [loc[(code, lasti)] for code, lasti in raw_frames
                if source_info_util.is_user_filename(code.co_filename)]
    samples.append({
       "location_id": frames,
       "value": [count],
       "label": [{
         "key": primitive_key,
         "str": s[primitive.name]
        }]
    })

  locations = [
      {"id": loc_id,
       "line": [{"function_id": func[code],
                 "line": xla_client.Traceback.code_addr2line(code, lasti)}]}
      for (code, lasti), loc_id in loc.items()
  ]
  functions = []
  for code, func_id in func.items():
    filename = code.co_filename
    name = code.co_qualname
    if workspace_root is not None:
      filename = _strip_workspace_root(filename, workspace_root)
    else:
      pattern = config.hlo_source_file_canonicalization_regex.value
      if pattern:
        filename = re.sub(pattern, '', filename)
    name = f"{filename.removesuffix('.py').replace('/', '.')}.{name}"
    functions.append({
        "id": func_id,
        "name": s[name],
        "filename": s[filename],
        "start_line": code.co_firstlineno,
    })
  # This is the JSON encoding of a pprof profile protocol buffer. See:
  # https://github.com/google/pprof/blob/master/proto/profile.proto for a
  # description of the format.
  sample_type_id = s[sample_type]
  sample_unit_id = s[sample_unit]
  comment_id = s[comment]
  json_profile = json.dumps({
      "string_table": list(s.keys()),
      "location": locations,
      "function": functions,
      "sample_type": [{"type": sample_type_id, "unit": sample_unit_id}],
      "sample": samples,
      "comment": comment_id,
  })
  return gzip.compress(_jax.json_to_pprof_profile(json_profile))


def pprof_equation_profile(jaxpr: core.Jaxpr, *,
                           workspace_root: str | None = None) -> bytes:
  """Generates a pprof profile that maps jaxpr equations to Python stack traces.

  By visualizing the profile using pprof, one can identify Python code that is
  responsible for yielding large numbers of jaxpr equations.

  Args:
    jaxpr: a Jaxpr.
    workspace_root: the root of the workspace. If specified, function names
      will be fully qualified, with respect to the workspace root.

  Returns:
    A gzip-compressed pprof Profile protocol buffer, suitable for passing to
    pprof tool for visualization.
  """
  d = Counter(
      (tb, eqn.primitive)
      for tb, eqn in _all_eqns_with_traceback(jaxpr, None, set())
  )
  comment = jaxpr.debug_info.func_name
  if func_filename := jaxpr.debug_info.func_filename:
    if workspace_root is not None:
      func_filename = _strip_workspace_root(func_filename, workspace_root)
    comment += f" at {func_filename}"
  if func_lineno := jaxpr.debug_info.func_lineno:
    comment += f":{func_lineno}"
  return _pprof_profile(
      d,
      workspace_root,
      sample_type="equations",
      sample_unit="count",
      comment=comment,
  )


def _child_jaxpr_binders_for_eqn(
    eqn: core.JaxprEqn,
    var: core.Var,
) -> list[tuple[core.Jaxpr, core.Var]]:
  """Return (child_jaxpr, binder) pairs for every occurrence of var in eqn.invars.

  Each control-flow primitive maps its equation inputs to nested-jaxpr binders
  differently.  cond does not forward the predicate to its branches; while
  spreads three input groups (cond-consts, body-consts, carry) across two
  jaxprs with different binder layouts.  The generic fallback uses a direct
  positional mapping via all_invars, which is correct for primitives such as
  scan whose equation inputs align 1-to-1 with the jaxpr's all_invars.
  """
  prim_name = eqn.primitive.name
  # Collect every position at which var appears (the same var can fill multiple
  # inputs, e.g. a while-loop carry that is also captured as a constant).
  positions = [i for i, v in enumerate(eqn.invars) if v == var]
  result: list[tuple[core.Jaxpr, core.Var]] = []

  if prim_name == 'cond':
    # eqn.invars = [pred, *branch_args]
    # branch.all_invars = [*branch_arg_binders]  (pred is NOT forwarded)
    branches = eqn.params.get('branches', ())
    for pos in positions:
      if pos == 0:
        continue  # predicate is consumed by cond itself, not passed to branches
      branch_idx = pos - 1
      for branch in branches:
        if branch_idx < len(branch.all_invars):
          result.append((branch, branch.all_invars[branch_idx]))

  elif prim_name == 'while':
    # eqn.invars = [*cond_consts(nc), *body_consts(nb), *carry]
    # cond_jaxpr.all_invars = [*cond_const_binders(nc), *carry_binders]
    # body_jaxpr.all_invars = [*body_const_binders(nb), *carry_binders]
    cond_jaxpr = eqn.params.get('cond_jaxpr')
    body_jaxpr = eqn.params.get('body_jaxpr')
    nc = eqn.params.get('cond_nconsts', 0)
    nb = eqn.params.get('body_nconsts', 0)
    for pos in positions:
      if pos < nc:
        # cond const -> cond_jaxpr.all_invars[pos]
        if cond_jaxpr is not None and pos < len(cond_jaxpr.all_invars):
          result.append((cond_jaxpr, cond_jaxpr.all_invars[pos]))
      elif pos < nc + nb:
        # body const -> body_jaxpr.all_invars[pos - nc]
        body_idx = pos - nc
        if body_jaxpr is not None and body_idx < len(body_jaxpr.all_invars):
          result.append((body_jaxpr, body_jaxpr.all_invars[body_idx]))
      else:
        # carry -> appears in both cond_jaxpr (after nc consts) and body_jaxpr
        # (after nb consts); index in cond_jaxpr = pos - nb, in body_jaxpr = pos - nc
        cond_idx = pos - nb
        if cond_jaxpr is not None and cond_idx < len(cond_jaxpr.all_invars):
          result.append((cond_jaxpr, cond_jaxpr.all_invars[cond_idx]))
        body_idx = pos - nc
        if body_jaxpr is not None and body_idx < len(body_jaxpr.all_invars):
          result.append((body_jaxpr, body_jaxpr.all_invars[body_idx]))

  else:
    # Generic positional mapping: eqn.invars[pos] -> jaxpr.all_invars[pos].
    # This is correct for primitives like scan where the equation inputs align
    # directly with the jaxpr's all_invars (consts first, then explicit inputs).
    for pos in positions:
      for val in eqn.params.values():
        vals = val if isinstance(val, tuple) else (val,)
        for v in vals:
          if isinstance(v, core.Jaxpr) and pos < len(v.all_invars):
            result.append((v, v.all_invars[pos]))

  return result


def eqns_using_var(jaxpr: core.Jaxpr, invar: core.Var) -> Iterator[core.JaxprEqn]:
  """Find the leaf equations using a variable."""
  for eqn in jaxpr.eqns:
    if invar not in eqn.invars:
      continue
    child_pairs = _child_jaxpr_binders_for_eqn(eqn, invar)
    if child_pairs:
      for child_jaxpr, binder in child_pairs:
        yield from eqns_using_var(child_jaxpr, binder)
    else:
      yield eqn


_jaxpr_id_counter = itertools.count()

def maybe_dump_jaxpr_to_file(
    fun_name: str, jaxpr: core.Jaxpr
) -> str | None:
  """Maybe dumps the `jaxpr` to a file.

  Dumps the jaxpr if JAX_DUMP_JAXPR_TO is defined.

  Args:
    fn: The name of the function whose jaxpr is being dumped.
    jaxpr: The jaxpr to dump.

  Returns:
    The path to the file where the jaxpr was dumped, or None if no file was
    dumped.
  """
  if not (out_dir := path.make_jax_dump_dir(config.jax_dump_ir_to.value)):
    return None
  modes = config.jax_dump_ir_modes.value.split(",")
  if (
      "jaxpr" not in modes
      and "jaxpr_html" not in modes
      and "eqn_count_pprof" not in modes
  ):
    return None
  id = next(_jaxpr_id_counter)
  if "jaxpr" in modes:
    logging.log(
        logging.INFO, "Dumping jaxpr for %s to %s.", fun_name, out_dir
    )
    jaxpr_path = out_dir / f"jax_{id:06d}_{fun_name}.jaxpr.txt"
    jaxpr_path.write_text(jaxpr.pretty_print())
  if "jaxpr_html" in modes:
    logging.log(
        logging.INFO, "Dumping jaxpr HTML for %s to %s.", fun_name, out_dir
    )
    html_path = out_dir / f"jax_{id:06d}_{fun_name}.jaxpr.html"
    html_path.write_text(jaxpr_to_html(jaxpr))
  if "eqn_count_pprof" in modes:
    logging.log(
        logging.INFO, "Dumping eqn count pprof for %s to %s.", fun_name, out_dir
    )
    eqn_prof_path = out_dir / f"jax_{id:06d}_{fun_name}.eqn_count_pprof"
    eqn_prof_path.write_bytes(pprof_equation_profile(jaxpr))
  return fun_name


def jaxpr_to_html(jaxpr: core.Jaxpr) -> str:
  """Renders a Jaxpr as HTML with interactive tracebacks and search."""

  # 1. Render jaxpr to string and get source map
  source_map_output: list[list[tuple[int, int, Any]]] = []
  rendered_str = jaxpr.pretty_print(
      source_map=source_map_output,
      use_color=True,
      output_format=pp.OutputFormat.HTML,
      separable_lines=True,
  )

  # 2. Process source map and build traceback DAG
  raw_frame_to_idx: dict[tuple[types.CodeType, int], int] = {}
  dag_nodes: list[dict[str, int | None]] = []
  node_to_idx: dict[tuple[int, int | None], int] = {}
  tb_to_node_idx: dict[Any, int | None] = {}

  def get_frame_idx(code: types.CodeType, lasti: int) -> int:
    key = (code, lasti)
    idx = raw_frame_to_idx.get(key)
    if idx is None:
      idx = len(raw_frame_to_idx)
      raw_frame_to_idx[key] = idx
    return idx

  def get_node_idx(frame_idx: int, parent_node_idx: int | None) -> int:
    key = (frame_idx, parent_node_idx)
    idx = node_to_idx.get(key)
    if idx is None:
      idx = len(dag_nodes)
      dag_nodes.append({"frame_idx": frame_idx, "parent": parent_node_idx})
      node_to_idx[key] = idx
    return idx

  def process_tb(tb: Any) -> int | None:
    idx = tb_to_node_idx.get(tb)
    if idx is not None:
      return idx

    code, lasti = tb.raw_frames()

    parent_node_idx = None
    # raw_frames gives inner to outer. We iterate from outer to inner.
    for i in reversed(range(len(code))):
      frame_idx = get_frame_idx(code[i], lasti[i])
      parent_node_idx = get_node_idx(frame_idx, parent_node_idx)

    tb_to_node_idx[tb] = parent_node_idx
    return parent_node_idx

  # 3. Generate HTML lines with spans
  lines = rendered_str.splitlines()
  html_lines = []
  line_to_nodes = defaultdict(set)

  for i, line in enumerate(lines):
    spans = source_map_output[i] if i < len(source_map_output) else []
    # Sort spans by start column
    spans.sort(key=lambda x: x[0])

    result = []
    last_idx = 0
    for start, end, tb in spans:
      if start > last_idx:
        result.append(line[last_idx:start])

      tb_node_idx = process_tb(tb)
      if tb_node_idx is not None:
        result.append(f'<span class="traceable" data-tb-idx="{tb_node_idx}">')
        result.append(line[start:end])
        result.append("</span>")
        line_to_nodes[i].add(tb_node_idx)
      else:
        result.append(line[start:end])
      last_idx = end

    if last_idx < len(line):
      result.append(line[last_idx:])

    html_lines.append("".join(result))

  # 4. Convert raw frames to final Frame representations with string pooling
  final_frames = []
  string_to_idx: dict[str, int] = {}

  def get_string_idx(s: str) -> int:
    idx = string_to_idx.get(s)
    if idx is None:
      idx = len(string_to_idx)
      string_to_idx[s] = idx
    return idx

  for code, lasti in raw_frame_to_idx:
    frame = source_info_util.raw_frame_to_frame(code, lasti)
    pattern = config.hlo_source_file_canonicalization_regex.value
    file_name = (
        re.sub(pattern, "", frame.file_name) if pattern else frame.file_name
    )
    final_frames.append({
        "file_idx": get_string_idx(file_name),
        "func_idx": get_string_idx(frame.function_name),
        "line": frame.start_line,
        "col": frame.start_column,
    })

  # 5. Build string_to_lines map
  string_to_lines = defaultdict(set)
  for i, node_indices in line_to_nodes.items():
    for node_idx in node_indices:
      curr = node_idx
      while curr is not None:
        node = dag_nodes[curr]
        frame_data = final_frames[node["frame_idx"]]
        string_to_lines[frame_data["file_idx"]].add(i)
        string_to_lines[frame_data["func_idx"]].add(i)
        curr = node["parent"]

  # 5. Construct final HTML and compress data

  data = {
      "frames": final_frames,
      "dag": dag_nodes,
      "strings": list(string_to_idx),
      "lines": html_lines,
      "string_to_lines": {str(k): list(v) for k, v in string_to_lines.items()},
  }

  json_data = json.dumps(data)
  compressed_data = gzip.compress(json_data.encode("utf-8"))
  base64_data = base64.b64encode(compressed_data).decode("utf-8")

  source_url_schema = config.source_url_schema.value or ""
  html_content = f"""
<!DOCTYPE html>
<html>
<head>
<style>
  body {{
    display: flex;
    font-family: monospace;
    margin: 0;
    height: 100vh;
  }}
  #left-pane-wrapper {{
    flex: 7;
    display: flex;
    overflow: hidden;
  }}
  #jaxpr-container {{
    flex: 1;
    overflow: auto;
    padding: 10px;
    background-color: #f5f5f5;
    line-height: 18px;
    font-size: 14px;
  }}
  .line {{
    height: 18px;
    white-space: pre;
  }}
  #pane-divider {{
    width: 5px;
    cursor: col-resize;
    background-color: #ccc;
  }}
  #side-pane {{
    flex: 3;
    overflow: auto;
    padding: 10px;
    background-color: #fff;
    border-left: 1px solid #ccc;
  }}
  #mini-map {{
    width: 30px;
    background-color: #f0f0f0;
    border-left: 1px solid #ddd;
    cursor: pointer;
  }}
  .traceable {{
    cursor: pointer;
    background-color: #e8f0fe;
  }}
  .traceable:hover {{
    background-color: #d2e3fc;
  }}
  .selected {{
    background-color: #aecbfa;
  }}
  .search-match {{
    background-color: #fff59d;
  }}
  .current-match {{
    background-color: #fff59d;
    border: 1px solid #f57f17;
    box-sizing: border-box;
  }}
  .frame {{
    margin-bottom: 8px;
    border-bottom: 1px solid #eee;
    padding-bottom: 4px;
  }}
  .frame-file {{ color: #5f6368; }}
  .frame-func {{ color: #1a73e8; font-weight: bold; }}
  .frame-loc {{ color: #80868b; }}
  .ansi-fg-30 {{ color: black; }}
  .ansi-fg-31 {{ color: #ea4335; }} /* red */
  .ansi-fg-32 {{ color: #34a853; }} /* green */
  .ansi-fg-33 {{ color: #fbcb05; }} /* yellow */
  .ansi-fg-34 {{ color: #4285f4; }} /* blue */
  .ansi-fg-35 {{ color: #a142f4; }} /* magenta */
  .ansi-fg-36 {{ color: #24b6d2; }} /* cyan */
  .ansi-fg-37 {{ color: white; }}
  .ansi-bg-40 {{ background-color: black; }}
  .ansi-bg-41 {{ background-color: #ea4335; }} /* red */
  .ansi-bg-42 {{ background-color: #34a853; }} /* green */
  .ansi-bg-43 {{ background-color: #fbcb05; }} /* yellow */
  .ansi-bg-44 {{ background-color: #4285f4; }} /* blue */
  .ansi-bg-45 {{ background-color: #a142f4; }} /* magenta */
  .ansi-bg-46 {{ background-color: #24b6d2; }} /* cyan */
  .ansi-bg-47 {{ background-color: white; }}
  .ansi-intensity-1 {{ font-weight: bold; }}
  .ansi-intensity-2 {{ opacity: 0.6; }}
  @keyframes flash {{
    0% {{ background-color: #fff59d; }}
    100% {{ background-color: transparent; }}
  }}
  .jump-highlight {{
    animation: flash 1.5s ease-out forwards;
  }}
  #search-controls {{
    margin-bottom: 10px;
  }}
  #search-input {{
    width: 60%;
  }}
</style>
</head>
<body>

<div id="left-pane-wrapper">
  <div id="jaxpr-container">
    <div id="virtual-scroll-spacer" style="position: relative;">
      <div id="visible-lines-container" style="position: absolute; top: 0; left: 0; right: 0;"></div>
    </div>
  </div>
  <canvas id="mini-map"></canvas>
</div>

<div id="pane-divider"></div>

<div id="side-pane">
  <h3>Search</h3>
  <div id="search-controls">
    <input type="text" id="search-input" placeholder="Search jaxpr...">
    <button id="search-prev">&lt;</button>
    <button id="search-next">&gt;</button>
    <span id="search-count"></span>
  </div>
  <div id="total-lines"></div>
  <hr>
  <h3>Traceback</h3>
  <div id="traceback-content">Click on a shaded line to see the traceback.</div>
</div>

<script>
  async function decompress(base64Data) {{
    const binary = atob(base64Data);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {{
      bytes[i] = binary.charCodeAt(i);
    }}
    const stream = new Response(bytes).body.pipeThrough(new DecompressionStream('gzip'));
    const result = await new Response(stream).text();
    return JSON.parse(result);
  }}

  const base64Data = "{base64_data}";
  const sourceUrlSchema = "{source_url_schema}";

  decompress(base64Data).then(data => {{
    const frames = data.frames;
    const dag = data.dag;
    const strings = data.strings;
    const allLines = data.lines;
    const stringToLines = data.string_to_lines;

    const varDefinitions = {{}};
    const anchorRegex = /<a id="(?:v_|g_)([^"]+)"/g;
    allLines.forEach((line, idx) => {{
      let match;
      while ((match = anchorRegex.exec(line)) !== null) {{
        const varName = match[1];
        varDefinitions[varName] = idx;
      }}
    }});

    document.getElementById('total-lines').textContent = `Total lines: ${{allLines.length}}`;

    const lineHeight = 18;
    const container = document.getElementById('jaxpr-container');
    const spacer = document.getElementById('virtual-scroll-spacer');
    const visibleContainer = document.getElementById('visible-lines-container');
    const miniMap = document.getElementById('mini-map');
    const miniMapCtx = miniMap.getContext('2d');

    const MAX_HEIGHT = 10000000; // Reduce to 10M pixels to be safer with browser limits
    const totalHeight = allLines.length * lineHeight;
    const useScaling = totalHeight > MAX_HEIGHT;
    const spacerHeight = useScaling ? MAX_HEIGHT : totalHeight;

    spacer.style.height = spacerHeight + 'px';

    const buffer = 5;
    let matchingLines = [];
    let currentMatchIdx = -1;
    let highlightedLineIdx = -1;

    function renderVisibleLines() {{
      const scrollTop = container.scrollTop;
      const containerHeight = container.clientHeight;

      const scale = useScaling ? ((totalHeight - containerHeight) / (MAX_HEIGHT - containerHeight)) : 1.0;
      const virtualScrollTop = scrollTop * scale;

      const startIdx = Math.floor(virtualScrollTop / lineHeight);
      const offset = virtualScrollTop % lineHeight;

      const renderedStartIdx = Math.max(0, startIdx - buffer);
      const actualBuffer = startIdx - renderedStartIdx;

      const endIdx = Math.min(allLines.length, Math.ceil((virtualScrollTop + containerHeight) / lineHeight) + buffer);

      visibleContainer.innerHTML = allLines.slice(renderedStartIdx, endIdx).map((line, idx) => {{
        const lineAbsoluteIdx = renderedStartIdx + idx;
        const isMatch = matchingLines.includes(lineAbsoluteIdx);
        const isCurrent = currentMatchIdx !== -1 && lineAbsoluteIdx === matchingLines[currentMatchIdx];
        const isHighlighted = lineAbsoluteIdx === highlightedLineIdx;

        let className = "line";
        if (isMatch) className += " search-match";
        if (isCurrent) className += " current-match";
        if (isHighlighted) className += " jump-highlight";

        return `<div class="${{className}}">${{line}}</div>`;
      }}).join('');

      if (useScaling) {{
        visibleContainer.style.top = (scrollTop - offset - (actualBuffer * lineHeight)) + 'px';
      }} else {{
        visibleContainer.style.top = (renderedStartIdx * lineHeight) + 'px';
      }}
    }}

    let scrollTicking = false;
    container.addEventListener('scroll', () => {{
      if (!scrollTicking) {{
        window.requestAnimationFrame(() => {{
          renderVisibleLines();
          drawMiniMap();
          scrollTicking = false;
        }});
        scrollTicking = true;
      }}
    }});
    // Removed old resize listener, handled at the bottom
    renderVisibleLines();

    // Event Delegation
    let selectedElement = null;
    container.addEventListener('click', (e) => {{
      const link = e.target.closest('a[href^="#v_"], a[href^="#g_"]');
      if (link) {{
        e.preventDefault();
        const href = link.getAttribute('href');
        const varName = href.substring(3); // strip "#v_" or "#g_"
        const lineIdx = varDefinitions[varName];
        if (lineIdx !== undefined) {{
          scrollToLine(lineIdx);
        }}
        return;
      }}

      const traceable = e.target.closest('.traceable');
      if (traceable) {{
        if (selectedElement) {{
          selectedElement.classList.remove('selected');
        }}
        traceable.classList.add('selected');
        selectedElement = traceable;
        const tbIdx = parseInt(traceable.getAttribute('data-tb-idx'));
        renderTraceback(tbIdx);
      }}
    }});

    function renderTraceback(nodeIdx) {{
      const contentDiv = document.getElementById('traceback-content');
      contentDiv.innerHTML = '';

      let currentIdx = nodeIdx;
      const renderedFrames = [];

      while (currentIdx !== null && currentIdx !== undefined) {{
        const node = dag[currentIdx];
        const frame = frames[node.frame_idx];
        const file = strings[frame.file_idx];
        const func = strings[frame.func_idx];
        renderedFrames.push({{file: file, func: func, line: frame.line, col: frame.col}});
        currentIdx = node.parent;
      }}

      renderedFrames.reverse();

      renderedFrames.forEach(frame => {{
        const frameDiv = document.createElement('div');
        frameDiv.className = 'frame';
        if (sourceUrlSchema) {{
          const url = sourceUrlSchema.replace('{{file}}', frame.file).replace('{{line}}', frame.line);
          frameDiv.innerHTML = `
            <a href="${{url}}" target="_blank">${{escapeHtml(frame.file)}}:${{frame.line}}</a>
            in <span class="frame-func">${{escapeHtml(frame.func)}}</span>
          `;
        }} else {{
          frameDiv.innerHTML = `
            <span class="frame-file">${{escapeHtml(frame.file)}}:${{frame.line}}</span>
            in <span class="frame-func">${{escapeHtml(frame.func)}}</span>
          `;
        }}
        contentDiv.appendChild(frameDiv);
      }});

      if (renderedFrames.length === 0) {{
        contentDiv.innerHTML = 'No traceback information available.';
      }}
    }}

    function escapeHtml(text) {{
      const div = document.createElement('div');
      div.textContent = text;
      return div.innerHTML;
    }}

    // Search Logic
    const searchInput = document.getElementById('search-input');
    const searchPrev = document.getElementById('search-prev');
    const searchNext = document.getElementById('search-next');
    const searchCount = document.getElementById('search-count');

    function performSearch() {{
      const query = searchInput.value.trim().toLowerCase();
      matchingLines = [];
      currentMatchIdx = -1;

      if (query) {{
        // 1. Find matching lines from stringToLines reverse map
        const matchingLinesSet = new Set();
        strings.forEach((str, idx) => {{
          if (str.toLowerCase().includes(query)) {{
            const lines = stringToLines[idx];
            if (lines) {{
              lines.forEach(l => matchingLinesSet.add(l));
            }}
          }}
        }});

        // 2. Combine with direct text matches (fallback/addition)
        allLines.forEach((line, idx) => {{
          if (matchingLinesSet.has(idx)) {{
            matchingLines.push(idx);
          }} else {{
            const text = line.replace(/<[^>]*>/g, '').toLowerCase();
            if (text.includes(query)) {{
              matchingLines.push(idx);
            }}
          }}
        }});
      }}

      updateSearchUI();
      renderVisibleLines();
      drawMiniMap();
    }}

    function updateSearchUI() {{
      if (matchingLines.length > 0) {{
        if (currentMatchIdx === -1) currentMatchIdx = 0;
        searchCount.textContent = `${{currentMatchIdx + 1}} / ${{matchingLines.length}}`;
      }} else {{
        searchCount.textContent = searchInput.value.trim() ? "0 / 0" : "";
        currentMatchIdx = -1;
      }}
    }}

    function scrollToLine(lineIdx) {{
      const containerHeight = container.clientHeight;
      const scale = useScaling ? ((totalHeight - containerHeight) / (MAX_HEIGHT - containerHeight)) : 1.0;
      const virtualScrollTop = lineIdx * lineHeight;
      const scrollTop = useScaling ? (virtualScrollTop / scale) : virtualScrollTop;

      container.scrollTop = scrollTop;
      highlightedLineIdx = lineIdx;
      renderVisibleLines();

      setTimeout(() => {{
        if (highlightedLineIdx === lineIdx) {{
          highlightedLineIdx = -1;
        }}
      }}, 1500);
    }}

    function goToMatch(idx) {{
      if (matchingLines.length === 0) return;
      currentMatchIdx = (idx + matchingLines.length) % matchingLines.length;
      updateSearchUI();

      const lineIdx = matchingLines[currentMatchIdx];
      scrollToLine(lineIdx);
      drawMiniMap();
    }}

    function drawMiniMap() {{
      const width = miniMap.clientWidth;
      const height = miniMap.clientHeight;
      miniMap.width = width;
      miniMap.height = height;

      miniMapCtx.clearRect(0, 0, width, height);

      if (allLines.length === 0) return;

      // Draw search matches
      miniMapCtx.fillStyle = '#fff59d';
      matchingLines.forEach(lineIdx => {{
        const y = (lineIdx / allLines.length) * height;
        miniMapCtx.fillRect(0, y, width, 2);
      }});

      // Draw current match
      if (currentMatchIdx !== -1) {{
        const lineIdx = matchingLines[currentMatchIdx];
        const y = (lineIdx / allLines.length) * height;
        miniMapCtx.fillStyle = '#f57f17';
        miniMapCtx.fillRect(0, y - 1, width, 4);
      }}

      // Draw viewport highlight
      const scrollTop = container.scrollTop;
      const containerHeight = container.clientHeight;
      const scale = useScaling ? ((totalHeight - containerHeight) / (MAX_HEIGHT - containerHeight)) : 1.0;
      const virtualScrollTop = scrollTop * scale;

      const viewportStartLine = virtualScrollTop / lineHeight;
      const viewportEndLine = (virtualScrollTop + containerHeight) / lineHeight;

      const yStart = (viewportStartLine / allLines.length) * height;
      const yEnd = (viewportEndLine / allLines.length) * height;

      miniMapCtx.fillStyle = 'rgba(0, 0, 0, 0.1)';
      miniMapCtx.fillRect(0, yStart, width, yEnd - yStart);
      miniMapCtx.strokeStyle = 'rgba(0, 0, 0, 0.3)';
      miniMapCtx.strokeRect(0, yStart, width, yEnd - yStart);
    }}

    window.addEventListener('resize', () => {{
      renderVisibleLines();
      drawMiniMap();
    }});

    miniMap.addEventListener('click', (e) => {{
      const rect = miniMap.getBoundingClientRect();
      const y = e.clientY - rect.top;
      const height = rect.height;
      const lineIdx = Math.floor((y / height) * allLines.length);
      scrollToLine(Math.min(lineIdx, allLines.length - 1));
    }});

    searchInput.addEventListener('input', performSearch);
    searchPrev.addEventListener('click', () => goToMatch(currentMatchIdx - 1));
    searchNext.addEventListener('click', () => goToMatch(currentMatchIdx + 1));

    // Initial draw
    drawMiniMap();
  }});

  // Simple resizable pane logic
  const divider = document.getElementById('pane-divider');
  const leftPane = document.getElementById('jaxpr-container');
  const rightPane = document.getElementById('side-pane');

  let isResizing = false;

  divider.addEventListener('mousedown', (e) => {{
    isResizing = true;
    document.body.style.cursor = 'col-resize';
    e.preventDefault();
  }});

  document.addEventListener('mousemove', (e) => {{
    if (!isResizing) return;
    const offsetRight = document.body.clientWidth - e.clientX;

    if (offsetRight > 100 && offsetRight < document.body.clientWidth - 100) {{
      rightPane.style.flex = 'none';
      rightPane.style.width = offsetRight + 'px';
    }}
  }});

  document.addEventListener('mouseup', () => {{
    isResizing = false;
    document.body.style.cursor = 'default';
  }});
</script>

</body>
</html>
"""
  return html_content
