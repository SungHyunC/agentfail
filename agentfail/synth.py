"""Synthetic trajectories in the exact raw formats of every corpus.

Used by the tests and the offline demo: `python -m agentfail synth` writes shards
under data/synth/<dataset>/<same relative path as on Hugging Face>, which
`python -m agentfail ingest --source synth` then processes like real downloads.

Each issue has 2-6 logged runs (so restart policies can be replayed). Failing
runs are longer and show more errors, repeated commands and failing tests, but
the distributions overlap so the task is not trivially separable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .config import Paths, load_config
from .registry import load_registry

S = pa.string()
TOOL_CALL = pa.struct([("function", pa.struct([("arguments", S), ("name", S)])), ("id", S), ("type", S)])

SCHEMAS = {
    "nebius_sweagent": pa.schema([
        ("instance_id", S), ("model_name", S), ("target", pa.bool_()),
        ("trajectory", pa.list_(pa.struct([("cutoff_date", S), ("mask", pa.bool_()), ("role", S),
                                           ("system_prompt", S), ("text", S)]))),
        ("exit_status", S), ("generated_patch", S), ("eval_logs", S)]),
    "swerebench_openhands": pa.schema([
        ("trajectory_id", S), ("instance_id", S), ("repo", S),
        ("trajectory", pa.list_(pa.struct([("content", S), ("name", S), ("role", S), ("tool_call_id", S),
                                           ("tool_calls", pa.list_(TOOL_CALL))]))),
        ("model_patch", S), ("exit_status", S), ("resolved", pa.int64()),
        ("gen_tests_correct", pa.float64()), ("pred_passes_gen_tests", pa.float64())]),
    "swesmith": pa.schema([("messages", S), ("instance_id", S), ("resolved", pa.bool_()), ("model", S),
                           ("traj_id", S), ("patch", S)]),
    "openhands_nvidia": pa.schema([
        ("instance_id", S), ("repo", S), ("license", S), ("trajectory_id", S),
        ("trajectory", pa.list_(pa.struct([("content", S), ("role", S), ("tool_calls", pa.list_(TOOL_CALL))]))),
        ("model_patch", S), ("dataset", S)]),
    "minisweagent": pa.schema([("instance_id", S),
                               ("messages", pa.list_(pa.struct([("content", S), ("role", S)])))]),
}

REPOS = ["acme/widgets", "pallets/flask", "psf/requests", "pydata/xarray", "sympy/sympy", "tiangolo/typer",
         "encode/httpx", "pytest-dev/pluggy", "python-attrs/attrs", "marshmallow/marsh"]
FILES = ["src/core.py", "src/utils.py", "src/models.py", "src/api/views.py"]
FUNCS = ["parse_config", "load_items", "render", "validate", "merge_dicts", "to_json", "resolve_path"]
MODELS = {"nebius_sweagent": ["swe-agent-llama-70b", "gpt-4o-2024-08-06", "qwen2.5-72b-instruct"],
          "swesmith": ["claude-3-7-sonnet-20250219"]}


@dataclass
class Step:
    kind: str                      # search view edit create test run git think submit noaction
    cmd: str                       # shell form (mini-swe-agent, bash tool)
    swe_cmd: str                   # SWE-agent command form (ticks)
    editor: dict | None = None     # str_replace_editor arguments, when an editor action
    obs: str = ""
    exit_code: int | None = 0
    thought: str = ""


@dataclass
class Run:
    instance_id: str
    repo: str
    resolved: bool
    model: str
    issue: str
    steps: list[Step] = field(default_factory=list)
    submitted: bool = True


# ----------------------------------------------------------------------------- behaviour model
def _traceback(rng, f, fn) -> str:
    err = rng.choice(["ValueError: invalid literal for int() with base 10: 'x'",
                      "TypeError: 'NoneType' object is not subscriptable",
                      "KeyError: 'name'", "AttributeError: 'dict' object has no attribute 'items_'"])
    return (f"Traceback (most recent call last):\n  File \"/repo/{f}\", line {rng.integers(10, 300)}, in {fn}\n"
            f"    return _impl(value)\n{err}")


def _step(rng, kind: str, f: str, fn: str, fail_obs: bool, n_tests: int) -> Step:
    line = int(rng.integers(10, 300))
    old, new = f"    return {fn}_old(x)", f"    return {fn}(x, strict=True)"
    if kind == "search":
        if rng.random() < 0.5:
            return Step(kind, f'grep -rn "def {fn}" src/', f'search_dir "def {fn}" src',
                        obs=f"{f}:{line}:def {fn}(value, strict=False):")
        return Step(kind, f'find . -name "{Path(f).name}"', f'find_file "{Path(f).name}"', obs=f"./{f}")
    if kind == "view":
        body = "\n".join(f"{line + i}    x{i} = compute({i})" for i in range(12))
        return Step(kind, f"sed -n '{line},{line + 40}p' {f}", f"open {f} {line}",
                    editor={"command": "view", "path": f"/repo/{f}"}, obs=body)
    if kind == "edit":
        st = Step(kind, f"sed -i 's/{fn}_old/{fn}/' {f}", f"edit {line}:{line + 2}\n{new}\nend_of_edit",
                  editor={"command": "str_replace", "path": f"/repo/{f}", "old_str": old, "new_str": new},
                  obs=f"The file /repo/{f} has been edited. Here's the result of running `cat -n` on a snippet.")
        if fail_obs:
            st.obs = (f"ERROR:\nNo replacement was performed, old_str `{old}` did not appear verbatim in /repo/{f}."
                      if rng.random() < 0.6 else
                      "Your proposed edit has introduced new syntax error(s). Please read this error message "
                      "carefully and then retry editing the file.\nE999 IndentationError: unexpected indent")
            st.exit_code = 1
        return st
    if kind == "create":
        script = f"from src.core import {fn}\nprint({fn}('1'))\n"
        return Step(kind, f"cat <<'EOF' > reproduce.py\n{script}EOF", "create reproduce.py",
                    editor={"command": "create", "path": "/repo/reproduce.py", "file_text": script},
                    obs="File created successfully at: /repo/reproduce.py")
    if kind == "test":
        st = Step(kind, "python -m pytest tests/test_core.py -q", "python -m pytest tests/test_core.py -q")
        if fail_obs:
            k = int(rng.integers(1, max(2, n_tests)))
            st.obs = f"{'F' * k}{'.' * (n_tests - k)}\nFAILED tests/test_core.py::test_{fn}\n" \
                     f"========= {k} failed, {n_tests - k} passed in 0.{rng.integers(10, 99)}s ========="
            st.exit_code = 1
        else:
            st.obs = f"{'.' * n_tests}\n========= {n_tests} passed in 0.{rng.integers(10, 99)}s ========="
        return st
    if kind == "run":
        st = Step(kind, "python reproduce.py", "python reproduce.py", obs="1")
        if fail_obs:
            st.obs, st.exit_code = _traceback(rng, f, fn), 1
        return st
    if kind == "git":
        return Step(kind, "git diff", "git diff", obs=f"diff --git a/{f} b/{f}\n-{old}\n+{new}")
    if kind == "think":
        return Step(kind, "", "", obs="Your thought has been logged.")
    raise ValueError(kind)


def make_run(rng, instance_id: str, repo: str, resolved: bool, model: str) -> Run:
    quality = rng.beta(5, 2) if resolved else rng.beta(2, 3.5)      # overlapping behaviour
    n = int(np.clip(rng.normal(30 if resolved else 52, 9 if resolved else 17), 6, 140))
    f, fn = str(rng.choice(FILES)), str(rng.choice(FUNCS))
    n_tests = int(rng.integers(3, 12))
    p_err = 0.04 + 0.30 * (1 - quality)
    p_repeat = 0.02 + 0.30 * (1 - quality)
    explore = max(2, int(n * rng.uniform(0.15, 0.35)))
    issue = f"{fn}() raises on valid input. Steps to reproduce: call {fn}('1') in {repo}."
    run = Run(instance_id, repo, resolved, model, issue)
    last: Step | None = None
    for i in range(n - 1):
        progress = i / max(1, n - 2)
        if last is not None and last.kind not in ("think", "noaction") and rng.random() < p_repeat:
            st = replace(last)                                       # the same command again ...
            if last.exit_code not in (0, None) and rng.random() < 0.3:
                ok = _step(rng, last.kind, f, fn, False, n_tests)    # ... which sometimes works this time
                st = replace(last, obs=ok.obs, exit_code=ok.exit_code)
        elif i < explore:
            st = _step(rng, str(rng.choice(["search", "view", "view"])), f, fn, False, n_tests)
        elif i == explore:
            st = _step(rng, "create", f, fn, False, n_tests)
        else:
            kind = str(rng.choice(["edit", "test", "run", "view", "think", "git"],
                                  p=[0.32, 0.26, 0.14, 0.18, 0.06, 0.04]))
            late_fix = resolved and progress > 0.75
            fail = (not late_fix) and rng.random() < (p_err + (0.45 if kind == "test" and not resolved else 0.0))
            st = _step(rng, kind, f, fn, fail, n_tests)
        if rng.random() < 0.02 * (1 - quality) * 3:
            st = Step("noaction", "", "", obs="")                    # the agent forgot to act
        st.thought = f"Step {i}: " + str(rng.choice([
            "Let me look at the implementation.", "I'll run the tests to check.",
            "The error suggests the parser is wrong; fixing it.", "Trying again with a different approach."]))
        run.steps.append(st)
        last = st
    if resolved:
        run.steps.append(_step(rng, "test", f, fn, False, n_tests))
    run.submitted = resolved or rng.random() < 0.55
    if run.submitted:
        run.steps.append(Step("submit", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git add -A && git diff --cached",
                              "submit", obs=f"diff --git a/{f} b/{f}", thought="The fix is done; submitting."))
    return run


def make_issues(rng, dataset: str, n_issues: int, labeled: bool, success_only: bool) -> list[Run]:
    runs = []
    models = MODELS.get(dataset, ["synthetic-model"])
    for k in range(n_issues):
        repo = str(rng.choice(REPOS))
        owner, name = repo.split("/")
        iid = f"{owner}__{name}-{1000 + k}"
        difficulty = rng.uniform(0, 1)
        for _ in range(int(rng.integers(2, 7))):
            model = str(rng.choice(models))
            skill = {"gpt-4o-2024-08-06": 0.4, "claude-3-7-sonnet-20250219": 0.6}.get(model, 0.0)
            p = 1 / (1 + np.exp(-(1.0 - 3.5 * difficulty + skill)))
            resolved = bool(rng.random() < p)
            if success_only and not resolved:
                continue
            runs.append(make_run(rng, iid, repo, resolved, model))
    return runs


# ----------------------------------------------------------------------------- renderers
def _editor_action_str(st: Step) -> str:
    e = st.editor or {}
    parts = ["str_replace_editor", e.get("command", ""), e.get("path", "")]
    if e.get("old_str"):
        parts += ["--old_str", repr(e["old_str"]), "--new_str", repr(e.get("new_str", ""))]
    return " ".join(p for p in parts if p)


def _uses_editor(st: Step) -> bool:
    return st.kind in ("edit", "create") or (st.kind == "view" and st.editor is not None)


def render_nebius(run: Run) -> dict:
    traj = [dict(role="system", text=None, system_prompt="SETTING: You are an autonomous programmer...",
                 mask=False, cutoff_date=None),
            dict(role="user", text=f"We're currently solving the following issue: ISSUE: {run.issue}",
                 system_prompt=None, mask=False, cutoff_date=None)]
    for st in run.steps:
        if st.kind == "noaction":
            traj.append(dict(role="ai", text=st.thought, system_prompt=None, mask=True, cutoff_date=None))
            traj.append(dict(role="user", text="Your output was not formatted correctly. You must always include "
                             "one discussion and one command as part of your response.", system_prompt=None,
                             mask=False, cutoff_date=None))
            continue
        cmd = st.swe_cmd or "ls"
        traj.append(dict(role="ai", text=f"{st.thought}\n```\n{cmd}\n```", system_prompt=None, mask=True,
                         cutoff_date=None))
        obs = st.obs or "Your command ran successfully and did not produce any output."
        traj.append(dict(role="user", text=f"{obs}\n(Open file: n/a)\n(Current directory: /repo)\nbash-$",
                         system_prompt=None, mask=False, cutoff_date=None))
    return dict(instance_id=run.instance_id, model_name=run.model, target=run.resolved, trajectory=traj,
                exit_status="submitted" if run.submitted else "exit_cost",
                generated_patch="diff --git a/x b/x" if run.submitted else "", eval_logs="synthetic")


def render_swesmith(run: Run, fmt: str, k: int) -> dict:
    msgs = [{"role": "system", "content": "You are a helpful assistant that can interact with a computer."},
            {"role": "user", "content": [{"type": "text", "text": f"<pr_description>\n{run.issue}\n</pr_description>"}]}]
    for j, st in enumerate(run.steps):
        if st.kind == "noaction":
            msgs.append({"role": "assistant", "content": st.thought})
            msgs.append({"role": "user", "content": "Your last output did not use any tool calls! Please make sure "
                                                    "your output includes exactly _ONE_ function call!"})
            continue
        if st.kind == "submit":
            name, args, action = "submit", {}, "submit"
        elif _uses_editor(st):
            name, args, action = "str_replace_editor", dict(st.editor), _editor_action_str(st)
        else:
            name, args, action = "bash", {"command": st.cmd or "ls"}, st.cmd or "ls"
        obs = "OBSERVATION:\n" + (st.obs or "Your command ran successfully and did not produce any output.")
        call_id = f"toolu_{k:05d}_{j:03d}"
        if fmt == "tool":
            msgs.append({"role": "assistant", "content": st.thought, "thought": st.thought, "action": action,
                         "agent": "main", "message_type": "action",
                         "tool_calls": [{"index": 1, "function": {"arguments": json.dumps(args), "name": name},
                                         "id": call_id, "type": "function"}]})
            msgs.append({"role": "tool", "content": [{"type": "text", "text": obs}], "agent": "main",
                         "message_type": "observation", "tool_call_ids": [call_id]})
        elif fmt == "xml":
            params = "".join(f"<parameter={key}>{val}</parameter>\n" for key, val in args.items())
            msgs.append({"role": "assistant", "content": f"{st.thought}\n\n<function={name}>\n{params}</function>"})
            msgs.append({"role": "user", "content": obs})
        else:
            msgs.append({"role": "assistant", "content": f"{st.thought}\n\n```\n{action}\n```"})
            msgs.append({"role": "user", "content": obs})
    return dict(messages=json.dumps(msgs), instance_id=run.instance_id, resolved=run.resolved, model=run.model,
                traj_id=f"{run.instance_id}.{fmt}{k:05d}", patch="diff --git a/x b/x" if run.submitted else "")


def _openhands_messages(run: Run, k: int, with_names: bool) -> list[dict]:
    def m(role, content, tool_calls=None, name=None, tool_call_id=None):
        d = {"role": role, "content": content, "tool_calls": tool_calls}
        if with_names:
            d.update(name=name, tool_call_id=tool_call_id)
        return d

    msgs = [m("system", "You are OpenHands agent, a helpful AI assistant..."),
            m("user", f"<uploaded_files>\n/workspace/repo\n</uploaded_files>\n<issue_description>\n{run.issue}\n</issue_description>")]
    for j, st in enumerate(run.steps):
        call_id = f"call_{k:05d}_{j:03d}"
        if st.kind == "noaction":
            msgs.append(m("assistant", st.thought))
            msgs.append(m("user", "Please continue working on the task on whatever approach you think is suitable."))
            continue
        if st.kind == "submit":
            name, args, obs = "finish", {"message": "I fixed the issue."}, ""
        elif st.kind == "think":
            name, args, obs = "think", {"thought": st.thought}, st.obs
        elif _uses_editor(st):
            name, args, obs = "str_replace_editor", dict(st.editor), st.obs
        else:
            name, args = "execute_bash", {"command": st.cmd, "is_input": "false"}
            obs = f"{st.obs}\n[The command completed with exit code {st.exit_code or 0}.]"
        calls = [{"function": {"arguments": json.dumps(args), "name": name}, "id": call_id, "type": "function"}]
        msgs.append(m("assistant", st.thought if st.kind != "think" else "", calls))
        if st.kind != "submit":
            msgs.append(m("tool", obs, None, name, call_id))
    return msgs


def render_rebench(run: Run, k: int) -> dict:
    return dict(trajectory_id=f"chatcmpl-{k:08x}", instance_id=run.instance_id, repo=run.repo,
                trajectory=_openhands_messages(run, k, True), model_patch="diff --git a/x b/x",
                exit_status="submit" if run.submitted else "error", resolved=int(run.resolved),
                gen_tests_correct=None, pred_passes_gen_tests=None)


def render_nvidia(run: Run, k: int, source: str) -> dict:
    return dict(instance_id=run.instance_id, repo=run.repo, license="MIT", trajectory_id=f"uuid-{k:08d}",
                trajectory=_openhands_messages(run, k, False), model_patch="diff --git a/x b/x", dataset=source)


def render_mini(run: Run) -> dict:
    msgs = [{"role": "system", "content": "You are a helpful assistant that can interact multiple times with a computer shell."},
            {"role": "user", "content": f"<pr_description>\nConsider the following PR description:\n{run.issue}\n</pr_description>"}]
    for st in run.steps:
        if st.kind in ("noaction", "think"):
            msgs.append({"role": "assistant", "content": f"THOUGHT: {st.thought}"})
            msgs.append({"role": "user", "content": "Please always provide EXACTLY ONE action in triple backticks, found 0 actions."})
            continue
        msgs.append({"role": "assistant", "content": f"THOUGHT: {st.thought}\n\n```bash\n{st.cmd}\n```"})
        if st.kind != "submit":
            msgs.append({"role": "user", "content": f"<returncode>{st.exit_code or 0}</returncode>\n<output>\n{st.obs}\n</output>"})
    return dict(instance_id=run.instance_id, messages=msgs)


# ----------------------------------------------------------------------------- MAST
MAST_CODES = ["1.1", "1.2", "1.3", "1.4", "1.5", "2.1", "2.2", "2.3", "2.4", "2.5", "2.6", "3.1", "3.2", "3.3"]


def make_mast(rng, n: int) -> list[dict]:
    out = []
    for i in range(n):
        ann = {c: int(rng.random() < 0.25) for c in MAST_CODES}
        lines = [f"[2025-03-31 19:{i % 60:02d}:41 INFO] **[Preprocessing]** ChatDev Starts"]
        for t in range(int(rng.integers(20, 80))):
            role = rng.choice(["Programmer", "Code Reviewer", "CEO", "Tester"])
            lines.append(f"[2025-03-31 19:{t % 60:02d}:{t % 60:02d} INFO] **{role}**: working on module {t}")
            if ann["1.3"] and rng.random() < 0.4:
                lines.append("[INFO] **Programmer**: I will implement the main function now.")  # repeated step
            if not ann["3.2"] and rng.random() < 0.3:
                lines.append("[INFO] **Tester**: running unit test suite, verify outputs")
            if rng.random() < 0.08:
                lines.append("Traceback (most recent call last):\nValueError: bad input")
        if not ann["1.5"]:
            lines.append("<INFO> Finished. TERMINATE")
        out.append({"mas_name": "ChatDev", "llm_name": "GPT-4o", "benchmark_name": "ProgramDev", "trace_id": i,
                    "trace": {"key": "ChatDev_ProgramDev_GPT4o", "index": i, "trajectory": "\n".join(lines)},
                    "mast_annotation": ann})
    return out


# ----------------------------------------------------------------------------- driver
def _write(rows: list[dict], schema: pa.Schema, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, row_group_size=256, compression="zstd")


def generate(cfg: dict | None = None, out: Path | None = None, issues_per_dataset: int | None = None,
             seed: int | None = None) -> Path:
    cfg = cfg or load_config()
    out = out or Paths.from_config(cfg).synth
    n = issues_per_dataset or int(cfg["synth"]["issues_per_dataset"])
    rng = np.random.default_rng(seed if seed is not None else int(cfg["synth"]["seed"]))
    reg = load_registry()

    def runs_for(name: str) -> list[Run]:
        e = reg[name]
        return make_issues(rng, name, n, e.is_labeled, e.label == "success_only")

    def split(rows: list, parts: int) -> list[list]:
        return [rows[i::parts] for i in range(parts)]

    runs = runs_for("nebius_sweagent")
    for i, part in enumerate(split([render_nebius(r) for r in runs], 2)):
        _write(part, SCHEMAS["nebius_sweagent"], out / "nebius_sweagent" / f"data/train-{i:05d}-of-00002.parquet")

    runs = runs_for("swesmith")
    for fmt, part in zip(("tool", "xml", "ticks"), split(runs, 3)):
        rows = [render_swesmith(r, fmt, k) for k, r in enumerate(part)]
        _write(rows, SCHEMAS["swesmith"], out / "swesmith" / f"data/{fmt}-00000-of-00001.parquet")

    runs = runs_for("swerebench_openhands")
    _write([render_rebench(r, k) for k, r in enumerate(runs)], SCHEMAS["swerebench_openhands"],
           out / "swerebench_openhands" / "trajectories.parquet")

    for name, source, parts in (("swezero", "internlm/SWE-Fixer-Train-110K", 2), ("swehero", "R2E-Gym/R2E-Gym-Subset", 1)):
        rows = [render_nvidia(r, k, source) for k, r in enumerate(runs_for(name))]
        for i, part in enumerate(split(rows, parts)):
            _write(part, SCHEMAS["openhands_nvidia"], out / name / f"data/train-{i:05d}-of-{parts:05d}.parquet")

    rows = [render_mini(r) for r in runs_for("minisweagent")]
    for i, part in enumerate(split(rows, 2)):
        _write(part, SCHEMAS["minisweagent"], out / "minisweagent" / f"data/train-{i:05d}-of-00002.parquet")

    mast_path = out / "mast" / "MAD_full_dataset.json"
    mast_path.parent.mkdir(parents=True, exist_ok=True)
    mast_path.write_text(json.dumps(make_mast(rng, max(60, n))), encoding="utf-8")
    return out
