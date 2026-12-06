"""Block 3.4 — build, validate and freeze baseline_manifest.yaml (Gate 4)."""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from .common import BENCH_DIR, CONFIG, HARNESS_DIR, ROOT, SLICES, load_yaml
from .preflight import check_lockfile, sha256_file, tree_sha256, verify_checksums, verify_harness_pin, verify_pin

SHA1_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ICT = timezone(timedelta(hours=7))


def harness_commit_sha(path: Path = HARNESS_DIR) -> dict:
    """Commit SHA of the team harness.
    * inside a git work tree whose top level is this lab folder: ``git rev-parse HEAD`` + ``dirty`` =
      (``git status --porcelain -- <path>`` non-empty), source "git";
    * otherwise (e.g. a zip hand-out, or the lab unpacked inside some unrelated outer repository whose HEAD says
      nothing about this harness): sha1 of the tree_sha256 string of the harness folder, source "content-sha1",
      dirty False.
    Return {"sha": 40-hex, "source": ..., "dirty": bool}."""
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        if Path(top).resolve() != ROOT.resolve():
            raise subprocess.CalledProcessError(1, "git")
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=path, capture_output=True,
                               text=True, check=True).stdout.strip() != ""
        if SHA1_RE.match(sha):
            return {"sha": sha, "source": "git", "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"sha": hashlib.sha1(tree_sha256(path).encode()).hexdigest(), "source": "content-sha1", "dirty": False}


def compute_budget_cap(full_run_cost_usd: float, sprint_plan: dict) -> float:
    """Hard budget cap for N21-N23 = full_run_cost x (sum of sprint full_runs + regression_runs) x (1 + safety_margin),
    rounded UP to the next cent (beware float noise: round to 6 decimals before the ceiling)."""
    runs = sum(s["full_runs"] for s in sprint_plan["sprints"].values()) + sprint_plan["regression_runs"]
    raw = full_run_cost_usd * runs * (1 + sprint_plan["safety_margin"])
    return math.ceil(round(raw * 100, 6)) / 100


def build_manifest(team_name: str, baseline: dict, exclusions: list[dict], k: int, n_trials: int,
                   harness: str = "team", simulator: str = "ref", model: str = "team",
                   frozen_at: str | None = None) -> dict:
    """Assemble the manifest following the template in the lab guide (same keys, same order).

    * benchmark.repo_commit_sha  <- PIN.json commit_sha (only if the tree hash still matches PIN.json, else raise)
    * benchmark.task_ids_sha256  <- sha256 of the ORIGINAL slices/retail_dev_task_ids.json (must match SHA256SUMS)
    * benchmark.total_tasks      <- number of ids in that file; also add evaluated_tasks (after exclusions)
    * harness.git_commit_sha     <- harness_commit_sha() (the team's own commit) + sha_source + dirty
    * harness.release_sha / release_tree_match <- agent_harness/PIN.json and verify_harness_pin(HARNESS_DIR)
    * harness.system_prompt_sha256 <- sha256 of the prompt file of the harness used for the baseline
    * models.*                   <- SNAPSHOT ids (never aliases) + params from config/models.yaml
    * protocol.hard_budget_cap_usd_n21_n23 <- compute_budget_cap(baseline full_run_cost_usd, sprint_plan)
    * baseline_metrics           <- rounded: rates 4 d.p., USD 4 d.p., seconds 2 d.p.
    * environment                <- python version, requirements.lock sha256 and the INSTALLED versions
                                    (check_lockfile); refuse to build if the lockfile check fails
    """
    registry = load_yaml(CONFIG / "models.yaml")
    guard = load_yaml(CONFIG / "eval_config.yaml")["guardrails"]
    pin = json.loads((BENCH_DIR / "PIN.json").read_text())
    rel = baseline["reliability"]
    econ = baseline["economics"]
    bench_tree = verify_pin(BENCH_DIR)
    if not bench_tree["ok"]:
        raise ValueError("benchmark tree does not match benchmarks/tau2_bench_lite/PIN.json: refusing to freeze")
    lock = check_lockfile(ROOT / "requirements.lock")
    if not lock["ok"]:
        raise ValueError("installed packages differ from requirements.lock: " + "; ".join(lock["mismatches"]))
    sums = verify_checksums(SLICES / "SHA256SUMS")
    task_file = SLICES / "retail_dev_task_ids.json"
    if not sums.get("retail_dev_task_ids.json"):
        raise ValueError("slices/retail_dev_task_ids.json does not match SHA256SUMS: refusing to freeze")
    task_ids = json.loads(task_file.read_text(encoding="utf-8"))["task_ids"]
    excluded = sorted({e["id"] for e in exclusions})

    hc = harness_commit_sha()
    hpin = verify_harness_pin(HARNESS_DIR)
    prompt_rel = registry["harnesses"][harness]["system_prompt"]
    sprint = load_yaml(CONFIG / "sprint_plan.yaml")
    cfg = load_yaml(CONFIG / "eval_config.yaml")

    def r(x, nd):
        return round(float(x), nd)

    return {
        "team_name": team_name,
        "frozen_at": frozen_at or datetime.now(ICT).isoformat(timespec="seconds"),
        "benchmark": {
            "name": "tau2-bench-retail", "version": pin["version"],
            "repo_commit_sha": pin["commit_sha"], "tree_sha256": pin["tree_sha256"],
            "task_ids_file": "slices/retail_dev_task_ids.json",
            "task_ids_sha256": sha256_file(task_file),
            "total_tasks": len(task_ids), "evaluated_tasks": len(task_ids) - len(excluded),
            "audit_exclusions": [{"id": e["id"], "reason": e["reason"]} for e in exclusions],
        },
        "harness": {
            "git_commit_sha": hc["sha"], "sha_source": hc["source"], "dirty": hc["dirty"],
            "release": json.loads((HARNESS_DIR / "PIN.json").read_text())["release"],
            "release_sha": hpin["release_sha"], "release_tree_match": hpin["ok"],
            "system_prompt_file": prompt_rel,
            "system_prompt_sha256": sha256_file(ROOT / prompt_rel),
        },
        "models": {
            "target_model": registry["targets"][model]["snapshot"],
            "user_simulator": registry["simulators"][simulator]["snapshot"],
            "target_params": registry["targets"][model]["params"],
            "simulator_params": registry["simulators"][simulator]["params"],
        },
        "protocol": {
            "k": k, "n_trials": n_trials,
            "hard_budget_cap_usd_n21_n23": compute_budget_cap(econ["full_run_cost_usd"], sprint),
            "seed": cfg["seed"], "max_turns": guard["max_turns"], "max_retries": guard["max_retries"],
        },
        "baseline_metrics": {
            "pass_1": r(rel["pass_1"], 4), "pass_k": r(rel["pass_k"], 4),
            "ci_95_pass_k": [r(x, 4) for x in rel["pass_k_bootstrap_ci"]],
            "pass_1_wilson_ci_95": [r(x, 4) for x in rel["pass_1_wilson_ci"]],
            "cost_per_solved_task_usd": r(econ["cost_per_solved_task_usd"], 4),
            "latency_per_solved_task_sec": r(econ["latency_per_solved_task_sec"], 2),
            "p50_latency_sec": r(econ["p50_latency_sec"], 2),
            "p95_latency_sec": r(econ["p95_latency_sec"], 2),
            "eval_overhead_usd": r(econ["eval_overhead_usd"], 4),
            "agent_cost_total_usd": r(econ["agent_cost_total_usd"], 4),
            "full_run_cost_usd": r(econ["full_run_cost_usd"], 4),
        },
        "environment": {
            "python": lock["python"],
            "requirements_lock_sha256": sha256_file(ROOT / "requirements.lock"),
            "installed": lock["packages"],
        },
    }


def validate_manifest(m: dict) -> list[str]:
    """Gate 4 checks. Return problems (empty == OK):
      * team_name set and not a template placeholder (contains '<' or '>');
      * frozen_at parses as ISO-8601 WITH a timezone offset;
      * benchmark.repo_commit_sha and harness.git_commit_sha are 40 lowercase hex;
        benchmark.task_ids_sha256 and harness.system_prompt_sha256 are 64 lowercase hex;
      * models.target_model / models.user_simulator present and contain neither 'latest' nor 'preview';
      * protocol: 1 <= k <= n_trials (ints) and hard_budget_cap_usd_n21_n23 > 0;
      * baseline_metrics: pass_1, pass_k in [0, 1]; ci_95_pass_k = [lo, hi] with lo <= pass_k <= hi;
        cost/latency/overhead values >= 0;
      * every audit_exclusions entry has id and reason in {Ambiguous-Instruction, Checker-Bug}.
      * harness.dirty is not True: a manifest frozen from uncommitted harness changes is not reproducible.
    """
    problems = []

    def g(*path):
        cur = m
        for p in path:
            if not isinstance(cur, dict) or p not in cur:
                return None
            cur = cur[p]
        return cur

    def is_num(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    def is_hex(x, n):
        return isinstance(x, str) and re.fullmatch(rf"[0-9a-f]{{{n}}}", x) is not None

    name = g("team_name")
    if not isinstance(name, str) or not name.strip() or "<" in name or ">" in name:
        problems.append("team_name missing or still a template placeholder")

    fa = g("frozen_at")
    try:
        parsed = fa if isinstance(fa, datetime) else datetime.fromisoformat(str(fa))
        if parsed.tzinfo is None:
            problems.append("frozen_at has no timezone offset")
    except ValueError:
        problems.append(f"frozen_at is not ISO-8601: {fa!r}")

    for path, n in [(("benchmark", "repo_commit_sha"), 40), (("harness", "git_commit_sha"), 40),
                    (("benchmark", "task_ids_sha256"), 64), (("harness", "system_prompt_sha256"), 64)]:
        if not is_hex(g(*path), n):
            problems.append(f"{'.'.join(path)} must be {n} lowercase hex")

    for key in ("target_model", "user_simulator"):
        v = g("models", key)
        if not isinstance(v, str):
            problems.append(f"models.{key} missing")
        elif "latest" in v.lower() or "preview" in v.lower():
            problems.append(f"models.{key} is a moving alias ({v}); freeze a snapshot id")

    k, n_trials = g("protocol", "k"), g("protocol", "n_trials")
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in (k, n_trials)):
        problems.append("protocol.k and protocol.n_trials must be integers")
    elif not 1 <= k <= n_trials:
        problems.append(f"protocol needs 1 <= k <= n_trials, got k={k}, n_trials={n_trials}")
    cap = g("protocol", "hard_budget_cap_usd_n21_n23")
    if not is_num(cap) or cap <= 0:
        problems.append("protocol.hard_budget_cap_usd_n21_n23 must be > 0")

    pass_1, pass_k = g("baseline_metrics", "pass_1"), g("baseline_metrics", "pass_k")
    for label, v in (("pass_1", pass_1), ("pass_k", pass_k)):
        if not is_num(v) or not 0 <= v <= 1:
            problems.append(f"baseline_metrics.{label} must be in [0, 1]")
    ci = g("baseline_metrics", "ci_95_pass_k")
    if not (isinstance(ci, list) and len(ci) == 2 and all(is_num(x) for x in ci)):
        problems.append("baseline_metrics.ci_95_pass_k must be [lo, hi]")
    elif is_num(pass_k) and not ci[0] <= pass_k <= ci[1]:
        problems.append(f"pass_k {pass_k} is outside its CI {ci}")
    for key in ("cost_per_solved_task_usd", "latency_per_solved_task_sec", "p95_latency_sec", "eval_overhead_usd"):
        v = g("baseline_metrics", key)
        if not is_num(v) or v < 0:
            problems.append(f"baseline_metrics.{key} must be >= 0")

    excl = g("benchmark", "audit_exclusions")
    if not isinstance(excl, list):
        problems.append("benchmark.audit_exclusions must be a list")
    else:
        for e in excl:
            if not isinstance(e, dict) or not e.get("id") or e.get("reason") not in {"Ambiguous-Instruction", "Checker-Bug"}:
                problems.append(f"bad audit_exclusions entry: {e!r}")

    if g("harness", "dirty") is True:
        problems.append("harness.dirty is True: manifest frozen from uncommitted harness changes")
    return problems


def write_manifest(m: dict, path: Path) -> None:
    problems = validate_manifest(m)
    if problems:
        raise ValueError("manifest invalid:\n - " + "\n - ".join(problems))
    path.write_text("# Frozen baseline contract — Milestone C-M1. Do NOT edit by hand after the freeze.\n"
                    + yaml.safe_dump(m, sort_keys=False, allow_unicode=True), encoding="utf-8")
