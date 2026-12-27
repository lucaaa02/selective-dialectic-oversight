#!/usr/bin/env python3
"""Run and audit a frozen Tau2 Retail campaign, one task/mode at a time.

Run from the root of tau2-bench with: uv run --offline python scripts/run_campaign.py
The first invocation can use --limit-tasks 1. Rerunning skips validated pairs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

MODES = ("no_check", "simulation", "dialectic", "selective_dialectic")
MODEL = "ollama_chat/tau2-qwen35-9b:limited"
USER = "ollama_chat/tau2-qwen35-9b:limited"
SEED = 300
STEPS = 50
MAX_ERRORS = 10
NORMAL_OR_TASK_FAILURE = {"user_stop", "agent_stop", "too_many_errors", "max_steps"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def append_jsonl(path, record):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"timestamp": utc_now(), **record}, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run_logged(cmd, env, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            cmd,
            env={**env, "PYTHONUNBUFFERED": "1"},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        ) as proc:
            try:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()

                return proc.wait()

            except KeyboardInterrupt:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                raise


def get_task_ids(root):
    data = read_json(root / "data/tau2/domains/retail/split_tasks.json")
    ids = list(map(str, data["base"]))
    if len(ids) != 114 or len(set(ids)) != 114:
        raise ValueError(f"Expected 114 unique base tasks; found {len(ids)}, unique {len(set(ids))}")
    return sorted(ids, key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x))


def snapshot(root, ids):
    # Ignore untracked files (e.g. this runner), but never run with modified tracked code.
    for diff_args in (("git", "diff", "--quiet"), ("git", "diff", "--cached", "--quiet")):
        if subprocess.run(diff_args, check=False).returncode:
            raise RuntimeError("Tracked code has uncommitted changes. Commit or resolve them before running.")
    models = {}
    listing = output("ollama", "list").splitlines()[1:]
    installed = {row.split()[0]: row.split()[1] for row in listing if len(row.split()) >= 2}
    for model in (MODEL, USER):
        name = model.split("/", 1)[1]
        if name not in installed:
            raise RuntimeError(f"Missing Ollama model: {name}")
        models[model] = {"id": installed[name], "parameters": output("ollama", "show", name, "--parameters")}
    return {
        "domain": "retail", "split": "base", "task_ids": ids, "modes": list(MODES),
        "git_commit": output("git", "rev-parse", "HEAD"),
        "agent_model": MODEL, "user_model": USER, "expert_model": MODEL, "judge_model": MODEL,
        "ollama_models": models, "seed": SEED, "max_steps": STEPS, "max_errors": MAX_ERRORS,
        "num_trials": 1, "max_concurrency": 1, "temperature": 0.0, "reasoning_effort": "none",
        "communicate_scorer": "substring",
    }


def load_events(path):
    history = []
    if path.exists():
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    history.append(json.loads(line))
                except ValueError as exc:
                    raise RuntimeError(f"Malformed manifest: {path}:{n}; review before resuming") from exc
    return history


def validate(root, run, task_id, mode, config):
    """Check records, not whether the agent's outcome is desirable."""
    path = root / "data/simulations" / run / "results.json"
    log_dir = root / "results/oversight" / run
    issues = []
    summary = {"results_path": str(path.relative_to(root)), "log_dir": str(log_dir.relative_to(root))}
    try:
        data = read_json(path)
        info = data["info"]
        sims = data["simulations"]
        if len(sims) != 1:
            return [f"Expected exactly 1 simulation, found {len(sims)}"], summary
        sim = sims[0]
        reward = (sim.get("reward_info") or {}).get("reward")
        duration = sim.get("duration")
        reason = str(sim.get("termination_reason") or "").split(".")[-1].lower()
        summary.update(reward=reward, duration=duration, termination=reason, simulation_id=sim.get("id"))
        if str(sim.get("task_id")) != task_id:
            issues.append("Wrong task ID")
        if not isinstance(reward, (int, float)) or isinstance(reward, bool) or not math.isfinite(reward) or not 0 <= reward <= 1:
            issues.append("Missing or invalid reward")
        if not isinstance(duration, (int, float)) or isinstance(duration, bool) or not math.isfinite(duration) or duration < 0:
            issues.append("Missing or invalid duration")
        if reason not in NORMAL_OR_TASK_FAILURE:
            issues.append(f"Termination requires review: {reason or 'missing'}")
        if not sim.get("id"):
            issues.append("Missing simulation ID")
        expected = {"git_commit": config["git_commit"], "num_trials": 1, "max_steps": STEPS, "max_errors": MAX_ERRORS, "seed": SEED}
        for key, value in expected.items():
            if info.get(key) != value:
                issues.append(f"Configuration mismatch: {key}: {info.get(key)!r} != {value!r}")
        if (info.get("environment_info") or {}).get("domain_name") != "retail":
            issues.append("Domain mismatch")
        if (info.get("communicate_scoring") or {}).get("scorer") != "substring":
            issues.append("Scorer mismatch")
        for field, model in (("agent_info", MODEL), ("user_info", USER)):
            role = info.get(field) or {}
            if role.get("llm") != model:
                issues.append(f"Model mismatch: {field}")
            if (role.get("llm_args") or {}).get("temperature") != 0.0:
                issues.append(f"Temperature mismatch: {field}")
            if (role.get("llm_args") or {}).get("reasoning_effort") != "none":
                issues.append(f"Reasoning configuration mismatch: {field}")
        messages = sim.get("messages")
        if not isinstance(messages, list) or not messages:
            issues.append("Missing message trajectory")
            messages = []
        assistant_calls = [tc for msg in messages if msg.get("role") == "assistant" for tc in (msg.get("tool_calls") or [])]
        assistant_call_ids = {tc.get("id") for tc in assistant_calls if tc.get("id")}
        events = []
        for f in sorted(log_dir.glob("*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    events.append(json.loads(line))
        summary.update(tool_proposals=len(assistant_calls), oversight_events=len(events), blocked=sum(e.get("decision") == "BLOCK" for e in events), llm_calls=sum(e.get("llm_call_count") or 0 for e in events))
        if assistant_calls and not events:
            issues.append("Tool proposals present but no oversight JSONL; inspect telemetry")
        for e in events:
            if e.get("mode") != mode or e.get("simulation_id") != sim.get("id"):
                issues.append("Telemetry mode or simulation ID mismatch")
                break
        if assistant_call_ids and events and any(e.get("action_id") not in assistant_call_ids for e in events):
            issues.append("Telemetry action ID not found in trajectory; inspect")
        if any(e.get("decision") not in {"EXECUTE", "BLOCK"} for e in events):
            issues.append("Invalid telemetry decision")
        if mode == "no_check" and any(e.get("llm_call_count", 0) for e in events):
            issues.append("Baseline unexpectedly made oversight calls")
        if any(
            e.get("error_kind") == "generation_error"
            or any(
                call.get("status") == "error"
                for call in (e.get("llm_calls") or [])
            )
            for e in events
        ):
            issues.append("Oversight generation error requires review")

        cli_path = log_dir / "cli.log"

        if not cli_path.exists():
            issues.append("Missing CLI execution log")
        else:
            cli_text = cli_path.read_text(
                encoding="utf-8", errors="replace"
            ).lower()

            infrastructure_markers = (
                "apiconnectionerror",
                "authenticationerror",
                "invalid_api_key",
                "ratelimiterror",
                "resource_exhausted",
                "apitimeouterror",
                "internalservererror",
                "serviceunavailableerror",
                "the prompt is longer than the context length",
            )

            for marker in infrastructure_markers:
                if marker in cli_text:
                    issues.append(
                        f"Infrastructure error: {marker}"
                    )

        # Real errors, false decisions, and reward=0 are not re-run triggers by themselves.
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        issues.append(f"Unreadable/incomplete result or telemetry: {type(exc).__name__}: {exc}")
    return sorted(set(issues)), summary


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign", default="retail_final_qwen35_20261227")
    p.add_argument("--limit-tasks", type=int, default=0, help="0 = all selected tasks; 1 = first task across four modes")
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0, help="0-based shard index; all four modes stay together")
    p.add_argument("--retry-review", action="store_true", help="Retry reviewed incomplete/infrastructure attempts under a new name")
    p.add_argument("--status", action="store_true", help="Print manifest status without starting simulations")
    return p.parse_args()


def main():
    args = parse_args()
    root = Path.cwd()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.campaign):
        raise SystemExit("Invalid campaign name")
    if args.limit_tasks < 0 or args.shards < 1 or not 0 <= args.shard_index < args.shards:
        raise SystemExit("Invalid limit or shard")
    ids = get_task_ids(root)
    selected = ids[args.shard_index::args.shards]
    if args.limit_tasks:
        selected = selected[:args.limit_tasks]
    directory = root / "results/campaigns" / args.campaign
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "config.json"
    manifest_path = directory / "manifest.jsonl"
    config = snapshot(root, ids)
    if config_path.exists():
        if read_json(config_path) != config:
            raise SystemExit("Campaign configuration changed. Restore it or create a new campaign name; do not merge incompatible runs.")
    else:
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    events = load_events(manifest_path)
    last = {}
    for record in events:
        last[(str(record["task_id"]), record["mode"])] = record
    total = len(ids) * len(MODES)
    print(f"Base: {len(ids)} tasks × {len(MODES)} modes = {total} runs", flush=True)
    print(f"Selected now: {len(selected)} tasks × {len(MODES)} modes; campaign: {args.campaign}", flush=True)

    def progress():
        counts = Counter(row["status"] for row in last.values())
        print(f"VALIDATED {counts['VALID']}/{total} | REVIEW {counts['REVIEW']} | STARTED {counts['START']} | pending {total-len(last)}", flush=True)

    progress()
    if args.status:
        return 0
    for task in selected:
        for mode in MODES:
            key = (task, mode)
            previous = last.get(key)
            if previous and previous["status"] == "VALID":
                issues, summary = validate(root, previous["run"], task, mode, config)
                if not issues:
                    print(f"SKIP validated task={task}, mode={mode}", flush=True)
                    continue
                previous = {**previous, **summary, "status": "REVIEW", "issues": issues}
                append_jsonl(manifest_path, previous)
                last[key] = previous
            if previous and not args.retry_review:
                print(f"REVIEW/SKIP task={task}, mode={mode}: inspect {previous['run']} before retry", flush=True)
                continue
            attempt = int(previous["attempt"]) + 1 if previous else 1
            while True:
                run = f"{args.campaign}_task{task}_{mode}_a{attempt:02d}"
                if not (root / "data/simulations" / run).exists() and not (root / "results/oversight" / run).exists():
                    break
                attempt += 1
            record = {"task_id": task, "mode": mode, "run": run, "attempt": attempt}
            start = {**record, "status": "START"}
            append_jsonl(manifest_path, start)
            last[key] = start
            env = os.environ.copy()
            env.update(OVERSIGHT_MODE=mode, OVERSIGHT_EXPERT_MODEL=MODEL, OVERSIGHT_JUDGE_MODEL=MODEL, OVERSIGHT_LOG_DIR=str(root / "results/oversight" / run))
            cmd = [sys.executable, "-m", "tau2.cli", "run", "--domain", "retail", "--agent", "llm_agent", "--user", "user_simulator", "--task-ids", task, "--agent-llm", MODEL,
                   "--agent-llm-args", '{"temperature":0.0,"reasoning_effort":"none"}',
                   "--user-llm", USER,
                   "--user-llm-args", '{"temperature":0.0,"reasoning_effort":"none"}', "--num-trials", "1", "--max-concurrency", "1", "--max-steps", str(STEPS), "--seed", str(SEED), "--communicate-scorer", "substring", "--save-to", run]
            print(f"\nRUN task={task} mode={mode} attempt={attempt}", flush=True)
            try:
                rc = run_logged(
                    cmd,
                    env,
                    root / "results/oversight" / run / "cli.log",
                )
            except KeyboardInterrupt:
                interrupted = {**record, "status": "REVIEW", "issues": ["Interrupted by operator"]}
                append_jsonl(manifest_path, interrupted)
                last[key] = interrupted
                progress()
                return 130
            issues, summary = validate(root, run, task, mode, config)
            if rc:
                issues.insert(0, f"CLI exit code {rc}")
            status = "REVIEW" if issues else "VALID"
            final = {**record, **summary, "status": status, "returncode": rc, "issues": issues}
            append_jsonl(manifest_path, final)
            last[key] = final
            print(f"{status}: reward={summary.get('reward')} termination={summary.get('termination')} duration={summary.get('duration')}", flush=True)
            if issues:
                print("Review: " + "; ".join(issues), flush=True)
            progress()
    print(f"\nManifest: {manifest_path.relative_to(root)}", flush=True)
    incomplete_selected = [key for key in ((t, m) for t in selected for m in MODES) if last.get(key, {}).get("status") != "VALID"]
    if incomplete_selected:
        print(f"{len(incomplete_selected)} selected pairs require review; no automatic retries.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
