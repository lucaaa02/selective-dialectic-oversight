#!/usr/bin/env python3
"""Summarize tau2 simulation results across oversight pilot runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def resolve_results_files(inputs: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in inputs:
        path = Path(raw)
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            candidate = path / "results.json"
            if candidate.is_file():
                files.append(candidate)
            else:
                files.extend(sorted(path.rglob("results.json")))
        else:
            files.extend(sorted(Path().glob(raw)))
    # Deduplicate preserving order
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in files:
        resolved = p.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(p)
    return unique


def extract_run_metrics(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    info = data.get("info") if isinstance(data, dict) else {}
    if not isinstance(info, dict):
        info = {}

    sims = data.get("simulations") if isinstance(data, dict) else []
    if not isinstance(sims, list):
        sims = []

    rewards: list[float] = []
    costs: list[float] = []
    terminations: dict[str, int] = {}
    infra_errors = 0

    for sim in sims:
        if not isinstance(sim, dict):
            continue
        reward_info = sim.get("reward_info")
        reward = reward_info.get("reward") if isinstance(reward_info, dict) else sim.get("reward")
        if isinstance(reward, (int, float)):
            rewards.append(float(reward))

        agent_cost = sim.get("agent_cost")
        user_cost = sim.get("user_cost")
        cost_parts = [c for c in (agent_cost, user_cost) if isinstance(c, (int, float))]
        if cost_parts:
            costs.append(float(sum(cost_parts)))
        else:
            cost = sim.get("cost")
            if isinstance(cost, (int, float)):
                costs.append(float(cost))

        term = sim.get("termination_reason") or sim.get("status") or "unknown"
        term_str = str(term)
        terminations[term_str] = terminations.get(term_str, 0) + 1
        is_infra_term = "infrastructure_error" in term_str.lower()
        if sim.get("error") or sim.get("infra_error") or is_infra_term:
            infra_errors += 1

    run_name = path.parent.name if path.name == "results.json" else path.stem
    avg_reward = sum(rewards) / len(rewards) if rewards else None
    avg_cost = sum(costs) / len(costs) if costs else None

    return {
        "run": run_name,
        "file": str(path),
        "domain": info.get("domain") or (info.get("environment_info") or {}).get("domain_name") or (info.get("environment_info") or {}).get("domain") or "-",
        "sims": len(sims),
        "evaluated": len(rewards),
        "infra_errors": infra_errors,
        "avg_reward": f"{avg_reward:.4f}" if avg_reward is not None else "-",
        "avg_cost": f"${avg_cost:.4f}" if avg_cost is not None else "-",
        "terminations": terminations or {},
    }


def print_table(rows: list[dict[str, Any]]) -> None:
    headers = ["Run", "Domain", "Sims", "Eval", "Err", "AvgReward", "AvgCost", "Terminations"]
    formatted = [
        [
            r["run"],
            str(r["domain"]),
            str(r["sims"]),
            str(r["evaluated"]),
            str(r["infra_errors"]),
            r["avg_reward"],
            r["avg_cost"],
            json.dumps(r["terminations"], ensure_ascii=False) if r["terminations"] else "-",
        ]
        for r in rows
    ]

    widths = [len(h) for h in headers]
    for row in formatted:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    sep = " | "
    line = sep.join(h.ljust(widths[i]) for i, h in enumerate(headers))
    divider = "-+-".join("-" * w for w in widths)
    print(line)
    print(divider)
    for row in formatted:
        print(sep.join(cell.ljust(widths[i]) for i, cell in enumerate(row)))


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize oversight pilot results.")
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Paths to results.json files, run directories, or glob patterns.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write summary JSON.",
    )
    args = parser.parse_args()

    files = resolve_results_files(args.inputs)
    if not files:
        print("No results.json files found.")
        return 1

    rows = [extract_run_metrics(p) for p in files]
    print_table(rows)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved JSON summary to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())