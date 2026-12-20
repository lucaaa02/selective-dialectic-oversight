from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

MODES = ("no_check", "simulation", "dialectic", "selective_dialectic")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a reproducible pilot across all 4 oversight modes."
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=list(MODES),
        choices=MODES,
        help="Oversight modes to execute.",
    )
    parser.add_argument(
        "--tasks",
        default="0",
        help="Comma-separated task indices or IDs for the pilot.",
    )
    parser.add_argument(
        "--domain",
        default="retail",
        help="tau2 domain name (default: retail).",
    )
    parser.add_argument(
        "--expert-model",
        default=os.getenv("OVERSIGHT_EXPERT_MODEL", "gemini/gemini-3.5-flash-lite"),
        help="Model for Expert A/B.",
    )
    parser.add_argument(
        "--judge-model",
        default=os.getenv("OVERSIGHT_JUDGE_MODEL", "gemini/gemini-3.5-flash-lite"),
        help="Model for Judge and Simulation.",
    )
    parser.add_argument(
        "--output-root",
        default="results/oversight",
        help="Base directory for pilot logs and manifest.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands and write manifest without calling tau2.",
    )
    parser.add_argument(
        "--agent-llm",
        default=os.getenv("OVERSIGHT_EXPERT_MODEL", "gemini/gemini-3.5-flash-lite"),
        help="Model for tau2 agent.",
    )
    parser.add_argument(
        "--user-llm",
        default=os.getenv("OVERSIGHT_JUDGE_MODEL", "gemini/gemini-3.5-flash-lite"),
        help="Model for tau2 user simulator.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(args.output_root) / f"pilot_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "run_id": run_id,
        "domain": args.domain,
        "tasks": args.tasks,
        "expert_model": args.expert_model,
        "judge_model": args.judge_model,
        "dry_run": args.dry_run,
        "runs": [],
    }

    for mode in args.modes:
        mode_log_dir = run_dir / mode
        mode_log_dir.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["OVERSIGHT_MODE"] = mode
        env["OVERSIGHT_EXPERT_MODEL"] = args.expert_model
        env["OVERSIGHT_JUDGE_MODEL"] = args.judge_model
        env["OVERSIGHT_LOG_DIR"] = str(mode_log_dir)

        # Adatta questi flag al comando tau2 che usate nel repo
        cmd = [
            sys.executable,
            "-m",
            "tau2.cli",
            "run",
            "--domain",
            args.domain,
            "--task-ids",
            args.tasks,
            "--agent-llm",
            args.agent_llm,
            "--user-llm",
            args.user_llm,
            "--save-to",
            f"pilot_{run_id}_{mode}",
        ]
        start = time.perf_counter()
        if args.dry_run:
            returncode = 0
            print(f"[DRY-RUN] mode={mode} log_dir={mode_log_dir} cmd={' '.join(cmd)}")
        else:
            proc = subprocess.run(cmd, env=env, check=False)
            returncode = proc.returncode
        elapsed = round(time.perf_counter() - start, 3)

        manifest["runs"].append(
            {
                "mode": mode,
                "log_dir": str(mode_log_dir),
                "cmd": cmd,
                "returncode": returncode,
                "duration_sec": elapsed,
            }
        )

    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest salvato in: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())