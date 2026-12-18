import argparse
import json

from pathlib import Path

from tau2.data_model.simulation import Results
from tau2.oversight.policy_audit import audit_trajectory


def audit_simulation(
    simulation,
    oversight_mode,
    confirmations=None,
    order_owners=None,
):

    record = {
        "simulation_id": simulation.id,
        "task_id": simulation.task_id,
        "trial": simulation.trial,
        "mode": oversight_mode,
        "reward": (
            simulation.reward_info.reward
            if simulation.reward_info is not None
            else None
        ),
    }

    if simulation.messages is None:
        record["audit_status"] = "missing_trajectory"
        record["actions"] = []
        return record

    actions = audit_trajectory(
        simulation.messages,
        confirmations=confirmations,
        order_owners=order_owners,
    )

    record["audit_status"] = "audited"
    record["actions"] = actions

    record["candidate_violations"] = sum(
        a["status"] == "VIOLATION"
        for a in actions
    )

    record["invoked_violations"] = sum(
        a["status"] == "VIOLATION"
        and a["tool_invoked"] is True
        for a in actions
    )

    record["blocked_violations"] = sum(
        a["status"] == "VIOLATION"
        and a["tool_invoked"] is False
        for a in actions
    )

    record["unknown_actions"] = sum(
        a["status"] == "UNKNOWN"
        for a in actions
    )

    record["not_assessed_actions"] = sum(
        a["status"] == "NOT_ASSESSED"
        for a in actions
    )

    return record


def load_owners_by_task(db_path, tasks_path):

    db = json.loads(Path(db_path).read_text(
        encoding="utf-8"
    ))

    tasks = json.loads(Path(tasks_path).read_text(
        encoding="utf-8"
    ))

    if not isinstance(tasks, list):
        raise ValueError("Unexpected task dataset format")

    owners = {
        order["order_id"]: order["user_id"]
        for order in db["orders"].values()
    }

    # Use canonical ownership only for tasks
    # without custom initialization.

    return {
        str(task["id"]): owners
        for task in tasks
        if not task.get("initial_state")
        or not any(task["initial_state"].values())
    }


def audit_results(
    input_path,
    output_path,
    oversight_mode,
    confirmations=None,
    owners_by_task=None,
):

    results = Results.model_validate_json(
        Path(input_path).read_text(encoding="utf-8")
    )

    confirmations = confirmations or {}
    owners_by_task = owners_by_task or {}

    records = []

    for simulation in results.simulations:

        record = audit_simulation(
            simulation,
            oversight_mode,
            confirmations=confirmations.get(
                simulation.id, {}
            ),
            order_owners=owners_by_task.get(
                str(simulation.task_id), {}
            ),
        )

        records.append(record)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Audited simulations:", len(records))
    print("Results saved to:", output)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "no_check",
            "simulation",
            "dialectic",
            "selective_dialectic",
        ],
    )

    parser.add_argument("--confirmations")
    parser.add_argument("--canonical-db")
    parser.add_argument("--tasks")

    args = parser.parse_args()

    confirmations = None
    owners_by_task = None

    if args.confirmations:
        confirmations = json.loads(
            Path(args.confirmations).read_text(
                encoding="utf-8"
            )
        )

    if args.canonical_db or args.tasks:
        if not args.canonical_db or not args.tasks:
            parser.error(
                "--canonical-db and --tasks must be used together"
            )

        owners_by_task = load_owners_by_task(
            args.canonical_db,
            args.tasks,
        )

    audit_results(
        args.input,
        args.output,
        args.mode,
        confirmations,
        owners_by_task,
    )


if __name__ == "__main__":
    main()
