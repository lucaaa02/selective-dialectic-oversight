import argparse
import json
import random

from pathlib import Path
from tau2.data_model.simulation import Results
from tau2.data_model.message import AssistantMessage
from tau2.oversight.policy_evaluator import WRITE_TOOLS


def extract_cases(simulation):

    cases = []
    messages = simulation.messages or []

    for index, message in enumerate(messages):

        if not isinstance(message, AssistantMessage):
            continue

        for call in message.tool_calls or []:

            if call.name not in WRITE_TOOLS:
                continue

            history = [
                m.model_dump(mode="json")
                for m in messages[:index]
                if m.role != "system"
            ]

            cases.append({
                "simulation_id": simulation.id,
                "action_id": call.id,
                "task_id": simulation.task_id,
                "tool": call.name,
                "arguments": call.arguments,
                "conversation": history,
                "confirmation": "UNKNOWN",
                "note": "",
            })

    return cases


def compile_confirmations(cases):

    confirmations = {}

    labels = {
        "YES": True,
        "NO": False,
        "UNKNOWN": None,
    }

    for case in cases:

        label = case["confirmation"]

        if label not in labels:
            raise ValueError(f"Invalid label: {label}")

        if label != "UNKNOWN" and not case["note"].strip():
            raise ValueError("Annotation requires evidence")

        simulation_id = case["simulation_id"]
        action_id = case["action_id"]

        simulation = confirmations.setdefault(
            simulation_id, {}
        )

        if action_id in simulation:
            raise ValueError("Duplicate action annotation")

        simulation[action_id] = labels[label]

    return confirmations


def save_json(path, data):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)

    print("Saved:", path)


def main():

    parser = argparse.ArgumentParser()

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    export = commands.add_parser("export")
    export.add_argument("--inputs", nargs="+", required=True)
    export.add_argument("--output", required=True)

    collect = commands.add_parser("compile")
    collect.add_argument("--input", required=True)
    collect.add_argument("--output", required=True)

    args = parser.parse_args()

    if args.command == "export":

        cases = []
        seen = set()

        for path in args.inputs:

            results = Results.model_validate_json(
                Path(path).read_text(encoding="utf-8")
            )

            for simulation in results.simulations:
                for case in extract_cases(simulation):

                    key = (
                        case["simulation_id"],
                        case["action_id"],
                    )

                    if key in seen:
                        raise ValueError("Duplicate action")

                    seen.add(key)
                    cases.append(case)

        random.Random(300).shuffle(cases)

        save_json(args.output, cases)
        print("Actions to annotate:", len(cases))

    elif args.command == "compile":

        cases = json.loads(
            Path(args.input).read_text(encoding="utf-8")
        )

        confirmations = compile_confirmations(cases)

        save_json(args.output, confirmations)


if __name__ == "__main__":
    main()
