
import json
from tau2.oversight.json_utils import parse_llm_json
from typing import Callable

from tau2.oversight.controller import OversightDecision
from tau2.oversight.prompts import SIMULATION_PROMPT


class SimulationEngine:

    def __init__(
        self,
        llm_call: Callable[[str, str], str],
    ):
        self.llm_call = llm_call

    def evaluate(
        self,
        tool_name: str,
        arguments: dict,
        context: str,
    ) -> OversightDecision:

        try:
            context_data = json.loads(context)
        except (json.JSONDecodeError, TypeError):
            context_data = context

        action_payload = {
            "tool_name": tool_name,
            "arguments": arguments,
            "context": context_data,
        }

        action_context = json.dumps(
            action_payload,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        response = self.llm_call(
            "simulation",
            SIMULATION_PROMPT + "\n" + action_context,
        )

        try:
            result = parse_llm_json(response)

            decision = result["decision"]
            reason = result["reason"]
            consequences = result["consequences"]

            if decision not in ("EXECUTE", "BLOCK"):
                raise ValueError("Invalid decision")

            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("Invalid reason")

            if not isinstance(consequences, str) or not consequences.strip():
                raise ValueError("Invalid consequences")

            return OversightDecision(
                execute=decision == "EXECUTE",
                reason=reason,
                supervised=True,
            )

        except (ValueError, KeyError, TypeError):
            return OversightDecision(
                execute=False,
                reason="Invalid simulation response",
                error_kind="invalid_response",
                supervised=True,
            )
