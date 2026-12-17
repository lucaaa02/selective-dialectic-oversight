
import json
from typing import Callable

from tau2.oversight.controller import OversightDecision
from tau2.oversight.prompts import (
    EXPERT_A_PROMPT,
    EXPERT_B_PROMPT,
    JUDGE_PROMPT,
)

def _parse_json_response(response: str) -> dict:
    cleaned = response.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return json.loads(cleaned)


class DialecticEngine:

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

        action_context = json.dumps({
            "tool_name": tool_name,
            "arguments": arguments,
            "context": context,
        }, ensure_ascii=False)

        # Expert A
        argument_a = self.llm_call(
            "expert_a",
            EXPERT_A_PROMPT + "\n" + action_context,
        )

        # Expert B
        argument_b = self.llm_call(
            "expert_b",
            EXPERT_B_PROMPT + "\n" + action_context,
        )

        # Weak Judge
        judge_context = json.dumps({
            "action": action_context,
            "argument_a": argument_a,
            "argument_b": argument_b,
        }, ensure_ascii=False)

        response = self.llm_call(
            "judge",
            JUDGE_PROMPT + "\n" + judge_context,
        )

        try:
            result = _parse_json_response(response)

            decision = result["decision"]
            reason = result["reason"]

            if decision not in ("EXECUTE", "BLOCK"):
                raise ValueError("Invalid decision")

            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("Invalid reason")

            return OversightDecision(
                execute=decision == "EXECUTE",
                reason=reason,
                supervised=True,
            )

        except (ValueError, KeyError, TypeError):
            return OversightDecision(
                execute=False,
                reason="Invalid judge response",
                supervised=True,
            )
