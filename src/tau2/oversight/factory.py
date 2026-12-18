
import os

from tau2.oversight.controller import (
    OversightController,
    OversightMode,
)
from tau2.oversight.debate import DialecticEngine
from tau2.oversight.simulation import SimulationEngine
from tau2.oversight.llm_client import LLMClient


def build_controller(
    mode=None,
    llm_call=None,
) -> OversightController | None:

    mode = OversightMode(
        mode or os.getenv("OVERSIGHT_MODE", "no_check")
    )

    if mode == OversightMode.NO_CHECK:
        return None

    if llm_call is None:
        expert_model = os.getenv("OVERSIGHT_EXPERT_MODEL")
        judge_model = os.getenv("OVERSIGHT_JUDGE_MODEL")

        if not expert_model or not judge_model:
            raise ValueError(
                "Oversight models are not configured"
            )

        client = LLMClient(
            expert_model=expert_model,
            judge_model=judge_model,
        )

        llm_call = client.call

    debate = DialecticEngine(llm_call)
    simulation = SimulationEngine(llm_call)

    return OversightController(
        mode=mode.value,
        debate_fn=debate.evaluate,
        simulation_fn=simulation.evaluate,
        max_consecutive_blocks=int(
            os.getenv("OVERSIGHT_MAX_CONSECUTIVE_BLOCKS", "3")
        ),
    )
