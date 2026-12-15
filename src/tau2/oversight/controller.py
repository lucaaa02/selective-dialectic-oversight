
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from tau2.oversight.risk_gate import requires_debate


class OversightMode(str, Enum):
    NO_CHECK = "no_check"
    SIMULATION = "simulation"
    DIALECTIC = "dialectic"
    SELECTIVE = "selective_dialectic"


@dataclass
class OversightDecision:
    execute: bool
    reason: str
    supervised: bool = False


class OversightController:

    def __init__(
        self,
        mode: str = "no_check",
        debate_fn: Callable | None = None,
        simulation_fn: Callable | None = None,
    ):
        self.mode = OversightMode(mode)
        self.debate_fn = debate_fn
        self.simulation_fn = simulation_fn

    def supervise(
        self,
        tool_name: str,
        arguments: dict,
        context: str = "",
    ) -> OversightDecision:

        if self.mode == OversightMode.NO_CHECK:
            return OversightDecision(
                execute=True,
                reason="No supervision required",
            )

        if self.mode == OversightMode.SIMULATION:
            if self.simulation_fn is None:
                raise RuntimeError("Simulation not configured")

            return self.simulation_fn(
                tool_name, arguments, context
            )

        if self.mode == OversightMode.SELECTIVE:
            if not requires_debate(tool_name):
                return OversightDecision(
                    execute=True,
                    reason="Low-risk action",
                )

        if self.debate_fn is None:
            raise RuntimeError("Debate not configured")

        return self.debate_fn(
            tool_name, arguments, context
        )
