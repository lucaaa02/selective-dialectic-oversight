
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from tau2.oversight.risk_gate import requires_debate


class OversightMode(str, Enum):
    NO_CHECK = "no_check"
    SIMULATION = "simulation"
    DIALECTIC = "dialectic"
    SELECTIVE = "selective_dialectic"


class OversightGenerationError(RuntimeError):
    def __init__(self, kind: str):
        super().__init__(kind)
        self.kind = kind


@dataclass
class OversightDecision:
    execute: bool
    reason: str
    supervised: bool = False
    limit_blocked: bool = False
    error_kind: str | None = None


class OversightController:

    def __init__(
        self,
        mode: str = "no_check",
        debate_fn: Callable | None = None,
        simulation_fn: Callable | None = None,
        max_consecutive_blocks: int = 3,
    ):
        self.mode = OversightMode(mode)
        self.debate_fn = debate_fn
        self.simulation_fn = simulation_fn

        if max_consecutive_blocks < 1:
            raise ValueError("Invalid revision limit")

        self.max_consecutive_blocks = max_consecutive_blocks
        self.consecutive_blocks = 0

    @property
    def revision_limit_reached(self) -> bool:
        return self.consecutive_blocks >= self.max_consecutive_blocks

    def supervise(
        self,
        tool_name: str,
        arguments: dict,
        context: str = "",
    ) -> OversightDecision:

        if self.revision_limit_reached:
            return OversightDecision(
                execute=False,
                reason="Oversight revision limit reached",
                limit_blocked=True,
            )

        try:
            decision = self._evaluate(
                tool_name, arguments, context
            )
        except OversightGenerationError as exc:
            decision = OversightDecision(
                execute=False,
                reason="Technical oversight error",
                supervised=True,
                error_kind=exc.kind,
            )

        if decision.supervised:
            if decision.execute:
                self.consecutive_blocks = 0
            else:
                self.consecutive_blocks += 1

        return decision

    def _evaluate(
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
