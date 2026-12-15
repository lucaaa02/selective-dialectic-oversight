
import time

from tau2.data_model.message import UserMessage
from tau2.utils.llm_utils import generate
from tau2.oversight.telemetry import record_llm_call


class LLMClient:

    def __init__(
        self,
        expert_model: str,
        judge_model: str,
        generate_fn=generate,
    ):
        self.models = {
            "expert_a": expert_model,
            "expert_b": expert_model,
            "judge": judge_model,
            "simulation": judge_model,
        }

        self.generate_fn = generate_fn

    def call(self, role: str, prompt: str) -> str:

        if role not in self.models:
            raise ValueError(f"Unknown role: {role}")

        start = time.perf_counter()

        response = self.generate_fn(
            model=self.models[role],
            messages=[
                UserMessage(
                    role="user",
                    content=prompt,
                )
            ],
            tools=[],
            temperature=0.0,
            call_name=f"oversight_{role}",
        )

        latency = time.perf_counter() - start
        usage = response.usage or {}

        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")

        total_tokens = (
            prompt_tokens + completion_tokens
            if prompt_tokens is not None
            and completion_tokens is not None
            else None
        )

        record_llm_call({
            "role": role,
            "model": self.models[role],
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost": response.cost,
            "latency": latency,
            "response": response.content,
        })

        content = response.content

        if not isinstance(content, str) or not content.strip():
            raise ValueError("Empty LLM response")

        return content.strip()
