
import time

from tau2.data_model.message import UserMessage
from tau2.utils.llm_utils import generate
from tau2.oversight.telemetry import record_llm_call
from tau2.oversight.controller import OversightGenerationError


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

        structured_args = {}

        if self.models[role] == "ollama_chat/tau2-qwen35-9b:limited":
            structured_args["reasoning_effort"] = "none"

        if (
            role in ("judge", "simulation")
            and self.models[role].startswith("ollama_chat/")
        ):
            properties = {
                "decision": {
                    "type": "string",
                    "enum": ["EXECUTE", "BLOCK"],
                },
                "reason": {"type": "string"},
            }

            if role == "simulation":
                properties["consequences"] = {"type": "string"}

            structured_args["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": f"oversight_{role}",
                    "schema": {
                        "type": "object",
                        "properties": properties,
                        "required": list(properties),
                        "additionalProperties": False,
                    },
                },
            }

        try:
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
                **structured_args,
            )
        except Exception as exc:
            record_llm_call({
                "role": role,
                "model": self.models[role],
                "prompt_tokens": None,
                "completion_tokens": None,
                "total_tokens": None,
                "cost": None,
                "latency": time.perf_counter() - start,
                "response": None,
                "status": "error",
                "error_type": type(exc).__name__,
            })

            raise OversightGenerationError(
                "generation_error"
            ) from exc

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
            raise OversightGenerationError("invalid_response")

        return content.strip()
