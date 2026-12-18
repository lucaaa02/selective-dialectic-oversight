import os
import json
import unittest
import tempfile

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tau2.data_model.message import (
    ToolCall,
    ToolMessage,
    AssistantMessage,
)
from tau2.oversight.controller import (
    OversightController,
    OversightDecision,
)
from tau2.oversight.factory import build_controller
from tau2.oversight.llm_client import LLMClient
from tau2.oversight.audit_results import audit_simulation
from tau2.oversight.confirmation_audit import (
    extract_cases,
    compile_confirmations,
)
from tau2.orchestrator.orchestrator import BaseOrchestrator
from tau2.evaluator.evaluator_action import ActionEvaluator


class TestOversightRegression(unittest.TestCase):

    def test_four_modes(self):

        def mock_generate(**kwargs):

            responses = {
                "oversight_expert_a": "Arguments in favor",
                "oversight_expert_b": "Arguments against",
                "oversight_judge":
                    '```json\n{"decision":"BLOCK","reason":"Test"}\n```',
                "oversight_simulation":
                    '{"decision":"EXECUTE","reason":"Test",'
                    '"consequences":"Test"}',
            }

            return SimpleNamespace(
                content=responses[kwargs["call_name"]],
                usage={
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                },
                cost=0.001,
            )

        client = LLMClient(
            expert_model="mock-expert",
            judge_model="mock-judge",
            generate_fn=mock_generate,
        )

        expected = {
            "no_check": (2, 0),
            "simulation": (2, 2),
            "dialectic": (0, 6),
            "selective_dialectic": (1, 3),
        }

        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {
                "OVERSIGHT_LOG_DIR": directory
            }):

                for mode, counts in expected.items():

                    with self.subTest(mode=mode):

                        executed = []

                        def get_response(call):
                            executed.append(call.name)

                            return ToolMessage(
                                id=call.id,
                                role="tool",
                                requestor="assistant",
                                content="{}",
                                error=False,
                            )

                        orchestrator = SimpleNamespace(
                            domain="retail",
                            simulation_id=mode,
                            num_errors=0,
                            agent_state=SimpleNamespace(
                                messages=[]
                            ),
                            oversight_controller=build_controller(
                                mode, client.call
                            ),
                            environment=SimpleNamespace(
                                get_policy=lambda: "Test policy",
                                get_response=get_response,
                            ),
                        )

                        calls = [
                            ToolCall(
                                id="call-1",
                                name="get_product_details",
                                arguments={},
                                requestor="assistant",
                            ),
                            ToolCall(
                                id="call-2",
                                name="cancel_pending_order",
                                arguments={},
                                requestor="assistant",
                            ),
                        ]

                        results = BaseOrchestrator._execute_tool_calls(
                            orchestrator, calls
                        )

                        path = Path(directory) / f"{mode}.jsonl"

                        records = [
                            json.loads(line)
                            for line in path.read_text().splitlines()
                        ]

                        llm_calls = sum(
                            r["llm_call_count"]
                            for r in records
                        )

                        self.assertEqual(len(executed), counts[0])
                        self.assertEqual(llm_calls, counts[1])
                        self.assertEqual(len(results), 2)

                        for result, record in zip(results, records):
                            if record["decision"] == "BLOCK":
                                self.assertEqual(
                                    result.execution_status,
                                    "rejected",
                                )


    def test_revision_limit(self):

        calls = []

        def block(tool, arguments, context):
            calls.append(tool)

            return OversightDecision(
                execute=False,
                reason="Test block",
                supervised=True,
            )

        controller = OversightController(
            mode="dialectic",
            debate_fn=block,
            max_consecutive_blocks=3,
        )

        for _ in range(5):
            decision = controller.supervise(
                "cancel_pending_order", {}
            )

        self.assertEqual(len(calls), 3)
        self.assertTrue(controller.revision_limit_reached)
        self.assertTrue(decision.limit_blocked)


    def test_generation_error(self):

        def failing_generate(**kwargs):
            raise TimeoutError("Mock timeout")

        client = LLMClient(
            expert_model="mock-expert",
            judge_model="mock-judge",
            generate_fn=failing_generate,
        )

        controller = build_controller(
            "dialectic",
            client.call,
        )

        decision = controller.supervise(
            "cancel_pending_order", {}
        )

        self.assertFalse(decision.execute)
        self.assertEqual(
            decision.error_kind,
            "generation_error",
        )


    def test_policy_pipeline(self):

        call = ToolCall(
            id="call-1",
            name="cancel_pending_order",
            arguments={
                "order_id": "123",
                "reason": "no longer needed",
            },
            requestor="assistant",
        )

        candidate = AssistantMessage(
            role="assistant",
            tool_calls=[call],
        )

        rejected = ToolMessage(
            id=call.id,
            role="tool",
            requestor="assistant",
            content="Action blocked by oversight",
            error=True,
            execution_status="rejected",
        )

        simulation = SimpleNamespace(
            id="test-simulation",
            task_id="test-task",
            trial=1,
            reward_info=SimpleNamespace(reward=0.0),
            messages=[candidate, rejected],
        )

        cases = extract_cases(simulation)

        self.assertEqual(len(cases), 1)
        self.assertEqual(
            cases[0]["confirmation"],
            "UNKNOWN",
        )

        cases[0]["confirmation"] = "NO"
        cases[0]["note"] = "No customer confirmation."

        confirmations = compile_confirmations(cases)

        result = audit_simulation(
            simulation,
            "selective_dialectic",
            confirmations=confirmations[simulation.id],
        )

        self.assertEqual(result["candidate_violations"], 1)
        self.assertEqual(result["invoked_violations"], 0)
        self.assertEqual(result["blocked_violations"], 1)

        self.assertEqual(
            ActionEvaluator.extract_tool_calls(
                simulation.messages
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
