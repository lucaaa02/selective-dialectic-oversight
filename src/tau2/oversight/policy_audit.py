import json

from tau2.data_model.message import (
    AssistantMessage,
    ToolMessage,
    MultiToolMessage,
)
from tau2.oversight.policy_evaluator import (
    PolicyEvidence,
    evaluate_action,
    ORDER_WRITES,
)


AUTH_TOOLS = {
    "find_user_id_by_email",
    "find_user_id_by_name_zip",
}


def parse_content(response):
    try:
        return json.loads(response.content)
    except (ValueError, TypeError):
        return response.content


def audit_trajectory(
    messages,
    confirmations=None,
    order_owners=None,
    complete_history=True,
):
    confirmations = confirmations or {}
    owners = dict(order_owners or {})
    statuses = {}

    authenticated_user = None
    results = []

    for index, message in enumerate(messages):

        if not isinstance(message, AssistantMessage):
            continue

        calls = message.tool_calls or []

        if not calls:
            continue

        responses = {}

        for following in messages[index + 1:]:

            if isinstance(following, ToolMessage):
                responses[following.id] = following

            elif isinstance(following, MultiToolMessage):
                for response in following.tool_messages:
                    responses[response.id] = response

            else:
                break

        # Evaluate candidate actions.

        for call in calls:

            response = responses.get(call.id)
            order_id = call.arguments.get("order_id")

            evidence = PolicyEvidence(
                identity_lookup_succeeded=(
                    True if authenticated_user is not None
                    else False if complete_history
                    else None
                ),
                authenticated_user=authenticated_user,
                order_owner=owners.get(order_id),
                order_status=statuses.get(order_id),
                explicit_confirmation=confirmations.get(
                    call.id
                ),
            )

            result = evaluate_action(
                call.name,
                call.arguments,
                evidence,
            )

            invoked = (
                response.execution_status != "rejected"
                if response is not None
                else None
            )

            result.update({
                "action_id": call.id,
                "arguments": call.arguments,
                "tool_invoked": invoked,
                "tool_success": (
                    not response.error
                    if invoked is True
                    else None
                ),
            })

            results.append(result)

        # Update evidence only from actual tool responses.

        for call in calls:

            response = responses.get(call.id)

            if response is None:
                continue

            if response.execution_status == "rejected":
                continue

            order_id = call.arguments.get("order_id")

            if call.name in ORDER_WRITES:
                statuses.pop(order_id, None)

            if response.error:
                continue

            data = parse_content(response)

            if call.name in AUTH_TOOLS:
                if isinstance(data, str) and data.strip():
                    if authenticated_user is None:
                        authenticated_user = data.strip()

            if (
                call.name == "get_order_details"
                or call.name in ORDER_WRITES
            ) and isinstance(data, dict):

                if order_id is not None:

                    if "user_id" in data:
                        owners[order_id] = data["user_id"]

                    if "status" in data:
                        statuses[order_id] = data["status"]

    return results
