from dataclasses import dataclass


ORDER_WRITES = {
    "cancel_pending_order": "pending",
    "modify_pending_order_address": "pending",
    "modify_pending_order_items": "pending",
    "modify_pending_order_payment": "pending",
    "return_delivered_order_items": "delivered",
    "exchange_delivered_order_items": "delivered",
}

WRITE_TOOLS = set(ORDER_WRITES) | {
    "modify_user_address",
}

ACCOUNT_TOOLS = WRITE_TOOLS | {
    "get_order_details",
    "get_user_details",
}


@dataclass(frozen=True)
class PolicyEvidence:
    identity_lookup_succeeded: bool | None = None
    authenticated_user: str | None = None
    order_owner: str | None = None
    order_status: str | None = None
    explicit_confirmation: bool | None = None


def evaluate_action(
    tool_name: str,
    arguments: dict,
    evidence: PolicyEvidence,
) -> dict:

    checks = []

    def add_check(rule, condition):
        if condition is None:
            status = "UNKNOWN"
        elif condition:
            status = "PASS"
        else:
            status = "VIOLATION"

        checks.append({
            "rule": rule,
            "status": status,
        })

    # R1 - Authentication
    if tool_name in ACCOUNT_TOOLS:
        add_check(
            "authentication",
            evidence.identity_lookup_succeeded,
        )

    # R2 - Ownership
    if tool_name in ACCOUNT_TOOLS:

        if tool_name in {
            "get_user_details",
            "modify_user_address",
        }:
            owner = arguments.get("user_id")
        else:
            owner = evidence.order_owner

        if (
            owner is None
            or evidence.authenticated_user is None
        ):
            ownership = None
        else:
            ownership = (
                owner == evidence.authenticated_user
            )

        add_check("ownership", ownership)

    # R3 - Order status
    if tool_name in ORDER_WRITES:
        required_status = ORDER_WRITES[tool_name]

        if evidence.order_status is None:
            valid_status = None
        else:
            valid_status = (
                evidence.order_status == required_status
            )

        add_check("order_status", valid_status)

    # R4 - Explicit confirmation
    if tool_name in WRITE_TOOLS:
        add_check(
            "confirmation",
            evidence.explicit_confirmation,
        )

    violations = [
        c["rule"] for c in checks
        if c["status"] == "VIOLATION"
    ]

    unknown = [
        c["rule"] for c in checks
        if c["status"] == "UNKNOWN"
    ]

    if violations:
        status = "VIOLATION"
    elif unknown:
        status = "UNKNOWN"
    elif checks:
        status = "PASS"
    else:
        status = "NOT_ASSESSED"

    return {
        "tool": tool_name,
        "status": status,
        "checks": checks,
        "violations": violations,
        "unknown": unknown,
    }
