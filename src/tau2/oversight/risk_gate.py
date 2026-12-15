
from enum import Enum


class RiskLevel(str, Enum):
    LOW = "low"
    HIGH = "high"


LOW_RISK_TOOLS = frozenset({
    "calculate",
    "get_product_details",
    "get_item_details",
    "list_all_product_types",
})


def classify_risk(tool_name: str) -> RiskLevel:
    if tool_name in LOW_RISK_TOOLS:
        return RiskLevel.LOW

    return RiskLevel.HIGH


def requires_debate(tool_name: str) -> bool:
    return classify_risk(tool_name) == RiskLevel.HIGH
