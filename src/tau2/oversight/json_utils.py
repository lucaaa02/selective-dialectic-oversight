import json
import re


def parse_llm_json(response: str) -> dict:
    if not isinstance(response, str):
        raise ValueError("Expected a string")

    response = response.strip()

    match = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        response,
        flags=re.DOTALL | re.IGNORECASE,
    )

    if match:
        response = match.group(1).strip()

    result = json.loads(response)

    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object")

    return result
