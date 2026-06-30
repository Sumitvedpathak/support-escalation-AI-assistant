"""
Shared utility for extracting JSON from LLM responses.

Claude reliably follows "respond only with JSON" instructions but is not
guaranteed to skip markdown code fences or stray whitespace/preamble in
100% of cases -- so we defensively strip fences and grab the outermost
JSON object rather than assuming response.content is already clean JSON.
This is the kind of small robustness detail that matters once this runs
against live traffic instead of a handful of manual test calls.
"""
from __future__ import annotations

import json
import re


def extract_json(raw: str) -> dict:
    """Parse a JSON object out of a raw LLM text response, tolerating
    common formatting noise like markdown code fences."""
    text = raw.strip()

    # Strip ```json ... ``` or ``` ... ``` fences if present.
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Last resort: grab the first {...} block in the text.
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        return json.loads(brace_match.group(0))

    raise ValueError(f"Could not extract JSON from LLM response: {raw[:200]!r}")
