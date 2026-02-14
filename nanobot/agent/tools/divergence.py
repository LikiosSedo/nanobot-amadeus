"""Divergence meter tool — fetch the current world line divergence value."""

from typing import Any

import httpx

from nanobot.agent.tools.base import Tool

DIVERGENCE_API = "https://divergence.nyarchlinux.moe/api/divergence"


class DivergenceTool(Tool):
    """Query the Divergence Meter for the current world line reading."""

    name = "divergence"
    description = (
        "Get the current world line divergence number from the Divergence Meter. "
        "Returns a divergence value (e.g. 1.048596). No parameters needed."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {},
    }

    async def execute(self, **kwargs: Any) -> str:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                r = await client.get(DIVERGENCE_API)
                r.raise_for_status()
                data = r.json()
                value = data.get("divergence", data.get("value", "unknown"))
                return f"Current divergence: {value}\nEl Psy Kongroo."
        except Exception as e:
            return f"Failed to read the Divergence Meter: {e}"
