"""Read the OpenRouter key's usage, the one source of truth for spend.

Episodes run one at a time, so the change in the key's usage across an
episode is what that episode cost, with no price table to maintain.
This only holds if nothing else is using the same key during a sweep, so
give benchy-bench a key of its own.
"""

import os
import time

import httpx

from benchy_bench.config import API_KEY_NAME

KEY_URL = 'https://openrouter.ai/api/v1/key'


def key_status() -> dict:
    """Usage and remaining limit of the key, in dollars.

    Raises:
        RuntimeError: If OpenRouter cannot be reached after five tries.
    """
    for attempt in range(5):
        try:
            reply = httpx.get(KEY_URL, headers=auth_headers(), timeout=30)
            reply.raise_for_status()
            return reply.json()['data']
        except Exception:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("could not read the key's status from OpenRouter")


def credit_left() -> float:
    """Dollars left under the key's limit; infinite if it has no limit."""
    remaining = key_status().get('limit_remaining')
    return float('inf') if remaining is None else float(remaining)


async def usage_now() -> float | None:
    """Dollars used on the key so far, or None if it cannot be read."""
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            reply = await client.get(KEY_URL, headers=auth_headers())
            reply.raise_for_status()
            return float(reply.json()['data']['usage'])
    except Exception:
        return None


def auth_headers() -> dict[str, str]:
    """The header that authenticates a request with the OpenRouter key."""
    return {'Authorization': f"Bearer {os.environ[API_KEY_NAME]}"}
