"""LiteLLM calls with retries, and the tokens and cost they use."""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import litellm
from litellm.exceptions import (
    APIConnectionError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)

from src.config import HarnessConfig


litellm.drop_params = True


API_ERRORS = (
    APIConnectionError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
    OSError,
)


@dataclass(frozen=True)
class TokenUsage:
    """Cumulative LLM token usage and estimated USD cost across a run.

    Attributes
    ----------
    prompt_tokens : int
        Total input tokens consumed.
    completion_tokens : int
        Total output tokens generated.
    total_tokens : int
        Sum of prompt and completion tokens.
    cost_usd : float
        Estimated USD cost across all LLM calls.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0


def _extract_cost_usd(response: Any) -> float:
    """Safely estimate USD cost for a LiteLLM response, returning 0.0 if unavailable."""
    try:
        return float(litellm.completion_cost(completion_response=response))
    except Exception:
        return 0.0


def _extract_usage(response: Any) -> TokenUsage:
    """Extract prompt, completion, total tokens, and estimated cost from a response."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return TokenUsage()
    prompt_t = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_t = int(getattr(usage, "completion_tokens", 0) or 0)
    total_t = int(getattr(usage, "total_tokens", prompt_t + completion_t) or 0)
    return TokenUsage(
        prompt_tokens=prompt_t,
        completion_tokens=completion_t,
        total_tokens=total_t,
        cost_usd=_extract_cost_usd(response),
    )


def add_usage(total: TokenUsage, *, step: TokenUsage) -> TokenUsage:
    """Accumulate ``step`` token usage and cost into ``total``."""
    return TokenUsage(
        prompt_tokens=total.prompt_tokens + step.prompt_tokens,
        completion_tokens=total.completion_tokens + step.completion_tokens,
        total_tokens=total.total_tokens + step.total_tokens,
        cost_usd=total.cost_usd + step.cost_usd,
    )


def call_single_tool(
    call_llm: Callable[..., Any],
    *,
    config: HarnessConfig,
    model: str,
    system_prompt: str,
    user_prompt: str,
    tools: list[dict[str, Any]],
    max_retries: int = 3,
) -> tuple[str | None, dict[str, Any], TokenUsage]:
    """Invoke the LLM once with transient network retry and parse its first tool call."""
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "tools": tools,
        "tool_choice": {"type": "function", "function": {"name": tools[0]["function"]["name"]}},
        "temperature": config.agent.temperature,
    }
    if config.agent.api_base is not None:
        kwargs["api_base"] = config.agent.api_base

    last_exc: Exception | None = None
    response: Any = None
    for attempt in range(max_retries + 1):
        try:
            response = call_llm(**kwargs)
            break
        except API_ERRORS as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            time.sleep(2.0 * (2**attempt))

    if response is None and last_exc is not None:
        raise last_exc

    step_usage = _extract_usage(response)
    message = response.choices[0].message
    tool_calls = getattr(message, "tool_calls", None) or []
    if not tool_calls:
        return None, {}, step_usage

    tc = tool_calls[0]
    raw_args = tc.function.arguments
    parsed_args: dict[str, Any] = (
        json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
    )
    return str(tc.function.name), parsed_args, step_usage
