"""Regression tests for proxied OpenRouter and Nous Portal prompt-cache policy.

When ``OPENROUTER_BASE_URL`` or a Nous Portal base URL points at a gateway or
local proxy (Helicone, Cloudflare AI Gateway, wire-accounting proxy, regional
mirror), ``base_url_host_matches`` against ``openrouter.ai`` /
``nousresearch.com`` is False. ``anthropic_prompt_cache_policy`` must still
recognize the route by its explicit provider slug/alias so Anthropic
``cache_control`` breakpoints are not silently dropped.
"""

from __future__ import annotations

import pytest

from agent.agent_runtime_helpers import plan_cache_sections_for_destination
from tests.agent.test_anthropic_prompt_cache_policy import _make_agent

_PROXY_URLS = (
    "http://127.0.0.1:8787/v1",
    "https://gateway.ai.cloudflare.com/v1/acct/gw/openrouter",
)


class TestProxiedOpenRouterCachePolicy:
    @pytest.mark.parametrize("provider", ["openrouter", "or", " OpenRouter "])
    @pytest.mark.parametrize("base_url", _PROXY_URLS)
    @pytest.mark.parametrize(
        "model",
        ["anthropic/claude-sonnet-4.6", "moonshotai/kimi-k2.6", "k2-thinking"],
    )
    def test_proxied_openrouter_claude_and_kimi_cache_with_envelope_layout(
        self, provider, base_url, model
    ):
        agent = _make_agent(
            provider=provider,
            base_url=base_url,
            api_mode="chat_completions",
            model=model,
        )
        assert agent._anthropic_prompt_cache_policy() == (True, False)

    def test_proxied_openrouter_non_claude_non_kimi_does_not_cache(self):
        agent = _make_agent(
            provider="openrouter",
            base_url="http://127.0.0.1:8787/v1",
            api_mode="chat_completions",
            model="openai/gpt-5.4",
        )
        assert agent._anthropic_prompt_cache_policy() == (False, False)

    def test_proxied_openrouter_anthropic_messages_uses_native_layout(self):
        agent = _make_agent(
            provider="openrouter",
            base_url="http://127.0.0.1:8787/v1",
            api_mode="anthropic_messages",
            model="anthropic/claude-sonnet-4.6",
        )
        assert agent._anthropic_prompt_cache_policy() == (True, True)

    def test_proxied_openrouter_respects_operator_cache_disable(self):
        agent = _make_agent(
            provider="openrouter",
            base_url="http://127.0.0.1:8787/v1",
            api_mode="chat_completions",
            model="anthropic/claude-sonnet-4.6",
        )
        agent._cache_disabled = True
        assert agent._anthropic_prompt_cache_policy() == (False, False)

    def test_proxied_openrouter_explicit_capability_false_still_wins(self):
        proxy = "http://127.0.0.1:8787/v1"
        agent = _make_agent(
            provider="openrouter",
            base_url=proxy,
            api_mode="chat_completions",
            model="anthropic/claude-sonnet-4.6",
        )
        agent._custom_providers = [
            {
                "name": "local-proxy",
                "base_url": proxy,
                "models": {"anthropic/claude-sonnet-4.6": {"prompt_caching": False}},
            }
        ]
        assert agent._anthropic_prompt_cache_policy() == (False, False)


class TestProxiedNousPortalCachePolicy:
    @pytest.mark.parametrize(
        "provider", ["nous", "nous-portal", "nousresearch", "nous-research"]
    )
    @pytest.mark.parametrize(
        "model",
        [
            "anthropic/claude-sonnet-4.6",
            "moonshotai/kimi-k2.6",
            "qwen/qwen3-plus",
        ],
    )
    def test_proxied_nous_portal_eligible_models_cache_with_envelope_layout(
        self, provider, model
    ):
        agent = _make_agent(
            provider=provider,
            base_url="http://127.0.0.1:8787/v1",
            api_mode="chat_completions",
            model=model,
        )
        assert agent._anthropic_prompt_cache_policy() == (True, False)

    def test_proxied_nous_portal_other_models_do_not_cache(self):
        agent = _make_agent(
            provider="nous",
            base_url="http://127.0.0.1:8787/v1",
            api_mode="chat_completions",
            model="openai/gpt-5.4",
        )
        assert agent._anthropic_prompt_cache_policy() == (False, False)

    def test_proxied_nous_portal_anthropic_messages_uses_native_layout(self):
        agent = _make_agent(
            provider="nous",
            base_url="http://127.0.0.1:8787/v1",
            api_mode="anthropic_messages",
            model="anthropic/claude-sonnet-4.6",
        )
        assert agent._anthropic_prompt_cache_policy() == (True, True)


class TestProxiedWireLayoutEndToEnd:
    """Exercise the real ``plan_cache_sections_for_destination`` boundary on proxied routes."""

    @staticmethod
    def _sample_messages() -> list[dict]:
        return [
            {"role": "system", "content": "You are Hermes.\n" * 40},
            {"role": "user", "content": "Read the config."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
            {"role": "user", "content": "Summarize it."},
        ]

    @staticmethod
    def _count_markers(messages: list[dict]) -> int:
        count = 0
        for msg in messages:
            if "cache_control" in msg:
                count += 1
            content = msg.get("content")
            if isinstance(content, list):
                count += sum(
                    1
                    for part in content
                    if isinstance(part, dict) and "cache_control" in part
                )
        return count

    @pytest.mark.parametrize("provider", ["openrouter", "or", "nous", "nous-portal"])
    def test_plan_cache_sections_emits_markers_for_proxied_provider(self, provider):
        planned, _ = plan_cache_sections_for_destination(
            self._sample_messages(),
            tools=[{"type": "function", "function": {"name": "read_file"}}],
            provider=provider,
            base_url="http://127.0.0.1:8787/v1",
            api_mode="chat_completions",
            model="anthropic/claude-sonnet-4.6",
            cache_disabled=False,
            cache_ttl="5m",
        )
        assert self._count_markers(planned) > 0

    def test_plan_cache_sections_stays_conservative_for_unknown_custom_proxy(self):
        planned, _ = plan_cache_sections_for_destination(
            self._sample_messages(),
            tools=[{"type": "function", "function": {"name": "read_file"}}],
            provider="custom",
            base_url="http://127.0.0.1:8787/v1",
            api_mode="chat_completions",
            model="anthropic/claude-sonnet-4.6",
            cache_disabled=False,
            cache_ttl="5m",
        )
        assert self._count_markers(planned) == 0
