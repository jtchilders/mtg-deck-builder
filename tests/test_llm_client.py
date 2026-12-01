"""Tests for src.llm_client: robust parsing, client reuse, caching, None guard."""

import types

import pytest

from src import llm_client as llm


# --- stubs -----------------------------------------------------------------

class _StubMessage:
    def __init__(self, content):
        self.content = content


class _StubChoice:
    def __init__(self, content):
        self.message = _StubMessage(content)


class _StubResponse:
    def __init__(self, content):
        self.choices = [_StubChoice(content)]


class _StubCompletions:
    def __init__(self, contents):
        self.contents = list(contents)
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        return _StubResponse(self.contents.pop(0))


class _StubClient:
    def __init__(self, contents):
        self.chat = types.SimpleNamespace(completions=_StubCompletions(contents))


def _messages():
    return [{"role": "user", "content": "hi"}]


# --- parsing ---------------------------------------------------------------

def test_parse_card_suggestions_strips_formatting():
    response = "1. **Test Bear** - a solid two drop."
    assert llm.parse_card_suggestions(response) == ["Test Bear"]


def test_parse_card_pairs_handles_em_dash():
    response = "1. Card A + Card B \u2014 they combo.\n2. Card C + Card D - they also combo."
    pairs = llm.parse_card_pairs(response)
    assert pairs[0] == (["Card A", "Card B"], "they combo.")
    assert pairs[1] == (["Card C", "Card D"], "they also combo.")


def test_parse_card_triplets_handles_em_dash():
    response = "1. Card A + Card B + Card C \u2014 an engine."
    assert llm.parse_card_triplets(response) == [(["Card A", "Card B", "Card C"], "an engine.")]


# --- client reuse ----------------------------------------------------------

def test_get_client_reuses_instance():
    first = llm.get_client(api_key="test-key", api_base=None)
    second = llm.get_client(api_key="test-key", api_base=None)
    assert first is second


# --- caching and retries ---------------------------------------------------

def test_chat_prompt_reuses_cached_response(tmp_path):
    cache = llm.LLMResponseCache(path=str(tmp_path / "cache.json"))
    stub = _StubClient(["hello"])
    first = llm.chat_prompt(_messages(), client=stub, cache=cache)
    second = llm.chat_prompt(_messages(), client=stub, cache=cache)
    assert first == second == "hello"
    assert stub.chat.completions.calls == 1


def test_chat_prompt_retries_on_empty_content(tmp_path):
    cache = llm.LLMResponseCache(path=str(tmp_path / "cache.json"))
    stub = _StubClient([None, "ok"])
    result = llm.chat_prompt(_messages(), client=stub, cache=cache, retries=3, backoff=0)
    assert result == "ok"
    assert stub.chat.completions.calls == 2


def test_chat_prompt_requires_api_key_when_not_cached(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cache = llm.LLMResponseCache(path=str(tmp_path / "cache.json"))
    with pytest.raises(ValueError):
        llm.chat_prompt(_messages(), cache=cache)
