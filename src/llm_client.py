"""
OpenAI chat client wrapper for MTG deck builder.

Adds, on top of the original thin wrapper:

* a single reused ``OpenAI`` client per (api_key, base_url) pair instead of
  constructing a new one on every call,
* an on-disk response cache so identical prompts are not paid for twice,
* a guard against empty/``None`` completions (which used to blow up later in
  ``parse_*`` with an ``AttributeError``),
* dash normalisation so the pair/triplet parsers tolerate the em dash that
  models routinely emit.
"""

import hashlib
import json
import logging
import os
import tempfile
import time
from typing import Any, Dict, List, Optional

from openai import OpenAI

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_CACHE_PATH = ".llm_cache.json"

# Unicode dashes normalised to ASCII so the " - " split works everywhere.
_DASHES = {
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2015": "-",
}

_CLIENTS: Dict[tuple, OpenAI] = {}


def load_config() -> Dict[str, str]:
    """Load configuration from environment variables."""
    config: Dict[str, str] = {}
    if "OPENAI_API_KEY" in os.environ:
        config["openai_api_key"] = os.environ["OPENAI_API_KEY"]
    if "OPENAI_API_BASE" in os.environ:
        config["openai_api_base"] = os.environ["OPENAI_API_BASE"]
    return config


def get_client(api_key: Optional[str] = None, api_base: Optional[str] = None) -> OpenAI:
    """Return a shared ``OpenAI`` client for the given credentials.

    The client is cached so repeated calls reuse the same connection pool.
    """
    config = load_config()
    key = api_key or config.get("openai_api_key")
    base = api_base if api_base is not None else config.get("openai_api_base")

    if not key:
        raise ValueError(
            "OpenAI API key not found. Please set the OPENAI_API_KEY environment variable."
        )

    cache_key = (key, base)
    if cache_key not in _CLIENTS:
        kwargs: Dict[str, Any] = {"api_key": key}
        if base:
            kwargs["base_url"] = base
            logger.info(f"Using custom API base URL: {base}")
        _CLIENTS[cache_key] = OpenAI(**kwargs)
    return _CLIENTS[cache_key]


def _cache_key(model: str, temperature: float, messages: List[Dict[str, str]]) -> str:
    payload = json.dumps(
        {"model": model, "temperature": temperature, "messages": messages},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LLMResponseCache:
    """A tiny JSON-backed cache of prompt -> completion."""

    def __init__(self, path: Optional[str] = None, enabled: bool = True):
        self.path = path or os.environ.get("MTG_LLM_CACHE", DEFAULT_CACHE_PATH)
        self.enabled = bool(enabled) and os.environ.get("MTG_DISABLE_LLM_CACHE") != "1"
        self._entries: Optional[Dict[str, str]] = None

    def _load(self) -> Dict[str, str]:
        if self._entries is None:
            try:
                with open(self.path, "r", encoding="utf-8") as handle:
                    data = json.load(handle)
                self._entries = dict(data.get("entries", {}))
            except (FileNotFoundError, json.JSONDecodeError, OSError):
                self._entries = {}
        return self._entries

    def get(self, key: str) -> Optional[str]:
        if not self.enabled:
            return None
        return self._load().get(key)

    def put(self, key: str, value: str) -> None:
        if not self.enabled:
            return
        entries = self._load()
        entries[key] = value
        try:
            # Write to a temp file and rename, so a crash mid-write cannot leave
            # a truncated cache behind.
            directory = os.path.dirname(os.path.abspath(self.path)) or "."
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=directory, prefix=".llm_cache_", suffix=".tmp", delete=False
            ) as handle:
                json.dump({"version": 1, "entries": entries}, handle, indent=2)
                temp_path = handle.name
            os.replace(temp_path, self.path)
        except OSError as exc:
            logger.warning(f"Could not write LLM cache to {self.path}: {exc}")


def chat_prompt(
    messages: List[Dict[str, str]],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.7,
    retries: int = 3,
    backoff: float = 1.0,
    use_cache: bool = True,
    client: Optional[Any] = None,
    cache: Optional[LLMResponseCache] = None,
) -> str:
    """Send a chat prompt to the OpenAI API with caching and retries.

    Args:
        messages: List of message dictionaries with 'role' and 'content'.
        model: OpenAI model to use.
        temperature: Temperature setting for the model.
        retries: Number of retry attempts.
        backoff: Initial backoff time in seconds (doubles each retry).
        use_cache: Whether to consult/populate the on-disk response cache.
        client: Optional pre-built client (used in tests).
        cache: Optional cache instance (used in tests).

    Returns:
        The response content from the API.

    Raises:
        ValueError: If no API key is configured and the prompt is not cached.
        Exception: If all retries are exhausted.
    """
    cache = cache if cache is not None else LLMResponseCache()
    key = _cache_key(model, temperature, messages)

    if use_cache:
        cached = cache.get(key)
        if cached is not None:
            logger.info("Using cached LLM response")
            return cached

    client = client if client is not None else get_client()

    for attempt in range(retries):
        try:
            logger.info(f"Sending chat prompt to OpenAI (attempt {attempt + 1}/{retries})")
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
            )
            content = response.choices[0].message.content
            if not content:
                raise ValueError("Empty response content from OpenAI")
            if use_cache:
                cache.put(key, content)
            logger.info("Successfully received response from OpenAI")
            return content
        except Exception as exc:
            logger.warning(f"Attempt {attempt + 1} failed: {exc}")
            if attempt + 1 == retries:
                logger.error(f"All {retries} attempts failed. Last error: {exc}")
                raise
            sleep_time = backoff * (2 ** attempt)
            if sleep_time > 0:
                logger.info(f"Waiting {sleep_time} seconds before retry...")
                time.sleep(sleep_time)

    raise RuntimeError("chat_prompt exhausted retries without returning")  # pragma: no cover


def normalize_dashes(text: str) -> str:
    """Replace unicode dashes with ASCII hyphens."""
    if not isinstance(text, str):
        return ""
    for dash, replacement in _DASHES.items():
        text = text.replace(dash, replacement)
    return text


def parse_card_suggestions(response: str) -> List[str]:
    """Parse card names from an LLM response."""
    suggestions: List[str] = []
    for line in normalize_dashes(response).splitlines():
        line = line.strip()
        if line and line[0].isdigit():
            parts = line.split(".", 1)
            if len(parts) > 1:
                name_part = parts[1].strip().replace("**", "").strip()
                for separator in [" - ", ":", " (", " ["]:
                    if separator in name_part:
                        name_part = name_part.split(separator)[0]
                suggestions.append(name_part.strip())
    return suggestions


def _parse_named_groups(response: str, size: int) -> List[tuple]:
    groups: List[tuple] = []
    for line in normalize_dashes(response).splitlines():
        line = line.strip()
        if not (line and line[0].isdigit()):
            continue
        parts = line.split(".", 1)
        if len(parts) <= 1:
            continue
        content = parts[1].strip()
        if " + " not in content or " - " not in content:
            continue
        cards_part = content.split(" - ")[0].strip()
        explanation = content.split(" - ", 1)[1].strip()
        card_names = [name.replace("**", "").strip() for name in cards_part.split(" + ")]
        if len(card_names) == size:
            groups.append((card_names, explanation))
    return groups


def parse_card_pairs(response: str) -> List[tuple]:
    """Parse card pairs and their explanations from an LLM response."""
    return _parse_named_groups(response, 2)


def parse_card_triplets(response: str) -> List[tuple]:
    """Parse card triplets and their explanations from an LLM response."""
    return _parse_named_groups(response, 3)


def test_connection() -> bool:
    """Test the OpenAI API connection."""
    try:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": "Hello! Please respond with 'Connection successful' if you can see this message.",
            },
        ]
        response = chat_prompt(messages)
        logger.info(f"Connection test response: {response}")
        return "Connection successful" in response
    except Exception as exc:
        logger.error(f"Connection test failed: {exc}")
        return False
