"""
Scryfall API client for MTG deck builder.

Compared with the original, this client:

* returns a typed :class:`CardResult` so callers can tell a permanent
  "not found" apart from a transient "server/network error" (only the latter
  is worth retrying),
* exposes :meth:`ScryfallClient.get_cards_by_ids`, which uses Scryfall's
  ``POST /cards/collection`` endpoint to fetch up to 75 cards per request,
  turning an N-request enrichment run into N/75 requests,
* keeps the original :meth:`get_card_by_id` / :meth:`get_card_by_name`
  behaviour for backwards compatibility.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import requests
from urllib.parse import urljoin

logger = logging.getLogger(__name__)

SCRYFALL_BASE_URL = "https://api.scryfall.com"
BATCH_SIZE = 75  # Scryfall's documented maximum for /cards/collection

STATUS_OK = "ok"
STATUS_NOT_FOUND = "not_found"
STATUS_ERROR = "error"


@dataclass
class CardResult:
    """Outcome of a single-card lookup."""

    status: str
    card: Optional[Dict] = None
    message: str = ""

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK

    @property
    def not_found(self) -> bool:
        return self.status == STATUS_NOT_FOUND

    @property
    def error(self) -> bool:
        return self.status == STATUS_ERROR


class ScryfallClient:
    """Client for interacting with the Scryfall API."""

    def __init__(
        self,
        base_url: str = SCRYFALL_BASE_URL,
        timeout: int = 30,
        session: Optional[requests.Session] = None,
    ):
        """
        Args:
            base_url: Base URL for Scryfall API.
            timeout: Request timeout in seconds.
            session: Optional pre-built session (used in tests).
        """
        self.base_url = base_url
        self.timeout = timeout
        self.session = session if session is not None else requests.Session()

        # Scryfall asks clients to identify themselves.
        self.session.headers.update(
            {"User-Agent": "MTG-Deck-Builder/1.0 (personal deck-building tool)"}
        )

    # -- single card --------------------------------------------------------

    def get_card_by_id_result(self, scryfall_id: str) -> CardResult:
        """Fetch card data by Scryfall ID, returning a typed result."""
        url = urljoin(self.base_url, f"/cards/{scryfall_id}")
        try:
            logger.debug(f"Fetching card with ID: {scryfall_id}")
            response = self.session.get(url, timeout=self.timeout)

            if response.status_code == 200:
                card_data = response.json()
                logger.debug(f"Successfully fetched card: {card_data.get('name', 'Unknown')}")
                return CardResult(STATUS_OK, card=card_data)
            if response.status_code == 404:
                logger.warning(f"Card not found with ID: {scryfall_id}")
                return CardResult(STATUS_NOT_FOUND, message="not found")
            logger.error(f"HTTP {response.status_code} error fetching card {scryfall_id}")
            return CardResult(STATUS_ERROR, message=f"HTTP {response.status_code}")

        except requests.exceptions.Timeout:
            logger.error(f"Timeout fetching card {scryfall_id}")
            return CardResult(STATUS_ERROR, message="timeout")
        except requests.exceptions.RequestException as exc:
            logger.error(f"Request error fetching card {scryfall_id}: {exc}")
            return CardResult(STATUS_ERROR, message=str(exc))
        except Exception as exc:  # pragma: no cover - defensive
            logger.error(f"Unexpected error fetching card {scryfall_id}: {exc}")
            return CardResult(STATUS_ERROR, message=str(exc))

    def get_card_by_id(self, scryfall_id: str) -> Optional[Dict]:
        """Fetch card data by Scryfall ID (returns the card dict or None)."""
        result = self.get_card_by_id_result(scryfall_id)
        return result.card

    # -- batched collection lookup -----------------------------------------

    def get_cards_by_ids(self, scryfall_ids: Sequence[str]) -> Dict[str, CardResult]:
        """Fetch many cards at once via ``POST /cards/collection``.

        IDs are de-duplicated (order preserved) and chunked into groups of
        ``BATCH_SIZE``. Returns a mapping of id -> :class:`CardResult`. A failed
        chunk marks every id in that chunk as ``STATUS_ERROR`` so the caller can
        retry just those.
        """
        results: Dict[str, CardResult] = {}
        unique_ids: List[str] = []
        seen = set()
        for scryfall_id in scryfall_ids:
            if not isinstance(scryfall_id, str) or not scryfall_id:
                continue
            if scryfall_id in seen:
                continue
            seen.add(scryfall_id)
            unique_ids.append(scryfall_id)

        url = urljoin(self.base_url, "/cards/collection")
        for start in range(0, len(unique_ids), BATCH_SIZE):
            chunk = unique_ids[start:start + BATCH_SIZE]
            identifiers = [{"id": scryfall_id} for scryfall_id in chunk]
            try:
                logger.debug(f"Fetching {len(chunk)} cards via /cards/collection")
                response = self.session.post(
                    url, json={"identifiers": identifiers}, timeout=self.timeout
                )
                if response.status_code != 200:
                    # A failed batch request says nothing about the individual
                    # cards, so it must not be reported as "not found" for them
                    # (that would mark up to 75 valid cards as permanently
                    # missing). Report the whole chunk as a transient error;
                    # per-card "not found" comes from the response body.
                    logger.error(f"HTTP {response.status_code} error on batch lookup")
                    for scryfall_id in chunk:
                        results[scryfall_id] = CardResult(
                            STATUS_ERROR, message=f"HTTP {response.status_code}"
                        )
                    continue

                payload = response.json()
                for card in payload.get("data", []):
                    card_id = card.get("id")
                    if card_id:
                        results[card_id] = CardResult(STATUS_OK, card=card)
                for missing in payload.get("not_found", []):
                    missing_id = missing.get("id")
                    if missing_id:
                        results[missing_id] = CardResult(STATUS_NOT_FOUND, message="not found")
                # Anything the API did not account for is treated as not found.
                for scryfall_id in chunk:
                    if scryfall_id not in results:
                        results[scryfall_id] = CardResult(STATUS_NOT_FOUND, message="not returned")

            except requests.exceptions.RequestException as exc:
                logger.error(f"Batch lookup failed: {exc}")
                for scryfall_id in chunk:
                    results[scryfall_id] = CardResult(STATUS_ERROR, message=str(exc))
            except Exception as exc:  # pragma: no cover - defensive
                logger.error(f"Unexpected batch lookup error: {exc}")
                for scryfall_id in chunk:
                    results[scryfall_id] = CardResult(STATUS_ERROR, message=str(exc))

        return results

    # -- name lookup (unchanged behaviour) ---------------------------------

    def get_card_by_name(self, card_name: str, set_code: Optional[str] = None) -> Optional[Dict]:
        """Fetch card data by name and optionally set code."""
        query = f'!"{card_name}"'
        if set_code:
            query += f" set:{set_code}"

        url = urljoin(self.base_url, "/cards/search")
        params = {"q": query}

        try:
            logger.debug(f"Searching for card: {card_name} (set: {set_code})")
            response = self.session.get(url, params=params, timeout=self.timeout)

            if response.status_code == 200:
                data = response.json()
                if data.get("data"):
                    card_data = data["data"][0]
                    logger.debug(f"Successfully found card: {card_data.get('name', 'Unknown')}")
                    return card_data
                logger.warning(f"No cards found for: {card_name}")
                return None
            if response.status_code == 404:
                logger.warning(f"No cards found for: {card_name}")
                return None
            logger.error(f"HTTP {response.status_code} error searching for card {card_name}")
            return None

        except requests.exceptions.Timeout:
            logger.error(f"Timeout searching for card {card_name}")
            return None
        except requests.exceptions.RequestException as exc:
            logger.error(f"Request error searching for card {card_name}: {exc}")
            return None
        except Exception as exc:  # pragma: no cover - defensive
            logger.error(f"Unexpected error searching for card {card_name}: {exc}")
            return None

    def close(self):
        """Close the session."""
        self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
