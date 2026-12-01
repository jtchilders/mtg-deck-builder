"""Tests for enrich_cards: batched enrichment and transient-only retries."""

import pandas as pd
import pytest

from src.scryfall_client import CardResult, STATUS_ERROR, STATUS_NOT_FOUND, STATUS_OK

from enrich_cards import EnrichmentProgress, _clamp_batch_size, enrich_card_data


class _FakeClient:
    """Stand-in for ScryfallClient that records every batch it is asked for."""

    def __init__(self, cards, error_once=None):
        self.cards = cards
        self.error_once = set(error_once or [])
        self._errored = set()
        self.calls = []

    def get_cards_by_ids(self, ids):
        ids = list(ids)
        self.calls.append(ids)
        results = {}
        for scryfall_id in ids:
            if scryfall_id in self.error_once and scryfall_id not in self._errored:
                self._errored.add(scryfall_id)
                results[scryfall_id] = CardResult(STATUS_ERROR, message="transient")
            elif scryfall_id in self.cards:
                results[scryfall_id] = CardResult(STATUS_OK, card=self.cards[scryfall_id])
            else:
                results[scryfall_id] = CardResult(STATUS_NOT_FOUND, message="not found")
        return results


def _collection(ids):
    return pd.DataFrame(
        {
            "Name": [f"Card {scryfall_id}" for scryfall_id in ids],
            "Set code": ["TST"] * len(ids),
            "Scryfall ID": ids,
            "Quantity": [1] * len(ids),
        }
    )


def _card(scryfall_id):
    return {
        "id": scryfall_id,
        "name": f"Card {scryfall_id}",
        "mana_cost": "{1}{W}",
        "type_line": "Creature - Bear",
        "oracle_text": "",
        "cmc": 2,
        "colors": ["W"],
        "color_identity": ["W"],
        "rarity": "common",
    }


def test_enrich_fills_fields(tmp_path):
    client = _FakeClient({"a": _card("a"), "b": _card("b")})
    progress = EnrichmentProgress(str(tmp_path / "progress.json"))
    out = enrich_card_data(_collection(["a", "b"]), client, progress, rate_limit=0)
    assert out.loc[0, "mana_cost"] == "{1}{W}"
    assert out.loc[0, "type_line"] == "Creature - Bear"
    assert (out["mana_cost"] != "").all()


def test_not_found_is_not_retried(tmp_path):
    client = _FakeClient({"a": _card("a")})
    progress = EnrichmentProgress(str(tmp_path / "progress.json"))
    enrich_card_data(_collection(["a", "missing"]), client, progress, rate_limit=0)
    # A single batch request; the permanently missing id must not be re-requested.
    assert len(client.calls) == 1
    assert "missing" in client.calls[0]


def test_transient_error_is_retried(tmp_path):
    client = _FakeClient({"a": _card("a")}, error_once={"a"})
    progress = EnrichmentProgress(str(tmp_path / "progress.json"))
    out = enrich_card_data(_collection(["a"]), client, progress, rate_limit=0, max_retries=3)
    assert out.loc[0, "mana_cost"] == "{1}{W}"
    assert len(client.calls) == 2


def test_resume_skips_completed(tmp_path):
    progress_path = str(tmp_path / "progress.json")
    first = EnrichmentProgress(progress_path)
    first.mark_completed("a")
    first.save_progress()

    client = _FakeClient({"a": _card("a"), "b": _card("b")})
    resumed = EnrichmentProgress(progress_path)
    enrich_card_data(_collection(["a", "b"]), client, resumed, rate_limit=0)
    assert client.calls == [["b"]]


def test_batches_are_chunked(tmp_path):
    ids = [f"id{i}" for i in range(100)]
    client = _FakeClient({scryfall_id: _card(scryfall_id) for scryfall_id in ids})
    progress = EnrichmentProgress(str(tmp_path / "progress.json"))
    enrich_card_data(_collection(ids), client, progress, rate_limit=0, batch_size=75)
    assert [len(call) for call in client.calls] == [75, 25]


def test_resume_flag_gates_progress_loading(tmp_path):
    path = str(tmp_path / "progress.json")
    first = EnrichmentProgress(path)
    first.mark_completed("a")
    first.save_progress()

    assert EnrichmentProgress(path, resume=True).completed_cards == {"a"}
    assert EnrichmentProgress(path, resume=False).completed_cards == set()


def test_clamp_batch_size():
    assert _clamp_batch_size(0) == 1
    assert _clamp_batch_size(500) == 75
    assert _clamp_batch_size(30) == 30
