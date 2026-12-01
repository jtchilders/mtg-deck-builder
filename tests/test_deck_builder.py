"""Tests for deck_builder: seed-colour candidates, strategy parsing, deck build."""

import re

import pandas as pd
import pytest

import deck_builder
from src import deck_rules as dr


def _row(name, qty, mana_cost, type_line, oracle, cmc, colors, identity, rarity="common"):
    return {
        "Name": name,
        "Quantity": qty,
        "mana_cost": mana_cost,
        "type_line": type_line,
        "oracle_text": oracle,
        "cmc": cmc,
        "colors": colors,
        "color_identity": identity,
        "rarity": rarity,
    }


@pytest.fixture
def collection():
    rows = [
        # Azorius (W/U)
        _row("Test Bear", 4, "{1}{W}", "Creature - Bear", "", 2, "W", "W", "common"),
        _row("Sky Knight", 4, "{2}{W}", "Creature - Knight", "Flying", 3, "W", "W", "uncommon"),
        _row("Blue Drake", 4, "{1}{U}", "Creature - Drake", "Flying", 2, "U", "U", "common"),
        _row("Blue Whale", 4, "{3}{U}", "Creature - Whale", "", 4, "U", "U", "rare"),
        _row("White Swords", 4, "{W}", "Instant", "Exile target creature.", 1, "W", "W", "uncommon"),
        _row("Blue Bounce", 4, "{1}{U}", "Instant", "Return target creature to its owner's hand.", 2, "U", "U", "common"),
        _row("White Wrath", 2, "{2}{W}{W}", "Sorcery", "Destroy all creatures.", 4, "W", "W", "rare"),
        _row("Blue Insight", 4, "{1}{U}", "Sorcery", "Draw two cards.", 2, "U", "U", "common"),
        _row("White Insight", 4, "{2}{W}", "Sorcery", "Draw a card.", 3, "W", "W", "common"),
        _row("White Sigil", 4, "{1}{W}", "Enchantment", "Creatures you control get +1/+1.", 2, "W", "W", "uncommon"),
        _row("Blue Sigil", 4, "{1}{U}", "Enchantment", "Creatures you control get +0/+2.", 2, "U", "U", "uncommon"),
        _row("Plus One Engine", 4, "{2}{W}", "Enchantment", "Put a +1/+1 counter on target creature.", 3, "W", "W", "common"),
        # Gruul (R/G) - must never appear in a W/U deck
        _row("Gruul Smasher", 4, "{2}{R}{G}", "Creature - Beast", "", 4, "R,G", "R,G", "rare"),
        _row("Gruul Removal", 4, "{1}{R}", "Instant", "Destroy target creature.", 2, "R", "R", "common"),
        _row("Green Growth", 4, "{1}{G}", "Sorcery", "Draw a card.", 2, "G", "G", "common"),
        # Lands
        _row("Azorius Guildgate", 2, "", "Land - Gate", "{T}: Add {W} or {U}.", 0, "", "W,U", "common"),
        _row("Evolving Wilds", 1, "", "Land", "{T}, Sacrifice: search for a basic land.", 0, "", "", "common"),
        _row("Gruul Turf", 1, "", "Land", "{T}: Add {R}{G}.", 0, "", "R,G", "common"),
    ]
    return pd.DataFrame(rows)


def _fake_llm(messages, **kwargs):
    """Route fake responses by the kind of prompt being sent."""
    user = messages[-1]["content"]
    if "Suggest 3 viable deck archetypes" in user:
        return "1. Azorius Control - counter and fly"
    if "card distribution" in user:
        return "Creatures: 18, Removal: 10, Card Draw: 6, Utility: 4, Lands: 22"
    names = re.findall(r"^• (.+?) \(", user, flags=re.M)
    return "\n".join(f"{i}. {name}" for i, name in enumerate(names[:15], 1))


def test_seed_colors_unions_card_identities(collection):
    assert deck_builder.seed_colors(["Gruul Smasher"], collection) == ["G", "R"]


def test_suggest_complements_uses_seed_colours(collection, monkeypatch):
    captured = {}

    def fake_chat(messages, **kwargs):
        captured["prompt"] = messages[-1]["content"]
        return "1. Gruul Removal - kills things"

    monkeypatch.setattr(deck_builder, "chat_prompt", fake_chat)
    deck_builder.suggest_complements(["Gruul Smasher"], collection, n=3)

    prompt = captured["prompt"]
    assert "Gruul Removal" in prompt  # on-colour candidate is offered
    assert "Test Bear" not in prompt  # white cards must not be offered for a R/G seed


def test_plan_deck_strategy_parses_and_normalises(collection, monkeypatch):
    monkeypatch.setattr(
        deck_builder,
        "chat_prompt",
        lambda messages, **kwargs: "Creatures: 20, Removal: 8, Card Draw: 4, Utility: 4, Lands: 24",
    )
    strategy = deck_builder.plan_deck_strategy("Azorius Control", ["W", "U"], collection)
    assert strategy["creatures"] == 20
    assert strategy["lands"] == 24
    assert sum(v for k, v in strategy.items() if k != "lands") == 36


def test_build_category_filters_to_offered_candidates(collection, monkeypatch):
    monkeypatch.setattr(
        deck_builder,
        "chat_prompt",
        lambda messages, **kwargs: "1. Test Bear\n2. Gruul Smasher\n3. Not A Real Card",
    )
    result = deck_builder.build_category("creatures", 3, [], "Azorius", ["W", "U"], collection)
    assert result == ["Test Bear"]


def test_build_deck_produces_legal_sixty_card_deck(collection, monkeypatch):
    monkeypatch.setattr(deck_builder, "chat_prompt", _fake_llm)
    deck, info = deck_builder.build_deck(["W", "U"], collection)

    assert sum(deck.values()) == 60
    assert info["total_cards"] == 60
    non_basics = {n: c for n, c in deck.items() if n not in dr.BASIC_LAND_NAMES}
    assert all(copies <= dr.MAX_COPIES for copies in non_basics.values())
    assert "Gruul Smasher" not in deck
    assert "Gruul Turf" not in deck
    assert info["nonbasic_lands"]  # non-basic lands are used


def test_counts_from_names_aggregates_duplicates():
    assert deck_builder.counts_from_names(["A", "A", "B"]) == {"A": 2, "B": 1}


def test_export_and_print_round_trip(collection, monkeypatch, tmp_path):
    monkeypatch.setattr(deck_builder, "chat_prompt", _fake_llm)
    deck, info = deck_builder.build_deck(["W", "U"], collection)

    out = tmp_path / "deck.csv"
    deck_builder.export_deck_to_csv(deck, info, collection, str(out))
    exported = pd.read_csv(out)

    assert int(exported["Quantity"].sum()) == 60
    assert {"Name", "Quantity", "Category"} <= set(exported.columns)
    deck_builder.print_deck(deck, info, collection)  # must not raise
