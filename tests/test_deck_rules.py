"""Tests for src.deck_rules: deterministic, side-effect-free deck construction.

These cover the pipeline bugs where decks were built from a random sample of
candidates, ignored owned quantities and the 4-of limit, produced decks that were
not 60 cards, never used non-basic lands, and mis-classified cards by substring.
"""

import pandas as pd
import pytest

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
        # White/Blue creatures, 4 owned each
        _row("Test Bear", 4, "{1}{W}", "Creature - Bear", "", 2, "W", "W", "common"),
        _row("Sky Knight", 4, "{2}{W}", "Creature - Knight", "Flying", 3, "W", "W", "uncommon"),
        _row("Blue Drake", 4, "{1}{U}", "Creature - Drake", "Flying", 2, "U", "U", "common"),
        _row("Blue Whale", 4, "{3}{U}", "Creature - Whale", "", 4, "U", "U", "rare"),
        # Off-identity creature: must never enter a W/U deck
        _row("Gruul Smasher", 4, "{2}{R}{G}", "Creature - Beast", "", 4, "R,G", "R,G", "rare"),
        # Removal
        _row("White Swords", 4, "{W}", "Instant", "Exile target creature.", 1, "W", "W", "uncommon"),
        _row("Blue Bounce", 4, "{1}{U}", "Instant", "Return target creature to its owner's hand.", 2, "U", "U", "common"),
        _row("White Wrath", 2, "{2}{W}{W}", "Sorcery", "Destroy all creatures.", 4, "W", "W", "rare"),
        # Card draw
        _row("Blue Insight", 4, "{1}{U}", "Sorcery", "Draw two cards.", 2, "U", "U", "common"),
        _row("White Insight", 4, "{2}{W}", "Sorcery", "Draw a card.", 3, "W", "W", "common"),
        # Utility
        _row("White Sigil", 4, "{1}{W}", "Enchantment", "Creatures you control get +1/+1.", 2, "W", "W", "uncommon"),
        _row("Blue Sigil", 4, "{1}{U}", "Enchantment", "Creatures you control get +0/+2.", 2, "U", "U", "uncommon"),
        _row("Plus One Engine", 4, "{2}{W}", "Enchantment", "Put a +1/+1 counter on target creature.", 3, "W", "W", "common"),
        # Lands
        _row("Azorius Guildgate", 2, "", "Land - Gate", "This land enters tapped. {T}: Add {W} or {U}.", 0, "", "W,U", "common"),
        _row("Command Tower", 1, "", "Land", "{T}: Add one mana of any color in your commander's color identity.", 0, "", "W,U,B,R,G", "common"),
        _row("Evolving Wilds", 1, "", "Land", "{T}, Sacrifice this land: Search your library for a basic land card.", 0, "", "", "common"),
        _row("Gruul Turf", 1, "", "Land", "{T}: Add {R}{G}.", 0, "", "R,G", "common"),
        _row("Plains", 1, "", "Basic Land - Plains", "({T}: Add {W}.)", 0, "", "W", "common"),
    ]
    return pd.DataFrame(rows)


def _strategy():
    return {"creatures": 18, "removal": 10, "card draw": 6, "utility": 4, "lands": 22}


def _selections():
    return {
        "creatures": ["Test Bear", "Sky Knight", "Blue Drake", "Blue Whale"],
        "removal": ["White Swords", "Blue Bounce", "White Wrath"],
        "card draw": ["Blue Insight", "White Insight"],
        "utility": ["White Sigil", "Blue Sigil", "Plus One Engine"],
    }


# --- colour identity -------------------------------------------------------

def test_parse_colors_splits_and_ignores_missing():
    assert dr.parse_colors("G,R") == {"G", "R"}
    assert dr.parse_colors("W") == {"W"}
    assert dr.parse_colors("") == set()
    assert dr.parse_colors(None) == set()
    assert dr.parse_colors(float("nan")) == set()


def test_identity_filter_excludes_off_colour_spells(collection):
    wu = dr.filter_by_identity(collection, ["W", "U"])
    names = set(wu["Name"])
    assert "Gruul Smasher" not in names
    assert "Test Bear" in names


# --- deterministic ranking -------------------------------------------------

def test_rank_candidates_is_deterministic(collection):
    first = list(dr.rank_candidates(collection, limit=5)["Name"])
    second = list(dr.rank_candidates(collection, limit=5)["Name"])
    assert first == second
    assert len(first) == 5


# --- mana base -------------------------------------------------------------

def test_count_pips_counts_coloured_symbols():
    assert dr.count_pips(["{2}{U}{U}"]) == {"U": 2}
    assert dr.count_pips(["{W}{U}"]) == {"W": 1, "U": 1}
    assert dr.count_pips(["{2}"]) == {}
    assert dr.count_pips(["{W/U}"]) == {"W": 1, "U": 1}


def test_distribute_basics_follows_pip_weighting():
    dist = dr.distribute_basics(25, {"U": 20, "W": 5}, ["W", "U"])
    assert sum(dist.values()) == 25
    assert dist["U"] > dist["W"]


def test_distribute_basics_even_without_pips():
    dist = dr.distribute_basics(24, {}, ["W", "U"])
    assert sum(dist.values()) == 24
    assert dist["W"] == 12 and dist["U"] == 12


# --- strategy parsing / normalisation --------------------------------------

def test_parse_strategy_handles_one_line_comma_format():
    text = "Creatures: 15, Removal: 10, Card Draw: 6, Utility: 4, Lands: 25"
    strategy = dr.parse_strategy_text(text)
    assert strategy["creatures"] == 15
    assert strategy["lands"] == 25


def test_parse_strategy_handles_numbered_questions():
    text = (
        "1. Number of creatures: 15\n"
        "2. Number of removal/interaction spells: 10\n"
        "3. Card draw: 6\n"
        "4. Utility: 4\n"
        "5. Lands: 25\n"
    )
    strategy = dr.parse_strategy_text(text)
    assert strategy["creatures"] == 15
    assert strategy["removal"] == 10
    assert strategy["card draw"] == 6
    assert strategy["utility"] == 4
    assert strategy["lands"] == 25


def test_normalize_strategy_clamps_lands_and_scales_spells():
    strategy = dr.normalize_strategy({"creatures": 30, "removal": 30, "lands": 40}, deck_size=60)
    assert strategy["lands"] <= dr.MAX_LANDS
    spell_total = sum(v for k, v in strategy.items() if k != "lands")
    assert spell_total == 60 - strategy["lands"]


# --- assembler -------------------------------------------------------------

def test_assemble_deck_builds_exactly_sixty_cards(collection):
    deck, info = dr.assemble_deck(_selections(), collection, ["W", "U"], _strategy())
    assert sum(deck.values()) == 60
    assert info["total_cards"] == 60


def test_assemble_deck_respects_four_of_limit(collection):
    deck, _ = dr.assemble_deck(_selections(), collection, ["W", "U"], _strategy())
    # Basic lands are exempt from the 4-of rule; everything else is capped.
    non_basics = {name: copies for name, copies in deck.items() if name not in dr.BASIC_LAND_NAMES}
    assert all(copies <= dr.MAX_COPIES for copies in non_basics.values())


def test_assemble_deck_respects_owned_quantity(collection):
    deck, _ = dr.assemble_deck(_selections(), collection, ["W", "U"], _strategy())
    # White Wrath is owned twice, so it can never exceed two copies
    assert deck.get("White Wrath", 0) <= 2


def test_assemble_deck_includes_non_basic_lands(collection):
    deck, _ = dr.assemble_deck(_selections(), collection, ["W", "U"], _strategy())
    names = set(deck)
    assert "Azorius Guildgate" in names
    assert "Command Tower" in names
    assert "Gruul Turf" not in names


def test_assemble_deck_never_includes_off_identity_spells(collection):
    selections = _selections()
    # The off-colour card is passed explicitly as an LLM pick, so this exercises
    # the selection path (not just the back-fill pool).
    selections["creatures"] = ["Gruul Smasher", "Test Bear", "Sky Knight", "Blue Drake"]
    deck, _ = dr.assemble_deck(selections, collection, ["W", "U"], _strategy())
    assert "Gruul Smasher" not in deck


# --- classification --------------------------------------------------------

def test_classify_card_distinguishes_removal_from_counters():
    counters = pd.Series({"type_line": "Enchantment", "oracle_text": "Put a +1/+1 counter on target creature."})
    assert dr.classify_card(counters) != "removal"

    removal = pd.Series({"type_line": "Instant", "oracle_text": "Destroy target creature."})
    assert dr.classify_card(removal) == "removal"

    land = pd.Series({"type_line": "Land", "oracle_text": "{T}: Add {W}."})
    assert dr.classify_card(land) == "lands"

    creature = pd.Series({"type_line": "Creature - Bear", "oracle_text": ""})
    assert dr.classify_card(creature) == "creatures"

    draw = pd.Series({"type_line": "Sorcery", "oracle_text": "Draw two cards."})
    assert dr.classify_card(draw) == "card draw"


# --- land / token detection (regression: real-data build came up one card short)

def test_land_type_detection_uses_word_boundaries():
    assert dr.is_land_type("Land - Gate")
    assert dr.is_land_type("Basic Land - Plains")
    assert not dr.is_land_type("Token Artifact - Lander")
    assert not dr.is_land_type("Creature - Highland")

    assert dr.is_token_type("Token Artifact - Lander")
    assert not dr.is_token_type("Artifact - Equipment")


def test_land_with_draw_text_is_not_a_spell_candidate(collection):
    df = pd.concat(
        [
            collection,
            pd.DataFrame([_row("Fountainport", 2, "", "Land", "{2}, {T}: Draw a card.", 0, "", "", "rare")]),
        ],
        ignore_index=True,
    )
    assert "Fountainport" not in set(dr.spell_pool(df, ["W", "U"])["Name"])


def test_token_artifact_is_neither_spell_nor_land(collection):
    df = pd.concat(
        [
            collection,
            pd.DataFrame([_row("Lander", 3, "", "Token Artifact - Lander", "", 0, "", "", "common")]),
        ],
        ignore_index=True,
    )
    assert "Lander" not in set(dr.spell_pool(df, ["W", "U"])["Name"])
    assert "Lander" not in set(df[dr.useful_land_mask(df, ["W", "U"])]["Name"])


def test_assemble_deck_is_exactly_sixty_with_land_like_oracle_text(collection):
    df = pd.concat(
        [
            collection,
            pd.DataFrame([_row("Fountainport", 2, "", "Land", "{2}, {T}: Draw a card.", 0, "", "", "rare")]),
        ],
        ignore_index=True,
    )
    selections = _selections()
    selections["card draw"] = ["Fountainport", "Blue Insight", "White Insight"]

    deck, info = dr.assemble_deck(selections, df, ["W", "U"], _strategy())
    assert sum(deck.values()) == 60
    assert info["total_cards"] == 60
    assert deck.get("Fountainport", 0) <= 2


# --- land selection quality -------------------------------------------------

def test_assemble_deck_limits_non_basic_lands(collection):
    extra = [
        _row(f"Utility Land {i}", 1, "", "Land", "{T}: Add {C}.", 0, "", "", "common")
        for i in range(20)
    ]
    df = pd.concat([collection, pd.DataFrame(extra)], ignore_index=True)

    deck, info = dr.assemble_deck(_selections(), df, ["W", "U"], _strategy())
    assert sum(deck.values()) == 60
    # land target 22, at most 4 + 4*len(colors) = 12 non-basics -> >= 10 basics
    assert sum(info["basics"].values()) >= 22 - (4 + 4 * 2)


def test_coloured_lands_rank_before_colourless_utility(collection):
    df = pd.concat(
        [
            collection,
            pd.DataFrame(
                [
                    _row("Zzz Utility Land", 1, "", "Land", "{T}: Add {C}.", 0, "", "", "mythic"),
                    _row("Aaa Dual Land", 4, "", "Land", "{T}: Add {W} or {U}.", 0, "", "W,U", "common"),
                ]
            ),
        ],
        ignore_index=True,
    )
    lands = dr.rank_lands(df, ["W", "U"])
    assert lands.index("Aaa Dual Land") < lands.index("Zzz Utility Land")


# --- ownership / input validation ------------------------------------------

def test_assemble_deck_skips_cards_not_in_collection(collection):
    selections = _selections()
    selections["utility"] = ["Phantom Card", "White Sigil", "Blue Sigil"]
    deck, info = dr.assemble_deck(selections, collection, ["W", "U"], _strategy())
    assert "Phantom Card" not in deck
    assert sum(deck.values()) == 60


def test_assemble_deck_skips_cards_owned_zero_times(collection):
    df = pd.concat(
        [
            collection,
            pd.DataFrame([_row("Ghost Card", 0, "{1}{W}", "Enchantment", "", 2, "W", "W", "common")]),
        ],
        ignore_index=True,
    )
    selections = _selections()
    selections["utility"] = ["Ghost Card", "White Sigil", "Blue Sigil"]
    deck, _ = dr.assemble_deck(selections, df, ["W", "U"], _strategy())
    assert "Ghost Card" not in deck


def test_assemble_deck_requires_at_least_one_colour(collection):
    with pytest.raises(ValueError):
        dr.assemble_deck(_selections(), collection, [], _strategy())


def test_normalize_strategy_respects_a_small_deck_size():
    strategy = dr.normalize_strategy({"creatures": 10, "lands": 24}, deck_size=20)
    assert sum(strategy.values()) == 20


def test_any_colour_land_detection_ignores_quoted_token_text():
    df = pd.DataFrame(
        [
            _row("Command Tower", 1, "", "Land", "{T}: Add one mana of any color.", 0, "", "W,U,B,R,G", "rare"),
            _row(
                "Exotic Orchard", 1, "", "Land",
                "{T}: Add one mana of any color that a land an opponent controls could produce.",
                0, "", "", "rare",
            ),
            _row(
                "Spatial Anomaly", 1, "", "Land",
                '{T}: Add {C}.\n{4}{R}, {T}, Sacrifice this land: It deals 2 damage to target creature. '
                'Create a tapped Planet land token named New Planet with "{T}: Add one mana of any color."',
                0, "", "R", "uncommon",
            ),
        ]
    )
    names = set(df[dr.useful_land_mask(df, ["U", "B"])]["Name"])
    assert "Command Tower" in names        # genuinely adds any colour
    assert "Exotic Orchard" in names       # same idea, different wording
    assert "Spatial Anomaly" not in names  # "any color" only inside the token it creates
