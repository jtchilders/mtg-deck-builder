"""Tests for deck_analyzer: optional-column handling and divide-by-zero guards."""

import pandas as pd
import pytest

import deck_analyzer


def _write(path, text):
    path.write_text(text)
    return str(path)


def test_read_deck_csv_adds_missing_optional_columns(tmp_path):
    path = _write(
        tmp_path / "deck.csv",
        "Name,Quantity,Mana Cost,Type,CMC,Colors,Category\n"
        "Test Bear,2,{1}{W},Creature - Bear,2,W,creatures\n",
    )
    df = deck_analyzer.read_deck_csv(path)
    for column in ["Rarity", "Power", "Toughness", "Oracle Text"]:
        assert column in df.columns


def test_analyze_all_land_deck_does_not_divide_by_zero():
    df = pd.DataFrame(
        {
            "Name": ["Island"],
            "Quantity": [60],
            "Mana Cost": [""],
            "Type": ["Basic Land - Island"],
            "CMC": [0],
            "Colors": [""],
            "Category": ["lands"],
        }
    )
    analysis = deck_analyzer.analyze_deck_structure(df)
    assert analysis["avg_cmc"] == 0
    assert analysis["total_cards"] == 60


def test_format_deck_for_llm_tolerates_missing_optional_columns():
    df = pd.DataFrame(
        {
            "Name": ["Test Bear"],
            "Quantity": [4],
            "Mana Cost": ["{1}{W}"],
            "Type": ["Creature - Bear"],
            "CMC": [2],
            "Colors": ["W"],
            "Category": ["creatures"],
        }
    )
    analysis = deck_analyzer.analyze_deck_structure(df)
    text = deck_analyzer.format_deck_for_llm(df, analysis)
    assert "Test Bear" in text


def test_analyze_empty_deck_does_not_divide_by_zero():
    df = pd.DataFrame(
        {
            "Name": [],
            "Quantity": [],
            "Mana Cost": [],
            "Type": [],
            "CMC": [],
            "Colors": [],
            "Category": [],
        }
    )
    analysis = deck_analyzer.analyze_deck_structure(df)
    assert analysis["total_cards"] == 0
    assert analysis["land_ratio"] == 0
    assert analysis["creature_ratio"] == 0


def test_analyze_ignores_nan_rarity_bucket():
    df = pd.DataFrame(
        {
            "Name": ["A", "B"],
            "Quantity": [1, 1],
            "Mana Cost": ["", ""],
            "Type": ["Creature", "Creature"],
            "CMC": [1, 1],
            "Colors": ["W", "U"],
            "Category": ["creatures", "creatures"],
            "Rarity": [float("nan"), "rare"],
        }
    )
    analysis = deck_analyzer.analyze_deck_structure(df)
    assert "nan" not in analysis["rarities"]
    assert analysis["rarities"].get("rare") == 1
