"""Tests for src.collection_filter: colour-identity filtering and imports."""

import pandas as pd
import pytest

from src import collection_filter as cf


@pytest.fixture
def collection():
    return pd.DataFrame(
        [
            {"Name": "Mono White", "colors": "W", "color_identity": "W", "type_line": "Creature", "cmc": 2},
            {"Name": "Azorius Card", "colors": "W,U", "color_identity": "W,U", "type_line": "Creature", "cmc": 3},
            {"Name": "White Green", "colors": "G,W", "color_identity": "G,W", "type_line": "Creature", "cmc": 3},
            {"Name": "Gruul Card", "colors": "R,G", "color_identity": "R,G", "type_line": "Creature", "cmc": 4},
            {"Name": "Colorless Rock", "colors": "", "color_identity": "", "type_line": "Artifact", "cmc": 2},
        ]
    )


def test_filter_by_color_excludes_off_colour_identities(collection):
    result = cf.filter_by_color(collection, ["W", "U"])
    names = set(result["Name"])
    assert "Mono White" in names       # identity {W} is within {W,U}
    assert "Azorius Card" in names     # identity {W,U} is within {W,U}
    assert "White Green" not in names  # identity {G,W} is not castable in W/U
    assert "Gruul Card" not in names
    assert "Colorless Rock" not in names


def test_module_imports_resolve():
    # The old module imported deck_builder as a top-level module, which failed
    # when the file was run or imported as part of the src package.
    assert callable(cf.load_collection)
    assert callable(cf.print_card_details)
