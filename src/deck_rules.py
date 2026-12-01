"""
Deck construction rules for MTG deck builder.

Pure, deterministic, side-effect-free helpers used by ``deck_builder``:

* colour-identity filtering (a card is only usable if its identity is a subset
  of the deck's colours; colourless cards are always usable),
* deterministic candidate ranking (replaces the old random ``df.sample``),
* copy limits derived from the owned quantity and the 4-of rule,
* a 60-card assembler that mixes non-basic lands with pip-weighted basics,
* card category classification with word-boundary matching.

Everything here is deliberately free of I/O and of the LLM so it can be unit
tested and so results are reproducible.
"""

import logging
import math
import re
from typing import Dict, Iterable, List, Optional, Sequence, Set

import pandas as pd

logger = logging.getLogger(__name__)

# Deck-building constants
DECK_SIZE = 60
MAX_COPIES = 4
MIN_LANDS = 17
MAX_LANDS = 27
DEFAULT_LANDS = 24
DEFAULT_CANDIDATE_LIMIT = 80

BASIC_LANDS = {"W": "Plains", "U": "Island", "B": "Swamp", "R": "Mountain", "G": "Forest"}
BASIC_LAND_NAMES = set(BASIC_LANDS.values())

SPELL_CATEGORIES = ["creatures", "removal", "card draw", "utility"]
CATEGORIES = SPELL_CATEGORIES + ["lands"]

_RARITY_RANK = {"mythic": 4, "rare": 3, "uncommon": 2, "common": 1}

_COLOR_SYMBOL_RE = re.compile(r"\{([^}]*)\}")

# Land and token detection must be word-boundary based: a plain substring test
# for "Land" also matches "Island", "Highland" and the "Lander" token, which
# caused lands to be offered as spells (and vice versa) during assembly.
_LAND_RE = re.compile(r"\bLand\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"\bToken\b", re.IGNORECASE)

# Removal is matched with word boundaries so that "+1/+1 counter" and
# "prevent damage" no longer register as removal, and "counter target" does.
_REMOVAL_RE = re.compile(
    r"(?:destroy target|destroy all|exile target|exile all|"
    r"counter target|deals? \d+ damage to (?:target|any target)|"
    r"return target .* to (?:its|their) owner)",
    re.IGNORECASE,
)
_DRAW_RE = re.compile(r"\bdraw\b", re.IGNORECASE)

# Category synonyms the LLM may emit, mapped onto the canonical category names.
_SYNONYMS = {
    "creature": "creatures",
    "creatures": "creatures",
    "creature count": "creatures",
    "number of creatures": "creatures",
    "removal": "removal",
    "removal/interaction": "removal",
    "removal/interaction spells": "removal",
    "number of removal/interaction spells": "removal",
    "interaction": "removal",
    "removal spells": "removal",
    "spot removal": "removal",
    "card draw": "card draw",
    "card_draw": "card draw",
    "card draw/selection": "card draw",
    "number of card draw/selection spells": "card draw",
    "card selection": "card draw",
    "card advantage": "card draw",
    "draw": "card draw",
    "draw spells": "card draw",
    "utility": "utility",
    "utility/protection": "utility",
    "number of utility/protection spells": "utility",
    "protection": "utility",
    "utility spells": "utility",
    "land": "lands",
    "lands": "lands",
    "number of lands": "lands",
    "mana base": "lands",
    "mana_base": "lands",
}

_STRATEGY_PAIR_RE = re.compile(r"([A-Za-z][A-Za-z /_]*?)\s*[:=]\s*(\d+)")


# --------------------------------------------------------------------------
# Card type predicates
# --------------------------------------------------------------------------

def is_land_type(type_line) -> bool:
    """True when the type line names a land ("Land", not "Island"/"Lander")."""
    return bool(_LAND_RE.search(str(type_line or "")))


def is_token_type(type_line) -> bool:
    """True for token cards, which are not deck-legal cards."""
    return bool(_TOKEN_RE.search(str(type_line or "")))


# Rules text quoted inside a card's own text describes a token the card creates,
# not the card's own abilities - so it must not count towards mana fixing.
_QUOTED_RE = re.compile(r'"[^"]*"|\u201c[^\u201d]*\u201d')
_ANY_COLOR_RE = re.compile(r"add (?:one mana of )?any color", re.IGNORECASE)


def produces_any_color(oracle_text) -> bool:
    """True when the card's own rules let it add mana of any colour.

    Quoted token rules are ignored, so a land whose own ability adds {C} but
    whose created token adds any colour is not treated as a mana fixer.
    """
    text = _QUOTED_RE.sub(" ", str(oracle_text or ""))
    return bool(_ANY_COLOR_RE.search(text))


# --------------------------------------------------------------------------
# Colour identity
# --------------------------------------------------------------------------

def parse_colors(value) -> Set[str]:
    """Parse a ManaBox/Scryfall colour string such as ``"G,R"`` into a set."""
    if value is None:
        return set()
    if isinstance(value, float) and math.isnan(value):
        return set()
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return set()
    return {part.strip().upper() for part in text.split(",") if part.strip()}


def row_color_identity(row) -> Set[str]:
    """Return the colour identity of a card row, preferring ``color_identity``."""
    identity = row.get("color_identity") if hasattr(row, "get") else None
    if identity is not None and str(identity).strip() not in ("", "nan"):
        return parse_colors(identity)
    colors = row.get("colors") if hasattr(row, "get") else None
    return parse_colors(colors)


def filter_by_identity(df: pd.DataFrame, colors: Sequence[str]) -> pd.DataFrame:
    """Keep only cards whose colour identity is a subset of ``colors``.

    Colourless cards (empty identity) are kept; a W/G card is dropped from a
    W/U deck. This is stricter, and more correct, than substring matching.
    """
    wanted = {c.upper() for c in colors}
    if "color_identity" in df.columns:
        identity = df["color_identity"]
    elif "colors" in df.columns:
        identity = df["colors"]
    else:
        return df
    mask = identity.map(lambda value: parse_colors(value) <= wanted)
    return df[mask]


# --------------------------------------------------------------------------
# Deterministic candidate ranking
# --------------------------------------------------------------------------

def rarity_rank(rarity) -> int:
    """Map a rarity name to a sortable rank (mythic highest)."""
    if rarity is None:
        return 0
    return _RARITY_RANK.get(str(rarity).strip().lower(), 0)


def rank_candidates(df: pd.DataFrame, limit: Optional[int] = None) -> pd.DataFrame:
    """Order candidates deterministically: rarity desc, then CMC, then name.

    This replaces ``DataFrame.sample`` so that the same collection always yields
    the same shortlist. It is a cheap heuristic stand-in for the embeddings
    pre-filter described in the project plan.
    """
    if df is None or df.empty:
        return df if df is not None else pd.DataFrame()

    ranked = df.copy()
    if "rarity" in ranked.columns:
        ranked["_rarity_rank"] = ranked["rarity"].map(rarity_rank)
    else:
        ranked["_rarity_rank"] = 0
    if "cmc" in ranked.columns:
        ranked["_cmc"] = pd.to_numeric(ranked["cmc"], errors="coerce").fillna(0.0)
    else:
        ranked["_cmc"] = 0.0

    ranked = ranked.sort_values(
        by=["_rarity_rank", "_cmc", "Name"],
        ascending=[False, True, True],
        kind="mergesort",
    )
    ranked = ranked.drop(columns=["_rarity_rank", "_cmc"])

    if limit is not None:
        ranked = ranked.head(limit)
    return ranked


def ranked_names(df: pd.DataFrame, limit: Optional[int] = None) -> List[str]:
    """Return the deterministically ranked card names from ``df``."""
    return list(rank_candidates(df, limit=limit)["Name"])


# --------------------------------------------------------------------------
# Availability and category classification
# --------------------------------------------------------------------------

def owned_quantity(df: pd.DataFrame) -> Dict[str, int]:
    """Total owned copies per card, keyed by lower-cased name."""
    if df is None or df.empty or "Quantity" not in df.columns:
        return {}
    quantity = pd.to_numeric(df["Quantity"], errors="coerce").fillna(1).astype(int)
    grouped = quantity.groupby(df["Name"].str.lower()).sum()
    return {str(name): int(total) for name, total in grouped.items()}


def classify_card(row) -> str:
    """Classify a single card row into a deck category."""
    type_line = str(row.get("type_line", "") or "")
    oracle = str(row.get("oracle_text", "") or "")
    lowered = type_line.lower()
    if is_land_type(type_line):
        return "lands"
    if "creature" in lowered:
        return "creatures"
    if _REMOVAL_RE.search(oracle):
        return "removal"
    if _DRAW_RE.search(oracle):
        return "card draw"
    return "utility"


def category_mask(df: pd.DataFrame, category: str) -> pd.Series:
    """Boolean mask selecting the cards that belong to ``category``."""
    if category == "creatures":
        return df["type_line"].str.contains("Creature", case=False, na=False, regex=False)
    if category == "removal":
        return df["oracle_text"].fillna("").str.contains(_REMOVAL_RE, regex=True, na=False)
    if category == "card draw":
        return df["oracle_text"].fillna("").str.contains(_DRAW_RE, regex=True, na=False)
    if category == "utility":
        type_line = df["type_line"].fillna("")
        return (
            type_line.str.contains("Enchantment", case=False, na=False, regex=False)
            | type_line.str.contains("Artifact", case=False, na=False, regex=False)
            | type_line.str.contains("Planeswalker", case=False, na=False, regex=False)
        )
    return pd.Series([True] * len(df), index=df.index)


def useful_land_mask(df: pd.DataFrame, colors: Sequence[str]) -> pd.DataFrame:
    """Non-basic, non-token lands worth playing in ``colors``.

    Includes lands whose identity is a subset of the deck's colours, colourless
    utility lands, and lands that produce "any color" (e.g. Command Tower).
    """
    wanted = {c.upper() for c in colors}
    if df is None or df.empty or "type_line" not in df.columns:
        return pd.Series([], dtype=bool)

    type_line = df["type_line"].fillna("")
    is_land = type_line.str.contains(_LAND_RE, regex=True, na=False)
    is_token = type_line.str.contains(_TOKEN_RE, regex=True, na=False)
    is_basic = df["Name"].isin(BASIC_LAND_NAMES)
    identity = df["color_identity"] if "color_identity" in df.columns else df.get("colors", pd.Series([""] * len(df), index=df.index))
    identity_ok = identity.map(lambda value: parse_colors(value) <= wanted)
    if "oracle_text" in df.columns:
        any_color = df["oracle_text"].map(produces_any_color)
    else:
        any_color = pd.Series([False] * len(df), index=df.index)
    return is_land & ~is_basic & ~is_token & (identity_ok | any_color)


def rank_lands(df: pd.DataFrame, colors: Sequence[str]) -> List[str]:
    """Rank playable non-basic lands for a deck.

    Coloured producers (identity within the deck's colours) come first, then
    lands that produce any colour, then colourless utility lands. Within each
    tier the usual deterministic ranking applies, so a common dual still beats a
    mythic colourless utility land.
    """
    if df is None or df.empty or "type_line" not in df.columns:
        return []
    lands = df[useful_land_mask(df, colors)]
    if lands.empty:
        return []

    wanted = {c.upper() for c in colors}

    def tier_of(row) -> int:
        identity = parse_colors(
            row.get("color_identity") if "color_identity" in row.index else row.get("colors")
        )
        if identity and identity <= wanted:
            return 0
        if produces_any_color(row.get("oracle_text")):
            return 1
        return 2

    lands = lands.copy()
    lands["_tier"] = lands.apply(tier_of, axis=1)

    names: List[str] = []
    for tier in (0, 1, 2):
        names.extend(ranked_names(lands[lands["_tier"] == tier]))
    return names


# --------------------------------------------------------------------------
# Mana base
# --------------------------------------------------------------------------

def count_pips(mana_costs: Iterable[str]) -> Dict[str, int]:
    """Count coloured mana symbols across a set of mana costs."""
    pips = {color: 0 for color in "WUBRG"}
    for cost in mana_costs:
        if not isinstance(cost, str):
            continue
        for symbol in _COLOR_SYMBOL_RE.findall(cost):
            for char in symbol.upper():
                if char in pips:
                    pips[char] += 1
    return {color: count for color, count in pips.items() if count > 0}


def distribute_basics(total: int, pips: Dict[str, int], colors: Sequence[str]) -> Dict[str, int]:
    """Split ``total`` basic lands across ``colors`` in proportion to pips.

    Falls back to an even split when no pip information is available. Uses the
    largest-remainder method so the counts always sum exactly to ``total``.
    """
    colors = [c.upper() for c in colors]
    if total <= 0 or not colors:
        return {}

    weights = {color: max(0, int(pips.get(color, 0))) for color in colors}
    if sum(weights.values()) == 0:
        weights = {color: 1 for color in colors}

    total_weight = sum(weights.values())
    raw = {color: total * weights[color] / total_weight for color in colors}
    counts = {color: int(math.floor(raw[color])) for color in colors}
    remainder = total - sum(counts.values())
    order = sorted(colors, key=lambda color: (-(raw[color] - counts[color]), color))
    for index in range(remainder):
        counts[order[index % len(order)]] += 1
    return {color: count for color, count in counts.items() if count > 0}


# --------------------------------------------------------------------------
# Strategy parsing / normalisation
# --------------------------------------------------------------------------

def canonical_category(label: str) -> Optional[str]:
    """Map an arbitrary LLM category label onto a canonical category name."""
    key = re.sub(r"\s+", " ", str(label).strip().lower()).strip(" .:")
    if key in _SYNONYMS:
        return _SYNONYMS[key]
    for synonym, canonical in _SYNONYMS.items():
        if synonym in key:
            return canonical
    return None


def parse_strategy_text(text: str) -> Dict[str, int]:
    """Extract category counts from an LLM response.

    Handles both the one-line comma form ("Creatures: 15, Removal: 10, ...")
    and the numbered-question form ("1. Number of creatures: 15"), and
    normalises the category names.
    """
    strategy: Dict[str, int] = {}
    if not text:
        return strategy
    for label, number in _STRATEGY_PAIR_RE.findall(text):
        canonical = canonical_category(label)
        if canonical:
            strategy[canonical] = int(number)
    return strategy


def _scale_to(counts: Dict[str, int], target: int) -> Dict[str, int]:
    """Scale ``counts`` so they sum exactly to ``target`` (largest remainder).

    If the input sums to zero there is nothing to scale proportionally, so every
    count is returned as zero.
    """
    total = sum(counts.values())
    if total <= 0 or target <= 0:
        return {key: 0 for key in counts}
    raw = {key: target * value / total for key, value in counts.items()}
    scaled = {key: int(math.floor(raw[key])) for key in counts}
    remainder = target - sum(scaled.values())
    order = sorted(counts, key=lambda key: (-(raw[key] - scaled[key]), key))
    for index in range(remainder):
        scaled[order[index % len(order)]] += 1
    return scaled


def normalize_strategy(
    strategy: Optional[Dict[str, int]],
    deck_size: int = DECK_SIZE,
    min_lands: int = MIN_LANDS,
    max_lands: int = MAX_LANDS,
) -> Dict[str, int]:
    """Coerce an LLM strategy into canonical keys whose counts sum to a deck.

    Lands are clamped to a sane range and the spell categories are scaled so
    that spells + lands == ``deck_size``.
    """
    clean: Dict[str, int] = {}
    for key, value in (strategy or {}).items():
        canonical = canonical_category(key)
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if canonical and number >= 0:
            clean[canonical] = number

    lands = clean.get("lands", DEFAULT_LANDS)
    lands = max(min_lands, min(max_lands, lands))
    # Never let the land count exceed the deck itself.
    lands = min(lands, deck_size)
    spell_slots = deck_size - lands

    spells = {category: clean.get(category, 0) for category in SPELL_CATEGORIES}
    if sum(spells.values()) == 0:
        spells = {"creatures": 18, "removal": 8, "card draw": 4, "utility": 4}
    if sum(spells.values()) != spell_slots:
        spells = _scale_to(spells, spell_slots)

    result = dict(spells)
    result["lands"] = lands
    return result


# --------------------------------------------------------------------------
# Assembler
# --------------------------------------------------------------------------

def _exact_name_map(df: pd.DataFrame) -> Dict[str, str]:
    return {str(name).lower(): str(name) for name in df["Name"].dropna().unique()}


def _mana_cost_map(df: pd.DataFrame) -> Dict[str, str]:
    if "mana_cost" not in df.columns:
        return {}
    costs: Dict[str, str] = {}
    for name, cost in zip(df["Name"], df["mana_cost"]):
        if str(name) not in costs:
            costs[str(name)] = "" if pd.isna(cost) else str(cost)
    return costs


def spell_pool(df: pd.DataFrame, colors: Sequence[str]) -> pd.DataFrame:
    """On-identity cards that can be cast as spells (no lands, no tokens)."""
    pool = filter_by_identity(df, colors)
    if pool.empty or "type_line" not in pool.columns:
        return pool
    type_line = pool["type_line"].fillna("")
    is_land = type_line.str.contains(_LAND_RE, regex=True, na=False)
    is_token = type_line.str.contains(_TOKEN_RE, regex=True, na=False)
    return pool[~is_land & ~is_token]


def assemble_deck(
    category_selections: Dict[str, List[str]],
    df: pd.DataFrame,
    colors: Sequence[str],
    strategy: Dict[str, int],
    deck_size: int = DECK_SIZE,
    max_copies: int = MAX_COPIES,
) -> "tuple[Dict[str, int], Dict[str, object]]":
    """Assemble a legal, exactly ``deck_size``-card deck.

    ``category_selections`` maps a category to an ordered list of card names the
    LLM chose (best first). Copies are expanded up to the 4-of limit and the
    owned quantity, unmet category targets are back-filled from the ranked
    on-identity pool, and the land slots are filled with coloured/utility
    non-basic lands first (bounded to ``4 + 4 * len(colors)`` *copies*, so a few
    4-of duals can occupy the whole allowance) and pip-weighted basics after.

    Returns ``(deck, info)`` where ``deck`` maps card name -> copy count and
    ``info`` reports totals, the land split and any shortfall.
    """
    colors = [c.upper() for c in colors]
    if not colors:
        raise ValueError("assemble_deck requires at least one colour")
    strategy = normalize_strategy(strategy, deck_size=deck_size)

    availability = owned_quantity(df)
    # A card you own zero times (or not at all) is never added: the cap is the
    # owned quantity, bounded by the 4-of rule.
    caps = {
        name: min(max_copies, quantity)
        for name, quantity in availability.items()
        if quantity > 0
    }
    exact_names = _exact_name_map(df)

    # Identity of every card, used to reject off-colour LLM picks.
    if "color_identity" in df.columns or "colors" in df.columns:
        identity_column = df["color_identity"] if "color_identity" in df.columns else df["colors"]
        identity_by_name = {
            str(name).lower(): parse_colors(identity)
            for name, identity in zip(df["Name"], identity_column)
        }
    else:
        identity_by_name = {}
    wanted = set(colors)

    # A land or token must never be counted as a spell, even if the caller
    # passes one in a spell category.
    if "type_line" in df.columns:
        type_line = df["type_line"].fillna("")
        non_spell_names = set(
            df.loc[
                type_line.str.contains(_LAND_RE, regex=True, na=False)
                | type_line.str.contains(_TOKEN_RE, regex=True, na=False),
                "Name",
            ].str.lower()
        )
    else:
        non_spell_names = set()

    spell_deck: Dict[str, int] = {}
    land_deck: Dict[str, int] = {}

    def add(target: Dict[str, int], name: str, count: int) -> int:
        if count <= 0:
            return 0
        cap = caps.get(name.lower(), 0)
        room = cap - target.get(name, 0)
        taken = max(0, min(room, count))
        if taken:
            target[name] = target.get(name, 0) + taken
        return taken

    # Spells: honour the LLM's picks per category first.
    spell_slots = deck_size - strategy["lands"]
    for category in SPELL_CATEGORIES:
        remaining = strategy.get(category, 0)
        for raw_name in category_selections.get(category, []):
            if remaining <= 0:
                break
            name = exact_names.get(str(raw_name).lower(), str(raw_name))
            if name.lower() in non_spell_names:
                logger.warning(f"Ignoring {name} in '{category}': it is a land or token, not a spell")
                continue
            card_identity = identity_by_name.get(name.lower(), set())
            if not card_identity <= wanted:
                logger.warning(
                    f"Ignoring {name} in '{category}': identity "
                    f"{sorted(card_identity)} is outside {colors}"
                )
                continue
            remaining -= add(spell_deck, name, remaining)

    # Back-fill any unmet spell slots from the ranked on-identity pool.
    if sum(spell_deck.values()) < spell_slots:
        for name in ranked_names(spell_pool(df, colors)):
            if sum(spell_deck.values()) >= spell_slots:
                break
            add(spell_deck, name, spell_slots - sum(spell_deck.values()))

    # Lands: coloured/any-colour non-basics first, then a bounded number of
    # utility lands, then pip-weighted basics so the deck keeps enough coloured
    # sources (an unbounded non-basic fill left a 2-colour deck on 2 basics).
    land_target = strategy["lands"]
    max_nonbasic = min(land_target, 4 + 4 * len(colors)) if colors else 0
    for name in rank_lands(df, colors):
        if sum(land_deck.values()) >= max_nonbasic:
            break
        add(land_deck, name, max_nonbasic - sum(land_deck.values()))

    basics_needed = land_target - sum(land_deck.values())
    if basics_needed > 0:
        mana_costs = _mana_cost_map(df)
        pips = count_pips(mana_costs.get(name, "") for name in spell_deck)
        for color, count in distribute_basics(basics_needed, pips, colors).items():
            basic = BASIC_LANDS[color]
            land_deck[basic] = land_deck.get(basic, 0) + count

    # Merge. Spells and lands are disjoint by construction (spell_pool excludes
    # land-typed cards, the land pool requires them); if that ever breaks, the
    # additive merge keeps the deck at full size and the warning flags it.
    overlap = set(spell_deck) & set(land_deck)
    if overlap:
        logger.warning(f"Cards classified as both spell and land: {sorted(overlap)}")
    deck: Dict[str, int] = dict(spell_deck)
    for name, copies in land_deck.items():
        deck[name] = deck.get(name, 0) + copies

    total = sum(deck.values())
    info = {
        "total_cards": total,
        "spell_count": sum(spell_deck.values()),
        "land_count": sum(land_deck.values()),
        "nonbasic_lands": [name for name in land_deck if name not in BASIC_LAND_NAMES],
        "basics": {name: count for name, count in land_deck.items() if name in BASIC_LAND_NAMES},
        "shortfall": max(0, deck_size - total),
        "category_counts": {category: strategy.get(category, 0) for category in SPELL_CATEGORIES},
    }
    return deck, info


def expand_deck(deck: Dict[str, int]) -> List[str]:
    """Expand a ``{name: copies}`` mapping into a flat list of card names."""
    expanded: List[str] = []
    for name, copies in deck.items():
        expanded.extend([name] * copies)
    return expanded
