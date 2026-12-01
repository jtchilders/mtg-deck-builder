#!/usr/bin/env python3
"""
MTG Deck Builder

Turns an enriched collection (see ``enrich_cards.py``) into suggestions,
synergy lists and complete 60-card decks.

Deck construction is delegated to :mod:`src.deck_rules`, which is deterministic
and enforces the real rules of the game: colour identity, the 4-of limit, owned
quantities, a 60-card total, non-basic lands, and pip-weighted basics. The LLM
chooses *which* cards to run; the rules module decides *how many* and fills the
mana base.
"""

import argparse
import csv
import logging
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src import deck_rules as rules
from src.llm_client import (
    DEFAULT_MODEL,
    chat_prompt,
    normalize_dashes,
    parse_card_pairs,
    parse_card_suggestions,
    parse_card_triplets,
)

logger = logging.getLogger(__name__)

DEFAULT_COLLECTION = "enriched.csv"
CANDIDATE_LIMIT = rules.DEFAULT_CANDIDATE_LIMIT

COLOR_NAMES = {"W": "White", "U": "Blue", "B": "Black", "R": "Red", "G": "Green"}
VALID_COLORS = list(COLOR_NAMES)

CATEGORY_DESCRIPTIONS = {
    "creatures": "creature cards that can attack and block",
    "removal": "removal and interaction spells that can deal with threats",
    "card draw": "card draw and selection spells",
    "utility": "utility and protection spells",
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def load_collection(path: str = DEFAULT_COLLECTION) -> pd.DataFrame:
    """Load the enriched collection from CSV."""
    try:
        df = pd.read_csv(path)
        logger.info(f"Loaded {len(df)} cards from {path}")
        return df
    except FileNotFoundError:
        logger.error(f"Collection file not found: {path}")
        raise


def _clean(value) -> str:
    """Return a printable string, mapping NaN/None to an empty string."""
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    text = str(value)
    return "" if text.lower() == "nan" else text


def _color_display(colors: List[str]) -> str:
    return " + ".join(COLOR_NAMES.get(color, color) for color in colors)


def seed_colors(seed_names: List[str], df: pd.DataFrame) -> List[str]:
    """Union of the colour identities of the seed cards (sorted)."""
    colors = set()
    for name in seed_names:
        matches = df[df["Name"].str.lower() == str(name).lower()]
        if not matches.empty:
            colors |= rules.row_color_identity(matches.iloc[0])
    return sorted(colors)


def _candidate_lines(cards: pd.DataFrame, show_colors: bool = False) -> str:
    """Render a candidate card list for a prompt."""
    if cards.empty:
        return "(no matching cards)"
    lines = []
    for _, row in cards.iterrows():
        oracle = _clean(row.get("oracle_text"))[:100].replace("\n", " ")
        suffix = f" [{_clean(row.get('colors'))}]" if show_colors else ""
        lines.append(
            f"• {row['Name']} ({_clean(row.get('mana_cost'))}) — "
            f"{_clean(row.get('type_line'))}{suffix}: {oracle}"
        )
    return "\n".join(lines)


def _first_numbered_item(response: str) -> str:
    """Return the text of the first numbered list item, or an empty string."""
    for line in normalize_dashes(response).splitlines():
        line = line.strip()
        if line and line[0].isdigit():
            parts = line.split(".", 1)
            if len(parts) > 1:
                return parts[1].strip()
    return ""


# --------------------------------------------------------------------------
# Stage 1 & 2: archetype and strategy
# --------------------------------------------------------------------------

def select_archetype(colors: List[str], df: pd.DataFrame, model: str = DEFAULT_MODEL,
                     temperature: float = 0.7) -> str:
    """Ask the LLM for a viable archetype for the given colours."""
    available = rules.filter_by_identity(df, colors)
    candidates = rules.rank_candidates(available, limit=50)
    display = _color_display(colors)

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert Magic: the Gathering deck-builder. Given a collection and "
                "color constraints, you will suggest viable deck archetypes that can be built "
                "from the available cards."
            ),
        },
        {
            "role": "user",
            "content": (
                f"I want to build a {display} deck from my collection.\n\n"
                f"Available cards in my collection:\n{_candidate_lines(candidates, show_colors=True)}\n\n"
                f"Suggest 3 viable deck archetypes for these colors. For each archetype, provide:\n"
                f"1. Archetype name (e.g., 'White Weenie Aggro', 'Azorius Control')\n"
                f"2. Brief strategy description\n"
                f"3. Key card types needed\n"
                f"4. Approximate mana curve target\n\n"
                f"Format your response as a numbered list. I will choose the first archetype."
            ),
        },
    ]

    try:
        response = chat_prompt(messages, model=model, temperature=temperature)
        logger.info("Received archetype suggestions from LLM")
        item = _first_numbered_item(response)
        if item:
            archetype = re.split(r"\s+-\s+|:\s*", item)[0].strip()
            if archetype:
                return archetype
        return f"{display} Midrange"
    except Exception as exc:
        logger.error(f"Failed to select archetype: {exc}")
        return f"{display} Midrange"


def plan_deck_strategy(archetype: str, colors: List[str], df: pd.DataFrame,
                       model: str = DEFAULT_MODEL, temperature: float = 0.7) -> Dict[str, int]:
    """Ask the LLM for the card distribution, then normalise it to a 60-card deck."""
    display = _color_display(colors)

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert Magic: the Gathering deck-builder. Given an archetype, "
                "you will define the optimal card distribution for a 60-card deck."
            ),
        },
        {
            "role": "user",
            "content": (
                f"I'm building a {archetype} deck with {display} colors.\n\n"
                f"Define the optimal card distribution for this archetype. Give one line per "
                f"category, in exactly this format:\n"
                f"Creatures: <n>\nRemoval: <n>\nCard Draw: <n>\nUtility: <n>\nLands: <n>\n"
            ),
        },
    ]

    try:
        response = chat_prompt(messages, model=model, temperature=temperature)
        logger.info("Received deck strategy from LLM")
        parsed = rules.parse_strategy_text(response)
        return rules.normalize_strategy(parsed)
    except Exception as exc:
        logger.error(f"Failed to plan deck strategy: {exc}")
        return rules.normalize_strategy({})


# --------------------------------------------------------------------------
# Stage 3: category selection
# --------------------------------------------------------------------------

def build_category(category: str, count: int, existing_cards: List[str], archetype: str,
                   colors: List[str], df: pd.DataFrame, model: str = DEFAULT_MODEL,
                   temperature: float = 0.7) -> List[str]:
    """Ask the LLM to pick cards for one category from an on-colour shortlist.

    Suggestions are restricted to the exact shortlist that was offered, so the
    model cannot introduce off-colour or unavailable cards.
    """
    if count <= 0:
        return []

    # spell_pool already excludes lands and tokens, so a land whose oracle text
    # mentions "draw" can never be offered as a card-draw spell.
    pool = rules.spell_pool(df, colors)
    pool = pool[rules.category_mask(pool, category)]

    existing_lower = {str(card).lower() for card in existing_cards}
    if existing_lower:
        pool = pool[~pool["Name"].str.lower().isin(existing_lower)]

    if pool.empty:
        logger.warning(f"No {category} cards found in collection")
        return []

    offered = rules.rank_candidates(pool, limit=CANDIDATE_LIMIT)
    offered_lower = {str(name).lower(): str(name) for name in offered["Name"]}

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert Magic: the Gathering deck-builder. You will select the best "
                "cards for a specific category in a deck."
            ),
        },
        {
            "role": "user",
            "content": (
                f"I'm building a {archetype} deck with {_color_display(colors)} colors.\n\n"
                f"Current deck: {', '.join(existing_cards) if existing_cards else 'Empty'}\n\n"
                f"I need {count} {CATEGORY_DESCRIPTIONS.get(category, category)} for this deck.\n\n"
                f"Available cards:\n{_candidate_lines(offered)}\n\n"
                f"Select exactly {count} cards from the available list that work best in this "
                f"{archetype} deck. Focus on cards that support the deck's strategy and work "
                f"well together.\n\n"
                f"Format your response as a numbered list with just the card names."
            ),
        },
    ]

    try:
        response = chat_prompt(messages, model=model, temperature=temperature)
        logger.info(f"Received {category} suggestions from LLM")
        picks: List[str] = []
        for name in parse_card_suggestions(response):
            exact = offered_lower.get(name.lower())
            if exact and exact not in picks:
                picks.append(exact)
            elif exact is None:
                logger.warning(f"LLM suggested {name}, which was not offered for {category}")
        return picks[:count]
    except Exception as exc:
        logger.error(f"Failed to build {category}: {exc}")
        return []


# --------------------------------------------------------------------------
# Deck assembly and reporting
# --------------------------------------------------------------------------

def analyze_deck_curve(deck: Dict[str, int], df: pd.DataFrame) -> Dict[str, int]:
    """Mana curve of a deck given as {card name: copies}."""
    curve: Dict[str, int] = {}
    total_nonland = 0

    for card_name, copies in deck.items():
        if card_name in rules.BASIC_LAND_NAMES:
            continue
        matches = df[df["Name"].str.lower() == card_name.lower()]
        if matches.empty:
            continue
        row = matches.iloc[0]
        type_line = _clean(row.get("type_line"))
        if rules.is_land_type(type_line):
            continue
        try:
            cmc_value = float(row.get("cmc", 0))
        except (TypeError, ValueError):
            cmc_value = 0.0
        cmc_key = f"CMC {int(cmc_value)}" if float(cmc_value).is_integer() else f"CMC {cmc_value}"
        curve[cmc_key] = curve.get(cmc_key, 0) + copies
        total_nonland += copies

    curve["Total Non-Land"] = total_nonland
    return curve


def build_deck(colors: List[str], df: pd.DataFrame, model: str = DEFAULT_MODEL,
               temperature: float = 0.7) -> Tuple[Dict[str, int], Dict]:
    """Build a legal, complete deck for the given colours.

    Returns ``(deck, info)`` where ``deck`` is a ``{card name: copies}`` mapping.
    """
    colors = [color.upper() for color in colors]
    logger.info(f"Building deck for colors: {colors}")

    archetype = select_archetype(colors, df, model, temperature)
    logger.info(f"Selected archetype: {archetype}")

    strategy = plan_deck_strategy(archetype, colors, df, model, temperature)
    logger.info(f"Deck strategy: {strategy}")

    selections: Dict[str, List[str]] = {}
    existing: List[str] = []
    for category in rules.SPELL_CATEGORIES:
        count = strategy.get(category, 0)
        logger.info(f"Building {category} category with target {count}")
        picks = build_category(category, count, existing, archetype, colors, df, model, temperature)
        selections[category] = picks
        existing.extend(picks)
        logger.info(f"LLM selected {len(picks)} {category} cards")

    deck, info = rules.assemble_deck(selections, df, colors, strategy)
    info.update(
        {
            "archetype": archetype,
            "colors": colors,
            "strategy": strategy,
            "selections": selections,
        }
    )
    info["curve"] = analyze_deck_curve(deck, df)

    logger.info(f"Built deck with {info['total_cards']} cards")
    if info["shortfall"]:
        logger.warning(
            f"Deck is {info['shortfall']} cards short: not enough on-colour cards in the collection"
        )
    return deck, info


def print_deck(deck: Dict[str, int], deck_info: Dict, df: pd.DataFrame) -> None:
    """Print a formatted deck list with curve analysis."""
    print(f"\n{'=' * 60}")
    print(f"DECK: {deck_info.get('archetype', 'Unknown')}")
    print(f"Colors: {', '.join(deck_info.get('colors', []))}")
    print(f"Total Cards: {deck_info.get('total_cards', sum(deck.values()))}")
    print(f"{'=' * 60}")

    grouped: Dict[str, List[Tuple[str, int]]] = {category: [] for category in rules.CATEGORIES}
    for card_name, copies in deck.items():
        if card_name in rules.BASIC_LAND_NAMES:
            grouped["lands"].append((card_name, copies))
            continue
        matches = df[df["Name"].str.lower() == card_name.lower()]
        if matches.empty:
            grouped["lands"].append((card_name, copies))
            continue
        grouped[rules.classify_card(matches.iloc[0])].append((card_name, copies))

    for category in rules.CATEGORIES:
        entries = grouped[category]
        if not entries:
            continue
        total = sum(copies for _, copies in entries)
        print(f"\n{category.upper()} ({total}):")
        for card_name, copies in sorted(entries):
            print(f"  {copies}x {card_name}")

    print(f"\nMANA CURVE:")
    curve = deck_info.get("curve", {})
    cmc_keys = [key for key in curve if key.startswith("CMC")]
    for cmc in sorted(cmc_keys, key=lambda key: float(key.split()[1])):
        print(f"  {cmc}: {curve[cmc]}")
    print(f"  Total Non-Land: {curve.get('Total Non-Land', 0)}")


def export_deck_to_csv(deck: Dict[str, int], deck_info: Dict, df: pd.DataFrame,
                       output_file: str = "deck_export.csv") -> None:
    """Export a ``{card name: copies}`` deck to a CSV file."""
    deck_data = []

    for card_name, count in deck.items():
        matches = df[df["Name"].str.lower() == card_name.lower()]
        if not matches.empty:
            row = matches.iloc[0]
            deck_data.append(
                {
                    "Name": row["Name"],
                    "Quantity": count,
                    "Mana Cost": _clean(row.get("mana_cost")),
                    "Type": _clean(row.get("type_line")),
                    "CMC": _clean(row.get("cmc")),
                    "Colors": _clean(row.get("colors")),
                    "Rarity": _clean(row.get("rarity")),
                    "Set": _clean(row.get("set_name")),
                    "Oracle Text": _clean(row.get("oracle_text")).replace("\n", " "),
                    "Power": _clean(row.get("power")),
                    "Toughness": _clean(row.get("toughness")),
                    "Category": rules.classify_card(row),
                }
            )
        else:
            # Basic lands are often not in the collection export.
            deck_data.append(
                {
                    "Name": card_name,
                    "Quantity": count,
                    "Mana Cost": "",
                    "Type": "Basic Land",
                    "CMC": "0",
                    "Colors": "",
                    "Rarity": "Common",
                    "Set": "",
                    "Oracle Text": "",
                    "Power": "",
                    "Toughness": "",
                    "Category": "lands",
                }
            )

    category_order = {category: index for index, category in enumerate(rules.CATEGORIES)}
    deck_data.sort(key=lambda entry: (category_order.get(entry["Category"], 99), entry["Name"]))

    try:
        with open(output_file, "w", newline="", encoding="utf-8") as csvfile:
            fieldnames = [
                "Name", "Quantity", "Mana Cost", "Type", "CMC", "Colors",
                "Rarity", "Set", "Oracle Text", "Power", "Toughness", "Category",
            ]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(deck_data)
        logger.info(f"Deck exported to {output_file}")
        print(f"Deck exported to {output_file}")
    except Exception as exc:
        logger.error(f"Failed to export deck to CSV: {exc}")
        print(f"Failed to export deck to CSV: {exc}")


# --------------------------------------------------------------------------
# Suggestions and synergies
# --------------------------------------------------------------------------

def suggest_complements(seed_names: List[str], df: pd.DataFrame, n: int = 8,
                        model: str = DEFAULT_MODEL, temperature: float = 0.7) -> List[str]:
    """Suggest cards that complement the seed cards, within their colour identity."""
    seeds = []
    for name in seed_names:
        matches = df[df["Name"].str.lower() == str(name).lower()]
        if matches.empty:
            logger.warning(f"Card not found in collection: {name}")
            continue
        row = matches.iloc[0]
        description = f"{row['Name']}"
        mana_cost = _clean(row.get("mana_cost"))
        type_line = _clean(row.get("type_line"))
        if mana_cost:
            description += f" ({mana_cost})"
        if type_line:
            description += f" — {type_line}"
        description += f": {_clean(row.get('oracle_text'))}"
        seeds.append(description)

    if not seeds:
        logger.error("No valid seed cards found in collection")
        return []

    # Candidate pool follows the seeds' colours (previously hard-coded to White).
    colors = seed_colors(seed_names, df)
    pool = rules.filter_by_identity(df, colors) if colors else df
    if "type_line" in pool.columns:
        spell_like = (
            pool["type_line"].str.contains("Creature", case=False, na=False, regex=False)
            | pool["type_line"].str.contains("Instant", case=False, na=False, regex=False)
            | pool["type_line"].str.contains("Sorcery", case=False, na=False, regex=False)
            | pool["type_line"].str.contains("Enchantment", case=False, na=False, regex=False)
            | pool["type_line"].str.contains("Artifact", case=False, na=False, regex=False)
            | pool["type_line"].str.contains("Planeswalker", case=False, na=False, regex=False)
        )
        pool = pool[spell_like]
    seed_lower = {str(name).lower() for name in seed_names}
    pool = pool[~pool["Name"].str.lower().isin(seed_lower)]

    candidates = rules.rank_candidates(pool, limit=CANDIDATE_LIMIT)

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert Magic: the Gathering deck-builder. Given a partial decklist "
                "or a list of seed cards, you will suggest cards that synergize with them to "
                "form a coherent strategy. IMPORTANT: You must ONLY suggest cards from the "
                "provided list of available cards."
            ),
        },
        {
            "role": "user",
            "content": (
                "I'm building around these cards:\n"
                + "\n".join(f"• {seed}" for seed in seeds)
                + f"\n\nAvailable cards in my collection:\n{_candidate_lines(candidates)}\n\n"
                + f"Suggest {n} cards from the available list that complement the seed cards. "
                + "For each suggestion, provide:\n"
                + "1. The exact card name (must match one from the available list)\n"
                + "2. A brief one-sentence rationale explaining why it works well with the seed cards\n\n"
                + "Format your response as a numbered list with each card name followed by a dash "
                + "and the rationale."
            ),
        },
    ]

    try:
        response = chat_prompt(messages, model=model, temperature=temperature)
        logger.info("Received suggestions from LLM")
        suggestions = parse_card_suggestions(response)
        logger.info(f"Parsed {len(suggestions)} card suggestions")
        return suggestions
    except Exception as exc:
        logger.error(f"Failed to get suggestions: {exc}")
        return []


def _synergy_pool(df: pd.DataFrame) -> pd.DataFrame:
    if "type_line" not in df.columns:
        return df
    return df[
        df["type_line"].str.contains("Creature", case=False, na=False, regex=False)
        | df["type_line"].str.contains("Instant", case=False, na=False, regex=False)
        | df["type_line"].str.contains("Sorcery", case=False, na=False, regex=False)
        | df["type_line"].str.contains("Enchantment", case=False, na=False, regex=False)
    ]


def find_synergistic_pairs(df: pd.DataFrame, n_pairs: int = 5, model: str = DEFAULT_MODEL,
                           temperature: float = 0.7) -> List[tuple]:
    """Find synergistic card pairs using the LLM over a ranked shortlist."""
    candidates = rules.rank_candidates(_synergy_pool(df), limit=100)

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert Magic: the Gathering deck-builder. You will find synergistic "
                "card pairs that work exceptionally well together. Look for cards that have "
                "strong interactions, combo potential, or synergistic abilities. IMPORTANT: You "
                "must ONLY suggest cards from the provided list."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Available cards in my collection:\n{_candidate_lines(candidates, show_colors=True)}\n\n"
                f"Find {n_pairs} synergistic card pairs from the available list. "
                f"For each pair, provide:\n"
                f"1. The exact card names (must match ones from the available list)\n"
                f"2. A brief explanation of how they synergize together\n\n"
                f"Format your response as a numbered list with each pair followed by the synergy "
                f"explanation. Example format:\n"
                f"1. Card A + Card B - Explanation of synergy\n"
                f"2. Card C + Card D - Explanation of synergy"
            ),
        },
    ]

    try:
        response = chat_prompt(messages, model=model, temperature=temperature)
        logger.info("Received synergistic pairs from LLM")
        pairs = parse_card_pairs(response)
        logger.info(f"Parsed {len(pairs)} card pairs")
        return pairs
    except Exception as exc:
        logger.error(f"Failed to get synergistic pairs: {exc}")
        return []


def find_synergistic_triplets(df: pd.DataFrame, n_triplets: int = 3, model: str = DEFAULT_MODEL,
                              temperature: float = 0.7) -> List[tuple]:
    """Find synergistic card triplets using the LLM over a ranked shortlist."""
    candidates = rules.rank_candidates(_synergy_pool(df), limit=100)

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert Magic: the Gathering deck-builder. You will find synergistic "
                "card triplets that work exceptionally well together. Look for three cards that "
                "form a powerful combination, combo, or synergistic engine. IMPORTANT: You must "
                "ONLY suggest cards from the provided list."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Available cards in my collection:\n{_candidate_lines(candidates, show_colors=True)}\n\n"
                f"Find {n_triplets} synergistic card triplets from the available list. "
                f"For each triplet, provide:\n"
                f"1. The exact card names (must match ones from the available list)\n"
                f"2. A brief explanation of how they synergize together\n\n"
                f"Format your response as a numbered list with each triplet followed by the synergy "
                f"explanation. Example format:\n"
                f"1. Card A + Card B + Card C - Explanation of synergy\n"
                f"2. Card D + Card E + Card F - Explanation of synergy"
            ),
        },
    ]

    try:
        response = chat_prompt(messages, model=model, temperature=temperature)
        logger.info("Received synergistic triplets from LLM")
        triplets = parse_card_triplets(response)
        logger.info(f"Parsed {len(triplets)} card triplets")
        return triplets
    except Exception as exc:
        logger.error(f"Failed to get synergistic triplets: {exc}")
        return []


# --------------------------------------------------------------------------
# Collection filtering and card details
# --------------------------------------------------------------------------

def filter_by_collection(names: List[str], df: pd.DataFrame) -> List[str]:
    """Filter card names to only those in the collection (exact case restored)."""
    lookup = {str(name).lower(): str(name) for name in df["Name"].dropna().unique()}
    filtered = []
    for name in names:
        exact = lookup.get(str(name).lower())
        if exact is not None:
            filtered.append(exact)
        else:
            logger.warning(f"Card not in collection: {name}")
    return filtered


def filter_pairs_by_collection(pairs: List[tuple], df: pd.DataFrame) -> List[tuple]:
    """Filter pairs to those where both cards are in the collection."""
    lookup = {str(name).lower(): str(name) for name in df["Name"].dropna().unique()}
    filtered = []
    for pair, explanation in pairs:
        if len(pair) != 2:
            continue
        first, second = pair
        if str(first).lower() in lookup and str(second).lower() in lookup:
            filtered.append(([lookup[str(first).lower()], lookup[str(second).lower()]], explanation))
        else:
            logger.warning(f"Pair not fully in collection: {first} + {second}")
    return filtered


def filter_triplets_by_collection(triplets: List[tuple], df: pd.DataFrame) -> List[tuple]:
    """Filter triplets to those where all three cards are in the collection."""
    lookup = {str(name).lower(): str(name) for name in df["Name"].dropna().unique()}
    filtered = []
    for triplet, explanation in triplets:
        if len(triplet) != 3:
            continue
        lowered = [str(name).lower() for name in triplet]
        if all(name in lookup for name in lowered):
            filtered.append(([lookup[name] for name in lowered], explanation))
        else:
            logger.warning(f"Triplet not fully in collection: {' + '.join(triplet)}")
    return filtered


def get_card_details(card_name: str, df: pd.DataFrame) -> Optional[Dict]:
    """Get detailed information about a card, or None if not found."""
    matches = df[df["Name"].str.lower() == str(card_name).lower()]
    if matches.empty:
        return None
    row = matches.iloc[0]
    return {
        "name": row["Name"],
        "mana_cost": _clean(row.get("mana_cost")),
        "type_line": _clean(row.get("type_line")),
        "oracle_text": _clean(row.get("oracle_text")),
        "power": _clean(row.get("power")),
        "toughness": _clean(row.get("toughness")),
        "cmc": _clean(row.get("cmc")),
        "colors": _clean(row.get("colors")),
        "rarity": _clean(row.get("rarity")),
        "set_name": _clean(row.get("set_name")),
        "quantity": row.get("Quantity", 1),
    }


def print_card_details(card_name: str, df: pd.DataFrame) -> None:
    """Print formatted card details."""
    details = get_card_details(card_name, df)
    if not details:
        print(f"Card not found: {card_name}")
        return

    print(f"\n{details['name']}")
    print(f"Mana Cost: {details['mana_cost']}")
    print(f"Type: {details['type_line']}")
    print(f"CMC: {details['cmc']}")
    print(f"Colors: {details['colors']}")
    print(f"Rarity: {details['rarity']}")
    print(f"Set: {details['set_name']}")
    print(f"Quantity: {details['quantity']}")
    print(f"Text: {details['oracle_text']}")
    if details["power"] and details["toughness"]:
        print(f"Power/Toughness: {details['power']}/{details['toughness']}")


def counts_from_names(names: List[str]) -> Dict[str, int]:
    """Turn a list of card names into a ``{name: copies}`` mapping."""
    counts: Dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    return counts


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(
        description="MTG Deck Builder - Suggest complementary cards, find synergies, and build complete decks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python deck_builder.py --seeds "Paladin Class" "Kitesail Cleric" --count 10
  python deck_builder.py --pairs 5 --details
  python deck_builder.py --triplets 3 -v --openai-temperature 0.8
  python deck_builder.py --build-deck W U --details
  python deck_builder.py --build-deck R G -v
  python deck_builder.py --build-deck W U --export-csv my_deck.csv
  python deck_builder.py --seeds "Paladin Class" --export-csv suggestions.csv
      """,
    )
    parser.add_argument("--seeds", "-s", nargs="+", help="Seed card names to build around")
    parser.add_argument("--count", "-c", type=int, default=8, help="Number of suggestions to request (default: 8)")
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION,
                        help=f"Path to enriched collection CSV (default: {DEFAULT_COLLECTION})")
    parser.add_argument("--details", "-d", action="store_true", help="Show detailed information")
    parser.add_argument("--pairs", "-p", type=int, metavar="N", help="Find N synergistic card pairs")
    parser.add_argument("--triplets", "-t", type=int, metavar="N", help="Find N synergistic card triplets")
    parser.add_argument("--build-deck", "-b", nargs="+", metavar="COLORS",
                        help="Build a complete 60-card deck for specified colors (e.g., W U)")
    parser.add_argument("--export-csv", "-e", type=str, metavar="FILE", help="Export to a CSV file")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose (DEBUG) logging")
    parser.add_argument("--openai-model", default=DEFAULT_MODEL, help=f"OpenAI model to use (default: {DEFAULT_MODEL})")
    parser.add_argument("--openai-temperature", type=float, default=0.7, help="OpenAI temperature (default: 0.7)")

    args = parser.parse_args()

    log_level = "DEBUG" if args.verbose else "INFO"
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%d-%m %H:%M",
    )

    if not args.seeds and not args.pairs and not args.triplets and not args.build_deck:
        parser.error("Must specify either --seeds, --pairs, --triplets, or --build-deck")

    try:
        df = load_collection(args.collection)

        if args.seeds:
            logger.info(f"Getting {args.count} suggestions for seed cards: {args.seeds}")
            raw_suggestions = suggest_complements(
                args.seeds, df, args.count, args.openai_model, args.openai_temperature
            )
            if not raw_suggestions:
                print("No suggestions received from LLM")
                return

            final_suggestions = filter_by_collection(raw_suggestions, df)
            if not final_suggestions:
                print("None of the suggested cards are in your collection")
                return

            print(f"\nSuggested complementary cards for {', '.join(args.seeds)}:")
            print("=" * 60)
            for index, card_name in enumerate(final_suggestions, 1):
                if args.details:
                    print_card_details(card_name, df)
                else:
                    print(f"{index}. {card_name}")
            print(f"\nFound {len(final_suggestions)} cards in your collection")

            if args.export_csv:
                info = {
                    "archetype": f"Suggestions for {', '.join(args.seeds)}",
                    "colors": [],
                    "strategy": {},
                    "curve": {},
                    "total_cards": len(final_suggestions),
                }
                export_deck_to_csv(counts_from_names(final_suggestions), info, df, args.export_csv)

        elif args.pairs:
            logger.info(f"Finding {args.pairs} synergistic card pairs")
            raw_pairs = find_synergistic_pairs(df, args.pairs, args.openai_model, args.openai_temperature)
            if not raw_pairs:
                print("No synergistic pairs found")
                return

            final_pairs = filter_pairs_by_collection(raw_pairs, df)
            if not final_pairs:
                print("None of the suggested pairs are fully in your collection")
                return

            print("\nSynergistic card pairs found:")
            print("=" * 60)
            for index, (pair, explanation) in enumerate(final_pairs, 1):
                print(f"{index}. {pair[0]} + {pair[1]}")
                print(f"   Synergy: {explanation}")
                if args.details:
                    for card_name in pair:
                        details = get_card_details(card_name, df)
                        if details:
                            print(f"   {card_name} ({details['mana_cost']}) [{details['colors']}]")
                            print(f"      Type: {details['type_line']}")
                            print(f"      Text: {details['oracle_text']}")
                print()
            print(f"\nFound {len(final_pairs)} synergistic pairs in your collection")

            if args.export_csv:
                info = {
                    "archetype": f"Synergistic Pairs ({args.pairs})",
                    "colors": [],
                    "strategy": {},
                    "curve": {},
                    "total_cards": len(final_pairs) * 2,
                }
                flattened = [name for pair, _ in final_pairs for name in pair]
                export_deck_to_csv(counts_from_names(flattened), info, df, args.export_csv)

        elif args.triplets:
            logger.info(f"Finding {args.triplets} synergistic card triplets")
            raw_triplets = find_synergistic_triplets(df, args.triplets, args.openai_model, args.openai_temperature)
            if not raw_triplets:
                print("No synergistic triplets found")
                return

            final_triplets = filter_triplets_by_collection(raw_triplets, df)
            if not final_triplets:
                print("None of the suggested triplets are fully in your collection")
                return

            print("\nSynergistic card triplets found:")
            print("=" * 60)
            for index, (triplet, explanation) in enumerate(final_triplets, 1):
                print(f"{index}. {' + '.join(triplet)}")
                print(f"   Synergy: {explanation}")
                if args.details:
                    for card_name in triplet:
                        details = get_card_details(card_name, df)
                        if details:
                            print(f"   {card_name} ({details['mana_cost']}) [{details['colors']}]")
                            print(f"      Type: {details['type_line']}")
                            print(f"      Text: {details['oracle_text']}")
                print()
            print(f"\nFound {len(final_triplets)} synergistic triplets in your collection")

            if args.export_csv:
                info = {
                    "archetype": f"Synergistic Triplets ({args.triplets})",
                    "colors": [],
                    "strategy": {},
                    "curve": {},
                    "total_cards": len(final_triplets) * 3,
                }
                flattened = [name for triplet, _ in final_triplets for name in triplet]
                export_deck_to_csv(counts_from_names(flattened), info, df, args.export_csv)

        elif args.build_deck:
            colors = [color.upper() for color in args.build_deck]
            logger.info(f"Building deck for colors: {colors}")

            invalid_colors = [color for color in colors if color not in VALID_COLORS]
            if invalid_colors:
                print(f"Invalid colors: {invalid_colors}. Valid colors are: {', '.join(VALID_COLORS)}")
                return

            deck, deck_info = build_deck(colors, df, args.openai_model, args.openai_temperature)
            if not deck:
                print("Failed to build deck")
                return

            print_deck(deck, deck_info, df)

            if args.export_csv:
                export_deck_to_csv(deck, deck_info, df, args.export_csv)

            if args.details:
                print("\nDECK ANALYSIS:")
                print(f"Archetype: {deck_info['archetype']}")
                print(f"Strategy: {deck_info['strategy']}")
                print(f"Total Cards: {deck_info['total_cards']}")
                if deck_info["shortfall"]:
                    print(f"WARNING: Deck is {deck_info['shortfall']} cards short of 60")

    except Exception as exc:
        logger.error(f"Error: {exc}")
        print(f"Error: {exc}")


if __name__ == "__main__":
    main()
