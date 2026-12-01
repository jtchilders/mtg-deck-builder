# MTG Deck Builder

Author: J. Taylor Childers with the help of Cursor AI.
A Python tool to enrich ManaBox CSV exports with Scryfall data and build decks using AI suggestions.

## Setup

```bash
# Install runtime dependencies
pip install -r requirements.txt

# Install development dependencies (pytest) if you want to run the tests
pip install -r requirements-dev.txt
```

## Phase 1: Enrich Collection

I have a collection of cards that I had added to my ManaBox collection. I can export the collection as a CSV file, however it doesn't include card details for deck building, but it does uniquely identify each card. So the first step is to use Scryfall to add the card details to the CSV file.

Enrich your ManaBox CSV with card details from Scryfall:

```bash
python enrich_cards.py --input manabox-db.csv --output enriched.csv
```

Cards are looked up in batches of 75 using Scryfall's `POST /cards/collection`
endpoint, so a 1,000-card collection costs roughly 14 requests instead of 1,000.
Only transient errors are retried; a permanently missing card is recorded and
skipped on subsequent runs.

**Options:**
- `-i, --input`: Input ManaBox CSV file (required)
- `-o, --output`: Output enriched CSV file (required)
- `--resume`: Resume from a previous run (progress is also saved on interrupt/failure)
- `--progress-file`: Progress file path (default: `enrichment_progress.json`)
- `--rate-limit`: Delay between batch requests in seconds (default: 0.1)
- `--max-retries`: Attempts for transiently failing batches (default: 3)
- `--batch-size`: Cards per collection request (default: 75, the Scryfall maximum)
- `-v, --verbose`: Debug logging

## Phase 2: Deck Building

The deck builder builds complete 60-card decks using a multi-stage AI approach:

1. **Archetype Selection**: AI suggests viable deck archetypes for your colors
2. **Strategy Planning**: Defines optimal card distribution by category
3. **Category Building**: Selects the best cards for each category (creatures, removal, etc.)
4. **Deck Assembly**: Expands copies, adds non-basic lands and pip-weighted basics
5. **Curve Analysis**: Analyzes and displays the deck's mana curve

The LLM chooses *which* cards to run; `src/deck_rules.py` decides *how many* and
fills the mana base. Assembly is deterministic and enforces the real rules:

- **Colour identity**: only cards castable in the deck's colours are used
- **4-of limit** and **owned quantity**: you can't field more copies than you own
- **60-card total**: unmet category targets are back-filled from the ranked pool
- **Non-basic lands**: dual/utility lands in your collection are used first
- **Pip-weighted basics**: the remaining basic lands follow your colour requirements

### Setup OpenAI API Key

```bash
export OPENAI_API_BASE="https://api.openai.com/v1"
export OPENAI_API_KEY="your-api-key-here"
```

Identical prompts are cached in `.llm_cache.json` so re-runs are free and
reproducible. Set `MTG_DISABLE_LLM_CACHE=1` to bypass the cache, or
`MTG_LLM_CACHE=/path/to/cache.json` to relocate it.

### Explore Collection

Run from the repository root:

```bash
# Show collection stats
python -m src.collection_filter --stats

# Filter by color and type
python -m src.collection_filter --colors W --types Creature --cmc-max 2

# Search by name
python -m src.collection_filter --search "Paladin"
```

`python src/collection_filter.py ...` also works.

### Get AI Suggestions

```bash
# Basic suggestions (candidate pool follows the seed cards' colours)
python deck_builder.py --seeds "Paladin Class" "Kitesail Cleric"

# More suggestions with details
python deck_builder.py --seeds "Speaker of the Heavens" --count 12 --details

# Find synergistic pairs
python deck_builder.py --pairs 5

# Find synergistic triplets
python deck_builder.py --triplets 3

# Build a complete 60-card deck
python deck_builder.py --build-deck W U --details

# Build deck with different colors
python deck_builder.py --build-deck R G -v

# Export deck to CSV
python deck_builder.py --build-deck W U --export-csv my_deck.csv
```

### Analyze a Deck

```bash
python deck_analyzer.py my_deck.csv
python deck_analyzer.py my_deck.csv -o analysis.txt -v
```

## Command Options

**Deck Builder:**
- `--seeds, -s`: Seed card names
- `--count, -c`: Number of suggestions (default: 8)
- `--collection`: Path to the enriched collection CSV (default: `enriched.csv`)
- `--details, -d`: Show detailed card info
- `--pairs, -p`: Find N synergistic pairs
- `--triplets, -t`: Find N synergistic triplets
- `--build-deck, -b`: Build a complete 60-card deck for specified colors
- `--export-csv, -e`: Export deck/suggestions to CSV file
- `--openai-model`, `--openai-temperature`: LLM settings

**Collection Filter:**
- `--colors, -c`: Filter by colors (W, U, B, R, G) using colour identity
- `--types, -t`: Filter by card types
- `--cmc-min/--cmc-max`: Filter by CMC range
- `--search`: Search by card name
- `--stats`: Show collection statistics

## Example Workflow

1. Enrich your collection: `python enrich_cards.py -i manabox-db.csv -o enriched.csv`
2. Explore options: `python -m src.collection_filter --search "Paladin"`
3. Get suggestions: `python deck_builder.py --seeds "Paladin Class" --count 10`
4. Find synergies: `python deck_builder.py --pairs 5 --details`
5. Build complete deck: `python deck_builder.py --build-deck W U --details`
6. Export deck: `python deck_builder.py --build-deck W U --export-csv my_deck.csv`
7. Analyze the result: `python deck_analyzer.py my_deck.csv`

## CSV Export

The deck builder can export decks and suggestions to CSV format for easy import into other tools:

```bash
# Export a complete deck
python deck_builder.py --build-deck W U --export-csv my_deck.csv

# Export card suggestions
python deck_builder.py --seeds "Paladin Class" --export-csv suggestions.csv

# Export synergistic pairs
python deck_builder.py --pairs 5 --export-csv pairs.csv
```

The CSV includes:
- Card details (name, mana cost, type, CMC, colors, rarity, set, oracle text)
- Quantity of each card
- Card categories (creatures, removal, card draw, utility, lands)

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

The tests cover the pure logic (deck rules, parsing, colour identity, mana base)
and never call the network or the LLM.

## Troubleshooting

- **"OpenAI API key not found"**: Set `OPENAI_API_KEY` environment variable
- **"Card not found"**: Check spelling or use collection filter to search
- **Deck is N cards short**: your collection doesn't have enough on-colour cards;
  the assembler fills what it can and reports the shortfall
- **Network errors**: Check internet connection and try again
