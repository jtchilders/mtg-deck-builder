#!/usr/bin/env python3
"""
MTG Card Enrichment Script

Reads a ManaBox CSV export, enriches it with data from the Scryfall API, and
writes an enriched CSV with additional card information.

Features:
- Batched lookups via Scryfall's POST /cards/collection (75 cards per request),
  so a 1000+ card collection costs ~15 requests instead of ~1000
- Retries only transient errors; permanent failures (404/400) are recorded and
  not retried
- Progress tracking with resume capability, saved even on failure/interrupt
- Configurable rate limiting and batch size

Usage:
    python enrich_cards.py --input manabox-db.csv --output enriched.csv
    python enrich_cards.py -i manabox-db.csv -o enriched.csv --resume -v
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.data_ingest import read_manabox_csv, validate_card_data
from src.scryfall_client import BATCH_SIZE, ScryfallClient
from src.transformer import extract_card_fields, get_required_fields


class EnrichmentProgress:
    """Track enrichment progress for resume capability."""

    def __init__(self, progress_file: str, resume: bool = True):
        """
        Args:
            progress_file: Path to the JSON progress file.
            resume: When False, any existing progress file is ignored and the
                run starts from scratch (this is what ``--resume`` controls).
        """
        self.progress_file = progress_file
        self.completed_cards = set()
        if resume:
            self.load_progress()

    def load_progress(self) -> None:
        """Load progress from file if it exists."""
        if Path(self.progress_file).exists():
            try:
                with open(self.progress_file, "r") as handle:
                    data = json.load(handle)
                self.completed_cards = set(data.get("completed_cards", []))
                logging.info(f"Loaded progress: {len(self.completed_cards)} cards already processed")
            except Exception as exc:
                logging.warning(f"Could not load progress file: {exc}")
                self.completed_cards = set()

    def save_progress(self) -> None:
        """Save current progress to file."""
        try:
            with open(self.progress_file, "w") as handle:
                json.dump(
                    {
                        "completed_cards": list(self.completed_cards),
                        "timestamp": time.time(),
                    },
                    handle,
                    indent=2,
                )
        except Exception as exc:
            logging.error(f"Could not save progress: {exc}")

    def mark_completed(self, card_id: str) -> None:
        """Mark a card as completed."""
        self.completed_cards.add(card_id)

    def is_completed(self, card_id: str) -> bool:
        """Check if a card is already completed."""
        return card_id in self.completed_cards


def setup_logging(level: str = "INFO") -> None:
    """Set up logging configuration with console output only."""
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%d-%m %H:%M",
    )
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper()))
    root_logger.handlers.clear()
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)


def _clamp_batch_size(value) -> int:
    """Clamp a user-supplied batch size to Scryfall's supported 1..75 range."""
    try:
        size = int(value)
    except (TypeError, ValueError):
        return BATCH_SIZE
    return max(1, min(size, BATCH_SIZE))


def enrich_card_data(
    df: pd.DataFrame,
    client: ScryfallClient,
    progress: EnrichmentProgress,
    rate_limit: float = 0.1,
    max_retries: int = 3,
    batch_size: int = BATCH_SIZE,
) -> pd.DataFrame:
    """
    Enrich the DataFrame with data from the Scryfall API, in batches.

    Args:
        df: Input DataFrame with card data (must contain 'Scryfall ID').
        client: ScryfallClient instance.
        progress: Progress tracker for resume capability.
        rate_limit: Delay between batch requests in seconds.
        max_retries: Maximum attempts for transiently failing batches.
        batch_size: Number of identifiers per /cards/collection request.

    Returns:
        Enriched DataFrame with additional columns.
    """
    enriched_df = df.copy()

    # Add new columns for enriched data
    for field in get_required_fields():
        enriched_df[field] = ""

    # A card can appear on several rows; keep every row index per id.
    indices_by_id = {}
    rows_without_id = 0
    for index, scryfall_id in zip(df.index, df["Scryfall ID"]):
        if isinstance(scryfall_id, str) and scryfall_id:
            indices_by_id.setdefault(scryfall_id, []).append(index)
        else:
            rows_without_id += 1

    if rows_without_id:
        logging.warning(f"{rows_without_id} row(s) have no Scryfall ID and were skipped")

    pending = []
    skipped_cards = 0
    for scryfall_id in indices_by_id:
        if progress.is_completed(scryfall_id):
            skipped_cards += 1
        else:
            pending.append(scryfall_id)

    if skipped_cards:
        logging.info(f"Skipping {skipped_cards} already processed cards")
    logging.info(
        f"Starting enrichment of {len(pending)} cards in batches of {batch_size}..."
    )

    successful_fetches = 0
    failed_fetches = 0

    def apply_card(scryfall_id: str, card: dict) -> None:
        fields = extract_card_fields(card)
        for index in indices_by_id.get(scryfall_id, []):
            for field, value in fields.items():
                enriched_df.at[index, field] = value

    try:
        chunks = [pending[start:start + batch_size] for start in range(0, len(pending), batch_size)]
        for chunk in tqdm(chunks, desc="Enriching cards"):
            results = client.get_cards_by_ids(chunk)

            # Retry only transient errors; permanent failures are never retried.
            for attempt in range(1, max_retries):
                errored = [sid for sid in chunk if results.get(sid) is not None and results[sid].error]
                if not errored:
                    break
                logging.warning(
                    f"Retrying {len(errored)} cards after transient error "
                    f"(attempt {attempt + 1}/{max_retries})"
                )
                if rate_limit > 0:
                    time.sleep(rate_limit * 2)
                results.update(client.get_cards_by_ids(errored))

            for scryfall_id in chunk:
                result = results.get(scryfall_id)
                if result is not None and result.ok:
                    try:
                        apply_card(scryfall_id, result.card)
                        successful_fetches += 1
                        progress.mark_completed(scryfall_id)
                    except Exception as exc:
                        logging.error(f"Error processing data for {scryfall_id}: {exc}")
                        failed_fetches += 1
                elif result is not None and result.not_found:
                    # Permanent: record it so --resume does not retry forever.
                    failed_fetches += 1
                    progress.mark_completed(scryfall_id)
                    logging.warning(f"Card not found: {scryfall_id}")
                else:
                    failed_fetches += 1
                    logging.warning(f"Failed to fetch data for: {scryfall_id}")

            if successful_fetches and successful_fetches % 100 == 0:
                progress.save_progress()
            if rate_limit > 0:
                time.sleep(rate_limit)
    finally:
        # Always persist progress, including on interrupt or failure.
        progress.save_progress()

    logging.info(
        f"Enrichment complete. Success: {successful_fetches}, "
        f"Failed: {failed_fetches}, Skipped: {skipped_cards}"
    )
    return enriched_df


def main():
    """Main function to run the enrichment process."""
    parser = argparse.ArgumentParser(
        description="Enrich ManaBox CSV with Scryfall data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python enrich_cards.py --input manabox-db.csv --output enriched.csv
  python enrich_cards.py -i manabox-db.csv -o enriched.csv --resume -v
  python enrich_cards.py -i manabox-db.csv -o enriched.csv --rate-limit 0.2 --max-retries 5
      """,
    )

    parser.add_argument("-i", "--input", required=True, help="Input ManaBox CSV file path")
    parser.add_argument("-o", "--output", required=True, help="Output enriched CSV file path")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose (DEBUG) logging")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from the progress file (without this flag a stale progress file is ignored)",
    )
    parser.add_argument(
        "--progress-file",
        default="enrichment_progress.json",
        help="Progress file path (default: enrichment_progress.json)",
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=0.1,
        help="Delay between batch requests in seconds (default: 0.1)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum attempts for transiently failing batches (default: 3)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help=f"Cards per Scryfall collection request (default: {BATCH_SIZE}, clamped to 1..{BATCH_SIZE})",
    )
    parser.add_argument("--openai-model", default="gpt-4o-mini", help="OpenAI model to use (default: gpt-4o-mini)")
    parser.add_argument(
        "--openai-temperature",
        type=float,
        default=0.7,
        help="OpenAI temperature setting (default: 0.7)",
    )

    args = parser.parse_args()

    log_level = "DEBUG" if args.verbose else "INFO"
    setup_logging(log_level)
    logger = logging.getLogger(__name__)

    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Input file not found: {args.input}")
        sys.exit(1)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        logger.info("Reading input CSV file...")
        df = read_manabox_csv(args.input)

        logger.info("Validating card data...")
        validate_card_data(df)

        progress = EnrichmentProgress(args.progress_file, resume=args.resume)

        logger.info("Initializing Scryfall client...")
        with ScryfallClient() as client:
            enriched_df = enrich_card_data(
                df,
                client,
                progress,
                rate_limit=args.rate_limit,
                max_retries=args.max_retries,
                batch_size=_clamp_batch_size(args.batch_size),
            )

            logger.info(f"Writing enriched data to {args.output}...")
            enriched_df.to_csv(args.output, index=False)

            logger.info(f"Successfully created enriched CSV: {args.output}")
            logger.info(f"Original columns: {list(df.columns)}")
            logger.info(f"New columns added: {get_required_fields()}")

            if Path(args.progress_file).exists():
                Path(args.progress_file).unlink()
                logger.info("Progress file cleaned up")

    except KeyboardInterrupt:
        logger.info("Process interrupted by user")
        logger.info("Progress has been saved. Use --resume to continue later.")
        sys.exit(1)
    except Exception as exc:
        logger.error(f"Error during enrichment: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
