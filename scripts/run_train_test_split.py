"""Create reproducible train-test split datasets from extracted URL features."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from malicious_url_detector.data.splitting import (  # noqa: E402
    DEFAULT_RANDOM_STATE,
    DEFAULT_SOURCE_ORDER_CUTOFF,
    DEFAULT_TEST_SIZE,
    run_train_test_split,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create stratified-random and source-order holdout splits from "
            "the URL feature dataset."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/url_features.csv"),
        help="Input URL feature CSV (default: data/processed/url_features.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/splits"),
        help="Directory for local split outputs (default: data/processed/splits).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=DEFAULT_TEST_SIZE,
        help=f"Random split test proportion (default: {DEFAULT_TEST_SIZE}).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help=f"Random split seed (default: {DEFAULT_RANDOM_STATE}).",
    )
    parser.add_argument(
        "--source-order-cutoff",
        type=int,
        default=DEFAULT_SOURCE_ORDER_CUTOFF,
        help=(
            "Source-row boundary: earlier rows train, rows at/after boundary "
            f"test (default: {DEFAULT_SOURCE_ORDER_CUTOFF})."
        ),
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    try:
        run_train_test_split(
            input_path=args.input,
            output_dir=args.output_dir,
            test_size=args.test_size,
            random_state=args.random_state,
            source_order_cutoff=args.source_order_cutoff,
        )
    except (FileNotFoundError, ValueError) as exc:
        logging.error("Train-test split failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
