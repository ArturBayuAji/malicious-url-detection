"""Run URL feature extraction from the repository root."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from malicious_url_detector.features.url_features import run_feature_extraction  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract numeric URL features from the cleaned dataset."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/malicious_urls_cleaned.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/url_features.csv"),
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/processed/feature_extraction_summary.json"),
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    run_feature_extraction(
        input_path=args.input,
        output_path=args.output,
        summary_path=args.summary,
    )


if __name__ == "__main__":
    main()
