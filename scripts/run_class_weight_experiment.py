"""Compare unweighted and balanced classifiers using training-only validation."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from malicious_url_detector.models.class_weighting import (  # noqa: E402
    run_class_weight_experiment,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare class_weight=None and class_weight='balanced' for Logistic Regression "
            "and Random Forest using validation subsets drawn only from outer training data."
        )
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "splits",
        help="Directory containing the prepared outer train/test split scenarios.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "model_training" / "class_weight_experiment",
        help="Directory for training-only validation metrics and summary.",
    )
    parser.add_argument("--validation-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--rf-n-estimators", type=int, default=100)
    parser.add_argument("--rf-max-depth", type=int, default=20)
    parser.add_argument("--rf-min-samples-leaf", type=int, default=2)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    try:
        run_class_weight_experiment(
            splits_dir=args.splits_dir,
            results_dir=args.results_dir,
            validation_size=args.validation_size,
            random_state=args.random_state,
            rf_n_estimators=args.rf_n_estimators,
            rf_max_depth=args.rf_max_depth,
            rf_min_samples_leaf=args.rf_min_samples_leaf,
        )
    except Exception as exc:  # noqa: BLE001 - report clear CLI failure to user
        logging.error("Class-weight experiment failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
