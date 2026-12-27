"""CLI for training-only decision-threshold analysis."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from malicious_url_detector.models.threshold_analysis import (  # noqa: E402
    DEFAULT_THRESHOLDS,
    run_threshold_analysis,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate fixed decision thresholds for unweighted and balanced "
            "Logistic Regression and Random Forest using training-only validation data."
        )
    )
    parser.add_argument(
        "--splits-dir", type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "splits",
        help="Directory containing prepared split scenario folders.",
    )
    parser.add_argument(
        "--results-dir", type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "model_training" / "threshold_analysis",
        help="Directory for threshold metrics and summary outputs.",
    )
    parser.add_argument(
        "--threshold-start", type=float, default=0.05,
        help="First threshold in the grid (default: 0.05).",
    )
    parser.add_argument(
        "--threshold-stop", type=float, default=0.95,
        help="Last threshold in the grid (default: 0.95).",
    )
    parser.add_argument(
        "--threshold-step", type=float, default=0.05,
        help="Threshold increment (default: 0.05).",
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
    if args.threshold_step <= 0 or args.threshold_stop < args.threshold_start:
        logging.error("Invalid threshold grid range or step.")
        return 2
    count = int(round((args.threshold_stop - args.threshold_start) / args.threshold_step)) + 1
    thresholds = [round(args.threshold_start + i * args.threshold_step, 10) for i in range(count)]
    try:
        run_threshold_analysis(
            splits_dir=args.splits_dir,
            results_dir=args.results_dir,
            thresholds=thresholds,
            validation_size=args.validation_size,
            random_state=args.random_state,
            rf_n_estimators=args.rf_n_estimators,
            rf_max_depth=args.rf_max_depth,
            rf_min_samples_leaf=args.rf_min_samples_leaf,
        )
    except Exception as exc:  # noqa: BLE001 - concise CLI error reporting
        logging.error("Threshold analysis failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
