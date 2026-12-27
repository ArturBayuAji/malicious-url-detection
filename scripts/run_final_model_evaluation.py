"""Run final held-out evaluation for validation-selected model candidates."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from malicious_url_detector.models.final_evaluation import (  # noqa: E402
    DEFAULT_RANDOM_STATE,
    DEFAULT_RF_MAX_DEPTH,
    DEFAULT_RF_MIN_SAMPLES_LEAF,
    DEFAULT_RF_N_ESTIMATORS,
    run_final_model_evaluation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select model/threshold candidates using validation metrics, refit on each "
            "complete outer training partition, and evaluate on its held-out test partition."
        )
    )
    parser.add_argument("--splits-dir", type=Path, default=Path("data/processed/splits"))
    parser.add_argument(
        "--validation-metrics",
        type=Path,
        default=Path("data/processed/model_training/threshold_analysis/threshold_metrics.csv"),
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("artifacts/models/final_evaluation"),
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("data/processed/model_training/final_evaluation"),
    )
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--rf-n-estimators", type=int, default=DEFAULT_RF_N_ESTIMATORS)
    parser.add_argument("--rf-max-depth", type=int, default=DEFAULT_RF_MAX_DEPTH)
    parser.add_argument("--rf-min-samples-leaf", type=int, default=DEFAULT_RF_MIN_SAMPLES_LEAF)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    try:
        run_final_model_evaluation(
            splits_dir=args.splits_dir,
            validation_metrics_path=args.validation_metrics,
            model_dir=args.model_dir,
            results_dir=args.results_dir,
            random_state=args.random_state,
            rf_n_estimators=args.rf_n_estimators,
            rf_max_depth=args.rf_max_depth,
            rf_min_samples_leaf=args.rf_min_samples_leaf,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        logging.error("Final model evaluation failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
