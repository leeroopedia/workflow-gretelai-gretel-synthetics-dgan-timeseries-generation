#!/usr/bin/env python3
"""Quick evaluation of synthetic data quality.

Computes basic statistics (mean, std, min, max) on both real and synthetic
features and prints a side-by-side comparison.

Usage:
    python scripts/evaluate.py --real-features data/features.npy \
                               --synthetic-features outputs/synthetic_features.npy
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _summarise(arr: np.ndarray, label: str) -> dict:
    """Compute per-feature statistics on a 3-d array."""
    n_features = arr.shape[2]
    stats = {}
    for f in range(n_features):
        flat = arr[:, :, f].flatten()
        stats[f"feature_{f}"] = {
            "mean": float(np.mean(flat)),
            "std": float(np.std(flat)),
            "min": float(np.min(flat)),
            "max": float(np.max(flat)),
        }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--real-features", type=str, required=True)
    parser.add_argument("--synthetic-features", type=str, required=True)
    parser.add_argument("--real-attributes", type=str, default=None)
    parser.add_argument("--synthetic-attributes", type=str, default=None)
    args = parser.parse_args()

    real = np.load(args.real_features)
    synth = np.load(args.synthetic_features)

    logger.info("Real features shape:      %s", real.shape)
    logger.info("Synthetic features shape:  %s", synth.shape)

    real_stats = _summarise(real, "real")
    synth_stats = _summarise(synth, "synthetic")

    header = f"{'Feature':<14} {'Stat':<6} {'Real':>10} {'Synthetic':>10} {'Diff':>10}"
    print()
    print(header)
    print("-" * len(header))

    for feat_key in sorted(real_stats.keys()):
        for stat in ("mean", "std", "min", "max"):
            r = real_stats[feat_key][stat]
            s = synth_stats.get(feat_key, {}).get(stat, float("nan"))
            diff = s - r
            print(f"{feat_key:<14} {stat:<6} {r:10.4f} {s:10.4f} {diff:+10.4f}")
        print()

    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
