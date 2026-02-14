#!/usr/bin/env python3
"""Train a DGAN (DoppelGANger) model on time series data.

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/quick_demo.yaml --demo
    python scripts/train.py --features data/features.npy --attributes data/attributes.npy
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.config import DGANConfig, Normalization
from src.training.dgan import DGAN
from src.utils.structures import ProgressInfo

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _progress(info: ProgressInfo) -> None:
    """Print progress on the same line."""
    pct = info.frac_completed * 100
    print(
        f"\r  Epoch {info.epoch + 1}/{info.total_epochs}  "
        f"Batch {info.batch + 1}/{info.total_batches}  "
        f"({pct:5.1f}%)",
        end="", flush=True,
    )


def _generate_demo_data(
    n_examples: int = 10000,
    seq_len: int = 20,
    n_features: int = 2,
    n_attributes: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Create synthetic sinusoidal data for demonstration purposes."""
    logger.info(
        "Generating demo data: %d examples, seq_len=%d, features=%d, attributes=%d",
        n_examples, seq_len, n_features, n_attributes,
    )
    rng = np.random.default_rng(42)
    attributes = rng.random((n_examples, n_attributes)).astype(np.float32)

    t = np.linspace(0, 2 * np.pi, seq_len)
    features = np.zeros((n_examples, seq_len, n_features), dtype=np.float32)
    for i in range(n_examples):
        freq = 1.0 + attributes[i, 0] * 3.0
        amp = 0.5 + attributes[i, 1] * 1.5
        phase = attributes[i, 2] * 2 * np.pi
        for f in range(n_features):
            features[i, :, f] = amp * np.sin(freq * t + phase + f * np.pi / 4)
            features[i, :, f] += rng.normal(0, 0.05, seq_len)

    return features, attributes


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default="config/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--features", type=str, default=None,
        help="Path to features .npy file (3-d: examples x seq_len x features).",
    )
    parser.add_argument(
        "--attributes", type=str, default=None,
        help="Path to attributes .npy file (2-d: examples x attributes).",
    )
    parser.add_argument(
        "--output", "-o", type=str, default="outputs/model.pt",
        help="Path to save the trained model.",
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Use built-in demo data (random sinusoids) instead of loading files.",
    )
    args = parser.parse_args()

    # ---- Load config ----
    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        logger.info("Loaded config from %s", config_path)
    else:
        logger.warning("Config file %s not found — using defaults", config_path)
        cfg = {}

    # Map normalization string → enum
    norm_str = cfg.pop("normalization", "ZERO_ONE")
    norm = Normalization.ZERO_ONE if norm_str == "ZERO_ONE" else Normalization.MINUSONE_ONE

    # Pop generation-only keys that are not part of DGANConfig
    cfg.pop("num_examples", None)

    config = DGANConfig(
        max_sequence_len=cfg.pop("max_sequence_len", 20),
        sample_len=cfg.pop("sample_len", 5),
        normalization=norm,
        **cfg,
    )

    # ---- Load or generate data ----
    if args.demo:
        features, attributes = _generate_demo_data(
            seq_len=config.max_sequence_len,
        )
    elif args.features is not None:
        features = np.load(args.features)
        logger.info("Loaded features: shape=%s", features.shape)
        attributes = None
        if args.attributes is not None:
            attributes = np.load(args.attributes)
            logger.info("Loaded attributes: shape=%s", attributes.shape)
    else:
        logger.info("No data specified — running with built-in demo data")
        features, attributes = _generate_demo_data(
            seq_len=config.max_sequence_len,
        )

    # ---- Train ----
    model = DGAN(config)
    model.train_numpy(
        features=features,
        attributes=attributes,
        progress_callback=_progress,
    )
    print()  # newline after progress bar

    # ---- Save ----
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output_path))
    logger.info("Training complete. Model saved to %s", output_path)


if __name__ == "__main__":
    main()
