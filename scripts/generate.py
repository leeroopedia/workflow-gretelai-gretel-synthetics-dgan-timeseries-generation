#!/usr/bin/env python3
"""Generate synthetic time series from a trained DGAN model.

Usage:
    python scripts/generate.py --model outputs/model.pt --num-examples 1000
    python scripts/generate.py --model outputs/model.pt -n 500 --output-dir outputs/
    python scripts/generate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.dgan import DGAN

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model", type=str, required=True,
        help="Path to saved DGAN model (.pt file).",
    )
    parser.add_argument(
        "--num-examples", "-n", type=int, default=1000,
        help="Number of synthetic examples to generate.",
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs/",
        help="Directory to write generated .npy files.",
    )
    parser.add_argument(
        "--cpu", action="store_true",
        help="Force CPU inference even if CUDA is available.",
    )
    args = parser.parse_args()

    # ---- Load model ----
    import torch

    load_kwargs = {}
    if args.cpu:
        load_kwargs["map_location"] = torch.device("cpu")

    model = DGAN.load(args.model, **load_kwargs)
    logger.info("Model loaded from %s", args.model)

    # ---- Generate ----
    logger.info("Generating %d synthetic examples ...", args.num_examples)
    attributes, features = model.generate_numpy(args.num_examples)

    # ---- Save ----
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    features_array = np.stack(features, axis=0)
    features_path = out_dir / "synthetic_features.npy"
    np.save(features_path, features_array)
    logger.info("Features saved to %s  (shape=%s)", features_path, features_array.shape)

    if attributes is not None:
        attr_path = out_dir / "synthetic_attributes.npy"
        np.save(attr_path, attributes)
        logger.info("Attributes saved to %s  (shape=%s)", attr_path, attributes.shape)

    logger.info("Generation complete!")


if __name__ == "__main__":
    main()
