# DGAN Time Series Generation

> Train a DoppelGANger (DGAN) generative adversarial network on multivariate time series data and generate synthetic sequences that preserve temporal correlations and attribute distributions.

## Overview

### What is this?

This project provides a complete workflow for generating realistic synthetic time series data using the DoppelGANger (DGAN) model. Given a dataset of multivariate time series — each potentially paired with fixed per-example attributes — the model learns temporal patterns and statistical distributions, then produces new synthetic sequences that are statistically similar to the originals.

### Why use this?

Real time series data is often sensitive, scarce, or expensive to collect. Synthetic data lets you:

- **Augment small datasets** — increase training set size for downstream ML tasks.
- **Share data safely** — generate privacy-preserving alternatives to sensitive records (medical, financial, network traffic).
- **Stress-test systems** — produce realistic edge cases and high-volume data for load or integration testing.

Without this workflow you would need to manually design statistical models or write complex simulation code for each new dataset.

### When to use this?

Use this workflow when you have multivariate time series data (with optional fixed attributes per series) and need synthetic sequences that exhibit the same temporal dynamics.

**Example use cases:**

- Generating synthetic sensor readings for IoT device testing
- Creating realistic financial time series (OHLC prices, transaction volumes)
- Producing synthetic network traffic data for security research
- Augmenting clinical trial time series for ML model training

---

## Quick Start

### Prerequisites

- Python 3.9+
- (Optional) CUDA-capable GPU for faster training

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-gretelai-gretel-synthetics-dgan-timeseries-generation.git
cd workflow-gretelai-gretel-synthetics-dgan-timeseries-generation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train on built-in demo data (random sinusoidal time series)
python scripts/train.py --config config/quick_demo.yaml --demo

# Generate 1000 synthetic examples from the trained model
python scripts/generate.py --model outputs/model.pt --num-examples 1000
```

---

## Project Structure

```
workflow-gretelai-gretel-synthetics-dgan-timeseries-generation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Full-training configuration
│   └── quick_demo.yaml           # Fast demo configuration (few epochs)
├── src/
│   ├── data/
│   │   ├── dataset.py            # Data loading, NaN handling, validation
│   │   └── transformations.py    # Encode / decode between original and internal formats
│   ├── models/
│   │   ├── config.py             # DGANConfig dataclass and enumerations
│   │   └── networks.py           # Generator and Discriminator PyTorch modules
│   ├── training/
│   │   └── dgan.py               # DGAN class: train, generate, save/load
│   └── utils/
│       ├── errors.py             # Custom exception classes
│       └── structures.py         # ProgressInfo dataclass
├── scripts/
│   ├── train.py                  # Training entry point
│   ├── generate.py               # Generation entry point
│   └── evaluate.py               # Basic synthetic-vs-real comparison
└── tests/
    └── test_config.py            # Configuration unit tests
```

**Why this structure?** DGAN is an ML training workflow with distinct concerns: data preprocessing, model architecture, training loop, and generation. The `src/` directory separates these into `data/`, `models/`, `training/`, and `utils/`, following standard ML project conventions. The `scripts/` directory provides clear entry points so users can train, generate, and evaluate without writing Python code.

---

## Configuration

All hyper-parameters are specified in a YAML file. The two key required parameters are:

| Parameter | Description | Default |
|-----------|-------------|---------|
| `max_sequence_len` | Length of each time series (all sequences padded/truncated to this) | *required* |
| `sample_len` | Time steps generated per LSTM cell (must divide `max_sequence_len`) | *required* |
| `epochs` | Number of training epochs | `400` |
| `batch_size` | Mini-batch size for training and generation | `1024` |
| `normalization` | `ZERO_ONE` (sigmoid) or `MINUSONE_ONE` (tanh) | `ZERO_ONE` |
| `apply_feature_scaling` | Scale continuous features to the normalisation range | `true` |
| `apply_example_scaling` | Add per-example midpoint/half-range as generated attributes | `true` |
| `use_attribute_discriminator` | Train a separate attribute discriminator | `true` |
| `gradient_penalty_coef` | WGAN-GP penalty weight | `10.0` |
| `cuda` | Use GPU if available | `true` |
| `mixed_precision_training` | Enable AMP for faster training | `false` |
| `num_examples` | Number of examples to generate (used by generate script) | `1000` |

See `config/default.yaml` for the full parameter list with comments.

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare your data

Data can be provided as:

- **NumPy arrays**: a 3-d features array `(n_examples, seq_len, n_features)` and an optional 2-d attributes array `(n_examples, n_attributes)`, saved as `.npy` files.
- **Demo mode**: use `--demo` to train on built-in synthetic sinusoidal data.

```bash
# Save your data as .npy files
python -c "
import numpy as np
features = np.random.rand(5000, 20, 3).astype('float32')
attributes = np.random.rand(5000, 2).astype('float32')
np.save('data/features.npy', features)
np.save('data/attributes.npy', attributes)
"
```

#### 2. Configure the model

Edit `config/default.yaml` or create a new YAML file. The most important settings are `max_sequence_len` and `sample_len` — make sure `max_sequence_len` matches your data and `sample_len` evenly divides it.

#### 3. Train

```bash
python scripts/train.py \
    --config config/default.yaml \
    --features data/features.npy \
    --attributes data/attributes.npy \
    --output outputs/model.pt
```

Training progress is printed inline showing epoch, batch, and completion percentage.

#### 4. Generate synthetic data

```bash
python scripts/generate.py \
    --model outputs/model.pt \
    --num-examples 5000 \
    --output-dir outputs/
```

This produces `outputs/synthetic_features.npy` and (if applicable) `outputs/synthetic_attributes.npy`.

#### 5. Evaluate quality

```bash
python scripts/evaluate.py \
    --real-features data/features.npy \
    --synthetic-features outputs/synthetic_features.npy
```

Prints a per-feature comparison of mean, std, min, and max between real and synthetic data.

### Advanced Options

```bash
# Force CPU inference
python scripts/generate.py --model outputs/model.pt -n 100 --cpu

# See all options
python scripts/train.py --help
python scripts/generate.py --help
python scripts/evaluate.py --help
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/
```

### Code Style

The project follows standard Python conventions with type hints throughout. Run `flake8` for linting:

```bash
pip install flake8
flake8 src/ scripts/ --max-line-length 120
```

---

## References

- [DoppelGANger paper (Lin et al., 2019)](https://arxiv.org/abs/1909.13403) — the original model architecture
- [gretel-synthetics](https://github.com/gretelai/gretel-synthetics) — reference implementation by Gretel.ai
- [gretel-synthetics documentation](https://gretel-synthetics.readthedocs.io/en/stable/)

---

## License

This project is provided under the [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0), consistent with the original gretel-synthetics repository.
