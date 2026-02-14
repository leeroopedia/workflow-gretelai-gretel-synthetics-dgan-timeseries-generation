"""Basic tests for DGANConfig."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.config import DGANConfig, Normalization


def test_config_defaults():
    cfg = DGANConfig(max_sequence_len=20, sample_len=5)
    assert cfg.epochs == 400
    assert cfg.normalization == Normalization.ZERO_ONE
    assert cfg.batch_size == 1024


def test_config_to_dict():
    cfg = DGANConfig(max_sequence_len=20, sample_len=5, epochs=10)
    d = cfg.to_dict()
    assert d["epochs"] == 10
    assert d["max_sequence_len"] == 20
    assert isinstance(d, dict)


def test_sample_len_divisibility():
    # Valid: 20 / 5 = 4
    DGANConfig(max_sequence_len=20, sample_len=5)
    # Valid: 20 / 4 = 5
    DGANConfig(max_sequence_len=20, sample_len=4)
