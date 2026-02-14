"""Model architecture and configuration for DGAN."""

from src.models.config import DGANConfig, Normalization, OutputType, DfStyle
from src.models.networks import Generator, Discriminator

__all__ = [
    "DGANConfig",
    "Normalization",
    "OutputType",
    "DfStyle",
    "Generator",
    "Discriminator",
]
