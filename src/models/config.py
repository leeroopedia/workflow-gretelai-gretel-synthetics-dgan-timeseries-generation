"""Configuration dataclasses and enumerations for DGAN.

This module contains:
- ``OutputType`` — whether a variable is discrete or continuous.
- ``Normalization`` — the target range for continuous scaling.
- ``DGANConfig`` — all hyper-parameters for training a DGAN model.
- ``DfStyle`` — wide vs. long DataFrame formats.
"""

from dataclasses import asdict, dataclass
from enum import Enum


class OutputType(Enum):
    """Supported variable types.

    Determines internal representation and the output activation in the
    generator network.
    """

    DISCRETE = 0
    CONTINUOUS = 1


class Normalization(Enum):
    """Normalization range for continuous variables.

    ZERO_ONE  → sigmoid activation → values in [0, 1]
    MINUSONE_ONE → tanh activation → values in [-1, 1]
    """

    ZERO_ONE = 0
    MINUSONE_ONE = 1


@dataclass
class DGANConfig:
    """Configuration for training a DGAN (DoppelGANger) model.

    Required fields:
        max_sequence_len: Length of time series sequences.  All training and
            generated data will have this length.
        sample_len: Number of time steps produced by each LSTM cell.  Must
            evenly divide ``max_sequence_len``.

    Architecture:
        attribute_noise_dim: Noise vector length for attribute generation.
        feature_noise_dim: Noise vector length for feature generation.
        attribute_num_layers: MLP layers in the attribute generator.
        attribute_num_units: Units per MLP layer in the attribute generator.
        feature_num_layers: LSTM layers in the feature generator.
        feature_num_units: Units per LSTM layer in the feature generator.
        use_attribute_discriminator: Train a separate discriminator on
            attributes to improve attribute distribution matching.

    Data transformation:
        normalization: Default range for continuous variables.
        apply_feature_scaling: Scale each continuous variable to the
            normalisation range before training and invert during generation.
        apply_example_scaling: Compute per-example midpoint/half-range and
            add them as extra generated attributes.  Helps when time series
            magnitudes are highly variable across examples.
        binary_encoder_cutoff: Discrete columns with more unique values than
            this threshold use binary encoding instead of one-hot.

    Training:
        batch_size: Examples per mini-batch.
        epochs: Number of full passes over the training data.
        generator_learning_rate / discriminator_learning_rate /
            attribute_discriminator_learning_rate: Adam learning rates.
        generator_beta1 / discriminator_beta1 /
            attribute_discriminator_beta1: Adam beta1 values.
        discriminator_rounds: Discriminator updates per generator update.
        generator_rounds: Generator updates per discriminator update.
        gradient_penalty_coef: Lambda for the WGAN-GP penalty.
        attribute_gradient_penalty_coef: Lambda for the attribute
            discriminator gradient penalty.
        attribute_loss_coef: Weight of the attribute discriminator loss
            relative to the feature discriminator loss.

    Hardware:
        cuda: Use GPU if available.
        mixed_precision_training: Enable AMP for lower memory / faster
            training on compatible hardware.
    """

    # ---- Model structure ----
    max_sequence_len: int
    sample_len: int

    attribute_noise_dim: int = 10
    feature_noise_dim: int = 10
    attribute_num_layers: int = 3
    attribute_num_units: int = 100
    feature_num_layers: int = 1
    feature_num_units: int = 100
    use_attribute_discriminator: bool = True

    # ---- Data transformation ----
    normalization: Normalization = Normalization.ZERO_ONE
    apply_feature_scaling: bool = True
    apply_example_scaling: bool = True
    binary_encoder_cutoff: int = 150

    # ---- Model initialisation ----
    forget_bias: bool = False

    # ---- Loss function ----
    gradient_penalty_coef: float = 10.0
    attribute_gradient_penalty_coef: float = 10.0
    attribute_loss_coef: float = 1.0

    # ---- Training ----
    generator_learning_rate: float = 0.001
    generator_beta1: float = 0.5
    discriminator_learning_rate: float = 0.001
    discriminator_beta1: float = 0.5
    attribute_discriminator_learning_rate: float = 0.001
    attribute_discriminator_beta1: float = 0.5
    batch_size: int = 1024
    epochs: int = 400
    discriminator_rounds: int = 1
    generator_rounds: int = 1

    # ---- Hardware ----
    cuda: bool = True
    mixed_precision_training: bool = False

    def to_dict(self) -> dict:
        """Return a plain dictionary representation of the config."""
        return asdict(self)


class DfStyle(str, Enum):
    """Supported DataFrame layout styles for ``train_dataframe``.

    WIDE — one row per example, time points spread across columns.
    LONG — one row per time point, grouped by an example-id column.
    """

    WIDE = "wide"
    LONG = "long"
