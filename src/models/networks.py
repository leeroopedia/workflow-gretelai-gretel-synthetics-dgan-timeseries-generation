"""PyTorch modules for the DGAN generator and discriminator networks.

The generator has three sub-networks:
  1. An MLP that maps attribute noise → attribute values.
  2. An MLP that maps (attribute noise + attributes) → additional attributes
     (per-example scaling midpoints and half-ranges).
  3. An LSTM that autoregressively maps (combined attributes + feature noise)
     → feature sequences.

The discriminator is a simple MLP that scores real vs. generated data.
"""

from collections import OrderedDict
from typing import cast, Iterable, List, Optional, Tuple, Union

import numpy as np
import torch

from src.models.config import Normalization


# ---------------------------------------------------------------------------
# Forward declarations for Output classes used only for type inspection.
# We import at the module level so the file can be compiled independently,
# but actual instances come from src.data.transformations at runtime.
# ---------------------------------------------------------------------------
from src.data.transformations import (
    BinaryEncodedOutput,
    ContinuousOutput,
    OneHotEncodedOutput,
    Output,
)


# ---------------------------------------------------------------------------
# Helper modules
# ---------------------------------------------------------------------------


class Merger(torch.nn.Module):
    """Concatenate the outputs of multiple sub-modules applied to the same input."""

    def __init__(
        self,
        modules: Union[torch.nn.ModuleList, Iterable[torch.nn.Module]],
        dim_index: int,
    ):
        super().__init__()
        if isinstance(modules, torch.nn.ModuleList):
            self.layers = modules
        else:
            self.layers = torch.nn.ModuleList(modules)
        self.dim_index = dim_index

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return torch.cat([m(input) for m in self.layers], dim=self.dim_index)


class OutputDecoder(torch.nn.Module):
    """Map a hidden vector to one or more output variables with appropriate activations."""

    def __init__(self, input_dim: int, outputs: List[Output], dim_index: int):
        super().__init__()
        if outputs is None or len(outputs) == 0:
            raise RuntimeError("OutputDecoder received no outputs")

        self.dim_index = dim_index
        self.generators = torch.nn.ModuleList()

        for output in outputs:
            cls_name = output.__class__.__name__
            if cls_name == "OneHotEncodedOutput":
                output = cast(OneHotEncodedOutput, output)
                self.generators.append(
                    torch.nn.Sequential(
                        OrderedDict([
                            ("linear", torch.nn.Linear(int(input_dim), int(output.dim))),
                            ("softmax", torch.nn.Softmax(dim=int(dim_index))),
                        ])
                    )
                )
            elif cls_name == "BinaryEncodedOutput":
                output = cast(BinaryEncodedOutput, output)
                self.generators.append(
                    torch.nn.Sequential(
                        OrderedDict([
                            ("linear", torch.nn.Linear(int(input_dim), int(output.dim))),
                            ("sigmoid", torch.nn.Sigmoid()),
                        ])
                    )
                )
            elif cls_name == "ContinuousOutput":
                output = cast(ContinuousOutput, output)
                if output.normalization == Normalization.ZERO_ONE:
                    normalizer = torch.nn.Sigmoid()
                elif output.normalization == Normalization.MINUSONE_ONE:
                    normalizer = torch.nn.Tanh()
                else:
                    raise RuntimeError(f"Unsupported normalization='{output.normalization}'")
                self.generators.append(
                    torch.nn.Sequential(
                        OrderedDict([
                            ("linear", torch.nn.Linear(int(input_dim), int(output.dim))),
                            ("normalization", normalizer),
                        ])
                    )
                )
            else:
                raise RuntimeError(f"Unsupported output type: {type(output)}")

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [gen(input) for gen in self.generators], dim=self.dim_index
        )


class SelectLastCell(torch.nn.Module):
    """Extract the hidden-state output from an LSTM, discarding cell state."""

    def forward(self, x):
        out, _ = x
        return out


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


class Generator(torch.nn.Module):
    """DGAN generator producing attributes and feature sequences.

    Args:
        attribute_outputs: metadata for attribute variables (may be None).
        additional_attribute_outputs: metadata for per-example scaling
            attributes (may be None).
        feature_outputs: metadata for feature variables.
        max_sequence_len: total time steps per sequence.
        sample_len: time steps generated per LSTM cell (must divide
            ``max_sequence_len``).
        attribute_noise_dim: length of attribute noise vector.
        feature_noise_dim: length of per-step feature noise vector.
        attribute_num_units: hidden units in attribute MLP layers.
        attribute_num_layers: number of attribute MLP layers.
        feature_num_units: hidden units per LSTM layer.
        feature_num_layers: number of stacked LSTM layers.
    """

    def __init__(
        self,
        attribute_outputs: Optional[List[Output]],
        additional_attribute_outputs: Optional[List[Output]],
        feature_outputs: List[Output],
        max_sequence_len: int,
        sample_len: int,
        attribute_noise_dim: Optional[int],
        feature_noise_dim: int,
        attribute_num_units: Optional[int],
        attribute_num_layers: Optional[int],
        feature_num_units: int,
        feature_num_layers: int,
    ):
        super().__init__()
        assert max_sequence_len % sample_len == 0

        self.sample_len = sample_len
        self.max_sequence_len = max_sequence_len

        self.attribute_gen, attribute_dim = self._make_attribute_generator(
            attribute_outputs,
            attribute_noise_dim,
            attribute_num_units,
            attribute_num_layers,
        )
        self.additional_attribute_gen, additional_attribute_dim = (
            self._make_attribute_generator(
                additional_attribute_outputs,
                attribute_noise_dim + attribute_dim,
                attribute_num_units,
                attribute_num_layers,
            )
        )

        self.feature_gen = torch.nn.Sequential(
            OrderedDict([
                (
                    "lstm",
                    torch.nn.LSTM(
                        int(attribute_dim + additional_attribute_dim + feature_noise_dim),
                        int(feature_num_units),
                        int(feature_num_layers),
                        batch_first=True,
                    ),
                ),
                ("selector", SelectLastCell()),
                (
                    "merger",
                    Merger(
                        [
                            OutputDecoder(int(feature_num_units), feature_outputs, dim_index=2)
                            for _ in range(self.sample_len)
                        ],
                        dim_index=2,
                    ),
                ),
            ])
        )

    @staticmethod
    def _make_attribute_generator(
        outputs: Optional[List[Output]],
        input_dim: int,
        num_units: int,
        num_layers: int,
    ) -> Tuple[Optional[torch.nn.Sequential], int]:
        """Build an MLP for attribute generation."""
        if not outputs:
            return None, 0
        seq: list[torch.nn.Module] = []
        last_dim = int(input_dim)
        for _ in range(num_layers):
            seq.append(torch.nn.Linear(last_dim, int(num_units)))
            seq.append(torch.nn.ReLU())
            seq.append(torch.nn.BatchNorm1d(int(num_units)))
            last_dim = int(num_units)

        seq.append(OutputDecoder(last_dim, outputs, dim_index=1))
        attribute_dim = sum(o.dim for o in outputs)
        return torch.nn.Sequential(*seq), int(attribute_dim)

    def forward(
        self,
        attribute_noise: torch.Tensor,
        feature_noise: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate attributes and feature sequences from noise.

        Returns a 3-element tuple ``(attributes, additional_attributes, features)``.
        Unused slots are filled with a NaN placeholder tensor.
        """
        empty = torch.Tensor(np.full((1, 1), np.nan))

        if self.attribute_gen is not None:
            attributes = self.attribute_gen(attribute_noise)

            if self.additional_attribute_gen is not None:
                additional_attributes = self.additional_attribute_gen(
                    torch.cat((attributes.detach(), attribute_noise), dim=1)
                )
                combined = torch.cat((attributes, additional_attributes), dim=1)
            else:
                additional_attributes = empty
                combined = attributes

            reshaped = combined.detach().unsqueeze(1).expand(-1, feature_noise.shape[1], -1)
            features = self.feature_gen(torch.cat((reshaped, feature_noise), 2))
            features = features.reshape(features.shape[0], self.max_sequence_len, -1)
            return attributes, additional_attributes, features

        if self.additional_attribute_gen is not None:
            additional_attributes = self.additional_attribute_gen(attribute_noise)
            reshaped = additional_attributes.detach().unsqueeze(1).expand(
                -1, feature_noise.shape[1], -1
            )
            features = self.feature_gen(torch.cat((reshaped, feature_noise), 2))
            features = features.reshape(features.shape[0], self.max_sequence_len, -1)
            return empty, additional_attributes, features

        features = self.feature_gen(feature_noise)
        features = features.reshape(features.shape[0], self.max_sequence_len, -1)
        return empty, empty, features


# ---------------------------------------------------------------------------
# Discriminator
# ---------------------------------------------------------------------------


class Discriminator(torch.nn.Module):
    """Simple MLP discriminator for WGAN-GP.

    Args:
        input_dim: total dimension of flattened input.
        num_layers: number of hidden layers.
        num_units: units per hidden layer.
    """

    def __init__(self, input_dim: int, num_layers: int = 5, num_units: int = 200):
        super().__init__()
        seq: list[torch.nn.Module] = []
        last_dim = input_dim
        for _ in range(num_layers):
            seq.append(torch.nn.Linear(int(last_dim), int(num_units)))
            seq.append(torch.nn.ReLU())
            last_dim = num_units
        seq.append(torch.nn.Linear(int(last_dim), 1))
        self.seq = torch.nn.Sequential(*seq)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return self.seq(input)
