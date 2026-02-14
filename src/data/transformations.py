"""Data transformation utilities for converting between original and internal
DGAN representation.

The DGAN model operates on normalised continuous values and one-hot / binary
encoded discrete values.  This module provides:

- ``Output`` hierarchy (``ContinuousOutput``, ``OneHotEncodedOutput``,
  ``BinaryEncodedOutput``) that stores per-variable encoding metadata and
  implements ``fit`` / ``transform`` / ``inverse_transform``.
- ``create_outputs_from_data`` — automatically infer output metadata from raw
  numpy arrays.
- ``transform_features`` / ``transform_attributes`` — convert raw data to the
  internal representation.
- ``inverse_transform_features`` / ``inverse_transform_attributes`` — convert
  generated internal data back to the original space.
"""

import abc
import uuid
from typing import cast, List, Optional, Tuple, Union

import numpy as np
from category_encoders import BinaryEncoder, OneHotEncoder
from scipy.stats import mode

from src.models.config import Normalization, OutputType
from src.utils.errors import ParameterError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _new_uuid() -> str:
    return f"gretel-{uuid.uuid4().hex}"


def rescale(
    original: np.ndarray,
    normalization: Normalization,
    global_min: Union[float, np.ndarray],
    global_max: Union[float, np.ndarray],
) -> np.ndarray:
    """Scale data to [0,1] (ZERO_ONE) or [-1,1] (MINUSONE_ONE)."""
    range_ = np.maximum(global_max - global_min, 1e-6)
    if normalization == Normalization.ZERO_ONE:
        return (original - global_min) / range_
    elif normalization == Normalization.MINUSONE_ONE:
        return (2.0 * (original - global_min) / range_) - 1.0
    raise ValueError(f"Unknown normalization: {normalization}")


def rescale_inverse(
    transformed: np.ndarray,
    normalization: Normalization,
    global_min: Union[float, np.ndarray],
    global_max: Union[float, np.ndarray],
) -> np.ndarray:
    """Inverse of ``rescale``."""
    range_ = global_max - global_min
    if normalization == Normalization.ZERO_ONE:
        return transformed * range_ + global_min
    elif normalization == Normalization.MINUSONE_ONE:
        return ((transformed + 1.0) / 2.0) * range_ + global_min
    raise ValueError(f"Unknown normalization: {normalization}")


# ---------------------------------------------------------------------------
# Output metadata classes
# ---------------------------------------------------------------------------


class Output(abc.ABC):
    """Base class storing metadata for a single variable."""

    def __init__(self, name: str):
        self.name = name
        self.is_fit = False

    @property
    @abc.abstractmethod
    def dim(self) -> int:
        """Dimension of the transformed (encoded) representation."""
        ...

    def fit(self, column: np.ndarray) -> None:
        if len(column.shape) != 1:
            raise ValueError("Expected 1-d numpy array for fit()")
        self._fit(column)
        self.is_fit = True

    def transform(self, column: np.ndarray) -> np.ndarray:
        if len(column.shape) != 1:
            raise ValueError("Expected 1-d numpy array for transform()")
        if not self.is_fit:
            raise RuntimeError("Cannot transform before fit()")
        return self._transform(column)

    def inverse_transform(self, columns: np.ndarray) -> np.ndarray:
        if not self.is_fit:
            raise RuntimeError("Cannot inverse_transform before fit()")
        return self._inverse_transform(columns)

    @abc.abstractmethod
    def _fit(self, column: np.ndarray) -> None: ...

    @abc.abstractmethod
    def _transform(self, column: np.ndarray) -> np.ndarray: ...

    @abc.abstractmethod
    def _inverse_transform(self, columns: np.ndarray) -> np.ndarray: ...


class OneHotEncodedOutput(Output):
    """Metadata and encoder for a one-hot encoded discrete variable."""

    def __init__(self, name: str, dim: Optional[int] = None):
        super().__init__(name)
        if dim is not None:
            self.fit(np.arange(dim))

    @property
    def dim(self) -> int:
        if self.is_fit:
            return len(self._encoder.get_feature_names())
        raise RuntimeError("Cannot return dim before fit()")

    def _fit(self, column: np.ndarray) -> None:
        self._encoder = OneHotEncoder(cols=0, return_df=False)
        self._encoder.fit(column)

    def _transform(self, column: np.ndarray) -> np.ndarray:
        return self._encoder.transform(column).astype("float", casting="safe")

    def _inverse_transform(self, columns: np.ndarray) -> np.ndarray:
        if len(columns.shape) != 2:
            raise ValueError(f"Expected 2-d array, got shape={columns.shape}")
        indices = np.argmax(columns, axis=1)
        b = np.zeros(columns.shape)
        b[np.arange(len(indices)), indices] = 1
        return self._encoder.inverse_transform(b).flatten()


class BinaryEncodedOutput(Output):
    """Metadata and encoder for a binary encoded discrete variable."""

    def __init__(self, name: str, dim: Optional[int] = None):
        super().__init__(name)
        self._convert_to_int = False
        if dim is not None:
            self.fit(np.arange(dim))

    @property
    def dim(self) -> int:
        if self.is_fit:
            return len(self._encoder.get_feature_names())
        raise RuntimeError("Cannot return dim before fit()")

    def _fit(self, column: np.ndarray) -> None:
        self._encoder = BinaryEncoder(cols=0, return_df=False)
        column = np.array(column) if not isinstance(column, np.ndarray) else column.copy()

        if np.issubdtype(column.dtype, np.integer):
            column = column.astype("float")
            self._convert_to_int = True

        nan_mask = [x is np.nan for x in column]
        if np.sum(nan_mask) > 0:
            self._nan_proxy = _new_uuid()
            column[nan_mask] = self._nan_proxy
        else:
            self._nan_proxy = None

        self._mode = mode(column, keepdims=False).mode
        self._encoder.fit(column)

    def _transform(self, column: np.ndarray) -> np.ndarray:
        column = column.copy()
        if self._nan_proxy:
            nan_mask = [x is np.nan for x in column]
            column[nan_mask] = self._nan_proxy
        return self._encoder.transform(column).astype("float", casting="safe")

    def _inverse_transform(self, columns: np.ndarray) -> np.ndarray:
        if len(columns.shape) != 2:
            raise ValueError(f"Expected 2-d array, got shape={columns.shape}")
        binary = (columns > 0.5).astype("int")
        original = self._encoder.inverse_transform(binary).flatten()

        nan_mask = [x is np.nan for x in original]
        original[nan_mask] = self._mode

        if self._nan_proxy:
            proxy_mask = [x == self._nan_proxy for x in original]
            original[proxy_mask] = np.nan

        if self._convert_to_int:
            original = original.astype("int")
        return original


class ContinuousOutput(Output):
    """Metadata for a continuous variable with min/max scaling."""

    def __init__(
        self,
        name: str,
        normalization: Normalization,
        apply_feature_scaling: bool,
        apply_example_scaling: bool,
        *,
        global_min: Optional[float] = None,
        global_max: Optional[float] = None,
    ):
        super().__init__(name)
        self.normalization = normalization
        self.apply_feature_scaling = apply_feature_scaling
        self.apply_example_scaling = apply_example_scaling

        if (global_min is None) != (global_max is None):
            raise ValueError("Must provide both global_min and global_max")
        if global_min is not None:
            self.is_fit = True
            self.global_min = global_min
            self.global_max = global_max

    @property
    def dim(self) -> int:
        return 1

    def _fit(self, column: np.ndarray) -> None:
        column = column.astype("float")
        self.global_min = float(np.nanmin(column))
        self.global_max = float(np.nanmax(column))

    def _transform(self, column: np.ndarray) -> np.ndarray:
        column = column.astype("float")
        if self.apply_feature_scaling:
            return rescale(column, self.normalization, self.global_min, self.global_max).reshape((-1, 1))
        return column.reshape((-1, 1))

    def _inverse_transform(self, columns: np.ndarray) -> np.ndarray:
        if self.apply_feature_scaling:
            return rescale_inverse(columns, self.normalization, self.global_min, self.global_max).flatten()
        return columns.flatten()


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------


def create_output(
    index: int,
    t: OutputType,
    data: np.ndarray,
    normalization: Normalization,
    apply_feature_scaling: bool,
    apply_example_scaling: bool,
    binary_encoder_cutoff: int,
) -> Output:
    """Create a single ``Output`` instance from data for one variable."""
    if t == OutputType.CONTINUOUS:
        output: Output = ContinuousOutput(
            name=f"a{index}",
            normalization=normalization,
            apply_feature_scaling=apply_feature_scaling,
            apply_example_scaling=apply_example_scaling,
        )
    elif t == OutputType.DISCRETE:
        if data.dtype == "float":
            unique_count = len(np.unique(data))
        else:
            unique_count = len(np.unique(data.astype("str")))
        if unique_count > binary_encoder_cutoff:
            output = BinaryEncodedOutput(name=f"a{index}")
        else:
            output = OneHotEncodedOutput(name=f"a{index}")
    else:
        raise RuntimeError(f"Unknown output type: {t}")

    output.fit(data.flatten())
    return output


def create_outputs_from_data(
    attributes: Optional[np.ndarray],
    features: list[np.ndarray],
    attribute_types: Optional[List[OutputType]],
    feature_types: Optional[List[OutputType]],
    normalization: Normalization,
    apply_feature_scaling: bool = False,
    apply_example_scaling: bool = False,
    binary_encoder_cutoff: int = 150,
) -> Tuple[Optional[List[Output]], List[Output]]:
    """Infer ``Output`` metadata from raw data arrays.

    Args:
        attributes: 2-d array of shape (n_examples, n_attributes) or None.
        features: list of 2-d arrays, one per sequence.
        attribute_types: ``OutputType`` per attribute column.
        feature_types: ``OutputType`` per feature column.
        normalization: target normalisation range.
        apply_feature_scaling: scale continuous variables.
        apply_example_scaling: add per-example midpoint/half-range attributes.
        binary_encoder_cutoff: threshold for binary vs. one-hot encoding.

    Returns:
        Tuple of (attribute_outputs, feature_outputs).
    """
    attribute_outputs = None
    if attributes is not None:
        if attribute_types is None:
            attribute_types = [OutputType.CONTINUOUS] * attributes.shape[1]
        elif len(attribute_types) != attributes.shape[1]:
            raise RuntimeError(
                "attribute_types length must match 2nd dimension of attributes"
            )
        attribute_types = cast(List[OutputType], attribute_types)
        attribute_outputs = [
            create_output(
                i, t, attributes[:, i],
                normalization=normalization,
                apply_feature_scaling=apply_feature_scaling,
                apply_example_scaling=False,
                binary_encoder_cutoff=binary_encoder_cutoff,
            )
            for i, t in enumerate(attribute_types)
        ]

    if feature_types is None:
        feature_types = [OutputType.CONTINUOUS] * features[0].shape[1]
    elif len(feature_types) != features[0].shape[1]:
        raise RuntimeError(
            "feature_types length must match 3rd dimension of features"
        )
    feature_types = cast(List[OutputType], feature_types)

    feature_outputs = [
        create_output(
            i, t,
            np.hstack([seq[:, i] for seq in features]),
            normalization=normalization,
            apply_feature_scaling=apply_feature_scaling,
            apply_example_scaling=apply_example_scaling,
            binary_encoder_cutoff=binary_encoder_cutoff,
        )
        for i, t in enumerate(feature_types)
    ]

    return attribute_outputs, feature_outputs


def create_additional_attribute_outputs(feature_outputs: List[Output]) -> List[Output]:
    """Create midpoint / half-range outputs for features with example scaling."""
    additional: List[Output] = []
    for output in feature_outputs:
        if isinstance(output, ContinuousOutput) and output.apply_example_scaling:
            additional.append(
                ContinuousOutput(
                    name=output.name + "_midpoint",
                    normalization=output.normalization,
                    apply_feature_scaling=False,
                    apply_example_scaling=False,
                    global_min=0.0 if output.normalization == Normalization.ZERO_ONE else -1.0,
                    global_max=1.0,
                )
            )
            additional.append(
                ContinuousOutput(
                    name=output.name + "_half_range",
                    normalization=Normalization.ZERO_ONE,
                    apply_feature_scaling=False,
                    apply_example_scaling=False,
                    global_min=0.0,
                    global_max=1.0,
                )
            )
    return additional


# ---------------------------------------------------------------------------
# Transform / inverse-transform
# ---------------------------------------------------------------------------


def _grouped_min_and_max(
    example_ids: np.ndarray, values: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-example min and max efficiently via sorting."""
    order = np.lexsort((values, example_ids))
    g = example_ids[order]
    d = values[order]

    min_idx = np.empty(len(g), dtype="bool")
    min_idx[0] = True
    min_idx[1:] = g[1:] != g[:-1]

    max_idx = np.empty(len(g), dtype="bool")
    max_idx[-1] = True
    max_idx[:-1] = g[1:] != g[:-1]

    return d[min_idx], d[max_idx]


def transform_attributes(
    original_data: np.ndarray,
    outputs: List[Output],
) -> np.ndarray:
    """Encode raw attributes into the DGAN internal representation."""
    parts = [output.transform(original_data[:, i]) for i, output in enumerate(outputs)]
    return np.concatenate(parts, axis=1, dtype=np.float32)


def transform_features(
    original_data: list[np.ndarray],
    outputs: List[Output],
    max_sequence_len: int,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Encode raw features into the DGAN internal representation.

    Returns:
        Tuple of (features_3d, additional_attributes_2d_or_None).
    """
    seq_lengths = [seq.shape[0] for seq in original_data]
    if max(seq_lengths) > max_sequence_len:
        raise ParameterError(
            f"Sequence length {max(seq_lengths)} > max_sequence_len={max_sequence_len}"
        )
    example_ids = np.repeat(range(len(original_data)), seq_lengths)
    long_data = np.vstack(original_data)

    parts: list[np.ndarray] = []
    additional_attribute_parts: list[np.ndarray] = []

    for index, output in enumerate(outputs):
        cls_name = output.__class__.__name__
        if cls_name in ("OneHotEncodedOutput", "BinaryEncodedOutput"):
            parts.append(output.transform(long_data[:, index]))
        elif cls_name == "ContinuousOutput":
            output = cast(ContinuousOutput, output)
            feature_scaled = output.transform(long_data[:, index])

            if output.apply_example_scaling:
                group_mins, group_maxes = _grouped_min_and_max(
                    example_ids, feature_scaled.flatten()
                )
                mins = np.repeat(group_mins, seq_lengths).reshape((-1, 1))
                maxes = np.repeat(group_maxes, seq_lengths).reshape((-1, 1))
                additional_attribute_parts.append(
                    ((group_mins + group_maxes) / 2).reshape((-1, 1))
                )
                additional_attribute_parts.append(
                    ((group_maxes - group_mins) / 2).reshape((-1, 1))
                )
                scaled = rescale(feature_scaled, output.normalization, mins, maxes)
            else:
                scaled = feature_scaled
            parts.append(scaled.reshape(-1, 1))
        else:
            raise RuntimeError(f"Unsupported output type: {type(output)}")

    long_transformed = np.concatenate(parts, axis=1, dtype=np.float32)

    features = np.zeros(
        (len(original_data), max_sequence_len, long_transformed.shape[1]),
        dtype=np.float32,
    )
    i = 0
    for ex, length in enumerate(seq_lengths):
        features[ex, :length, :] = long_transformed[i : i + length, :]
        i += length

    additional_attributes = (
        np.concatenate(additional_attribute_parts, axis=1, dtype=np.float32)
        if additional_attribute_parts
        else None
    )
    return features, additional_attributes


def inverse_transform_attributes(
    transformed_data: np.ndarray,
    outputs: list[Output],
) -> Optional[np.ndarray]:
    """Map internal attribute representation back to original space."""
    if np.isnan(transformed_data).any():
        return None
    parts = []
    idx = 0
    for output in outputs:
        original = output.inverse_transform(transformed_data[:, idx : idx + output.dim])
        parts.append(original.reshape((-1, 1)))
        idx += output.dim
    return np.hstack(parts)


def inverse_transform_features(
    transformed_data: np.ndarray,
    outputs: List[Output],
    additional_attributes: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Map internal feature representation back to original space.

    Returns:
        3-d numpy array of shape (n_examples, max_sequence_len, n_features).
    """
    t_idx = 0
    aa_idx = 0
    parts = []

    for output in outputs:
        cls_name = output.__class__.__name__
        if cls_name in ("OneHotEncodedOutput", "BinaryEncodedOutput"):
            v = transformed_data[:, :, t_idx : t_idx + output.dim]
            original = output.inverse_transform(v.reshape((-1, v.shape[-1])))
            target_shape = (transformed_data.shape[0], transformed_data.shape[1], 1)
            parts.append(original.reshape(target_shape))
            t_idx += output.dim
        elif cls_name == "ContinuousOutput":
            output = cast(ContinuousOutput, output)
            transformed = transformed_data[:, :, t_idx]

            if output.apply_example_scaling:
                if additional_attributes is None:
                    raise ValueError(
                        "additional_attributes required when apply_example_scaling=True"
                    )
                midpoint = additional_attributes[:, aa_idx]
                half_range = additional_attributes[:, aa_idx + 1]
                aa_idx += 2
                mins = np.expand_dims(midpoint - half_range, 1)
                maxes = np.expand_dims(midpoint + half_range, 1)
                example_scaled = rescale_inverse(
                    transformed, output.normalization, mins, maxes
                )
            else:
                example_scaled = transformed

            original = output.inverse_transform(example_scaled)
            target_shape = list(transformed_data.shape)
            target_shape[-1] = 1
            parts.append(original.reshape(target_shape))
            t_idx += 1
        else:
            raise RuntimeError(f"Unsupported output type: {type(output)}")

    return np.concatenate(parts, axis=2)
