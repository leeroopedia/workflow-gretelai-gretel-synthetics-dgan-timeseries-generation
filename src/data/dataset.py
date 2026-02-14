"""Utilities for loading time series data from CSV / numpy files and
preparing it for DGAN training.

Supports both numpy array input and pandas DataFrame input (wide and long
formats).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def load_numpy_data(
    features_path: str,
    attributes_path: Optional[str] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load features and (optionally) attributes from ``.npy`` files.

    Args:
        features_path: Path to a 3-d ``.npy`` array of shape
            ``(n_examples, max_sequence_len, n_features)``.
        attributes_path: Path to a 2-d ``.npy`` array of shape
            ``(n_examples, n_attributes)`` or ``None``.

    Returns:
        ``(features, attributes)`` tuple.
    """
    features = np.load(features_path)
    logger.info("Loaded features with shape %s", features.shape)

    attributes = None
    if attributes_path is not None:
        attributes = np.load(attributes_path)
        logger.info("Loaded attributes with shape %s", attributes.shape)

    return features, attributes


def load_csv_long(
    csv_path: str,
    feature_columns: List[str],
    example_id_column: str,
    attribute_columns: Optional[List[str]] = None,
    time_column: Optional[str] = None,
) -> pd.DataFrame:
    """Load a CSV in *long* format (one row per time step).

    Args:
        csv_path: Path to the CSV file.
        feature_columns: Column names containing time-varying features.
        example_id_column: Column used to split rows into separate examples.
        attribute_columns: Column names for per-example fixed attributes.
        time_column: Column used to sort time steps within each example.

    Returns:
        pandas DataFrame ready for ``DGAN.train_dataframe``.
    """
    df = pd.read_csv(csv_path)
    logger.info("Loaded CSV with %d rows and %d columns", len(df), len(df.columns))

    if time_column and time_column in df.columns:
        df[time_column] = pd.to_datetime(df[time_column])
        df = df.sort_values([example_id_column, time_column])

    return df


def load_csv_wide(
    csv_path: str,
    attribute_columns: Optional[List[str]] = None,
    feature_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load a CSV in *wide* format (one row per example).

    Args:
        csv_path: Path to the CSV file.
        attribute_columns: Column names for per-example fixed attributes.
        feature_columns: Column names for time points (remaining columns
            are used if ``None``).

    Returns:
        pandas DataFrame ready for ``DGAN.train_dataframe``.
    """
    df = pd.read_csv(csv_path)
    logger.info("Loaded CSV with %d rows and %d columns", len(df), len(df.columns))
    return df


def find_max_consecutive_nans(array: np.ndarray) -> int:
    """Return the maximum run-length of consecutive NaN values in a 1-d array."""
    return int(
        np.max(
            np.diff(
                np.concatenate(([-1], np.where(~np.isnan(array))[0], [len(array)]))
            )
            - 1
        )
    )


def validation_check(
    features: list[np.ndarray],
    continuous_features_ind: list[int],
    invalid_examples_ratio_cutoff: float = 0.5,
    nans_ratio_cutoff: float = 0.1,
    consecutive_nans_max: int = 5,
    consecutive_nans_ratio_cutoff: float = 0.05,
) -> np.ndarray:
    """Identify valid (usable) examples based on NaN density.

    Returns a boolean array of shape ``(n_examples,)`` where ``True``
    indicates a valid example.
    """
    nan_ratio_per_feature = np.array([
        [np.mean(np.isnan(seq[:, i].astype("float"))) for i in continuous_features_ind]
        for seq in features
    ])
    ok_ratio = nan_ratio_per_feature < nans_ratio_cutoff

    cons_nans_per_feature = np.array([
        [find_max_consecutive_nans(seq[:, i].astype("float")) for i in continuous_features_ind]
        for seq in features
    ])
    threshold = np.clip(
        [consecutive_nans_ratio_cutoff * seq.shape[0] for seq in features],
        a_min=2, a_max=consecutive_nans_max,
    ).reshape((-1, 1))
    ok_cons = cons_nans_per_feature < threshold

    valid = np.all(np.logical_and(ok_ratio, ok_cons), axis=1)

    from src.utils.errors import DataError

    if np.mean(valid) < invalid_examples_ratio_cutoff:
        raise DataError(
            f"More than {100 * invalid_examples_ratio_cutoff}% of examples are invalid "
            f"due to NaNs in continuous features."
        )
    if (~valid).any():
        logger.warning(
            "%d examples (%.1f%%) have too many NaNs and will be excluded.",
            int((~valid).sum()),
            np.mean(~valid) * 100,
        )
    return valid


def nan_linear_interpolation(
    features: list[np.ndarray],
    continuous_features_ind: list[int],
) -> None:
    """Replace NaN values with linearly interpolated values (in-place)."""
    for seq in features:
        for i in continuous_features_ind:
            col = seq[:, i].astype("float")
            is_nan = np.isnan(col)
            if is_nan.any():
                idx = lambda z: z.nonzero()[0]  # noqa: E731
                seq[is_nan, i] = np.interp(idx(is_nan), idx(~is_nan), col[~is_nan])
