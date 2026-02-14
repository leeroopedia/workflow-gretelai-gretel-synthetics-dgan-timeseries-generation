"""Custom error classes for DGAN workflow."""


class DGANError(Exception):
    """Base class for all DGAN errors."""


class DataError(DGANError):
    """Problems with training data (missing values, wrong shapes, etc.)."""


class ParameterError(DGANError):
    """Invalid configuration or parameter input."""


class InternalError(DGANError):
    """Unexpected internal state — likely a bug."""
