"""Measurement interface. All numeric arguments are NumPy arrays."""


def measure(trace, calibration):
    """Return location and positive uncertainty, each (beats,12,4)."""
    raise NotImplementedError
