"""Amplitude classification of peaks as "low", "middle" or "high", based on quantiles."""
import numpy as np

from signal_classes import PeakSet

DEFAULT_LOW_Q = 1 / 3
DEFAULT_HIGH_Q = 2 / 3

LOW, MIDDLE, HIGH = "low", "middle", "high"
AMPLITUDE_CLASSES = (LOW, MIDDLE, HIGH)


def check_quantiles(low_q: float, high_q: float) -> None:
    if not 0 < low_q < high_q < 1:
        raise ValueError("quantiles must satisfy 0 < low_q < high_q < 1")


def amplitude_thresholds(values, low_q: float = DEFAULT_LOW_Q,
                         high_q: float = DEFAULT_HIGH_Q) -> tuple[float, float]:
    """Heights at the `low_q` and `high_q` quantiles (NaN, NaN if there are no finite values)."""
    check_quantiles(low_q, high_q)
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).any():
        return float("nan"), float("nan")
    low, high = np.nanquantile(values, [low_q, high_q])
    return float(low), float(high)


def classify_amplitudes(values, low_q: float = DEFAULT_LOW_Q,
                        high_q: float = DEFAULT_HIGH_Q) -> np.ndarray:
    """Classify every value as "low", "middle" or "high" relative to the other values.

    Strictly below the low threshold is "low", strictly above the high threshold is
    "high", everything else (including ties, flat data and single values) is "middle".
    Non-finite values get an empty string. Returned in the same order as `values`.
    """
    values = np.asarray(values, dtype=float)
    low, high = amplitude_thresholds(values, low_q, high_q)
    classes = np.full(values.shape, MIDDLE, dtype="<U6")
    classes[values < low] = LOW
    classes[values > high] = HIGH
    classes[~np.isfinite(values)] = ""
    return classes


def classify_groups(values, groups, low_q: float = DEFAULT_LOW_Q,
                    high_q: float = DEFAULT_HIGH_Q) -> np.ndarray:
    """Classify values separately within each group (e.g. each suction).

    Args:
        values: Peak heights.
        groups: Group label per value, same shape as `values`
            (e.g. `SuctionDetector.peak_labels()`).
    """
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    if groups.shape != values.shape:
        raise ValueError("values and groups must have the same shape")
    classes = np.full(values.shape, "", dtype="<U6")
    for g in np.unique(groups):
        mask = groups == g
        classes[mask] = classify_amplitudes(values[mask], low_q, high_q)
    return classes


def classify_peak_set(peak_set: PeakSet, groups=None, low_q: float = DEFAULT_LOW_Q,
                      high_q: float = DEFAULT_HIGH_Q) -> np.ndarray:
    """Classify the peaks of a `PeakSet`, across the whole set or within `groups`."""
    if groups is None:
        return classify_amplitudes(peak_set.y, low_q, high_q)
    return classify_groups(peak_set.y, groups, low_q, high_q)


def class_counts(classes) -> dict[str, int]:
    """Number of low / middle / high entries in an array of classes."""
    classes = np.asarray(classes)
    return {name: int(np.sum(classes == name)) for name in AMPLITUDE_CLASSES}