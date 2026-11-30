"""
WRITTEN BY ARTICIAL INTELLIGENCE (AI) - CLAUDE SONNET 5.5
Tests for the classifier. To test the classifier, run the following command in the terminal:
pytest tests/test_classifier.py
Last modified: 30.11.2026

"""
from types import SimpleNamespace

import numpy as np
import pytest

from classifier import (
    AMPLITUDE_CLASSES,
    DEFAULT_HIGH_Q,
    DEFAULT_LOW_Q,
    amplitude_thresholds,
    check_quantiles,
    class_counts,
    classify_amplitudes,
    classify_groups,
    classify_peak_set,
)

NAN = float("nan")
ONE_TO_NINE = [1, 2, 3, 4, 5, 6, 7, 8, 9]
ONE_TO_NINE_CLASSES = ["low"] * 3 + ["middle"] * 3 + ["high"] * 3

BAD_QUANTILES = [
    (0.5, 0.5),
    (0.7, 0.3),
    (0.0, 0.5),
    (0.5, 1.0),
    (-0.1, 0.5),
    (0.5, 1.5),
]


# --------------------------------------------------------------------------- constants
def test_constants():
    assert DEFAULT_LOW_Q == pytest.approx(1 / 3)
    assert DEFAULT_HIGH_Q == pytest.approx(2 / 3)
    assert AMPLITUDE_CLASSES == ("low", "middle", "high")


# --------------------------------------------------------------------------- check_quantiles
@pytest.mark.parametrize("low_q, high_q", [(0.1, 0.9), (1 / 3, 2 / 3), (0.01, 0.02)])
def test_check_quantiles_valid_returns_none(low_q, high_q):
    assert check_quantiles(low_q, high_q) is None


@pytest.mark.parametrize("low_q, high_q", BAD_QUANTILES)
def test_check_quantiles_invalid_raises(low_q, high_q):
    with pytest.raises(ValueError, match="quantiles"):
        check_quantiles(low_q, high_q)


# --------------------------------------------------------------------------- amplitude_thresholds
def test_thresholds_default_quantiles():
    low, high = amplitude_thresholds(ONE_TO_NINE)
    assert low == pytest.approx(11 / 3)
    assert high == pytest.approx(19 / 3)


def test_thresholds_custom_quantiles():
    assert amplitude_thresholds([0, 10, 20, 30, 40], 0.25, 0.75) == (10.0, 30.0)


def test_thresholds_returns_python_floats():
    low, high = amplitude_thresholds([0, 10, 20, 30, 40], 0.25, 0.75)
    assert type(low) is float and type(high) is float


def test_thresholds_ignore_nan():
    low, high = amplitude_thresholds([NAN, 1, 2, 3])
    assert low == pytest.approx(1 + 2 / 3)
    assert high == pytest.approx(2 + 1 / 3)


def test_thresholds_order_independent():
    assert amplitude_thresholds([9, 1, 5, 3, 7, 2, 8, 4, 6]) == pytest.approx(
        amplitude_thresholds(ONE_TO_NINE)
    )


def test_thresholds_flat_data():
    assert amplitude_thresholds([4, 4, 4, 4]) == (4.0, 4.0)


def test_thresholds_single_value():
    assert amplitude_thresholds([7]) == (7.0, 7.0)


@pytest.mark.parametrize("values", [[], [NAN], [NAN, NAN, NAN]])
def test_thresholds_no_finite_values_gives_nan(values):
    low, high = amplitude_thresholds(values)
    assert np.isnan(low) and np.isnan(high)


@pytest.mark.parametrize("low_q, high_q", BAD_QUANTILES)
def test_thresholds_invalid_quantiles_raise(low_q, high_q):
    with pytest.raises(ValueError):
        amplitude_thresholds(ONE_TO_NINE, low_q, high_q)


@pytest.mark.parametrize("values", [[], [NAN]])
def test_thresholds_invalid_quantiles_raise_even_without_data(values):
    with pytest.raises(ValueError):
        amplitude_thresholds(values, 0.8, 0.2)


# --------------------------------------------------------------------------- classify_amplitudes
def test_classify_evenly_spread_values():
    result = classify_amplitudes(ONE_TO_NINE)
    np.testing.assert_array_equal(result, ONE_TO_NINE_CLASSES)


def test_classify_preserves_input_order():
    values = [9, 1, 5, 2, 8, 3, 7, 4, 6]
    expected = {v: c for v, c in zip(ONE_TO_NINE, ONE_TO_NINE_CLASSES)}
    result = classify_amplitudes(values)
    np.testing.assert_array_equal(result, [expected[v] for v in values])


def test_classify_accepts_numpy_array_and_returns_string_array():
    result = classify_amplitudes(np.array(ONE_TO_NINE, dtype=float))
    assert isinstance(result, np.ndarray)
    assert result.dtype.kind == "U"
    np.testing.assert_array_equal(result, ONE_TO_NINE_CLASSES)


def test_classify_thresholds_are_strict():
    # thresholds are 10 and 30: values equal to a threshold are "middle"
    result = classify_amplitudes([0, 10, 20, 30, 40], 0.25, 0.75)
    np.testing.assert_array_equal(result, ["low", "middle", "middle", "middle", "high"])


def test_classify_custom_quantiles_change_result():
    default = classify_amplitudes(ONE_TO_NINE)
    wide = classify_amplitudes(ONE_TO_NINE, 0.1, 0.9)
    np.testing.assert_array_equal(
        wide, ["low"] + ["middle"] * 7 + ["high"]
    )
    assert not np.array_equal(default, wide)


def test_classify_flat_data_is_all_middle():
    np.testing.assert_array_equal(classify_amplitudes([5, 5, 5, 5]), ["middle"] * 4)


def test_classify_ties_stay_middle():
    # thresholds are both 1 -> only the 2 is strictly above
    result = classify_amplitudes([1, 1, 1, 1, 1, 2])
    np.testing.assert_array_equal(result, ["middle"] * 5 + ["high"])


def test_classify_single_value_is_middle():
    np.testing.assert_array_equal(classify_amplitudes([42.0]), ["middle"])


def test_classify_empty_input_gives_empty_output():
    result = classify_amplitudes([])
    assert result.shape == (0,)


def test_classify_nan_gets_empty_string_and_is_ignored_for_thresholds():
    result = classify_amplitudes([NAN] + ONE_TO_NINE)
    np.testing.assert_array_equal(result, [""] + ONE_TO_NINE_CLASSES)


def test_classify_nan_in_the_middle_of_data():
    values = [1, 2, 3, NAN, 4, 5, 6, 7, 8, 9]
    expected = ONE_TO_NINE_CLASSES[:3] + [""] + ONE_TO_NINE_CLASSES[3:]
    np.testing.assert_array_equal(classify_amplitudes(values), expected)


@pytest.mark.parametrize("values", [[NAN], [NAN, NAN, NAN]])
def test_classify_all_nan_gives_all_empty(values):
    np.testing.assert_array_equal(classify_amplitudes(values), [""] * len(values))


def test_classify_keeps_shape_of_2d_input():
    values = np.array(ONE_TO_NINE, dtype=float).reshape(3, 3)
    result = classify_amplitudes(values)
    assert result.shape == (3, 3)
    np.testing.assert_array_equal(
        result, np.array(ONE_TO_NINE_CLASSES).reshape(3, 3)
    )


@pytest.mark.parametrize("low_q, high_q", BAD_QUANTILES)
def test_classify_invalid_quantiles_raise(low_q, high_q):
    with pytest.raises(ValueError):
        classify_amplitudes(ONE_TO_NINE, low_q, high_q)


# --------------------------------------------------------------------------- classify_groups
def test_groups_are_classified_independently():
    values = [1, 2, 3, 100, 200, 300]
    groups = ["a", "a", "a", "b", "b", "b"]
    result = classify_groups(values, groups)
    np.testing.assert_array_equal(
        result, ["low", "middle", "high", "low", "middle", "high"]
    )


def test_groups_differ_from_global_classification():
    values = [1, 2, 3, 100, 200, 300]
    groups = ["a", "a", "a", "b", "b", "b"]
    global_result = classify_amplitudes(values)
    np.testing.assert_array_equal(
        global_result, ["low", "low", "middle", "middle", "high", "high"]
    )
    assert not np.array_equal(global_result, classify_groups(values, groups))


def test_groups_interleaved_keep_original_positions():
    values = [1, 10, 2, 20, 3, 30]
    groups = [0, 1, 0, 1, 0, 1]
    result = classify_groups(values, groups)
    np.testing.assert_array_equal(
        result, ["low", "low", "middle", "middle", "high", "high"]
    )


def test_groups_single_group_equals_plain_classification():
    result = classify_groups(ONE_TO_NINE, ["x"] * 9)
    np.testing.assert_array_equal(result, classify_amplitudes(ONE_TO_NINE))


def test_groups_single_element_group_is_middle():
    result = classify_groups([1, 2, 3, 50], ["a", "a", "a", "solo"])
    np.testing.assert_array_equal(result, ["low", "middle", "high", "middle"])


def test_groups_nan_values_get_empty_string():
    values = [1, 2, 3, NAN, 10, 20, 30]
    groups = ["a", "a", "a", "a", "b", "b", "b"]
    result = classify_groups(values, groups)
    np.testing.assert_array_equal(
        result, ["low", "middle", "high", "", "low", "middle", "high"]
    )


def test_groups_with_all_nan_group():
    values = [NAN, NAN, 1, 2, 3]
    groups = ["bad", "bad", "ok", "ok", "ok"]
    result = classify_groups(values, groups)
    np.testing.assert_array_equal(result, ["", "", "low", "middle", "high"])


def test_groups_custom_quantiles_are_forwarded():
    values = [0, 10, 20, 30, 40]
    result = classify_groups(values, ["g"] * 5, 0.25, 0.75)
    np.testing.assert_array_equal(
        result, ["low", "middle", "middle", "middle", "high"]
    )


def test_groups_empty_input_gives_empty_output():
    result = classify_groups([], [])
    assert result.shape == (0,)


def test_groups_shape_mismatch_raises():
    with pytest.raises(ValueError, match="same shape"):
        classify_groups([1, 2, 3], ["a", "b"])


def test_groups_invalid_quantiles_raise():
    with pytest.raises(ValueError):
        classify_groups(ONE_TO_NINE, ["a"] * 9, 0.9, 0.1)


# --------------------------------------------------------------------------- classify_peak_set
def make_peak_set(y):
    # classify_peak_set only reads `.y`, so a stand-in object is enough
    return SimpleNamespace(y=np.asarray(y, dtype=float))


def test_peak_set_without_groups():
    result = classify_peak_set(make_peak_set(ONE_TO_NINE))
    np.testing.assert_array_equal(result, ONE_TO_NINE_CLASSES)


def test_peak_set_with_groups():
    peak_set = make_peak_set([1, 2, 3, 100, 200, 300])
    groups = ["a", "a", "a", "b", "b", "b"]
    result = classify_peak_set(peak_set, groups)
    np.testing.assert_array_equal(
        result, ["low", "middle", "high", "low", "middle", "high"]
    )


def test_peak_set_custom_quantiles():
    result = classify_peak_set(make_peak_set([0, 10, 20, 30, 40]), None, 0.25, 0.75)
    np.testing.assert_array_equal(
        result, ["low", "middle", "middle", "middle", "high"]
    )


def test_peak_set_custom_quantiles_with_groups():
    result = classify_peak_set(make_peak_set([0, 10, 20, 30, 40]), ["g"] * 5, 0.25, 0.75)
    np.testing.assert_array_equal(
        result, ["low", "middle", "middle", "middle", "high"]
    )


def test_peak_set_empty():
    assert classify_peak_set(make_peak_set([])).shape == (0,)


def test_peak_set_group_shape_mismatch_raises():
    with pytest.raises(ValueError):
        classify_peak_set(make_peak_set([1, 2, 3]), ["a", "b"])


# --------------------------------------------------------------------------- class_counts
def test_class_counts_basic():
    classes = ["low", "low", "middle", "high", "high", "high"]
    assert class_counts(classes) == {"low": 2, "middle": 1, "high": 3}


def test_class_counts_ignores_empty_strings_and_unknown_labels():
    classes = ["low", "", "middle", "", "other", "high"]
    assert class_counts(classes) == {"low": 1, "middle": 1, "high": 1}


def test_class_counts_empty_input():
    assert class_counts([]) == {"low": 0, "middle": 0, "high": 0}


def test_class_counts_key_order():
    assert list(class_counts(["high"])) == ["low", "middle", "high"]


def test_class_counts_values_are_python_ints():
    counts = class_counts(np.array(["low", "high"]))
    assert all(type(v) is int for v in counts.values())


def test_class_counts_of_classification_output():
    counts = class_counts(classify_amplitudes([NAN] + ONE_TO_NINE))
    assert counts == {"low": 3, "middle": 3, "high": 3}
