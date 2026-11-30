"""
Written by Artificial Intelligence (AI) - Claude Sonnet 5.5
Tests for the suction detection module. To test the suction detection, run the following command in the terminal:
pytest tests/test_suctionDetection.py
Last modified: 30.11.2026
"""
import csv
from types import SimpleNamespace

import numpy as np
import pytest

from suction_detection import (
    CSV_COLUMNS,
    DEFAULT_MAX_GAP,
    DEFAULT_TOP_N,
    Suction,
    SuctionDetector,
    _nanmean,
    export_suction_csv,
    print_suction_report,
)

NAN = float("nan")

# Standard data: three suctions with max_gap=10
#   suction 1: t=0,1,2    heights 1,5,3
#   suction 2: t=20,21    heights 2,4
#   suction 3: t=50       height  7
TIMES = [0, 1, 2, 20, 21, 50]
VALUES = [1, 5, 3, 2, 4, 7]
PROMINENCES = [0.5, 2, 1, 0.1, 3, 4]

# Same peaks, shuffled, to test original-order handling
SHUFFLED_TIMES = [21, 0, 20, 1, 50, 2]
SHUFFLED_VALUES = [4, 1, 2, 5, 7, 3]


# --------------------------------------------------------------------------- helpers
def make_detector(times=TIMES, values=VALUES, properties=None, **kwargs):
    return SuctionDetector(**kwargs).detect(times, values, properties)


def make_peak_set(times=TIMES, values=VALUES, properties=None, channel=0, label="A"):
    return SimpleNamespace(x=np.asarray(times, dtype=float), y=np.asarray(values),
                           properties=properties or {}, channel=channel, label=label)


def make_result(*peak_sets):
    return SimpleNamespace(peak_sets=list(peak_sets))


class FakeOut:
    """Records the calls `add_to_result` makes to `AnalysisResult.peaks`."""

    def __init__(self):
        self.calls = []

    def peaks(self, times, values, channel, label, properties):
        self.calls.append((times, values, channel, label, properties))


def line_starting(text, prefix):
    return next(line for line in text.splitlines() if line.startswith(prefix))


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------- constants
def test_constants():
    assert DEFAULT_MAX_GAP == 10.0
    assert DEFAULT_TOP_N == 3


# --------------------------------------------------------------------------- _nanmean
def test_nanmean_ignores_nan():
    assert _nanmean([1, NAN, 3]) == 2.0


@pytest.mark.parametrize("values", [[], [NAN], [NAN, NAN]])
def test_nanmean_without_values_is_nan(values):
    assert np.isnan(_nanmean(values))


# --------------------------------------------------------------------------- Suction
class TestSuction:
    @staticmethod
    def make(values=(1, 5, 3), times=(0.0, 1.0, 2.0), properties=None):
        return Suction(number=1, indices=np.arange(len(values)), times=np.array(times),
                       values=np.array(values, dtype=float), properties=properties or {})

    def test_basic_properties(self):
        s = self.make()
        assert s.n_peaks == 3
        assert s.start == 0.0
        assert s.end == 2.0
        assert s.duration == 2.0

    def test_largest_peak(self):
        s = self.make()
        assert s.largest_peak_index == 1
        assert s.largest_peak_value == 5.0
        assert s.largest_peak_time == 1.0

    def test_largest_peak_tie_returns_first(self):
        assert self.make(values=(5, 5, 1)).largest_peak_index == 0

    def test_top_peak_indices_highest_first(self):
        np.testing.assert_array_equal(self.make().top_peak_indices(2), [1, 2])

    def test_top_peak_indices_ties_keep_original_order(self):
        np.testing.assert_array_equal(self.make(values=(5, 5, 5)).top_peak_indices(2), [0, 1])

    def test_top_peak_indices_n_larger_than_size(self):
        np.testing.assert_array_equal(self.make().top_peak_indices(10), [1, 2, 0])

    def test_top_mean_height(self):
        s = self.make()
        assert s.top_mean_height(2) == 4.0
        assert s.top_mean_height(1) == 5.0
        assert s.top_mean_height() == 3.0  # default n=3, mean of 1, 5, 3

    def test_top_mean_height_n_larger_than_size_uses_all_peaks(self):
        assert self.make().top_mean_height(10) == 3.0

    def test_top_mean_prominence(self):
        s = self.make(properties={"prominences": np.array([0.5, 2.0, 1.0])})
        assert s.top_mean_prominence(2) == pytest.approx(1.5)
        assert s.top_mean_prominence(1) == pytest.approx(2.0)

    def test_top_mean_prominence_missing_is_nan(self):
        assert np.isnan(self.make().top_mean_prominence())

    def test_height_variance_is_population_variance(self):
        assert self.make().height_variance == pytest.approx(8 / 3)

    def test_single_peak(self):
        s = self.make(values=(7,), times=(50.0,))
        assert s.n_peaks == 1
        assert s.duration == 0.0
        assert s.height_variance == 0.0
        assert s.largest_peak_value == 7.0
        assert s.top_mean_height() == 7.0

    def test_to_dict(self):
        assert self.make().to_dict() == {
            "number": 1, "start": 0.0, "end": 2.0, "duration": 2.0, "n_peaks": 3,
            "largest_peak_value": 5.0, "largest_peak_time": 1.0,
        }

    def test_to_dict_uses_plain_python_types(self):
        d = self.make().to_dict()
        assert type(d["number"]) is int and type(d["n_peaks"]) is int
        for key in ("start", "end", "duration", "largest_peak_value", "largest_peak_time"):
            assert type(d[key]) is float

    def test_to_csv_row(self):
        s = self.make(properties={"prominences": np.array([0.5, 2.0, 1.0])})
        row = s.to_csv_row(top_n=2)
        assert list(row) == [
            "number", "start", "end", "duration", "n_peaks", "largest_peak_value",
            "largest_peak_time", "top_mean_height", "top_mean_prominence", "height_variance",
        ]
        assert row["top_mean_height"] == 4.0
        assert row["top_mean_prominence"] == pytest.approx(1.5)
        assert row["height_variance"] == pytest.approx(8 / 3)

    def test_to_csv_row_default_top_n(self):
        assert self.make().to_csv_row()["top_mean_height"] == 3.0


# --------------------------------------------------------------------------- SuctionDetector: init
def test_default_max_gap():
    assert SuctionDetector().max_gap == 10.0


def test_max_gap_is_stored_as_float():
    assert type(SuctionDetector(max_gap=5).max_gap) is float


@pytest.mark.parametrize("max_gap", [0, -1, -0.001])
def test_non_positive_max_gap_raises(max_gap):
    with pytest.raises(ValueError, match="max_gap"):
        SuctionDetector(max_gap=max_gap)


def test_new_detector_is_empty():
    d = SuctionDetector()
    assert d.count == 0
    assert d.suctions == []
    assert d.n_peaks_total == 0


# --------------------------------------------------------------------------- SuctionDetector: detect
def test_detect_groups_by_gap():
    d = make_detector()
    assert d.count == 3
    assert [s.n_peaks for s in d.suctions] == [3, 2, 1]
    assert [s.number for s in d.suctions] == [1, 2, 3]
    np.testing.assert_array_equal(d.suctions[0].times, [0, 1, 2])
    np.testing.assert_array_equal(d.suctions[1].times, [20, 21])
    np.testing.assert_array_equal(d.suctions[2].times, [50])
    np.testing.assert_array_equal(d.suctions[0].values, [1, 5, 3])
    np.testing.assert_array_equal(d.suctions[1].values, [2, 4])
    np.testing.assert_array_equal(d.suctions[2].values, [7])


def test_detect_returns_self():
    d = SuctionDetector()
    assert d.detect(TIMES, VALUES) is d


def test_detect_sets_n_peaks_total():
    assert make_detector().n_peaks_total == 6


def test_gap_equal_to_max_gap_stays_in_same_suction():
    assert make_detector([0, 10], [1, 1]).count == 1


def test_gap_just_above_max_gap_splits():
    assert make_detector([0, 10.001], [1, 1]).count == 2


def test_custom_max_gap():
    assert make_detector(max_gap=100).count == 1
    assert make_detector(max_gap=0.5).count == 6


def test_suction_can_be_longer_than_max_gap_because_peaks_chain():
    d = make_detector([0, 8, 16, 24], [1, 1, 1, 1], max_gap=10)
    assert d.count == 1
    assert d.suctions[0].duration == 24.0


def test_unsorted_times_are_sorted_within_suctions():
    d = make_detector(SHUFFLED_TIMES, SHUFFLED_VALUES)
    assert d.count == 3
    np.testing.assert_array_equal(d.suctions[0].times, [0, 1, 2])
    np.testing.assert_array_equal(d.suctions[0].values, [1, 5, 3])
    np.testing.assert_array_equal(d.suctions[1].times, [20, 21])
    np.testing.assert_array_equal(d.suctions[1].values, [2, 4])


def test_indices_refer_to_original_peak_order():
    d = make_detector(SHUFFLED_TIMES, SHUFFLED_VALUES)
    np.testing.assert_array_equal(d.suctions[0].indices, [1, 3, 5])
    np.testing.assert_array_equal(d.suctions[1].indices, [2, 0])
    np.testing.assert_array_equal(d.suctions[2].indices, [4])


def test_duplicate_times_form_one_suction():
    d = make_detector([1, 1, 1], [1, 2, 3])
    assert d.count == 1
    assert d.suctions[0].duration == 0.0


def test_single_peak():
    d = make_detector([3.5], [9])
    assert d.count == 1
    assert d.suctions[0].n_peaks == 1


def test_empty_input():
    d = make_detector([], [])
    assert d.count == 0
    assert d.n_peaks_total == 0
    assert d.get_suction_info() == []
    assert d.get_peak_info() == []
    assert d.peak_labels().shape == (0,)
    assert np.isnan(d.mean_height_variance)


def test_detect_again_replaces_previous_results():
    d = make_detector()
    d.detect([0, 1], [1, 2])
    assert d.count == 1
    assert d.n_peaks_total == 2


def test_detect_accepts_numpy_arrays():
    d = SuctionDetector().detect(np.array(TIMES, dtype=float), np.array(VALUES))
    assert d.count == 3


def test_detect_properties_are_split_per_suction():
    d = make_detector(properties={"prominences": PROMINENCES})
    np.testing.assert_allclose(d.suctions[0].properties["prominences"], [0.5, 2, 1])
    np.testing.assert_allclose(d.suctions[1].properties["prominences"], [0.1, 3])
    np.testing.assert_allclose(d.suctions[2].properties["prominences"], [4])


def test_detect_properties_follow_time_sorting():
    props = {"prominences": [10, 20, 30, 40, 50, 60]}
    d = make_detector(SHUFFLED_TIMES, SHUFFLED_VALUES, props)
    np.testing.assert_array_equal(d.suctions[0].properties["prominences"], [20, 40, 60])
    np.testing.assert_array_equal(d.suctions[1].properties["prominences"], [30, 10])


def test_detect_drops_properties_of_wrong_length_and_scalars():
    props = {"prominences": PROMINENCES, "too_short": [1, 2], "scalar": 5}
    d = make_detector(properties=props)
    assert set(d.suctions[0].properties) == {"prominences"}


def test_detect_properties_none_gives_empty_properties():
    d = make_detector(properties=None)
    assert all(s.properties == {} for s in d.suctions)


@pytest.mark.parametrize("bad_time", [NAN, float("inf"), -float("inf")])
def test_non_finite_times_raise(bad_time):
    with pytest.raises(ValueError, match="finite"):
        make_detector([0, bad_time], [1, 2])


def test_times_must_be_one_dimensional():
    with pytest.raises(ValueError, match="one-dimensional"):
        make_detector([[0, 1], [2, 3]], [[1, 2], [3, 4]])


def test_times_and_values_must_have_same_shape():
    with pytest.raises(ValueError, match="same shape"):
        make_detector([0, 1, 2], [1, 2])


# --------------------------------------------------------------------------- SuctionDetector: from_peak_set
def test_from_peak_set_detects_suctions():
    d = SuctionDetector.from_peak_set(make_peak_set())
    assert d.count == 3
    assert d.max_gap == DEFAULT_MAX_GAP


def test_from_peak_set_forwards_kwargs():
    d = SuctionDetector.from_peak_set(make_peak_set(), max_gap=100)
    assert d.max_gap == 100.0
    assert d.count == 1


def test_from_peak_set_uses_properties():
    d = SuctionDetector.from_peak_set(make_peak_set(properties={"prominences": PROMINENCES}))
    np.testing.assert_allclose(d.suctions[1].properties["prominences"], [0.1, 3])


def test_from_peak_set_invalid_max_gap_raises():
    with pytest.raises(ValueError):
        SuctionDetector.from_peak_set(make_peak_set(), max_gap=0)


# --------------------------------------------------------------------------- SuctionDetector: results
def test_mean_height_variance():
    # variances: 8/3, 1, 0
    assert make_detector().mean_height_variance == pytest.approx(11 / 9)


def test_mean_height_variance_without_suctions_is_nan():
    assert np.isnan(SuctionDetector().mean_height_variance)


def test_get_suction_info_list():
    info = make_detector().get_suction_info()
    assert info == [
        {"number": 1, "start": 0.0, "end": 2.0, "duration": 2.0, "n_peaks": 3,
         "largest_peak_value": 5.0, "largest_peak_time": 1.0},
        {"number": 2, "start": 20.0, "end": 21.0, "duration": 1.0, "n_peaks": 2,
         "largest_peak_value": 4.0, "largest_peak_time": 21.0},
        {"number": 3, "start": 50.0, "end": 50.0, "duration": 0.0, "n_peaks": 1,
         "largest_peak_value": 7.0, "largest_peak_time": 50.0},
    ]


def test_get_suction_info_single():
    assert make_detector().get_suction_info(2) == {
        "number": 2, "start": 20.0, "end": 21.0, "duration": 1.0, "n_peaks": 2,
        "largest_peak_value": 4.0, "largest_peak_time": 21.0,
    }


@pytest.mark.parametrize("number", [0, 4, -1, 100])
def test_get_suction_info_unknown_number_raises(number):
    with pytest.raises(KeyError):
        make_detector().get_suction_info(number)


def test_get_suction_info_on_empty_detector_with_number_raises():
    with pytest.raises(KeyError):
        SuctionDetector().get_suction_info(1)


def test_peak_labels_in_original_order():
    np.testing.assert_array_equal(make_detector().peak_labels(), [1, 1, 1, 2, 2, 3])
    np.testing.assert_array_equal(
        make_detector(SHUFFLED_TIMES, SHUFFLED_VALUES).peak_labels(), [2, 1, 2, 1, 3, 1]
    )


def test_peak_labels_before_detection_is_empty():
    assert SuctionDetector().peak_labels().shape == (0,)


def test_get_peak_info_single_peak():
    assert make_detector().get_peak_info(1) == {
        "peak_index": 1, "time": 1.0, "value": 5.0, "suction_number": 1,
        "position_in_suction": 2, "is_largest_in_suction": True,
        "suction_start": 0.0, "suction_end": 2.0, "suction_n_peaks": 3,
    }


def test_get_peak_info_peak_that_is_not_largest():
    assert make_detector().get_peak_info(3) == {
        "peak_index": 3, "time": 20.0, "value": 2.0, "suction_number": 2,
        "position_in_suction": 1, "is_largest_in_suction": False,
        "suction_start": 20.0, "suction_end": 21.0, "suction_n_peaks": 2,
    }


def test_get_peak_info_list_is_in_original_order():
    rows = make_detector(SHUFFLED_TIMES, SHUFFLED_VALUES).get_peak_info()
    assert [r["peak_index"] for r in rows] == [0, 1, 2, 3, 4, 5]
    assert [r["time"] for r in rows] == SHUFFLED_TIMES
    assert [r["value"] for r in rows] == SHUFFLED_VALUES
    assert [r["suction_number"] for r in rows] == [2, 1, 2, 1, 3, 1]
    assert [r["position_in_suction"] for r in rows] == [2, 1, 1, 2, 1, 3]
    assert [r["is_largest_in_suction"] for r in rows] == [True, False, False, True, True, False]


def test_get_peak_info_exactly_one_largest_per_suction():
    rows = make_detector().get_peak_info()
    for number in (1, 2, 3):
        flags = [r["is_largest_in_suction"] for r in rows if r["suction_number"] == number]
        assert sum(flags) == 1


@pytest.mark.parametrize("peak_index", [-1, 6, 100])
def test_get_peak_info_out_of_range_raises(peak_index):
    with pytest.raises(IndexError):
        make_detector().get_peak_info(peak_index)


def test_add_to_result_adds_one_peak_set_per_suction():
    out = FakeOut()
    make_detector(properties={"prominences": PROMINENCES}).add_to_result(out, channel=2)
    assert len(out.calls) == 3
    times, values, channel, label, props = out.calls[1]
    np.testing.assert_array_equal(times, [20, 21])
    np.testing.assert_array_equal(values, [2, 4])
    assert channel == 2
    assert label == "Suction 2"
    np.testing.assert_allclose(props["prominences"], [0.1, 3])
    assert [c[3] for c in out.calls] == ["Suction 1", "Suction 2", "Suction 3"]


def test_add_to_result_custom_label_prefix():
    out = FakeOut()
    make_detector().add_to_result(out, channel=0, label_prefix="Run")
    assert [c[3] for c in out.calls] == ["Run 1", "Run 2", "Run 3"]


def test_add_to_result_with_no_suctions_adds_nothing():
    out = FakeOut()
    SuctionDetector().add_to_result(out, channel=0)
    assert out.calls == []


# --------------------------------------------------------------------------- report
class TestReport:
    def test_header(self):
        lines = make_detector().report().splitlines()
        assert lines[0] == "=" * 78
        assert lines[1] == "SUCTION REPORT"
        assert lines[2] == "=" * 78

    def test_title(self):
        assert "SUCTION REPORT - My title" in make_detector().report("My title").splitlines()

    def test_counts_and_gap_are_stated(self):
        text = make_detector().report()
        assert "Peaks: 6" in text
        assert "> 10 s" in text
        assert "Suctions detected: 3" in text

    def test_custom_gap_is_stated(self):
        assert "> 2.5 s" in make_detector(max_gap=2.5).report()

    def test_no_peaks(self):
        text = SuctionDetector().report()
        assert "Peaks: 0" in text
        assert "Suctions detected: 0" in text
        assert "height var." not in text
        assert "Mean suction length" not in text
        assert text.splitlines()[-1] == "=" * 78

    def test_table_has_header_and_one_row_per_suction(self):
        lines = make_detector().report().splitlines()
        header_idx = next(i for i, line in enumerate(lines) if "height var." in line)
        assert "top3 height" in lines[header_idx]
        assert "top3 prom." in lines[header_idx]
        rows = lines[header_idx + 1: header_idx + 4]
        assert [row.split()[0] for row in rows] == ["1", "2", "3"]
        assert [row.split()[1] for row in rows] == ["3", "2", "1"]  # peaks
        assert rows[0].split()[2:5] == ["0.000", "2.000", "2.000"]  # start, end, length

    def test_top_n_changes_table_header_and_means(self):
        text = make_detector().report(top_n=2)
        assert "top2 height" in text
        assert line_starting(text, "Mean top-2 peak height").endswith("4.67")  # (4 + 3 + 7) / 3

    def test_overall_averages(self):
        text = make_detector(properties={"prominences": PROMINENCES}).report()
        assert line_starting(text, "Mean top-3 peak height").endswith("4.33")      # (3 + 3 + 7) / 3
        assert line_starting(text, "Mean top-3 peak prominence").endswith("2.24")
        assert line_starting(text, "Mean peak height variance").endswith("1.22")   # 11 / 9
        assert line_starting(text, "Mean suction length").endswith("1.000 s")      # (2 + 1 + 0) / 3

    def test_missing_prominence_is_shown_as_nan(self):
        text = make_detector().report()
        assert line_starting(text, "Mean top-3 peak prominence").endswith("nan")


# --------------------------------------------------------------------------- print_suction_report
def test_print_report_without_peak_sets(capsys):
    print_suction_report(make_result())
    assert "no peak sets in the analysis result" in capsys.readouterr().out


def test_print_report_one_report_per_peak_set(capsys):
    result = make_result(make_peak_set(channel=0, label="First"),
                         make_peak_set(channel=2, label="Second"))
    print_suction_report(result)
    out = capsys.readouterr().out
    assert out.count("SUCTION REPORT") == 2
    assert "SUCTION REPORT - Channel 1 [First]" in out
    assert "SUCTION REPORT - Channel 3 [Second]" in out


def test_print_report_forwards_max_gap_and_top_n(capsys):
    print_suction_report(make_result(make_peak_set()), max_gap=100, top_n=2)
    out = capsys.readouterr().out
    assert "Suctions detected: 1" in out
    assert "> 100 s" in out
    assert "top2 height" in out


# --------------------------------------------------------------------------- CSV export
def test_csv_columns_constant():
    assert CSV_COLUMNS == [
        "channel", "label", "number", "start", "end", "duration", "n_peaks",
        "largest_peak_value", "largest_peak_time",
        "top_mean_height", "top_mean_prominence", "height_variance",
    ]


def test_csv_returns_row_count_and_writes_header(tmp_path):
    path = tmp_path / "out.csv"
    n = export_suction_csv(make_result(make_peak_set()), path)
    assert n == 3
    with open(path, newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == CSV_COLUMNS


def test_csv_row_values(tmp_path):
    path = tmp_path / "out.csv"
    export_suction_csv(make_result(make_peak_set(label="A", channel=0)), path)
    rows = read_csv(path)
    assert len(rows) == 3
    first = rows[0]
    assert first["channel"] == "1"  # channels are written 1-based
    assert first["label"] == "A"
    assert first["number"] == "1"
    assert float(first["start"]) == 0.0
    assert float(first["end"]) == 2.0
    assert float(first["duration"]) == 2.0
    assert first["n_peaks"] == "3"
    assert float(first["largest_peak_value"]) == 5.0
    assert float(first["largest_peak_time"]) == 1.0
    assert float(first["top_mean_height"]) == 3.0
    assert float(first["height_variance"]) == pytest.approx(8 / 3)
    assert [r["number"] for r in rows] == ["1", "2", "3"]


def test_csv_nan_prominence_is_empty_cell(tmp_path):
    path = tmp_path / "out.csv"
    export_suction_csv(make_result(make_peak_set()), path)
    assert all(r["top_mean_prominence"] == "" for r in read_csv(path))


def test_csv_prominence_is_written_when_available(tmp_path):
    path = tmp_path / "out.csv"
    peak_set = make_peak_set(properties={"prominences": PROMINENCES})
    export_suction_csv(make_result(peak_set), path, top_n=2)
    rows = read_csv(path)
    assert [float(r["top_mean_prominence"]) for r in rows] == pytest.approx([1.5, 1.55, 4.0])


def test_csv_multiple_peak_sets(tmp_path):
    path = tmp_path / "out.csv"
    result = make_result(make_peak_set(channel=0, label="A"),
                         make_peak_set([0, 1], [1, 2], channel=1, label="B"))
    n = export_suction_csv(result, path)
    rows = read_csv(path)
    assert n == 4
    assert [(r["channel"], r["label"], r["number"]) for r in rows] == [
        ("1", "A", "1"), ("1", "A", "2"), ("1", "A", "3"), ("2", "B", "1"),
    ]


def test_csv_max_gap_override(tmp_path):
    path = tmp_path / "out.csv"
    n = export_suction_csv(make_result(make_peak_set()), path, max_gap=100)
    assert n == 1
    assert read_csv(path)[0]["n_peaks"] == "6"


def test_csv_top_n_override(tmp_path):
    path = tmp_path / "out.csv"
    export_suction_csv(make_result(make_peak_set()), path, top_n=1)
    heights = [float(r["top_mean_height"]) for r in read_csv(path)]
    assert heights == [5.0, 4.0, 7.0]


def test_csv_without_peak_sets_writes_only_header(tmp_path):
    path = tmp_path / "out.csv"
    n = export_suction_csv(make_result(), path)
    assert n == 0
    assert read_csv(path) == []
    assert path.read_text(encoding="utf-8").strip() == ",".join(CSV_COLUMNS)


def test_csv_peak_set_without_peaks_adds_no_rows(tmp_path):
    path = tmp_path / "out.csv"
    n = export_suction_csv(make_result(make_peak_set([], [])), path)
    assert n == 0
    assert read_csv(path) == []


def test_csv_accepts_string_path(tmp_path):
    path = str(tmp_path / "out.csv")
    assert export_suction_csv(make_result(make_peak_set()), path) == 3


def test_csv_label_with_comma_and_unicode_roundtrips(tmp_path):
    path = tmp_path / "out.csv"
    export_suction_csv(make_result(make_peak_set(label="a,b ä")), path)
    assert read_csv(path)[0]["label"] == "a,b ä"


def test_csv_overwrites_existing_file(tmp_path):
    path = tmp_path / "out.csv"
    path.write_text("old content\n" * 50, encoding="utf-8")
    export_suction_csv(make_result(make_peak_set()), path)
    assert "old content" not in path.read_text(encoding="utf-8")