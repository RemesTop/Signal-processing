"""
Unit tests for peak_finder.py (analysis functions, filters, baseline correction, peak finding).

WRITTEN BY ARTIFICIAL INTELLIGENCE (AI) - CLAUDE SONNET 5.5 AND GPT-6 LUNA
To test the peak finder, run the following command in the terminal:
pytest tests/test_peakfinder.py
Last modified: 30.11.2026
"""
import dataclasses
import inspect
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

import peak_finder as pf

FS = 1000  # sample rate used for most synthetic test signals (Hz)
REALISTIC_FS = 20_000  # used where the GUI default parameters need a realistic sample rate
KNOWN_PEAKS = [0.5, 1.0, 1.5]
PEAKS = {"prominence": 40}  # what the GUI passes as default prominence

# --------------------------------------------------------------- helpers


@dataclass
class FakeSlice:
    """Minimal stand-in for signal_classes.Slice."""
    data: np.ndarray
    time: np.ndarray
    sample_rate: float
    channel_indices: list


class FakeResult:
    """Minimal stand-in for signal_classes.AnalysisResult.

    Records every call to line(time, y, channel, label) and
    peaks(time, y, channel, label, properties=None).
    """

    def __init__(self):
        self.lines = []
        self.peak_calls = []

    def line(self, time, y, channel, label):
        self.lines.append({"time": time, "y": y, "channel": channel, "label": label})

    def peaks(self, time, y, channel, label, properties=None):
        self.peak_calls.append({"time": time, "y": y, "channel": channel,
                                "label": label, "properties": properties})


def make_signal(peak_times=tuple(KNOWN_PEAKS), duration=2.0, amplitude=100.0,
                sigma=0.02, offset=0.0, n_channels=1, seed=0, fs=FS):
    """Gaussian peaks on a flat baseline with a little noise.
    Returns (time, data) where data has shape (n_samples, n_channels)."""
    rng = np.random.default_rng(seed)
    time = np.arange(int(duration * fs)) / fs
    signal = np.zeros_like(time)
    for t0 in peak_times:
        signal += amplitude * np.exp(-0.5 * ((time - t0) / sigma) ** 2)
    data = np.column_stack([signal + offset + rng.normal(0, 1, time.size)
                            for _ in range(n_channels)])
    return time, data


def make_slice(channel_indices=(0,), n_channels=1, fs=FS, **kwargs):
    time, data = make_signal(n_channels=n_channels, fs=fs, **kwargs)
    return FakeSlice(data, time, fs, list(channel_indices))


def assert_peaks_near(found_times, expected_times, tol=0.02):
    found_times = np.sort(np.asarray(found_times))
    assert len(found_times) == len(expected_times)
    np.testing.assert_allclose(found_times, expected_times, atol=tol)


def roughness(y):
    """Standard deviation of sample-to-sample differences (lower = smoother)."""
    return np.std(np.diff(np.asarray(y)))


@pytest.fixture
def out():
    return FakeResult()


@pytest.fixture
def clean_registry():
    """Restore ANALYSIS_FUNCTIONS after a test that registers functions."""
    saved = dict(pf.ANALYSIS_FUNCTIONS)
    yield pf.ANALYSIS_FUNCTIONS
    pf.ANALYSIS_FUNCTIONS.clear()
    pf.ANALYSIS_FUNCTIONS.update(saved)


@pytest.fixture
def fake_pybaselines(monkeypatch):
    """Replace pybaselines.morphological.jbcd with a recorder returning a constant baseline of 4.
    Works whether or not pybaselines is installed."""
    calls = []

    def jbcd(x, half_window):
        calls.append({"x": x.copy(), "half_window": half_window})
        return np.full_like(x, 4.0), {"fake": True}

    module = SimpleNamespace(morphological=SimpleNamespace(jbcd=jbcd))
    monkeypatch.setitem(pf.sys.modules, "pybaselines", module)
    monkeypatch.setattr(pf, "pybaselines", module, raising=False)
    return calls


# --------------------------------------------------------------- AnalysisParameter / AnalysisFunction


class TestAnalysisParameter:
    def test_label_and_comment_default_to_none(self):
        p = pf.AnalysisParameter("height", 5)
        assert p.name == "height"
        assert p.default == 5
        assert p.label is None
        assert p.comment is None

    def test_label_and_comment_are_stored(self):
        p = pf.AnalysisParameter("height", 5, "Peak height", "Some help")
        assert p.label == "Peak height"
        assert p.comment == "Some help"

    def test_is_frozen(self):
        p = pf.AnalysisParameter("height", 5)
        with pytest.raises(dataclasses.FrozenInstanceError):
            p.default = 10


class TestAnalysisFunction:
    @pytest.fixture
    def func(self):
        return pf.AnalysisFunction(
            key="f",
            title="F",
            function=lambda s, out: None,
            parameters=(
                pf.AnalysisParameter("a", 1),
                pf.AnalysisParameter("b", None),
                pf.AnalysisParameter("c", 0.5),
            ),
        )

    def test_defaults(self, func):
        assert func.defaults == {"a": 1, "b": None, "c": 0.5}

    def test_defaults_empty_without_parameters(self):
        f = pf.AnalysisFunction("f", "F", lambda s, out: None)
        assert f.defaults == {}

    def test_parameters_for_call_keeps_set_values(self, func):
        assert func.parameters_for_call({"a": 2, "b": 3}) == {"a": 2, "b": 3}

    def test_parameters_for_call_drops_none_when_default_is_none(self, func):
        # "b" has default None -> an unset (None) value is left out
        assert func.parameters_for_call({"a": 2, "b": None}) == {"a": 2}

    def test_parameters_for_call_keeps_none_when_default_is_not_none(self, func):
        # "a" has a non-None default -> explicit None is the user's choice, keep it
        assert func.parameters_for_call({"a": None}) == {"a": None}

    def test_parameters_for_call_unknown_none_parameter_is_dropped(self, func):
        assert func.parameters_for_call({"zzz": None}) == {}

    def test_parameters_for_call_empty(self, func):
        assert func.parameters_for_call({}) == {}


# --------------------------------------------------------------- registry / decorator

EXPECTED_REGISTRY = {
    "Raw signal with peaks": "raw_signal_with_peaks",
    "Processed": "full_processing",
    "SciPy decimation": "scipy_decimation",
    "Custom decimation": "custom_decimation",
    "Extra low-pass": "extra_lowpass",
    "Band-pass filter": "band_pass_filter",
    "Savitzky-Golay filter": "savitzy_golay",
    "Gaussian kernel filter": "gaussian_kernel",
    "Moving average filter": "moving_average",
    "Median filter": "median_filtered",
    "Baseline correction": "baseline_correction",
    "Baseline correction pybaselines": "baseline_correction_pybaselines",
}
REGISTERED_TITLES = list(pf.ANALYSIS_FUNCTIONS)


class TestRegistry:
    @pytest.mark.parametrize("title, key", EXPECTED_REGISTRY.items())
    def test_builtin_functions_are_registered(self, title, key):
        entry = pf.ANALYSIS_FUNCTIONS[title]
        assert entry.key == key
        assert entry.title == title
        assert entry.function is getattr(pf, key)

    def test_example_analysis_is_not_registered(self):
        keys = {f.key for f in pf.ANALYSIS_FUNCTIONS.values()}
        assert "example_analysis" not in keys

    def test_decorator_returns_original_function(self, clean_registry):
        def my_func(s, out):
            pass

        assert pf.analysis_function("My title")(my_func) is my_func

    def test_decorator_registers_under_title(self, clean_registry):
        params = (pf.AnalysisParameter("x", 1),)

        @pf.analysis_function("Registered", params)
        def my_func(s, out):
            pass

        entry = clean_registry["Registered"]
        assert entry.key == "my_func"
        assert entry.function is my_func
        assert entry.parameters == params

    def test_same_title_overwrites(self, clean_registry):
        @pf.analysis_function("Dup")
        def first(s, out): ...

        @pf.analysis_function("Dup")
        def second(s, out): ...

        assert clean_registry["Dup"].function is second

    @pytest.mark.parametrize("title", REGISTERED_TITLES)
    def test_every_registered_function_has_peak_parameters(self, title):
        names = {p.name for p in pf.ANALYSIS_FUNCTIONS[title].parameters}
        assert {p.name for p in pf.FIND_PEAKS_PARAMETERS} <= names

    @pytest.mark.parametrize("title", REGISTERED_TITLES)
    def test_default_prominence_is_40(self, title):
        assert pf.ANALYSIS_FUNCTIONS[title].defaults["prominence"] == 40

    @pytest.mark.parametrize("title", REGISTERED_TITLES)
    def test_parameter_names_are_unique(self, title):
        names = [p.name for p in pf.ANALYSIS_FUNCTIONS[title].parameters]
        assert len(names) == len(set(names))

    @pytest.mark.parametrize("title", REGISTERED_TITLES)
    def test_every_gui_parameter_is_accepted_by_the_function(self, title):
        entry = pf.ANALYSIS_FUNCTIONS[title]
        signature = inspect.signature(entry.function).parameters
        accepts_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.values())
        peak_names = {p.name for p in pf.FIND_PEAKS_PARAMETERS}
        for p in entry.parameters:
            assert p.name in signature or (accepts_kwargs and p.name in peak_names), p.name

    @pytest.mark.parametrize("title", REGISTERED_TITLES)
    def test_gui_defaults_match_function_signature_defaults(self, title):
        entry = pf.ANALYSIS_FUNCTIONS[title]
        signature = inspect.signature(entry.function).parameters
        mismatches = {}
        for p in entry.parameters:
            sig_param = signature.get(p.name)
            if (sig_param is not None and sig_param.default is not inspect.Parameter.empty
                    and sig_param.default != p.default):
                mismatches[p.name] = {"gui_default": p.default, "function_default": sig_param.default}
        assert not mismatches

    def test_processed_gui_defaults(self):
        assert pf.ANALYSIS_FUNCTIONS["Processed"].defaults == {
            "height": 70, "threshold": None, "distance": None, "prominence": 40,
            "width": (None, None), "wlen": None, "rel_height": 0.5, "plateau_size": None,
            "width_height_ratio": (None, 2), "decimation_factor": 10,
            "additional_filter": False, "window_length": 21, "polyorder": 3,
            "block_size": 10, "baseline_window": 600, "bias": None,
        }

    def test_processed_keeps_explicit_none_height_but_drops_none_bias(self):
        entry = pf.ANALYSIS_FUNCTIONS["Processed"]
        assert entry.parameters_for_call({"height": None, "bias": None}) == {"height": None}


class TestFindPeaksParameters:
    def test_names_match_scipy_find_peaks_options(self):
        names = [p.name for p in pf.FIND_PEAKS_PARAMETERS]
        assert names == ["height", "threshold", "distance", "prominence",
                         "width", "wlen", "rel_height", "plateau_size"]

    def test_defaults(self):
        defaults = {p.name: p.default for p in pf.FIND_PEAKS_PARAMETERS}
        assert defaults["rel_height"] == 0.5
        assert defaults["prominence"] == 40
        assert defaults["width"] == (None, None)
        assert defaults["height"] is None
        assert defaults["distance"] is None

    def test_modified_defaults_applied(self):
        params = {p.name: p.default for p in pf._find_peaks_parameters(prominence=50, height=3)}
        assert params["prominence"] == 50
        assert params["height"] == 3
        assert params["rel_height"] == 0.5  # untouched

    def test_labels_and_comments_are_kept(self):
        by_name = {p.name: p for p in pf._find_peaks_parameters(height=3)}
        assert by_name["height"].label == "Peak height"
        assert by_name["threshold"].comment is not None

    def test_no_overrides_equals_originals(self):
        assert pf._find_peaks_parameters() == pf.FIND_PEAKS_PARAMETERS

    def test_unknown_override_is_ignored(self):
        assert pf._find_peaks_parameters(not_a_param=1) == pf.FIND_PEAKS_PARAMETERS


# --------------------------------------------------------------- butterworth_lowpass_filter


class TestButterworthLowpass:
    def test_output_has_same_shape(self):
        x = np.random.default_rng(0).normal(size=500)
        assert pf.butterworth_lowpass_filter(x, cutoff=50, fs=1000).shape == x.shape

    def test_removes_high_frequency_keeps_low(self):
        fs = 2000
        t = np.arange(4000) / fs
        low = np.sin(2 * np.pi * 10 * t)
        high = np.sin(2 * np.pi * 400 * t)
        y = pf.butterworth_lowpass_filter(low + high, cutoff=50, fs=fs)
        middle = slice(500, -500)  # ignore edge effects
        np.testing.assert_allclose(y[middle], low[middle], atol=0.05)

    def test_constant_signal_is_unchanged(self):
        y = pf.butterworth_lowpass_filter(np.full(300, 7.0), cutoff=50, fs=1000)
        np.testing.assert_allclose(y, 7.0, atol=1e-6)

    def test_zero_phase(self):
        # A peak should stay at the same index after filtering (filtfilt)
        x = np.zeros(1000)
        x[500] = 1.0
        y = pf.butterworth_lowpass_filter(x, cutoff=100, fs=1000)
        assert np.argmax(y) == 500

    @pytest.fixture
    def butter_spy(self, monkeypatch):
        """Record the arguments passed to scipy's butter()."""
        calls = []
        real_butter = pf.butter

        def spy(order, cutoff, *args, **kwargs):
            calls.append({"order": order, "cutoff": cutoff})
            return real_butter(order, cutoff, *args, **kwargs)

        monkeypatch.setattr(pf, "butter", spy)
        return calls

    def test_cutoff_none_uses_max_cutoff(self, butter_spy):
        # fs=1000, factor 10 -> output Nyquist 50 Hz -> max cutoff 0.8 * 50 = 40
        pf.butterworth_lowpass_filter(np.zeros(500), cutoff=None, fs=1000, decimation_factor=10)
        assert butter_spy[0]["cutoff"] == pytest.approx(40)

    def test_cutoff_above_max_is_clamped(self, butter_spy):
        pf.butterworth_lowpass_filter(np.zeros(500), cutoff=1000, fs=1000, decimation_factor=10)
        assert butter_spy[0]["cutoff"] == pytest.approx(40)

    def test_cutoff_below_max_is_kept(self, butter_spy):
        pf.butterworth_lowpass_filter(np.zeros(500), cutoff=10, fs=1000, decimation_factor=10)
        assert butter_spy[0]["cutoff"] == pytest.approx(10)

    def test_custom_nyquist_multiplier(self, butter_spy):
        pf.butterworth_lowpass_filter(np.zeros(500), fs=1000, nyquist_cutoff_multiplier=0.5)
        assert butter_spy[0]["cutoff"] == pytest.approx(250)

    def test_order_is_forwarded(self, butter_spy):
        pf.butterworth_lowpass_filter(np.zeros(500), cutoff=50, fs=1000, order=2)
        assert butter_spy[0]["order"] == 2

    def test_default_sample_rate_is_used(self, butter_spy):
        pf.butterworth_lowpass_filter(np.zeros(500), cutoff=None)
        assert butter_spy[0]["cutoff"] == pytest.approx(0.8 * pf.DEFAULT_SAMPLE_RATE / 2)

    def test_short_signal_does_not_raise(self):
        # padlen is limited to x.size - 1
        y = pf.butterworth_lowpass_filter(np.arange(8, dtype=float), cutoff=50, fs=1000)
        assert y.shape == (8,)


# --------------------------------------------------------------- butterworth_bandpass_filter


class TestButterworthBandpass:
    def test_output_has_same_shape(self):
        x = np.random.default_rng(0).normal(size=500)
        assert pf.butterworth_bandpass_filter(x, 10, 100, fs=1000).shape == x.shape

    def test_keeps_band_and_removes_below_and_above(self):
        fs = 2000
        t = np.arange(8000) / fs
        in_band = np.sin(2 * np.pi * 100 * t)
        drift = 5 * np.sin(2 * np.pi * 1 * t)
        hiss = np.sin(2 * np.pi * 800 * t)
        y = pf.butterworth_bandpass_filter(in_band + drift + hiss, 50, 200, fs=fs)
        middle = slice(1000, -1000)
        np.testing.assert_allclose(y[middle], in_band[middle], atol=0.05)

    def test_constant_signal_becomes_zero(self):
        y = pf.butterworth_bandpass_filter(np.full(1000, 7.0), 10, 100, fs=1000)
        np.testing.assert_allclose(y, 0.0, atol=1e-6)

    def test_zero_phase(self):
        x = np.zeros(2000)
        x[1000] = 1.0
        y = pf.butterworth_bandpass_filter(x, 10, 200, fs=1000)
        assert np.argmax(y) == 1000

    def test_order_and_cutoffs_are_forwarded(self, monkeypatch):
        calls = []
        real_butter = pf.butter

        def spy(order, cutoff, *args, **kwargs):
            calls.append((order, cutoff, kwargs.get("btype")))
            return real_butter(order, cutoff, *args, **kwargs)

        monkeypatch.setattr(pf, "butter", spy)
        pf.butterworth_bandpass_filter(np.zeros(500), 10, 100, fs=1000, order=2)
        assert calls == [(2, (10, 100), "bandpass")]

    @pytest.mark.parametrize("low, high", [(10, 500), (10, 800), (100, 10)])
    def test_invalid_cutoffs_raise(self, low, high):
        with pytest.raises(ValueError):
            pf.butterworth_bandpass_filter(np.zeros(500), low, high, fs=1000)

    def test_short_signal_does_not_raise(self):
        y = pf.butterworth_bandpass_filter(np.arange(8, dtype=float), 10, 100, fs=1000)
        assert y.shape == (8,)


# --------------------------------------------------------------- remove_baseline_morphological


class TestRemoveBaselineMorphological:
    def test_constant_signal_becomes_zero(self):
        y = pf.remove_baseline_morphological(np.full(1000, 100.0))
        np.testing.assert_allclose(y, 0, atol=1e-9)

    def test_explicit_bias_is_subtracted(self):
        # baseline == 100 everywhere, so output is x - (100 + bias)
        y = pf.remove_baseline_morphological(np.full(1000, 100.0), bias=5.0)
        np.testing.assert_allclose(y, -5.0, atol=1e-9)

    def test_bias_zero_is_respected_not_replaced_by_estimate(self):
        # Noisy data: the baseline is a lower envelope, so the estimated bias
        # (median residual) is clearly non-zero.
        x = 50 + np.random.default_rng(0).normal(size=1000)
        y_zero = pf.remove_baseline_morphological(x, bias=0.0)
        y_auto = pf.remove_baseline_morphological(x)
        assert np.median(y_auto) == pytest.approx(0.0, abs=1e-9)  # bias=None -> estimated
        assert abs(np.median(y_zero)) > 0.1                       # bias=0 is used as given

    @pytest.mark.parametrize("n", [1, 5, 10, 11, 99, 100, 1234])
    def test_output_length_matches_input(self, n):
        x = np.random.default_rng(0).normal(size=n)
        assert pf.remove_baseline_morphological(x).shape == (n,)

    def test_input_is_not_modified(self):
        x = np.random.default_rng(0).normal(size=500)
        original = x.copy()
        pf.remove_baseline_morphological(x)
        np.testing.assert_array_equal(x, original)

    def test_removes_slow_ramp_and_keeps_peak(self):
        n = 2000
        ramp = 0.01 * np.arange(n)           # slow drift, 0 -> 20
        peak = np.zeros(n)
        peak[995:1005] = 50                   # narrow peak
        y = pf.remove_baseline_morphological(ramp + peak, block_size=10, baseline_window=400)

        assert abs(np.median(y)) < 1.0                        # drift removed
        assert 990 <= np.argmax(y) <= 1010                    # peak position kept
        assert y.max() > 40                                   # peak height mostly kept

    @pytest.mark.parametrize("bad", [0, -1, 1.5, "10", None])
    def test_invalid_block_size_raises(self, bad):
        with pytest.raises(ValueError, match="block_size"):
            pf.remove_baseline_morphological(np.zeros(100), block_size=bad)

    @pytest.mark.parametrize("bad", [0, -5, 2.5, "100", None])
    def test_invalid_baseline_window_raises(self, bad):
        with pytest.raises(ValueError, match="baseline_window"):
            pf.remove_baseline_morphological(np.zeros(100), baseline_window=bad)

    def test_numpy_integer_parameters_accepted(self):
        y = pf.remove_baseline_morphological(
            np.zeros(100), block_size=np.int64(10), baseline_window=np.int32(50))
        assert y.shape == (100,)

    def test_signal_shorter_than_block_size(self):
        y = pf.remove_baseline_morphological(np.array([1.0, 2.0, 3.0]), block_size=10)
        assert y.shape == (3,)


# --------------------------------------------------------------- scipy_find_peaks


class TestScipyFindPeaks:
    @pytest.fixture
    def simple(self):
        x = np.array([0, 1, 0, 3, 0, 2, 0], dtype=float)
        t = np.arange(len(x)) * 0.1
        return t, x

    def test_records_peaks_with_values(self, out, simple):
        t, x = simple
        pf.scipy_find_peaks(out, t, x, 0, "L", {})
        call = out.peak_calls[0]
        np.testing.assert_allclose(call["time"], [0.1, 0.3, 0.5])
        np.testing.assert_array_equal(call["y"], [1, 3, 2])

    def test_channel_and_label_are_forwarded(self, out, simple):
        t, x = simple
        pf.scipy_find_peaks(out, t, x, 2, "My label", {})
        assert out.peak_calls[0]["channel"] == 2
        assert out.peak_calls[0]["label"] == "My label"

    def test_options_are_forwarded(self, out, simple):
        t, x = simple
        pf.scipy_find_peaks(out, t, x, 0, "L", {"height": 2.5})
        np.testing.assert_allclose(out.peak_calls[0]["time"], [0.3])

    def test_unknown_options_are_ignored(self, out, simple):
        t, x = simple
        pf.scipy_find_peaks(out, t, x, 0, "L", {"decimation_factor": 5, "foo": "bar"})
        assert len(out.peak_calls[0]["time"]) == 3

    def test_properties_are_passed_on(self, out, simple):
        t, x = simple
        pf.scipy_find_peaks(out, t, x, 0, "L", {"prominence": 0})
        assert "prominences" in out.peak_calls[0]["properties"]

    def test_no_peaks_found(self, out):
        pf.scipy_find_peaks(out, np.arange(5.0), np.zeros(5), 0, "L", {})
        assert len(out.peak_calls[0]["time"]) == 0


class TestScipyFindPeaksWidthHeightRatio:
    """x has two triangular peaks (index 2 and 7). At half prominence both are
    1 sample wide, so width/height = 1/10 = 0.1 and 1/5 = 0.2."""

    OPTIONS = {"height": 0, "width": (None, None)}

    @pytest.fixture
    def data(self):
        x = np.array([0, 0, 10, 0, 0, 0, 0, 5, 0, 0], dtype=float)
        t = np.arange(len(x)) * 0.1
        return t, x

    def run(self, out, data, ratio, options=None):
        t, x = data
        pf.scipy_find_peaks(out, t, x, 0, "L", self.OPTIONS if options is None else options,
                            width_height_ratio=ratio)
        return out.peak_calls[0]

    def test_ratio_values_are_added_to_properties(self, out, data):
        call = self.run(out, data, (None, 1))
        np.testing.assert_allclose(call["properties"]["width/height ratio"], [0.1, 0.2])

    def test_upper_limit_removes_wide_peaks(self, out, data):
        call = self.run(out, data, (None, 0.15))
        np.testing.assert_allclose(call["time"], [0.2])
        np.testing.assert_array_equal(call["y"], [10])

    def test_lower_limit_removes_narrow_peaks(self, out, data):
        call = self.run(out, data, (0.15, None))
        np.testing.assert_allclose(call["time"], [0.7])
        np.testing.assert_array_equal(call["y"], [5])

    def test_scalar_ratio_is_a_lower_limit(self, out, data):
        call = self.run(out, data, 0.15)
        np.testing.assert_allclose(call["time"], [0.7])

    def test_all_properties_are_filtered_with_the_peaks(self, out, data):
        props = self.run(out, data, (None, 0.15))["properties"]
        assert set(props) >= {"peak_heights", "widths", "prominences", "width/height ratio"}
        assert all(len(v) == 1 for v in props.values())
        np.testing.assert_allclose(props["peak_heights"], [10])
        np.testing.assert_allclose(props["width/height ratio"], [0.1])

    def test_no_peak_passes(self, out, data):
        call = self.run(out, data, (None, 0.01))
        assert len(call["time"]) == 0
        assert len(call["properties"]["width/height ratio"]) == 0

    def test_none_disables_the_filter(self, out, data):
        call = self.run(out, data, None)
        assert len(call["time"]) == 2
        assert "width/height ratio" not in call["properties"]

    def test_filter_is_skipped_without_width_option(self, out, data):
        call = self.run(out, data, (None, 0.15), options={"height": 0})
        assert len(call["time"]) == 2
        assert "width/height ratio" not in call["properties"]

    def test_filter_is_skipped_without_height_option(self, out, data):
        call = self.run(out, data, (None, 0.15), options={"width": (None, None)})
        assert len(call["time"]) == 2
        assert "width/height ratio" not in call["properties"]


# --------------------------------------------------------------- analysis functions


class TestExampleAnalysis:
    def test_outputs_line_and_fixed_peaks(self, out):
        s = make_slice()
        pf.example_analysis(s, out)
        assert out.lines[0]["label"] == "Example"
        assert out.lines[0]["channel"] == 0
        np.testing.assert_array_equal(out.peak_calls[0]["time"], s.time[[10, 50, 100]])
        np.testing.assert_array_equal(out.peak_calls[0]["y"], s.data[[10, 50, 100], 0])
        assert out.peak_calls[0]["label"] == "Example"


class TestRawSignalWithPeaks:
    def test_line_is_unprocessed_signal(self, out):
        s = make_slice()
        pf.raw_signal_with_peaks(s, out)
        np.testing.assert_array_equal(out.lines[0]["y"], s.data[:, 0])
        np.testing.assert_array_equal(out.lines[0]["time"], s.time)
        assert out.lines[0]["label"] == "Raw"

    def test_finds_known_peaks(self, out):
        pf.raw_signal_with_peaks(make_slice(), out, **PEAKS)
        assert out.peak_calls[0]["label"] == "Raw"
        assert_peaks_near(out.peak_calls[0]["time"], KNOWN_PEAKS, tol=0.005)

    def test_only_requested_channels_are_processed(self, out):
        s = make_slice(channel_indices=(1,), n_channels=3)
        pf.raw_signal_with_peaks(s, out, **PEAKS)
        assert [l["channel"] for l in out.lines] == [1]
        assert [c["channel"] for c in out.peak_calls] == [1]

    def test_multiple_channels_get_separate_lines(self, out):
        s = make_slice(channel_indices=(0, 1), n_channels=2)
        pf.raw_signal_with_peaks(s, out, **PEAKS)
        assert [l["channel"] for l in out.lines] == [0, 1]
        assert [c["channel"] for c in out.peak_calls] == [0, 1]

    def test_user_prominence_overrides_default(self, out):
        pf.raw_signal_with_peaks(make_slice(), out, prominence=1000)
        assert len(out.peak_calls[0]["time"]) == 0

    def test_low_prominence_finds_noise_peaks_too(self, out):
        pf.raw_signal_with_peaks(make_slice(), out, prominence=0.1, distance=1)
        assert len(out.peak_calls[0]["time"]) > 3

    def test_default_distance_is_5ms_in_samples(self, out):
        # Two peaks 3 samples apart (3 ms): the smaller must be suppressed by
        # the default 5-sample minimum distance
        x = np.zeros(200)
        x[100] = 100
        x[103] = 90
        s = FakeSlice(x[:, None], np.arange(200) / FS, FS, [0])
        pf.raw_signal_with_peaks(s, out)
        assert len(out.peak_calls[0]["time"]) == 1

    def test_explicit_distance_overrides_default(self, out):
        x = np.zeros(200)
        x[100] = 100
        x[103] = 90
        s = FakeSlice(x[:, None], np.arange(200) / FS, FS, [0])
        pf.raw_signal_with_peaks(s, out, distance=1)
        assert len(out.peak_calls[0]["time"]) == 2

    def test_unknown_options_are_ignored(self, out):
        pf.raw_signal_with_peaks(make_slice(), out, prominence=40, decimation_factor=5, foo=1)
        assert len(out.peak_calls[0]["time"]) == 3


# Functions that low-pass, downsample, optionally filter further and then find peaks.
# name -> (label of line and peaks, extra kwargs suited to the 1 kHz test signal)
FILTER_FUNCTIONS = {
    "scipy_decimation": ("Decimated SciPy", {}),
    "custom_decimation": ("Decimated custom", {}),
    "extra_lowpass": ("Low-pass filtered", {"lowpass_cutoff": 40}),
    "band_pass_filter": ("Band-pass filtered",
                         {"decimation_factor": 5, "low_cutoff": 2, "high_cutoff": 60}),
    "savitzy_golay": ("Savitzky-Golay", {"window_length": 5, "polyorder": 2}),
    "gaussian_kernel": ("Gaussian kernel", {"sigma": 1}),
    "moving_average": ("Moving average", {"filter_size": 3}),
    "median_filtered": ("Median filter", {"kernel_size": 3}),
    "baseline_correction": ("Baseline custom", {"block_size": 5, "baseline_window": 100}),
    "full_processing": ("Processed signal", {"block_size": 5, "baseline_window": 100}),
}


def run_filter_function(name, s, out, **overrides):
    label, kwargs = FILTER_FUNCTIONS[name]
    getattr(pf, name)(s, out, **{**kwargs, **overrides})
    return label, kwargs.get("decimation_factor", 10)


@pytest.mark.parametrize("name", FILTER_FUNCTIONS)
class TestFilterFunctionsCommon:
    def test_line_is_labelled_and_downsampled(self, out, name):
        s = make_slice()
        label, factor = run_filter_function(name, s, out, **PEAKS)
        line = out.lines[0]
        assert line["label"] == label
        assert line["channel"] == 0
        np.testing.assert_array_equal(line["time"], s.time[::factor])
        assert len(line["y"]) == len(line["time"])

    def test_finds_known_peaks(self, out, name):
        label, _ = run_filter_function(name, make_slice(), out, **PEAKS)
        assert out.peak_calls[0]["label"] == label
        assert out.peak_calls[0]["channel"] == 0
        assert_peaks_near(out.peak_calls[0]["time"], KNOWN_PEAKS)

    def test_peaks_lie_on_the_line(self, out, name):
        run_filter_function(name, make_slice(), out, **PEAKS)
        call, line = out.peak_calls[0], out.lines[0]
        positions = np.searchsorted(line["time"], call["time"])
        np.testing.assert_array_equal(line["y"][positions], call["y"])

    def test_only_requested_channels_are_processed(self, out, name):
        s = make_slice(channel_indices=(2,), n_channels=3)
        run_filter_function(name, s, out, **PEAKS)
        assert [l["channel"] for l in out.lines] == [2]
        assert [c["channel"] for c in out.peak_calls] == [2]

    def test_multiple_channels(self, out, name):
        s = make_slice(channel_indices=(0, 1), n_channels=2)
        run_filter_function(name, s, out, **PEAKS)
        assert [l["channel"] for l in out.lines] == [0, 1]
        assert [c["channel"] for c in out.peak_calls] == [0, 1]
        for call in out.peak_calls:
            assert_peaks_near(call["time"], KNOWN_PEAKS)

    def test_high_prominence_finds_nothing(self, out, name):
        run_filter_function(name, make_slice(), out, prominence=1000)
        assert len(out.peak_calls[0]["time"]) == 0

    def test_input_data_is_not_modified(self, out, name):
        s = make_slice()
        original = s.data.copy()
        run_filter_function(name, s, out, **PEAKS)
        np.testing.assert_array_equal(s.data, original)


class TestScipyDecimation:
    def test_line_length_for_other_factor(self, out):
        s = make_slice()
        pf.scipy_decimation(s, out, decimation_factor=4)
        assert len(out.lines[0]["y"]) == len(s.time[::4])


class TestCustomDecimation:
    def test_filter_reduces_noise(self, out):
        s = make_slice()
        pf.custom_decimation(s, out, decimation_factor=10)
        assert roughness(out.lines[0]["y"][:30]) < roughness(s.data[:300, 0])


class TestExtraLowpass:
    def test_extra_filter_smooths_more_than_custom_decimation(self, out):
        s = make_slice()
        out2 = FakeResult()
        pf.custom_decimation(s, out, decimation_factor=10)
        pf.extra_lowpass(s, out2, decimation_factor=10, lowpass_cutoff=20)
        assert roughness(out2.lines[0]["y"]) < roughness(out.lines[0]["y"])


class TestBandPassFilterFunction:
    def test_without_decimation_line_keeps_original_time_axis(self, out):
        s = make_slice()
        pf.band_pass_filter(s, out, decimation_factor=1, low_cutoff=2, high_cutoff=100, **PEAKS)
        np.testing.assert_array_equal(out.lines[0]["time"], s.time)
        assert len(out.lines[0]["y"]) == len(s.time)
        assert_peaks_near(out.peak_calls[0]["time"], KNOWN_PEAKS, tol=0.005)

    def test_removes_dc_offset(self, out):
        s = make_slice(offset=500.0)
        pf.band_pass_filter(s, out, decimation_factor=5, low_cutoff=2, high_cutoff=60)
        assert abs(np.median(out.lines[0]["y"])) < 5

    def test_bias_is_subtracted(self, out):
        s = make_slice()
        out2 = FakeResult()
        kwargs = dict(decimation_factor=5, low_cutoff=2, high_cutoff=60)
        pf.band_pass_filter(s, out, bias=0, **kwargs)
        pf.band_pass_filter(s, out2, bias=10, **kwargs)
        np.testing.assert_allclose(out.lines[0]["y"] - out2.lines[0]["y"], 10.0, atol=1e-9)

    def test_cutoff_above_output_nyquist_raises(self, out):
        # factor 10 at 1 kHz -> Nyquist 50 Hz, so a 250 Hz upper cutoff is invalid
        with pytest.raises(ValueError):
            pf.band_pass_filter(make_slice(), out, decimation_factor=10, high_cutoff=250)


class TestSavitzkyGolay:
    def test_exact_polynomial_fit_leaves_line_unchanged(self, out):
        # polyorder == window_length - 1 reproduces the input exactly
        s = make_slice()
        out2 = FakeResult()
        pf.custom_decimation(s, out)
        pf.savitzy_golay(s, out2, window_length=5, polyorder=4)
        np.testing.assert_allclose(out2.lines[0]["y"], out.lines[0]["y"], atol=1e-8)

    def test_smooths_the_line(self, out):
        s = make_slice()
        out2 = FakeResult()
        pf.custom_decimation(s, out)
        pf.savitzy_golay(s, out2, window_length=11, polyorder=2)
        assert roughness(out2.lines[0]["y"][:30]) < roughness(out.lines[0]["y"][:30])


class TestGaussianKernel:
    def test_negligible_sigma_leaves_line_unchanged(self, out):
        s = make_slice()
        out2 = FakeResult()
        pf.custom_decimation(s, out)
        pf.gaussian_kernel(s, out2, sigma=0.01)
        np.testing.assert_allclose(out2.lines[0]["y"], out.lines[0]["y"])

    def test_larger_sigma_smooths_more(self, out):
        s = make_slice()
        out2 = FakeResult()
        pf.gaussian_kernel(s, out, sigma=1)
        pf.gaussian_kernel(s, out2, sigma=3)
        assert roughness(out2.lines[0]["y"][:30]) < roughness(out.lines[0]["y"][:30])


class TestMovingAverage:
    def test_filter_size_one_leaves_line_unchanged(self, out):
        s = make_slice()
        out2 = FakeResult()
        pf.custom_decimation(s, out)
        pf.moving_average(s, out2, filter_size=1)
        np.testing.assert_allclose(out2.lines[0]["y"], out.lines[0]["y"])

    def test_larger_filter_smooths_more(self, out):
        s = make_slice()
        out2 = FakeResult()
        pf.moving_average(s, out, filter_size=3)
        pf.moving_average(s, out2, filter_size=11)
        assert roughness(out2.lines[0]["y"][:30]) < roughness(out.lines[0]["y"][:30])


class TestMedianFiltered:
    def test_kernel_size_one_leaves_line_unchanged(self, out):
        s = make_slice()
        out2 = FakeResult()
        pf.custom_decimation(s, out)
        pf.median_filtered(s, out2, kernel_size=1)
        np.testing.assert_allclose(out2.lines[0]["y"], out.lines[0]["y"])

    def test_even_kernel_size_raises(self, out):
        with pytest.raises(ValueError):
            pf.median_filtered(make_slice(), out, kernel_size=4)


class TestBaselineCorrection:
    KWARGS = dict(decimation_factor=10, block_size=5, baseline_window=100)

    def test_removes_offset(self, out):
        s = make_slice(offset=500.0)
        pf.baseline_correction(s, out, **self.KWARGS)
        assert abs(np.median(out.lines[0]["y"])) < 5

    def test_finds_known_peaks_despite_offset(self, out):
        s = make_slice(offset=500.0)
        pf.baseline_correction(s, out, **self.KWARGS, **PEAKS)
        assert_peaks_near(out.peak_calls[0]["time"], KNOWN_PEAKS)

    def test_baseline_window_none_uses_default(self, out):
        s = make_slice()
        pf.baseline_correction(s, out, decimation_factor=10, block_size=5, baseline_window=None)
        assert len(out.lines[0]["y"]) == len(s.time[::10])

    def test_explicit_bias_shifts_line(self, out):
        s = make_slice(offset=500.0)
        out2 = FakeResult()
        pf.baseline_correction(s, out, bias=0.0, **self.KWARGS)
        pf.baseline_correction(s, out2, bias=10.0, **self.KWARGS)
        diff = out.lines[0]["y"] - out2.lines[0]["y"]
        np.testing.assert_allclose(diff, 10.0, atol=1e-9)

    def test_decimation_factor_one_without_downsampling(self, out):
        s = make_slice()
        pf.baseline_correction(s, out, decimation_factor=1, block_size=5, baseline_window=100)
        assert len(out.lines[0]["y"]) == len(s.time)
        np.testing.assert_array_equal(out.lines[0]["time"], s.time)


class TestFullProcessing:
    KWARGS = dict(block_size=5, baseline_window=100)

    def test_removes_offset(self, out):
        pf.full_processing(make_slice(offset=500.0), out, **self.KWARGS)
        assert abs(np.median(out.lines[0]["y"])) < 5

    def test_finds_known_peaks_despite_offset(self, out):
        pf.full_processing(make_slice(offset=500.0), out, **self.KWARGS)
        assert_peaks_near(out.peak_calls[0]["time"], KNOWN_PEAKS)

    def test_default_height_70_hides_small_peaks(self, out):
        pf.full_processing(make_slice(amplitude=50.0), out, **self.KWARGS)
        assert len(out.peak_calls[0]["time"]) == 0

    def test_explicit_height_overrides_default(self, out):
        pf.full_processing(make_slice(amplitude=50.0), out, height=20, **self.KWARGS)
        assert_peaks_near(out.peak_calls[0]["time"], KNOWN_PEAKS)

    def test_additional_filter_smooths_the_line(self, out):
        s = make_slice()
        out2 = FakeResult()
        pf.full_processing(s, out, additional_filter=False, **self.KWARGS)
        pf.full_processing(s, out2, additional_filter=True, window_length=21, polyorder=3, **self.KWARGS)
        assert roughness(out2.lines[0]["y"][:30]) < roughness(out.lines[0]["y"][:30])

    def test_explicit_bias_shifts_line(self, out):
        s = make_slice()
        out2 = FakeResult()
        pf.full_processing(s, out, bias=0.0, **self.KWARGS)
        pf.full_processing(s, out2, bias=10.0, **self.KWARGS)
        np.testing.assert_allclose(out.lines[0]["y"] - out2.lines[0]["y"], 10.0, atol=1e-9)

    def test_width_height_ratio_limit_keeps_normal_peaks(self, out):
        pf.full_processing(make_slice(), out, width=(None, None),
                           width_height_ratio=(None, 2), **self.KWARGS)
        call = out.peak_calls[0]
        assert_peaks_near(call["time"], KNOWN_PEAKS)
        ratios = call["properties"]["width/height ratio"]
        assert len(ratios) == 3
        assert np.all((ratios > 0.01) & (ratios < 0.2))

    def test_width_height_ratio_limit_removes_wide_peaks(self, out):
        pf.full_processing(make_slice(), out, width=(None, None),
                           width_height_ratio=(None, 0.001), **self.KWARGS)
        assert len(out.peak_calls[0]["time"]) == 0

    def test_width_height_ratio_none_disables_filter(self, out):
        pf.full_processing(make_slice(), out, width=(None, None),
                           width_height_ratio=None, **self.KWARGS)
        assert "width/height ratio" not in out.peak_calls[0]["properties"]
        assert len(out.peak_calls[0]["time"]) == 3

    def test_baseline_window_none_falls_back_to_default(self, out):
        # The GUI comment of this parameter says "If None: (3 * 2000) // decimation_factor"
        pf.full_processing(make_slice(), out, block_size=5, baseline_window=None)
        assert len(out.lines[0]["y"]) == len(make_slice().time[::10])


class TestBaselineCorrectionPybaselines:
    @pytest.mark.parametrize(("half_window", "expected_half_window"), [(17, 17), (None, 3000)])
    def test_selected_channel_is_corrected_and_half_window_is_forwarded(
        self, out, fake_pybaselines, half_window, expected_half_window
    ):
        s = make_slice(channel_indices=(1,), n_channels=2, offset=20.0)
        original = s.data.copy()
        pf.baseline_correction_pybaselines(s, out, decimation_factor=2, half_window=half_window)
        assert [c["half_window"] for c in fake_pybaselines] == [expected_half_window]
        assert len(out.lines) == 1
        assert out.lines[0]["label"] == "Baseline pybaselines"
        assert out.lines[0]["channel"] == 1
        np.testing.assert_array_equal(out.lines[0]["time"], s.time[::2])
        np.testing.assert_allclose(out.lines[0]["y"], fake_pybaselines[0]["x"] - 4.0)
        np.testing.assert_array_equal(s.data, original)
        assert len(out.peak_calls) == 1
        assert out.peak_calls[0]["label"] == "Baseline pybaselines"
        assert out.peak_calls[0]["channel"] == 1

    def test_default_half_window(self, out, fake_pybaselines):
        pf.baseline_correction_pybaselines(make_slice(), out)
        assert fake_pybaselines[0]["half_window"] == 960

    def test_without_decimation_the_time_axis_is_unchanged(self, out, fake_pybaselines):
        s = make_slice()
        pf.baseline_correction_pybaselines(s, out, decimation_factor=1)
        np.testing.assert_array_equal(out.lines[0]["time"], s.time)

    def test_input_data_is_not_modified_without_decimation(self, out, fake_pybaselines):
        s = make_slice(offset=20.0)
        original = s.data.copy()
        pf.baseline_correction_pybaselines(s, out, decimation_factor=1)
        np.testing.assert_array_equal(s.data, original)

    def test_returns_without_processing_when_pybaselines_is_unavailable(self, out, monkeypatch, capsys):
        monkeypatch.delitem(pf.sys.modules, "pybaselines", raising=False)
        s = make_slice()
        pf.baseline_correction_pybaselines(s, out)
        assert out.lines == []
        assert out.peak_calls == []
        assert "pybaselines package is required" in capsys.readouterr().out

    def test_runs_with_real_pybaselines(self, out):
        pytest.importorskip("pybaselines")
        s = make_slice(offset=300.0)
        pf.baseline_correction_pybaselines(s, out, half_window=30, **PEAKS)
        assert len(out.lines[0]["y"]) == len(s.time[::10])
        assert_peaks_near(out.peak_calls[0]["time"], KNOWN_PEAKS)


# --------------------------------------------------------------- GUI parameters -> analysis function


@pytest.mark.parametrize("title", REGISTERED_TITLES)
def test_every_function_runs_with_its_gui_default_parameters(out, title):
    """Mimics the GUI: call the function with `parameters_for_call(defaults)` on a 20 kHz signal."""
    if title == "Baseline correction pybaselines":
        pytest.importorskip("pybaselines")
    entry = pf.ANALYSIS_FUNCTIONS[title]
    s = make_slice(fs=REALISTIC_FS)
    entry.function(s, out, **entry.parameters_for_call(entry.defaults))
    assert len(out.lines) == 1
    assert len(out.peak_calls) == 1
    assert len(out.lines[0]["time"]) == len(out.lines[0]["y"])


@pytest.mark.parametrize("title", [
    "Raw signal with peaks", "Processed", "SciPy decimation",
    "Custom decimation", "Baseline correction",
])
def test_gui_defaults_find_the_known_peaks(out, title):
    entry = pf.ANALYSIS_FUNCTIONS[title]
    s = make_slice(fs=REALISTIC_FS)
    entry.function(s, out, **entry.parameters_for_call(entry.defaults))
    assert_peaks_near(out.peak_calls[0]["time"], KNOWN_PEAKS)


# --------------------------------------------------------------- peak_finder class


class TestPeakFinderClass:
    @pytest.fixture
    def triangle(self):
        # single triangular peak at index 3 (value 3), prominence 3
        return np.array([0, 1, 2, 3, 2, 1, 0], dtype=float)

    def test_default_time_axis_is_sample_index(self, triangle):
        pfinder = pf.peak_finder(triangle)
        np.testing.assert_array_equal(pfinder.t, np.arange(7))

    def test_accepts_lists(self):
        pfinder = pf.peak_finder([0, 1, 0], [0.0, 0.1, 0.2])
        assert isinstance(pfinder.y, np.ndarray)
        assert isinstance(pfinder.t, np.ndarray)

    def test_find_returns_peak_times(self, triangle):
        t = np.arange(7) * 0.1
        times = pf.peak_finder(triangle, t).find()
        np.testing.assert_allclose(times, [0.3])

    def test_find_returns_indices_when_no_time_given(self, triangle):
        np.testing.assert_array_equal(pf.peak_finder(triangle).find(), [3])

    def test_find_stores_peaks_and_properties(self, triangle):
        pfinder = pf.peak_finder(triangle)
        pfinder.find(prominence=1)
        np.testing.assert_array_equal(pfinder.peaks, [3])
        assert "prominences" in pfinder.properties

    def test_find_forwards_kwargs(self):
        y = np.array([0, 1, 0, 5, 0, 2, 0], dtype=float)
        pfinder = pf.peak_finder(y)
        np.testing.assert_array_equal(pfinder.find(), [1, 3, 5])
        np.testing.assert_array_equal(pfinder.find(height=3), [3])

    def test_find_no_peaks_returns_empty(self):
        assert len(pf.peak_finder(np.zeros(10)).find()) == 0

    def test_time_frames_half_prominence(self, triangle):
        t = np.arange(7) * 0.1
        pfinder = pf.peak_finder(triangle, t)
        pfinder.find()
        # half prominence = 1.5 -> crossings at index 1.5 and 4.5
        np.testing.assert_allclose(pfinder.time_frames(), [[0.15, 0.45]])

    def test_time_frames_full_prominence(self, triangle):
        pfinder = pf.peak_finder(triangle, np.arange(7) * 0.1)
        pfinder.find()
        np.testing.assert_allclose(pfinder.time_frames(rel_height=1.0), [[0.0, 0.6]])

    def test_time_frames_one_row_per_peak(self):
        y = np.array([0, 1, 0, 5, 0, 2, 0], dtype=float)
        pfinder = pf.peak_finder(y)
        pfinder.find()
        frames = pfinder.time_frames()
        assert frames.shape == (3, 2)
        assert np.all(frames[:, 0] < frames[:, 1])

    def test_time_frames_window_contains_peak(self):
        time, data = make_signal()
        pfinder = pf.peak_finder(data[:, 0], time)
        peak_times = pfinder.find(prominence=40)
        frames = pfinder.time_frames()
        assert np.all(frames[:, 0] < peak_times)
        assert np.all(peak_times < frames[:, 1])

    def test_time_frames_no_peaks_gives_empty_2d_array(self):
        pfinder = pf.peak_finder(np.zeros(10))
        pfinder.find()
        assert pfinder.time_frames().shape == (0, 2)

    def test_time_frames_before_find_raises(self, triangle):
        with pytest.raises(AttributeError):
            pf.peak_finder(triangle).time_frames()