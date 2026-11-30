"""
Functions used to process a signal data set and find peaks in it.
"""
from dataclasses import dataclass
from collections.abc import Callable
from typing import TypeVar
import sys

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks, peak_widths, butter, sosfiltfilt, decimate, savgol_filter, medfilt
from scipy.signal._peak_finding import _unpack_condition_args, _select_by_property
try:
    import pybaselines
except ImportError:
    print("Failed to import pybaselines")

from downsampler import downsample
from signal_constants import DEFAULT_SAMPLE_RATE
from signal_classes import AnalysisResult, Slice


# -------------------------------------------------- Analysis classes


@dataclass(frozen=True)
class AnalysisParameter:
    """A parameter of a signal analysis / peak finding function that's
    editable in the GUI.
    
    Defines the name and default value of the variable, and the label
    and comment that are shown to the user. The label defaults to `name`.
    """
    name: str
    default: object
    label: str | None = None
    comment: str | None = None


@dataclass(frozen=True)
class AnalysisFunction:
    """A description of a signal analysis function including its unique
    string key, display title and parameters as `AnalysisParameter`s."""
    key: str
    title: str
    function: Callable[..., None]
    parameters: tuple[AnalysisParameter, ...] = ()

    @property
    def defaults(self) -> dict[str, object]:
        return {parameter.name: parameter.default for parameter in self.parameters}

    def parameters_for_call(self, values: dict[str, object]) -> dict[str, object]:
        """Return configured values, leaving unset optional parameters to the analysis function."""
        defaults = self.defaults
        return {
            name: value
            for name, value in values.items()
            if value is not None or defaults.get(name) is not None
        }


ANALYSIS_FUNCTIONS: dict[str, AnalysisFunction] = {}
"""Dictionary of all registered signal analysis functions.
The key is title of the `AnalysisFunction`.
"""

AnalysisFunctionType = TypeVar("AnalysisFunctionType", bound=Callable[..., None])
def analysis_function(
    title: str,
    parameters: tuple[AnalysisParameter, ...] = (),
) -> Callable[[AnalysisFunctionType], AnalysisFunctionType]:
    """Decorator for registering an analysis function by creating an `AnalysisFunction`
    instance for it and adding it to the `ANALYSIS_FUNCTIONS` dictionary.
    """
    def register(function: AnalysisFunctionType) -> AnalysisFunctionType:
        key = function.__name__
        ANALYSIS_FUNCTIONS[title] = AnalysisFunction(key, title, function, parameters)
        return function

    return register



# -------------------------------------------------- Filtering


def butterworth_lowpass_filter(
    x: np.ndarray,
    cutoff: float | None = None,
    fs: float = DEFAULT_SAMPLE_RATE,
    decimation_factor: int = 1,
    nyquist_cutoff_multiplier: float = 0.8,
    order: int = 4,
) -> np.ndarray:
    """
    Low-pass filter that keeps the cutoff below the output Nyquist
    frequency based on `decimation_factor` and `nyquist_cutoff_multiplier`
    when `cutoff` is `None`.
    """
    output_nyquist = fs / (2 * decimation_factor)
    max_cutoff = nyquist_cutoff_multiplier * output_nyquist
    cutoff = max_cutoff if cutoff is None else min(cutoff, max_cutoff)

    sos = butter(order, cutoff, btype="low", fs=fs, output="sos")
    
    # Default signal padding from sosfiltfilt
    default_padlen = 3 * (2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(),
                                                 (sos[:, 5] == 0).sum()))
    return sosfiltfilt(sos, x, padlen=min(default_padlen, x.size - 1))


def butterworth_bandpass_filter(
    x: np.ndarray,
    low_cutoff: float,
    high_cutoff: float,
    fs: float = DEFAULT_SAMPLE_RATE,
    order: int = 4,
) -> np.ndarray:
    """Keep signal frequencies between `low_cutoff` and `high_cutoff`."""
    sos = butter(order, (low_cutoff, high_cutoff), btype="bandpass", fs=fs, output="sos")

    # Default signal padding from sosfiltfilt
    default_padlen = 3 * (2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(),
                                                 (sos[:, 5] == 0).sum()))
    return sosfiltfilt(sos, x, padlen=min(default_padlen, x.size - 1))



# -------------------------------------------------- Baseline correction


def remove_baseline_morphological(
    x: np.ndarray,
    block_size: int = 10,
    baseline_window: int = 1200,
    bias: float | None = None
) -> np.ndarray:
    """Remove a slow varying baseline estimated with a morphological opening.

    The opening size is based on `baseline_window`, which is measured in
    samples of the input signal. The opening uses medians of `block_size`
    samples to reduce sensitivity to noise.
    If `bias` is `None`, its value is estimated as the median residual.
    """
    if not isinstance(block_size, (int, np.integer)) or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if not isinstance(baseline_window, (int, np.integer)) or baseline_window < 1:
        raise ValueError("baseline_window must be a positive integer")

    # Median of each block of the signal
    # Each blocks center point is also stored
    full_size = x.size // block_size * block_size
    medians = np.median(x[:full_size].reshape(-1, block_size), axis=1) if full_size else np.empty(0)
    centers = (np.arange(len(medians)) * block_size + (block_size - 1) / 2)
    if full_size < x.size:
        medians = np.append(medians, np.median(x[full_size:]))
        centers = np.append(centers, full_size + (x.size - full_size - 1) / 2)

    # Apply the 1D morphological opening using a minimum filter and a maximum filter
    opening_size = min(max(1, int(np.ceil(baseline_window / block_size))), len(medians))
    opened = ndimage.minimum_filter1d(medians, size=opening_size)
    opened = ndimage.maximum_filter1d(opened, size=opening_size)

    # Smoothing
    smoothed = ndimage.uniform_filter1d(opened, size=max(1, opening_size // 4))

    # Interpolate the baseline points to the entire signal length
    baseline = np.interp(np.arange(x.size), centers, smoothed)

    # Remove constant offset (estimated as the median residual between signal and baseline)
    if bias is None:
        bias = float(np.median(x - baseline))
    return x - (baseline + bias)



# -------------------------------------------------- Peak finding


# --------- scipy.signal.find_peaks ---------

FIND_PEAKS_PARAMETERS = (
    AnalysisParameter("height", None, "Peak height"),
    AnalysisParameter("threshold", None, "Peak threshold", "Vertical distance to neighboring samples."),
    AnalysisParameter("distance", None, "Peak distance",
                      "If None: (0.005 * s.sample_rate) / decimation_factor"
                      "\nHorizontal distance between peaks."),
    AnalysisParameter("prominence", 40, "Peak prominence"),
    AnalysisParameter("width", (None, None), "Peak width"),
    AnalysisParameter("wlen", None, "Peak wlen",
                      "Window length for prominences. Low value speeds up calculation."),
    AnalysisParameter("rel_height", 0.5, "Peak rel. height",
                      "Relative height of a peak where the width is calculated (0-1, zero is top, one is bottom)."),
    AnalysisParameter("plateau_size", None, "Peak plateau size", "Size of the flat top of peaks."),
)
"""All adjustable parameters of `scipy.signal.find_peaks` for GUI editing."""


def _find_peaks_parameters(**modified_defaults: object) -> tuple[AnalysisParameter, ...]:
    """Return the adjustable `scipy.signal.find_peaks` parameters with analysis-specific defaults."""
    return tuple(
        AnalysisParameter(
            parameter.name,
            modified_defaults.get(parameter.name, parameter.default),
            parameter.label,
            parameter.comment
        )
        for parameter in FIND_PEAKS_PARAMETERS
    )


def scipy_find_peaks(out: AnalysisResult,
                     time: np.ndarray,
                     x: np.ndarray,
                     channel: int,
                     label: str,
                     peak_options: dict,
                     width_height_ratio: tuple | float | None = None):
    """Convenience function for calling `scipy.signal.find_peaks`
    and adding the result to the AnalysisResult.
    """
    # Make sure to only pass the appropriate parameters to find_peaks
    peak_options = {key: name for key, name in peak_options.items() if key in
                    (param.name for param in FIND_PEAKS_PARAMETERS)}
    idx, properties = find_peaks(x, **peak_options)
    
    # Width/height ratio
    if (width_height_ratio is not None
        and "widths" in properties and "peak_heights" in properties):
        # This code is adapted from the scipy.signal.find_peaks function
        width_height = properties["widths"] / properties["peak_heights"]
        whmin, whmax = _unpack_condition_args(width_height_ratio, x, idx)
        keep = _select_by_property(width_height, whmin, whmax)
        idx = idx[keep]
        properties["width/height ratio"] = width_height
        properties = {key: array[keep] for key, array in properties.items()}
        
    
    out.peaks(time[idx], x[idx], channel, label, properties)



# -------------------------------------------------- Analysis functions


# @analysis_function("Example analysis")
def example_analysis(s: Slice, out: AnalysisResult):
    """Example of a signal analysis function. Returns the unprocessed signal
    and peaks at points 10, 50 and 100.

    **Line:**<br>
    Unprocessed.

    **Peaks:**<br>
    `scipy.signal.find_peaks` with a 5 ms minimum peak distance and 40 prominence.
    """
    # Loop through channels (columns) of the signal
    # Filter and detect peaks only for requested channel(s) to optimize performance
    for ch in s.channel_indices:
        y = s.data[:, ch]
        
        # Add line where
        # - the x value of each point is the time
        # - the y value of each point is the amplitude of the signal in this channel
        out.line(s.time, y,
                 ch, "Example")
        
        # Example of the indices of found peaks
        idx = [10, 50, 100]
        # Add peaks, which is just taking the values of the line definition above at the peak indices
        out.peaks(s.time[idx], y[idx],
                  ch, "Example")


@analysis_function(
    "Raw signal with peaks",
    FIND_PEAKS_PARAMETERS,
)
def raw_signal_with_peaks(s: Slice, out: AnalysisResult,
                          **peak_options):
    """Basic peak detection without pre-processing.

    **Line:**<br>
    Unprocessed.

    **Peaks:**<br>
    `scipy.signal.find_peaks` with a 5 ms minimum peak distance and 40 prominence.
    """
    # TODO improve: these dynamic default values are troublesome because they don't show up in the parameter dialog
    # This value is used if the corresponding parameter is set to "None" in the parameter dialog, and this value
    # isn't communicated to the user in any way.
    peak_options.setdefault("distance", max(1, int(0.005 * s.sample_rate)))

    # Filter and detect peaks only for requested channel(s) to optimize performance
    for ch in s.channel_indices:
        x = s.data[:, ch]
        
        # Create line
        out.line(s.time, x, ch, "Raw")
        
        # Find peaks
        scipy_find_peaks(out, s.time, x, ch, "Raw", peak_options)


@analysis_function(
    "Processed",
    (
        # Find peaks parameters are at the top for this one so they're easily accessible
        *_find_peaks_parameters(
            height=70
        ),
        AnalysisParameter("width_height_ratio", (None, 2), "Width/height ratio"),
        AnalysisParameter("decimation_factor", 10, "Decimation factor"),
        AnalysisParameter("additional_filter", False, "Use a Savitzky-Golay filter after decimation?"),
        AnalysisParameter("window_length", 21, "Window length", "For the Savitzky-Golay filter."),
        AnalysisParameter("polyorder", 3, "Polyorder", "For the Savitzky-Golay filter."),
        AnalysisParameter("block_size", 10, "Block size",
                          "Size of the blocks whose medians are used for baseline correction, in samples."),
        AnalysisParameter("baseline_window", 600, "Window size",
                          "If None: (3 * 2000) // decimation_factor"
                          "\nSize of the morphological opening in baseline correction, in samples."),
        AnalysisParameter("bias", None, "Bias",
                          "Constant bias to subtract from the signal.\nIf None, estimated as the median residual.")
    ),
)
def full_processing(s: Slice, out: AnalysisResult,
                    decimation_factor: int = 10,
                    additional_filter: bool = False,
                    window_length: int = 21,
                    polyorder: int = 3,
                    block_size: int = 10,
                    baseline_window: int = 600,
                    bias: float | None = None,
                    width_height_ratio: tuple | float | None = (None, 2),
                    **peak_options):
    """Main signal analysis function for processing the signal
    and finding peaks. Combines decimation, smoothing, baseline
    correction and peak finding.

    **Line:**<br>
    Butterworth low-pass filter, downsampling, optional Savitzky-
    Golay filter for smoothing, morphological baseline correction.

    **Peaks:**<br>
    `scipy.signal.find_peaks` with an additional width-to-height ratio
    criterion. Distance defaults to `(0.005 * s.sample_rate) / decimation_factor`
    if `None`.
    """
    peak_options.setdefault("distance", max(1, int(0.005 * s.sample_rate) / decimation_factor))
    peak_options.setdefault("height", 70)
        
    # Filter and detect peaks only for requested channel(s) to optimize performance
    for ch in s.channel_indices:
        x = s.data[:, ch]
        
        # Low-pass filter for downsampling
        x = butterworth_lowpass_filter(
            x,
            decimation_factor=decimation_factor,
            fs=s.sample_rate
        )
        
        # Decimation/downsampling
        time = s.time[::decimation_factor]
        x = downsample(x, decimation_factor)
        
        # Additional low-pass filter
        if (additional_filter):
            x = savgol_filter(
                x,
                window_length=window_length,
                polyorder=polyorder
            )
        
        # Baseline correction
        # Subtract the morphological opening baseline
        x = remove_baseline_morphological(
            x,
            block_size=block_size,
            baseline_window=baseline_window,
            bias=bias
        )
        
        # Create line
        out.line(time, x, ch, "Processed signal")
        
        # Find peaks
        scipy_find_peaks(out, time, x, ch, "Processed signal", peak_options,
                         width_height_ratio=width_height_ratio)


@analysis_function(
    "SciPy decimation",
    (
        AnalysisParameter("decimation_factor", 10, "Decimation factor"),
        *FIND_PEAKS_PARAMETERS
    ),
)
def scipy_decimation(s: Slice, out: AnalysisResult,
                     decimation_factor: int = 10,
                     **peak_options):
    """SciPy's decimation and peak finding.

    **Line:**<br>
    Decimated by a factor of 10 with `scipy.signal.decimate`.

    **Peaks:**<br>
    `scipy.signal.find_peaks` with a 5 ms minimum peak distance and 40 prominence.
    """
    peak_options.setdefault("distance", max(1, int(0.005 * s.sample_rate) / decimation_factor))
    
    # Filter and detect peaks only for requested channel(s) to optimize performance
    for ch in s.channel_indices:
        x = s.data[:, ch]
        
        time = s.time[::decimation_factor]
        x = decimate(x, decimation_factor)
        
        # Create line
        out.line(time, x, ch, "Decimated SciPy")
        
        # Find peaks
        scipy_find_peaks(out, time, x, ch, "Decimated SciPy", peak_options)


@analysis_function(
    "Custom decimation",
    (
        AnalysisParameter("decimation_factor", 10, "Decimation factor"),
        *FIND_PEAKS_PARAMETERS
    ),
)
def custom_decimation(s: Slice, out: AnalysisResult,
                      decimation_factor: int = 10,
                      **peak_options):
    """Low-pass filter and downsample, then SciPy peak finding.

    **Line:**<br>
    Downsampled by a factor of 10 using `butterworth_lowpass_filter` and
    `downsampler.downsample`.

    **Peaks:**<br>
    `scipy.signal.find_peaks` with a 5 ms minimum peak distance and 40 prominence.
    """
    peak_options.setdefault("distance", max(1, int(0.005 * s.sample_rate) / decimation_factor))
    
    # Filter and detect peaks only for requested channel(s) to optimize performance
    for ch in s.channel_indices:
        x = s.data[:, ch]
        
        x = butterworth_lowpass_filter(
            x,
            decimation_factor=decimation_factor,
            cutoff=None,
            fs=s.sample_rate
        )
        
        time = s.time[::decimation_factor]
        x = downsample(x, decimation_factor)
        
        out.line(time, x, ch, "Decimated custom")
        
        # Find peaks
        scipy_find_peaks(out, time, x, ch, "Decimated custom", peak_options)


@analysis_function(
    "Extra low-pass",
    (
        AnalysisParameter("decimation_factor", 10, "Decimation factor"),
        AnalysisParameter("lowpass_cutoff", 250, "Low-pass cutoff (Hz)", "Frequencies above this are attenuated."),
        *FIND_PEAKS_PARAMETERS
    ),
)
def extra_lowpass(s: Slice, out: AnalysisResult,
                  decimation_factor: int = 10,
                  lowpass_cutoff: float | None = 250,
                  **peak_options):
    """`custom_decimation` with an added low-pass filter after downsampling.

    **Line:**<br>
    Downsampled by a factor of 10 using `butterworth_lowpass_filter` and
    `downsampler.downsample`. Then low-pass filter at 250 Hz.

    **Peaks:**<br>
    `scipy.signal.find_peaks` with a 5 ms minimum peak distance and 40 prominence.
    """
    peak_options.setdefault("distance", max(1, int(0.005 * s.sample_rate) / decimation_factor))
    
    # Filter and detect peaks only for requested channel(s) to optimize performance
    for ch in s.channel_indices:
        x = s.data[:, ch]
        
        x = butterworth_lowpass_filter(
            x,
            decimation_factor=decimation_factor,
            fs=s.sample_rate
        )
        
        time = s.time[::decimation_factor]
        x = downsample(x, decimation_factor)
        
        # More low-pass for removing noise
        x = butterworth_lowpass_filter(
            x,
            cutoff=lowpass_cutoff,
            fs=s.sample_rate / decimation_factor
        )
        
        out.line(time, x, ch, "Low-pass filtered")
        
        # Find peaks
        scipy_find_peaks(out, time, x, ch, "Low-pass filtered", peak_options)


@analysis_function(
    "Band-pass filter",
    (
        AnalysisParameter("decimation_factor", 10, "Decimation factor"),
        AnalysisParameter("low_cutoff", 10, "Lower cutoff (Hz)", "Frequencies below this are attenuated."),
        AnalysisParameter("high_cutoff", 250, "Upper cutoff (Hz)", "Frequencies above this are attenuated."),
        AnalysisParameter("bias", 0, "Bias"),
        *FIND_PEAKS_PARAMETERS
    ),
)
def band_pass_filter(s: Slice, out: AnalysisResult,
                     decimation_factor: int = 10,
                     low_cutoff: float = 10,
                     high_cutoff: float = 250,
                     bias: float = 0,
                     **peak_options):
    """Anti-alias, downsample, band-pass filter, and detect peaks.

    **Line:**<br>
    Downsampled by the specified factor using `butterworth_lowpass_filter`
    and `downsampler.downsample`, then band-pass filtered between
    `low_cutoff` and `high_cutoff` Hz.

    **Peaks:**<br>
    `scipy.signal.find_peaks` with a 5 ms minimum peak distance and 40 prominence.
    """
    peak_options.setdefault("distance", max(1, int(0.005 * s.sample_rate) / decimation_factor))

    for ch in s.channel_indices:
        x = s.data[:, ch]
        time = s.time
        sample_rate = s.sample_rate

        if decimation_factor > 1:
            x = butterworth_lowpass_filter(
                x,
                decimation_factor=decimation_factor,
                fs=s.sample_rate
            )
            time = s.time[::decimation_factor]
            x = downsample(x, decimation_factor)
            sample_rate /= decimation_factor

        x = butterworth_bandpass_filter(
            x,
            low_cutoff=low_cutoff,
            high_cutoff=high_cutoff,
            fs=sample_rate
        )
        
        x -= bias

        out.line(time, x, ch, "Band-pass filtered")

        scipy_find_peaks(out, time, x, ch, "Band-pass filtered", peak_options)


@analysis_function(
    "Savitzky-Golay filter",
    (
        AnalysisParameter("decimation_factor", 10, "Decimation factor"),
        AnalysisParameter("window_length", 21, "Window length"),
        AnalysisParameter("polyorder", 2, "Polyorder"),
        *FIND_PEAKS_PARAMETERS
    ),
)
def savitzy_golay(s: Slice, out: AnalysisResult,
                  decimation_factor: int = 10,
                  window_length: int = 21,
                  polyorder: int = 2,
                  **peak_options):
    """`custom_decimation` with an added low-pass filter after downsampling.

    **Line:**<br>
    Downsampled by a factor of 10 using `butterworth_lowpass_filter` and
    `downsampler.downsample`. Then a Savitzky-Golay filter is applied.

    **Peaks:**<br>
    `scipy.signal.find_peaks` with a 5 ms minimum peak distance and 40 prominence.
    """
    peak_options.setdefault("distance", max(1, int(0.005 * s.sample_rate) / decimation_factor))
    
    # Filter and detect peaks only for requested channel(s) to optimize performance
    for ch in s.channel_indices:
        x = s.data[:, ch]
        
        x = butterworth_lowpass_filter(
            x,
            decimation_factor=decimation_factor,
            fs=s.sample_rate
        )
        
        time = s.time[::decimation_factor]
        x = downsample(x, decimation_factor)
        
        # Savitzky-Golay
        x = savgol_filter(
            x,
            window_length=window_length,
            polyorder=polyorder
        )
        
        out.line(time, x, ch, "Savitzky-Golay")
        
        # Find peaks
        scipy_find_peaks(out, time, x, ch, "Savitzky-Golay", peak_options)


@analysis_function(
    "Gaussian kernel filter",
    (
        AnalysisParameter("decimation_factor", 10, "Decimation factor"),
        AnalysisParameter("sigma", 3, "Sigma", "Scalar standard deviation for Gaussian kernel"),
        *FIND_PEAKS_PARAMETERS
    ),
)
def gaussian_kernel(s: Slice, out: AnalysisResult,
                  decimation_factor: int = 10,
                  sigma: int = 3,
                  **peak_options):
    """`custom_decimation` with an added low-pass filter after downsampling.

    **Line:**<br>
    Downsampled by a factor of 10 using `butterworth_lowpass_filter` and
    `downsampler.downsample`. Then a Gaussian kernel filter is applied.

    **Peaks:**<br>
    `scipy.signal.find_peaks` with a 5 ms minimum peak distance and 40 prominence.
    """
    peak_options.setdefault("distance", max(1, int(0.005 * s.sample_rate) / decimation_factor))
    
    # Filter and detect peaks only for requested channel(s) to optimize performance
    for ch in s.channel_indices:
        x = s.data[:, ch]
        
        x = butterworth_lowpass_filter(
            x,
            decimation_factor=decimation_factor,
            fs=s.sample_rate
        )
        
        time = s.time[::decimation_factor]
        x = downsample(x, decimation_factor)
        
        # Gaussian kernel
        x = ndimage.gaussian_filter1d(
            x,
            sigma=sigma
        )
        
        out.line(time, x, ch, "Gaussian kernel")
        
        # Find peaks
        scipy_find_peaks(out, time, x, ch, "Gaussian kernel", peak_options)


@analysis_function(
    "Moving average filter",
    (
        AnalysisParameter("decimation_factor", 10, "Decimation factor"),
        AnalysisParameter("filter_size", 11, "Filter size"),
        *FIND_PEAKS_PARAMETERS
    ),
)
def moving_average(s: Slice, out: AnalysisResult,
                  decimation_factor: int = 10,
                  filter_size: int = 3,
                  **peak_options):
    """`custom_decimation` with an added low-pass filter after downsampling.

    **Line:**<br>
    Downsampled by a factor of 10 using `butterworth_lowpass_filter` and
    `downsampler.downsample`. Then a moving average filter is applied.

    **Peaks:**<br>
    `scipy.signal.find_peaks` with a 5 ms minimum peak distance and 40 prominence.
    """
    peak_options.setdefault("distance", max(1, int(0.005 * s.sample_rate) / decimation_factor))
    
    # Filter and detect peaks only for requested channel(s) to optimize performance
    for ch in s.channel_indices:
        x = s.data[:, ch]
        
        x = butterworth_lowpass_filter(
            x,
            decimation_factor=decimation_factor,
            fs=s.sample_rate
        )
        
        time = s.time[::decimation_factor]
        x = downsample(x, decimation_factor)
        
        # Moving average
        x = ndimage.uniform_filter1d(
            x,
            size=filter_size
        )
        
        out.line(time, x, ch, "Moving average")
        
        # Find peaks
        scipy_find_peaks(out, time, x, ch, "Moving average", peak_options)


@analysis_function(
    "Median filter",
    (
        AnalysisParameter("decimation_factor", 10, "Decimation factor"),
        AnalysisParameter("kernel_size", 3, "Kernel size"),
        *FIND_PEAKS_PARAMETERS
    ),
)
def median_filtered(s: Slice, out: AnalysisResult,
                  decimation_factor: int = 10,
                  kernel_size: int = 3,
                  **peak_options):
    """`custom_decimation` with an added low-pass filter after downsampling.

    **Line:**<br>
    Downsampled by a factor of 10 using `butterworth_lowpass_filter` and
    `downsampler.downsample`. Then a median filter is applied.

    **Peaks:**<br>
    `scipy.signal.find_peaks` with a 5 ms minimum peak distance and 40 prominence.
    """
    peak_options.setdefault("distance", max(1, int(0.005 * s.sample_rate) / decimation_factor))
    
    # Filter and detect peaks only for requested channel(s) to optimize performance
    for ch in s.channel_indices:
        x = s.data[:, ch]
        
        x = butterworth_lowpass_filter(
            x,
            decimation_factor=decimation_factor,
            fs=s.sample_rate
        )
        
        time = s.time[::decimation_factor]
        x = downsample(x, decimation_factor)
        
        # Median filter
        x = medfilt(
            x,
            kernel_size=kernel_size
        )
        
        out.line(time, x, ch, "Median filter")
        
        # Find peaks
        scipy_find_peaks(out, time, x, ch, "Median filter", peak_options)


@analysis_function(
    "Baseline correction",
    (
        AnalysisParameter("decimation_factor", 10, "Decimation factor"),
        AnalysisParameter("block_size", 10, "Block size",
                          "Size of the blocks whose medians are used for baseline correction, in samples."),
        AnalysisParameter("baseline_window", 600, "Window size",
                          "If None: (3 * 2000) // decimation_factor"
                          "\nSize of the morphological opening in baseline correction, in samples."),
        AnalysisParameter("bias", None, "Bias",
                          "Constant bias to subtract from the signal.\nIf None, estimated as the median residual."),
        *FIND_PEAKS_PARAMETERS
    ),
)
def baseline_correction(s: Slice, out: AnalysisResult,
                        decimation_factor: int = 10,
                        block_size: int = 10,
                        baseline_window: int = 600,
                        bias: float = None,
                        **peak_options):
    """Low-pass filter, downsample, and baseline correction. Then SciPy peak finding.

    **Line:**<br>
    Downsampled by a factor of 10 using `butterworth_lowpass_filter` and
    `downsampler.downsample`, then baseline corrected based on `block_size`, `baseline_window`
    and `bias`.

    **Peaks:**<br>
    `scipy.signal.find_peaks` with a 5 ms minimum peak distance and 40 prominence.
    """
    peak_options.setdefault("distance", max(1, int(0.005 * s.sample_rate) / decimation_factor))
    
    if baseline_window is None:
        baseline_window = 6_000 // decimation_factor
    
    # Filter and detect peaks only for requested channel(s) to optimize performance
    for ch in s.channel_indices:
        x = s.data[:, ch]
        time = s.time
        
        if decimation_factor > 1:
            x = butterworth_lowpass_filter(
                x,
                decimation_factor=decimation_factor,
                cutoff=None,
                fs=s.sample_rate
            )
            
            time = s.time[::decimation_factor]
            x = downsample(x, decimation_factor)
            
        # Subtract the morphological opening baseline
        x = remove_baseline_morphological(
            x,
            block_size=block_size,
            baseline_window=baseline_window,
            bias=bias
        )
        
        out.line(time, x, ch, "Baseline custom")
        
        # Find peaks
        scipy_find_peaks(out, time, x, ch, "Baseline custom", peak_options)


@analysis_function(
    "Baseline correction pybaselines",
    (
        AnalysisParameter("decimation_factor", 10, "Decimation factor"),
        AnalysisParameter("half_window", 960, "Half-window",
                          "Half of the window used for morphological baseline calculation, in samples."
                          "\nIf None, it is optimized automatically, which is slow."),
        *FIND_PEAKS_PARAMETERS
    ),
)
def baseline_correction_pybaselines(s: Slice, out: AnalysisResult,
                                    decimation_factor: int = 10,
                                    half_window: int = 960,
                                    **peak_options):
    """Low-pass filter, downsample, and baseline correction with `pybaselines`.
    Then SciPy peak finding.

    **Line:**<br>
    Downsampled by a factor of 10 using `butterworth_lowpass_filter` and
    `downsampler.downsample`, then baseline corrected using `pybaselines.morphological.imor`.

    **Peaks:**<br>
    `scipy.signal.find_peaks` with a 5 ms minimum peak distance and 40 prominence.
    """
    if not "pybaselines" in sys.modules:
        print("The pybaselines package is required to run baseline_correction_pybaselines")
        return
    
    peak_options.setdefault("distance", max(1, int(0.005 * s.sample_rate) / decimation_factor))
    
    if half_window is None:
        half_window = 6_000 // decimation_factor
    
    for ch in s.channel_indices:
        x = s.data[:, ch]
        time = s.time
        
        if decimation_factor > 1:
            x = butterworth_lowpass_filter(
                x,
                decimation_factor=decimation_factor,
                cutoff=None,
                fs=s.sample_rate
            )
            
            time = s.time[::decimation_factor]
            x = downsample(x, decimation_factor)
            
        # Subtract the baseline
        # Other functions can also be tested: https://pybaselines.readthedocs.io/en/latest/algorithms/index.html
        # If half_window is left to None, the function will optimize and select it itself, but it will be much slower
        
        # baseline, params = pybaselines.morphological.imor(x, half_window=half_window)
        baseline, params = pybaselines.morphological.jbcd(x, half_window=half_window)
        # baseline, params = pybaselines.whittaker.lsrpls(x)
        
        
        x -= baseline
        
        out.line(time, x, ch, "Baseline pybaselines")
        
        # Find peaks
        scipy_find_peaks(out, time, x, ch, "Baseline pybaselines", peak_options)



# -------------------------------------------------- Peak finder


class peak_finder:
    def __init__(self, y, t=None):
        self.y = np.asarray(y)
        # If no time array is given, use sample indices as the time axis
        self.t = np.arange(len(self.y)) if t is None else np.asarray(t)

    def find(self, **kwargs):
        """
        Find peaks using scipy.signal.find_peaks.
        kwargs are passed straight through (height, distance, prominence, width, ...).
        Returns the time values of the peaks.
        """
        self.peaks, self.properties = find_peaks(self.y, **kwargs)
        return self.t[self.peaks]

    def time_frames(self, rel_height=0.5):
        """
        Return the time window (start, end) of each peak, measured at
        rel_height of the peak's prominence (0.5 = half prominence).
        Call find() first.
        """
        _, _, left, right = peak_widths(self.y, self.peaks, rel_height=rel_height)
        # left/right are fractional indices, so interpolate onto the time axis
        idx = np.arange(len(self.t))
        starts = np.interp(left, idx, self.t)
        ends = np.interp(right, idx, self.t)
        return np.column_stack((starts, ends))