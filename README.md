# Signal Processing

This is a signal processing and peak detection GUI application written in Python for the Industrial Project 2026 course.

## Running the application

Go to the [Releases](https://github.com/RemesTop/Signal-processing/releases/latest) tab of this application's GitHub repository and download `SignalProcessing.exe`. Run the file, and the application should open. Once you have the application running, see [Using the application](#using-the-application).

This application only supports Windows, and Windows Defender might warn you about an unrecognized app when running the executable.

If you want to run the latest version of the application from the source code, see [Running the application from source code](#running-the-application-from-source-code).

## Using the application

After launching the application you can:

1. Select a `.csv` or `.dat` signal file to read using the "Browse" button.
   - A csv file will be converted to a dat file in the background using multiple CPU threads. Keep the dat file to avoid having to convert it again.
   - You can also convert multiple csv files ahead of time through the File menu option "Convert CSV to DAT".
2. Select which channels to analyze.
   - The signal files are expected to contain two channels of data.
   - If only one is needed, you can select that from the dropdown to speed up the signal analysis.
3. Click "Run" to run the signal analysis and show the results.
   - For a very long signal, you can also click the arrow next to the Run button and select "Run at time...". This will automatically bring you to the specified time in the loaded signal.

After running the signal analysis, the graph will display the signal in a time-amplitude graph. Found peaks are marked on the graph, and the title above the graph shows the total file duration and active analysis functions. The graph legend shows the currently visible and total number of found peaks, e.g. (10/100) means 10 peaks are currently visible out of 100 total peaks in this signal. The lines and peak symbols in the legend can be clicked to toggle them. Right-clicking the graph will show additional display options. The View menu contains graphing and window-related options.

Next, you can examine and edit the results:

1. Hover over the peaks to see their heights, widths, and other information.
2. If necessary, edit the peak finding setting in "Graph options".
   - See [Editing the signal processing and peak finding](#editing-the-signal-processing-and-peak-finding).
3. Classify the peaks by amplitude by checking View > "Show amplitude classes by suction".
   - Peaks in each suction are automatically classified into "low", "middle", and "high" categories by amplitude.
4. Finally, you can export info on the suctions and found peaks by clicking "Export suctions" at the bottom of the window.

### Large file handling

Very large recordings are not loaded into memory all at once. Instead, the app reads the `.dat` file in slices from disk as you pan along the X axis, prefetching the next section before you reach the edge so the graph stays responsive. While you view the first part of a large file, the remaining slices are counted in the background and the total peak count updates live as it finishes.

### Editing the signal processing and peak finding

Click the "Graph options" button to edit the options and parameters that are used in signal processing and peak finding. The values of most parameters can be `None` for no value, the default value, or a simple numerical value or calculation. Click "Apply" to re-process the current signal and update the graph. Doing that will also save the selected functions and the parameters so they persist after closing the app.

For most of the parameters with "peak" in their name, the values can be as follows:
- `None` for no filtering.
- `(None, None)` for no filtering but inclusion in the peak tooltip.
- A single number for a minimum.
- An open range for a minimum or maximum, e.g. `(None, 100)` means less than 100.
- A closed range for a minimum and maximum, e.g. `(100, 200)` means between 100 and 200.

**Editable options:**

This section explains the editable parameters that control general plotting and the main signal analysis function, called "Processed".

General:

- Length of visible slice
  - Defines the longest slice of a signal that is shown at once.
  - A lower value can improve the speed of the signal processing.
- Remove invisible points
  - Improves performance significantly by only showing as many points on the graph as are visible at the current resolution and zoom.

Signal analysis:

- Decimation factor
  - A decimation of 10 keeps only one in every ten points of the signal for analysis and displaying, improving the speed of the signal processing.
  - Too high of a value can lower the peaks and make peak detection worse.
  - A decimation of 1 keeps each sample of the signal.
- Peak height
  - Filter peaks by the signal reading (Y-axis value) at the peak.
- Peak threshold
  - Filter peaks by the vertical distance of the peak to neighboring samples.
- Peak distance
  - Filter peaks by the horizontal distance between peaks.
  - Only supports `None` and single numerical values.
- Peak prominence
  - Filter peaks by their height from the lowest contour line.
- Peak width
  - Filter peaks by their width.
- Peak wlen
  - Window length for prominence calculation. Low value speeds up calculation.
  - Only used when peak prominence is specified.
- Peak rel. height
  - Relative height of a peak where the width is calculated (0-1, zero is top, one is bottom).
  - Only used when peak width is specified.
- Peak plateau size
  - Filter peaks by the size of the flat tops of peaks.
- Width/height ratio
  - Filter peaks by their width-to-height ratio.
  - Requires width and height to not be `None`.
  - Also supports the range syntax.
- Use a Savitzky-Golay filter after decimation?
  - Whether to use a smoothing filter in the processing, `True` or `False`.
- Window length
  - The smoothing filter window length used if the Savitzky-Golay filter is enabled.
- Polyorder
  - The order of the polynomial used to fit the samples if the Savitzky-Golay filter is enabled.
- Block size
  - The size of the blocks that baseline correction processes the data with.
- Window size
  - The size of the window that is used for baseline correction. Should be larger than the width of any peaks.
- Bias
  - Optional value to shift the data vertically by.


Clicking "Show advanced function options" shows a list for selecting different signal processing functions. "Raw signal with peaks" does no processing to the data. "Processed" is the main function that should be used for general use. Other functions can be used for testing.

## Running the application from source code

1. Open a terminal and create a virtual environment
   - Optional but recommended. The rest of these instructions assume you're using the virtual environment.
2. Install requirements if needed
3. Run scripts (with venv)

Once you have the application running, see [Using the application](#using-the-application).

### Requirements

Listed inside `requirements.txt`.

You can install all requirements with venv

### Use a virtual environment

1. Create a virtual environment in the project root
2. Activate it
3. Install the project requirements

Example:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

Then run scripts from the activated venv:

```powershell
python signal_app.py
```

The venv is used to keep the project packages separate from the rest of the Python installation on your computer.

## Running unit tests

Create a file called 'pytest.ini' at the project root, with the following contents:

```ini
[pytest]
pythonpath = src
testpaths = tests
```

This is to configure both the source path and test path. Run tests by typing `pytest` in a terminal to run all tests, or `pytest tests/[TEST FILENAME]` to run a specific test.
