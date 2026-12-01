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

1. If necessary, edit the peak finding setting in "Graph options".
   - See [Editing the signal processing and peak finding](#editing-the-signal-processing-and-peak-finding).
2. Classify the peaks by amplitude by checking View > "Show amplitude classes by suction".
   - Peaks in each suction are automatically classified into "low", "middle", and "high" categories by amplitude.
3. Finally, you can export info on the suctions and found peaks by clicking "Export suctions" at the bottom of the window.

### Large file handling

Very large recordings are not loaded into memory all at once. Instead, the app reads the `.dat` file in slices from disk as you pan along the X axis, prefetching the next section before you reach the edge so the graph stays responsive. While you view the first part of a large file, the remaining slices are counted in the background and the total peak count updates live as it finishes.

### Editing the signal processing and peak finding

Click the "Graph options" button to edit the parameters that are used in signal processing and peak finding. The values of the parameters can be `None` for no value or the default value, simple numerical values, calculations, or a tuple like `(10, None)` or `(-5, 5)` for the parameters that support that. Click "Apply" to re-process the current signal and update the graph. Doing that will also save the selected functions and the parameters so they persist after closing the app.

**Parameters:**
- Length of visible slice
  - Defines the longest slice of a signal that is shown at once.
  - A lower value can improve the speed of the signal processing.
- Remove invisible points
  - Improves performance significantly by only showing as many points on the graph as are visible at the current resolution and zoom.
- Decimation factor
  - A decimation of 10 keeps only one in every ten points of the signal for analysis and displaying, improving the speed of the signal processing.
  - Too high of a value can lower the peaks and make peak detection worse.
  - A decimation of 1 keeps each sample of the signal.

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
