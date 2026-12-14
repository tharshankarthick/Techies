HydraQ Desktop (Windows 10/11, 64-bit)
======================================

1. Copy the HydraQ-Desktop folder anywhere (keep all its files together:
   HydraQ.exe, payload.tar.xz.001, payload.tar.xz.002, ..., build_id.txt).
2. Double-click HydraQ.exe.
   - The first start unpacks the bundled Python runtime and all modules
     (about two minutes on a typical laptop; about 1.2 GB of free disk space needed)
     into %LOCALAPPDATA%\HydraQ\<build id>. Later starts take a few seconds.
   - HydraQ opens in its own Microsoft Edge (or Chrome) app window.
   - Closing that window stops HydraQ.

Everything runs locally and offline: Python 3.14, Streamlit, OR-Tools CP-SAT,
Qiskit, Qiskit Aer, qiskit-optimization, NumPy, pandas, SciPy, scikit-learn,
Plotly and NetworkX are bundled, together with the app's checked-in datasets.
No internet connection, Python installation or administrator rights are needed.

If it does not start, the server log is at
%LOCALAPPDATA%\HydraQ\<build id>\server.log

To remove HydraQ: delete the unzipped folder and %LOCALAPPDATA%\HydraQ.

Research prototype: no live CMWSSB telemetry or infrastructure control;
quantum results come from a local CPU simulator.
