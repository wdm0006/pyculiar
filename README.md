pyculiar
========

Anomaly detection for time series using S-H-ESD (Seasonal Hybrid Extreme Studentized Deviate), inspired by
Twitter's [AnomalyDetection](https://github.com/twitter/AnomalyDetection) R package.

This library implements the algorithm from scratch in C (as a Python extension module) for performance, with only
`numpy` and `pandas` as runtime dependencies. No scipy or statsmodels required.

Licensed under the MIT License.

History
-------

This project descends from two earlier implementations:

- [twitter/AnomalyDetection](https://github.com/twitter/AnomalyDetection) — the original R package by Twitter (2015)
- [nicolasmiller/pyculiarity](https://github.com/nicolasmiller/pyculiarity) — a Python port by Nicolas Steven Miller (2015), which used rpy2 to call R

This fork (by [wdm0006](https://github.com/wdm0006/pyculiar)) originally replaced the R dependency with
statsmodels and scipy. As of v0.2.0 the computational core has been rewritten from scratch in C, eliminating all
remaining third-party numerical dependencies beyond numpy and pandas.

Installation
------------

    pip install pyculiar

For development:

    pip install -e ".[dev]"

Usage
-----

The main entry point is `detect_ts`, which expects a two-column Pandas DataFrame with timestamps and
numeric values. Timestamps may be Unix seconds (int64/float64) or a `datetime64` column
(naive values are treated as UTC, tz-aware values are converted to UTC); strings are rejected.
Output timestamps are always Unix seconds.
Infinite observations (`inf`/`-inf`) raise `ValueError`; remove or replace them before detection.
With the default `inplace=True`, input timestamps are converted to UTC datetimes;
original column names are restored even on early returns or detection errors.
Use `inplace=False` to process a copy.

```python
from pyculiar import detect_ts
import pandas as pd

data = pd.read_csv("tests/raw_data.csv", usecols=["timestamp", "count"])
data["timestamp"] = pd.to_datetime(data["timestamp"]).astype(int) // 10**9

results = detect_ts(data, max_anoms=0.05, alpha=0.001, direction="both", granularity="min")
print(results["anoms"])
```

Parameters:

- `max_anoms`: Maximum anomalies as a fraction of data (0.0 - 0.49)
- `direction`: `'pos'`, `'neg'`, or `'both'`
- `alpha`: Statistical significance level (typically 0.01 - 0.1)
- `granularity`: `'day'`, `'hr'`, `'min'`, or `'sec'` (timestamps are Unix seconds, so millisecond data is not supported)
- `threshold`: Optional filtering — `None`, `'med_max'`, `'p95'`, or `'p99'`
- `e_value`: Include expected values in output (bool)
- `return_details`: Add `direction` (`pos`/`neg`, sign of the tested residual) and `residual` (observation - seasonal - median, the value ESD tested) columns (bool, default False)
- `fill_missing`: `None` (default) raises `ValueError` on NaNs between valid observations; `'linear'` interpolates them before decomposition. Leading/trailing NaNs are always dropped, and interpolated timestamps are never reported as anomalies
- `gap_policy`: Empty time bins after resampling are dropped by default (`None`); `'error'` raises `ValueError` naming the first gap, and `'interpolate'` fills the regular grid linearly. Filled bins are never reported as anomalies. Detections match original rows by their floored bin, preserving non-aligned timestamps
- `only_last`: Optional positive `pd.Timedelta`. Detection still runs over the full history; only anomalies with timestamps strictly after `latest_input_timestamp - only_last` are returned (anchored to the newest input row, not the wall clock)
- `longterm`: Enable piecewise processing for series > 1 month (bool)

Monitoring recent data
----------------------

Seasonal detection needs history, but alerts usually concern only the latest data. Pass `only_last`
to keep the full history as statistical context and report just the most recent window:

```python
recent = detect_ts(history, granularity="hr", only_last=pd.Timedelta(hours=1), inplace=False)["anoms"]
```

This is a reporting filter applied to the finished result, not a streaming mode. Repeated overlapping
calls can return the same anomaly more than once, so callers must deduplicate alerts themselves.

Run the tests
-------------

    pytest

Copyright and License
---------------------

Copyright 2025 Will McGinnis

Licensed under the MIT License. See [LICENSE](LICENSE) for details.

Original R source Copyright 2015 Twitter, Inc and other contributors.
Python port Copyright 2015 Nicolas Steven Miller.
