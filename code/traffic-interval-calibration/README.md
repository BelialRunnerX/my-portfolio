# When 90% traffic intervals stop covering

**Dylan Hooper · Data science portfolio 10 · Synthetic benchmark**

Can prediction intervals calibrated before deployment still cover the next day's traffic at unfamiliar intersections or after a change in demand? Here, site holdout alone did not show a clear penalty. An injected demand shift did: ridge coverage fell from 88.1% to 70.5% at familiar sites, even though ridge still beat the seasonal baseline on point error. Neither model maintained 90% after the shift.

![Coverage and mean interval width by test scenario](results/coverage-by-scenario.svg)

## Run offline

Use CPython 3.12.14 (pinned in `.python-version`); no package install or external data is required.

```sh
python -m unittest -v
python traffic.py replay --data rebuilt-data --out rebuilt-results
python traffic.py predict --row '[12,84,8,20,4,1,0,0,1]'
```

The nine prediction inputs follow the CSV schema, excluding the outcome. The example has a new intersection, four lanes and a rain forecast; the fitted ridge center is 214.3 vehicles with bounds 161.4–267.2. Nonnegative real-valued endpoints are used directly for integer counts. See the [case study](CASE_STUDY.md) for evaluation, uncertainty and limitations. The [data dictionary](DATA.md) describes the simulator and fields.

| File | Purpose |
|---|---|
| `traffic.py` | Generator, leak-free fitting/calibration, inference and evaluation |
| `figures.py` | SVG report renderer |
| `test_traffic.py` | Split, leakage, interval, data round-trip and metric checks |
| `data/weeks-*.csv.gz` | Seeded synthetic outcomes and forecast-time features |
| `results/model.json` | Ridge coefficients, seasonal medians and two calibration radii |
| `results/metrics.json` | Full results, including weather/holiday slices in all four cells |
