# Case study: separate cold-start coverage from demand drift

## Protocol

The test concerns **one forecasted hourly count**, not the probability every hour on a day is covered. Predictors are fixed before the first test day. The two site cohorts share calendar and regional weather within each test window, so comparisons of sites within a window do not also change dates. New sites are a disjoint draw from the same simulator, not structurally out-of-distribution roads.

| Phase | Weeks (inclusive, zero-based) | Familiar sites 0–19 | New sites 20–27 |
|---|---|---:|---:|
| Train | 0–7 | 6,720 rows | Excluded |
| Calibrate | 8–11 | 3,360 rows | Excluded |
| Later reference, no injected shift | 12–19 | 6,720 test rows | 2,688 test rows |
| Later injected shift | 20–27 | 6,720 test rows | 2,688 test rows |

The ridge regression uses lane count, road class, retail flag, forecast rain, holidays, hour/weekend terms, and six selected interactions. Coefficients fit by least squares with a fixed ridge penalty of 12 (intercept unpenalized). The baseline uses the pooled training median for each hour × weekday/weekend bucket; pooling makes it usable for either cohort. Both methods have the same information cutoff and use the same calibration and test rows. Ridge intentionally uses more of the known covariates; this compares whole forecast recipes, not a feature-matched ablation. Slice definitions (prior-day rain vs dry forecast, holiday vs not) and model settings are fixed without scoring test rows. The phase cutoff for the intervention comes from the simulation design, not retrospective detection.

For each method, score the calibration data with absolute residuals. With 3,360 observations, the finite sample rank is the 3,025th smallest score: ceiling((3,360 + 1) × 0.90). Fitted half-widths are 78.0 and 52.9 vehicles for seasonal and ridge. At inference use center ± half-width, with a lower cap at zero. The standard split-conformal result is *marginal* under exchangeable scores; neither dependence nor demand drift is removed by using a conformal rank. Treat all reported coverages as empirical, not guarantees, and weather/holiday coverages as slice diagnostics, not conditional guarantees. See [Angelopoulos & Bates](https://arxiv.org/abs/2107.07511).

## Results

Ranges in the SVGs and JSON are approximate 95% bootstrap percentile ranges for empirical coverage with the model and radii fixed, not prediction intervals or shifts in guaranteed coverage. In each cell and slice, 1,200 draws independently resample whole weeks and whole site trajectories, multiplying the weights where a sampled week and site meet. Both methods get identical weights per draw so the JSON also includes paired ranges for ridge minus seasonal coverage. Shared regional days and the within-week temporal pattern stay together. This is a diagnostic adaptation of [Owen's pigeonhole bootstrap](https://arxiv.org/abs/0712.1111): it can miss dependence across weeks, and 8 weeks and 8 cold-start sites offer limited precision. A holiday slice can occupy as few as four weeks. Empty draws are omitted and the count retained. No model retraining uncertainty, repeated simulation uncertainty, or multiple-testing correction is attempted. Between-cell comparisons below are descriptive, not formal causal or significance tests.

| Holdout | Coverage, seasonal / ridge | Width, seasonal / ridge | Point MAE, seasonal / ridge | Interval score, seasonal / ridge |
|---|---:|---:|---:|---:|
| Later, familiar | 89.1% / 88.1% | 156 / 106 | 39.9 / 26.6 | 197.2 / 147.4 |
| Later, new | 88.3% / 89.1% | 156 / 106 | 41.4 / 26.3 | 206.7 / 143.2 |
| Shift, familiar | 78.8% / 70.5% | 156 / 106 | 49.5 / 40.1 | 284.2 / 257.0 |
| Shift, new | 77.8% / 68.6% | 156 / 106 | 49.1 / 41.9 | 287.1 / 259.3 |

Coverage means the share of realized counts between inclusive bounds. Width, MAE and interval score are in vehicles. The interval score is width plus 20 times the distance outside the interval, if any (lower is better). It complements coverage: width alone rewards narrow intervals even when they miss.

- **Cold start alone was not an evident failure.** Later ridge coverage at new sites was 89.1% vs 88.1% at familiar sites. This is not evidence of equivalence or transfer to genuinely different roads.
- **Point error and coverage told different stories.** Under the demand shift, ridge still had lower MAE and lower pooled interval score. Its narrower intervals missed more often, mostly by underpredicting: 30.9% of shifted/new outcomes exceeded the ridge upper bound. Paired bootstrap ranges for the coverage gap include zero in all four cells, so do not infer a definitive ridge-vs-seasonal coverage difference.
- **The slices mattered.** Before the injected shift at familiar sites, ridge covered 83.7% on rain-forecast rows vs 91.0% on dry-forecast rows, and 80.0% on holidays vs 88.7% otherwise. A forecast rain day is not necessarily a realized rain day. A day can belong to both the rain and holiday slices. In shifted familiar/rain rows, the seasonal baseline even had a lower interval score (290.4 vs 319.4): the pooled ridge advantage did not carry to every subgroup.

![Weather and holiday slice coverage for ridge before the injected shift](results/coverage-by-regime.svg)

## What I would do next

Keep the frozen pair as a benchmark. In a real pilot, log issuance-time weather forecasts, use actual held-out site IDs and monitor rolling coverage, upper-tail misses and interval width together, separately by site cohort and weather. Check the number of distinct weeks and holidays before acting on a slice. If upper-tail misses persist after label arrival, pause decisions that rely on the upper bound, compare recalibration on a strictly later window with refitting the biased center, and test both on a subsequent untouched window. A rolling or heteroskedastic conformal method is a candidate to test, not a guaranteed fix for an abrupt shift. This project used one synthetic network, one seed, one designed intervention and a deliberately simple forecast model; none of its numbers estimate real network performance.
