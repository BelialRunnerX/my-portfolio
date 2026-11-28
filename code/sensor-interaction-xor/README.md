# Finding a rule that neither sensor reveals alone

**Controlled benchmark · statistical discovery · held-out sensor sessions**

What if two sensors predict a binary outcome together, but neither predicts it alone? This synthetic experiment asks whether a small, permutation-calibrated interaction search can identify the right pair, quantify its usefulness on new sessions, and avoid announcing a pair when all candidates are noise.

**Result:** At moderate noise, confirmed recovery rose from **3/24** with 64 discovery rows to **24/24** with 1,024. At high noise and 1,024 rows it was only **1/24**. In the moderate-noise showcase, a four-cell lookup on the selected pair scored **0.672 AUROC** on unseen sessions, versus **0.597** for all-sensor Extra Trees and **0.466** for all-sensor linear logistic regression. These are results from a planted benchmark, not discovery in a real sensor system.

![Three panels showing weak marginal Pearson and mutual information scores and one separated pairwise score](results/dependence.png)

## Why a marginal screen fails

The label is the XOR of two independently sampled fair latent signs. For ideal latent signs, each sign has one bit of entropy, H(S03) = H(S11) = 1. Entropy quantifies uncertainty about the variable itself. Mutual information, I(X;Y) = H(Y) − H(Y|X), quantifies how much observing X reduces uncertainty about Y. Either sign alone leaves the XOR outcome equally likely: I(S03;Y) = I(S11;Y) = 0. The ordered pair determines the noiseless label and has one bit of mutual information with it. Realized finite-sample scores need not exactly match population values.

Here, for MI, each observed sensor is discretized by a fixed zero threshold, independent of both labels and test data. A single sensor gives two states; a pair gives four joint states; the target gives two states. Compute the empirical plug-in MI by summing p(x,y) log₂[p(x,y)/(p(x)p(y))] over occupied cells. These are **discrete** bits after thresholding, not continuous MI or entropy estimates. The pooled estimator can be upward-biased, especially for sparse tables and a selected winner. The Pearson comparison uses raw continuous readings. A high-entropy decoy could have zero population MI with the label.

## Experiment design

- **Signal:** Sample 16 independent latent ±1 signs in every row. Define the label by latent S03 XOR latent S11. Feature measurement starts from latent signs, never from the label, and neither latent signs, metadata, label nor target-derived feature engineering is given to a model. Shared causes of observations and label are intentional.
- **Nuisance:** Raw measurements include sensor-specific gain drawn uniformly from 0.8 to 1.2, session offset with standard deviation 0.35, independent Gaussian measurement noise with σ of 0.2, 1.2 or 3.0, and a correlated row-level nuisance factor (SD 0.55) shared by the 14 decoys.
- **Split:** A session contains 32 rows. The discovery set uses 2, 8 or 32 sessions; every trial generates a separate 16-session holdout from another seed stream. No session crosses that boundary. Varying discovery size changes the number of sessions as well as rows, not just row count within fixed sessions.
- **Search:** Rank all 120 pairs by plug-in joint MI, select exactly one with deterministic pair-order tie-breaking. Compare its score with the maximum across all 120 pairs on each of 99 label permutations. Shuffle only within session to preserve group sizes and label counts. Include the observed count via (1 + exceedances)/100. The smallest available p-value is 0.01.
- **Confirm:** On new sessions, evaluate the selected pair only. Compare its MI with a separate within-session permutation null. Declare confirmation only if discovery's family-wise gate and the fixed-pair holdout gate both satisfy p ≤ .05; never substitute the runner-up. Recovery requires the exact planted pair. Holding out tests dependence, not an independent claim of feature identity outside this generator.
- **Predict:** Fit Laplace-smoothed positive frequencies (positive count + 1)/(cell count + 2) in the winner's four discovery cells. Compare against a constant prevalence score, standardized L2 logistic regression on all raw columns, and 192 Extra Trees on those same raw columns. No hyperparameters were tuned against the holdout. Candidate selection and lookup weights do not use holdout labels. The same unseen sessions support both prediction and confirmation, so the two readouts are not independent evidence.

## What the benchmark measured

Confirmed recovery over 24 independent trials per cell. Parentheses show how often the correct pair merely ranked first, regardless of p-values.

| Measurement noise σ | 64 rows | 256 rows | 1,024 rows |
|---|---:|---:|---:|
| 0.2 | 24/24 (24) | 24/24 (24) | 24/24 (24) |
| 1.2 | 3/24 (9) | 23/24 (24) | 24/24 (24) |
| 3.0 | 0/24 (0) | 0/24 (3) | 1/24 (6) |

The moderate-noise, 1,024-row cell puts a planted sensor first only 1/24 times by absolute Pearson and 3/24 times by marginal MI. Picking one of 16 at random would put either planted sensor first with probability 2/16, an orientation reference rather than a formal null calibration. For the showcase, S03 and S11 gave marginal MI of 0.000687 and 0.000062 bits, versus 0.091227 bits for the pair in discovery and 0.084119 on holdout. Both permutation p-values were 0.01 (resolution floor). Wilson 95% intervals show the uncertainty in the sweep: 24/24 is about 86%–100%, and 1/24 is about 0.7%–20%.

**False discoveries matter.** In 48 independently replicated global-null experiments (σ = 1.2, 256 discovery rows), an uncorrected test on the search winner alone triggered 44 times. The max-statistic discovery gate triggered 5 times; zero passed both gates. The max-statistic gate's observed 5/48 rate is above 5%, but its 95% Wilson interval is 4.5%–22.2%, too wide to estimate calibration precisely. Zero observed confirmations still allows roughly 7.4% by that interval. The uncorrected winner p-values are reported as a deliberately invalid negative control, not evidence. Exchangeability within session follows from the simulated global null; in real time-series data autocorrelation could invalidate this shuffle scheme.

| Fixed showcase (512 unseen rows) | AUROC | 95% session bootstrap | Balanced accuracy |
|---|---:|---:|---:|
| Pair lookup | .672 | .633–.714 | .669 |
| Constant | .500 | .500–.500 | .500 |
| Linear logistic | .466 | .420–.511 | .453 |
| Extra Trees | .597 | .557–.643 | .573 |

![Confirmed recovery heatmap and four-model held-out AUROC with interval marks](results/recovery.png)

The 700-resample percentile intervals resample entire holdout sessions and condition on the one fitted model per method. They do not measure uncertainty from refitting, drift to unrelated sites or the significance of a model-to-model difference. Treat the below-chance linear point estimate as a noisy realization, not a claim the model is systematically worse than chance. The lookup has a favorable inductive bias because the simulator is designed around signs and a low-order interaction; that is a design result, not a general ranking of algorithms.

**A useful failure:** At σ = 3.0 and 64 rows, S09 × S10 won discovery for repeat 0 with an apparent 0.201 bits, above the showcase's real signal. Its max-adjusted p was .07, and held-out MI fell to 0.005 bits (p = .31). Its pair lookup AUROC was .519. Treat a maximum score as a candidate, not a finding. At higher noise, sign thresholding discards information about measurement confidence and pure sign flips blur XOR: even more discovery rows did not rescue most runs with the fixed holdout size. This does not prove there was no residual signal. The design tests one fixed planted pair, one class balance, contemporaneous complete rows, and only in-distribution but independently drawn sessions. Higher-order rules, nonzero thresholds, missing readings, temporal dependencies and changing physics are out of scope.

## Reproduce and run inference

Tested with Python 3.12.14 and pinned numerical packages. No downloads or private data required after installing the dependencies.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py run --output rerun
python benchmark.py predict --input results/example.csv --output predictions.csv
```

Prediction accepts exactly the 16 finite numeric columns S00 through S15 in order. It loads the included JSON weights by default; provide `--weights` to use a new fit. Prediction emits one probability and one 0/1 decision per input row. These probabilities estimate synthetic labels only. `results/trials.csv` records each replication, both gates and both marginal leaders; `results/summary.json` stores the aggregate counts, intervals and full-precision showcase and hard-case results. The saved weights belong to showcase repeat 0. Figures reproduce from the same run.
