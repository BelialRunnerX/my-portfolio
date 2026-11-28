# A ring template holds up on unseen terrain
### Lunar crater candidate verification on spatially held-out synthetic terrain

Can a small neural network beat a physically motivated ring template on unseen terrain? On 16 held-out regions, the ring scored **69.8% balanced accuracy** and the CNN **68.9%**. On a separate 12-region stress test, scores were **67.8%** and **64.8%**. Neither paired interval established a winner. The models made different errors: the CNN found more small craters, while the template found more large ones.

**Scope:** All imagery and labels are synthetic. This is verification of pre-centered candidate patches, not end-to-end crater localization and not a measurement of performance on the Moon.

![Estimates and uncertainty for the two held-out sets](figures/01_spatial_holdout.png)

## Run it

Reference environment: Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0. No GPU or dataset download. Run these commands from the project root (shell example):

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -v
python benchmark.py predict
python benchmark.py benchmark --model results/model.npz --out replay
python benchmark.py benchmark --out refit
```

- **Inference:** `predict --images path.npy` accepts finite grayscale arrays shaped 32 × 32 or N × 32 × 32. With no argument it scores eight fixed candidates, identified in `results/examples_metadata.json`. Scores are not calibrated probabilities.
- **Replay:** Regenerates inputs and applies saved weights and thresholds, without refitting or recreating the training-loss trace. Compare `splits` and `thresholds` with the bundled report.
- **Refit:** Repeats generation, CNN training and validation cutoff selection from the recorded seeds. Last-digit scores and near-threshold decisions can differ across platforms; byte-identical retraining is not promised.
- **Plots:** Install `requirements-plots.txt`, then run `python plots.py`. The figures can also be generated against `refit/report.json` with `--report`.
- **Audit:** `results/predictions.csv.gz` (decompress with `gzip -dk results/predictions.csv.gz`) has candidate keys, conditions, truth, scores and decisions. `results/report.json` has thresholds, whole-region metrics, bootstrap intervals, slice counts and training losses. The array-only model checkpoint loads without pickle.

See [the technical write-up](WRITEUP.md) for methodology, interpretation, and a real-data follow-up.
