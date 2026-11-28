# Machine sound split audit
Synthetic, offline experiment. No real recordings or third-party material included.
Use Python 3.12, install requirements.txt in a virtual environment, then run:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py
python predict.py scalar
python predict.py spectrogram
```
Training writes both SVGs, detailed metrics in JSON/CSV, and portable NumPy weights. The two inference checks regenerate the unseen-unit test partition and verify that the saved weights reproduce the four reported metrics. Optionally score a .npy feature matrix with `--features` (9 scalar or 320 spectrogram inputs). See the article for interpretation. No field claims.
