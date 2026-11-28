# Mineral spectra: which wavelengths earn their place?

Portfolio #4: Five mineral labels from real USGS laboratory measurements. The question is whether train-only mutual-information bands preserve more information than broad shape and matched alternative wavelength masks, evaluated on specimens not seen in training.

## Run offline

Python 3.12 and CPU. Install the exact package versions, then use:

```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python spectra.py
OPENBLAS_NUM_THREADS=1 python verify.py
OPENBLAS_NUM_THREADS=1 python predict.py JR2501
```

The bundled selected snapshot contains the exact 79 reconstructed traces plus accession/source metadata. No data network is needed to run the compact release. Run `python fetch_source.py` to fetch and validate the pinned upstream archive and record-map bytes; if both files are present the trainer decodes from those inputs instead. The verifier checks input hash, group isolation, row counts, weights-to-prediction-to-metric agreement, mask counts and SVG XML. The optional predictor lists supported held specimens without an argument, and uses the frozen model on those spectra. It is not an external spectrum ingest utility. The web case study is static; its figure URLs are relative paths.

## Data scope and provenance

Kokaly et al. (2017), [USGS Spectral Library Version 7 Data](https://www.usgs.gov/data/usgs-spectral-library-version-7-data), [DOI 10.5066/F7RR1WDJ](https://doi.org/10.5066/F7RR1WDJ), CC0 1.0 according to the provider. [USGS instrumentation and processing report](https://pubs.usgs.gov/ds/1035/). Exact [iSpec distribution](https://github.com/samthiele/ispec/tree/745e01bfc2f2cb5b67c7d23d2c99ee9a3f227d1d/public/libraries), attributed to Sam Thiele/HZDR Exploration Department. The distribution is an independently published **lossy, quantized V7b Fourier reconstruction**, not original native-channel ASCII. Numerical Fourier evaluation uses only archive coefficients; no iSpec source is included. SHA-256 checks pin both inputs. Public record links and label provenance for every included trace are in `results/provenance.csv`.

The rule matches the five mineral names and labeled variants with parseable accession IDs. We scanned all **439 Beckman** and **448 ASD** records in the mirror archive, retaining 58 and 21 respectively; no selected reconstruction was missing or nonfinite. These are counts in this distribution, not the entire official release. Reconstruction may mask original missing-channel history. Both instrument cohorts covered 450–2450 nm; we sampled a common fixed 10 nm grid without extrapolation. NIC4 was excluded. Labels are USGS library assignments, not independent validations. Differences in variant composition, laboratory handling, and spectral compression can influence results.

## Design

1. Strip particle-size/repeat suffixes to a parent accession; union exact numerical duplicates at eight-decimal rounding; use a per-instrument median profile for each accession. The fixed stratified specimen shuffle uses seed 2811 plus class index; 30 Beckman groups train and 17 untouched groups test, with test supports of 2 hematite, 3 jarosite, 3 kaolinite, 5 muscovite, and 4 olivine. Distinct accessions can still arise from one preparation series. No analyzer or classifier sees primary test groups during fitting.
2. Logistic baseline learns brightness, slope, and broad curvature. Full residual logistic and the CNN instead use each spectrum minus its fitted quadratic. This removes explicit low-order terms but does not isolate all measurement artifacts. Actual 1D CNN: 12 width-7 shared filters, ReLU, eight position-aware mean-pooled blocks, and softmax. It learns via class-weighted cross-entropy and Adam. Fixed hyperparameters, no claimed nested CV.
3. Estimate feature-wise mutual information on training residuals, average over five adjacent grid channels, retain four disjoint 50 nm nominal blocks (20 channels). Compare against 40 random sets of four blocks and 26 distinct single 20-channel spans; all controls fixed independently of test results.
4. Two questions have separate evaluations: (a) frozen all-band CNN keep-only ablation after full-spectrum detrending, with dropped residuals replaced by training means, and (b) select raw channels **before** detrending, then refit a fresh logistic model for every mask, so dropped measurements cannot leak into the reduced-acquisition predictions. The former is out-of-distribution model sensitivity, not a hardware acquisition experiment. Reported random-mask summaries are descriptive, not independent test cohorts or significance tests.

## Frozen results

| Configuration | Held-out macro-F1 |
|--|--:|
| Broad shape logistic | 0.754 |
| Full residual logistic | 1.000 |
| Full residual CNN | 1.000 |
| Reduced retrained logistic: MI / random median / contiguous median | 0.956 / 0.946 / 0.719 |
| Frozen CNN keep-only: MI / random median / contiguous median | 0.451 / 0.272 / 0.261 |

Selected blocks begin 700, 1350, 1800 and 2350 nm; these are not universal diagnostic regions. 19/40 scattered masks and 0/26 contiguous masks matched or beat MI in the refit experiment. Frozen CNN counts: 5/40 and 3/26. This is stronger evidence for distributing bands than evidence for the ranking. The shape model misclassified all three jarosites; logistic on the full residual spectrum tied the CNN, which had no observed advantage. For 17/17, a two-sided exact 95% **accuracy** interval is approximately 0.805–1.000, conditional on independent groups. It is not a macro-F1 interval or a bound under field shift.

**Stress checks, not validation cohorts:** ASD 7/7 across four labels after excluding all training-accession matches. Four overlap the Beckman test; three occur in neither Beckman partition, and eligible hematite support is zero. One post-hoc 4/4 jarosite synthesis-series check excludes those four IDs from training and evaluates one class only; it does not imply wider lab portability. Natural mixtures, different preparation, field data, compression loss, and new sensor response functions remain untested.

**Interview takeaway:** The specimen, not the spectrum, was the independent split unit. A simple full-spectrum model tied the CNN, and matched random controls showed that broad spectral coverage mattered more than this exact MI ranking. Next experiment: preregister a field/sensor split with more material families and genuinely independent preparation cohorts.
