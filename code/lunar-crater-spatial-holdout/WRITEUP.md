# Technical write-up | Lunar crater candidate benchmark

## Question and provenance

Does learning a modest image representation improve on a morphology prior when the evaluation unit is unseen geography? Here every “geography” is a generated 256 × 256 elevation-and-albedo canvas. There are no Moon coordinates, real images or labels, external datasets, or pretrained models. A USGS lunar mosaic was identified but not retrieved for this benchmark. All-synthetic imagery is preferable to passing unannotated backgrounds off as crater-free.

Each canvas combines correlated elevation and albedo fields. Candidate geometry changes elevation or albedo **before** shading the whole canvas under a single light azimuth and elevation, applying blur and noise, and quantizing to 8 bits. A positive has an imperfect, jittered elliptical bowl and raised rim. Negatives are plain terrain, a bowl without a rim, a rim without a bowl, an albedo ring, or a scar. Both classes go through the same renderer. A fixed 8 × 8 grid yields 64 nonoverlapping 32 × 32 patches, with 32 positives assigned to shuffled grid positions. The models receive no label, terrain category, lighting, size, or location metadata. Candidate insertions taper near tile boundaries; this design does not rule out simulator shortcuts. Centering, the fixed size range and equal prevalence especially simplify the task.

## Evaluation contract

| Partition | Whole canvases | Candidates | Use |
|---|---:|---:|---|
| Train | 32 | 2,048 | CNN weight fitting only |
| Validation | 10 | 640 | Lock one decision cutoff per model |
| Test | 16 | 1,024 | Same-generator holdout |
| Compound shift | 12 | 768 | Stress test with no updates |

Independent random substreams generate entire canvases assigned to partitions before any crop. No common terrain parent, overlapping crop or augmented variant crosses partitions. Patches within a region can be correlated. Each split balances rough and smooth regions and includes both lighting bands; the test and shift panels balance all four combinations. The shift simultaneously lowers sun elevations, increases blur and noise, and introduces more distorted, shallower craters with weaker, less uniform rims. It tests a joint change, not a calibrated deployment distribution or a causal ablation. There is no random-patch split result used to infer performance across geography.

Both models get the same per-patch standardized grayscale pixels. The baseline correlates templates representing directional slopes of a bowl-and-rim shape at three radii and seven lighting axes, taking the largest absolute normalized response. The CNN uses 16 learned 5 × 5 stride-2 filters, ReLU, averaging over each of four quadrants, a 32-unit ReLU head and a sigmoid. It has 2,529 parameters trained with mini-batch Adam and binary cross-entropy for 24 epochs, without epoch or architecture search. Mean training loss moved from 0.685 to 0.507.

One cutoff per model maximizes validation balanced accuracy (average of sensitivity and specificity) over 201 validation-score quantiles plus reject-all; ties favor the higher cutoff. Locked thresholds were 0.270202 for the ring and 0.475576 for the CNN (rounded). The metric is the average of region-level balanced accuracy. For each holdout, 10,000 paired bootstrap draws resample entire regions with replacement, keeping both models' results together. The resulting percentile intervals are conditional on the fitted models and cutoffs. They don't account for retraining variation, mismatch between simulator and Moon, or threshold-estimation uncertainty. Twelve and sixteen regions are modest samples.

## Results

| Holdout | Ring BA (95% interval) | CNN BA (95% interval) | Paired CNN − ring (95% interval) |
|---|---:|---:|---:|
| Test | 69.8% (66.1–73.4%) | 68.9% (64.6–73.0%) | −0.9 pp (−5.0 to +2.9 pp) |
| Compound shift | 67.8% (65.0–71.4%) | 64.8% (59.5–70.1%) | −3.0 pp (−7.7 to +1.7 pp) |

The CNN led validation 73.1% to 70.9%. That lead did not carry to either holdout. The intervals establish neither equivalence nor superiority. On this specific synthetic problem, the template is the sensible first choice for simplicity; the CNN is worth revisiting if small-crater recall matters more than the aggregate metric.

![Failure slices with counts printed next to each group](figures/02_failure_slices.png)

- **Size:** On test, the ring got 76/173 small craters and the CNN 97/173 (44% vs 56% recall). For large ones the direction flipped: 147/156 vs 123/156 (94% vs 79%). Under shift that large-crater gap persisted, 119/127 vs 93/127. These counts do not tell us what specific filters learned.
- **Terrain:** Both missed substantially more rough-region positives on test, ring 108/256 and CNN 116/256, versus 48/256 and 44/256 in smoother regions. Eight regions contributed to each subgroup.
- **Lighting:** On test, low-sun terrain had higher recall than high-sun terrain: ring 203/256 vs 153/256; CNN 201/256 vs 151/256. It also produced more false positives for both. Low/high bands are relative to each partition, not identical physical angles in test and shift.
- **Lookalikes:** On test, rimless pits fooled the ring 70/110 times and the CNN 55/110. The CNN was more vulnerable to rim-only ridges, 49/97 vs 28/97. The slices overlap and are descriptive, not independent significance tests.

## Interview walkthrough and next experiment

Start with `test_region_atomicity_and_tile_ownership`. In the CSV, reconstruct the 16 held-out confusion matrices before averaging. Then run `predict` and match a fixed patch to its CSV row. Trace `windows → forward → fit` for the shared kernels and gradients. The paired region differences and pit-versus-ridge breakdown make the case for keeping interpretable baselines even when validation favors a learned model.

A real-data follow-up would register an independently labeled crater catalog to a consistently projected public raster such as the [USGS LROC WAC 100 m morphology mosaic](https://astrogeology.usgs.gov/search/map/moon_lro_lroc_wac_global_morphology_mosaic_100m). Use geographically buffered splits, track common observation lineage, and audit catalog completeness by diameter and terrain. Don't split overlapping mosaic derivatives or alternate views of the same site across sets. A mosaic alone is not an independent multi-illumination test. For end-to-end detection, implement candidate generation, duplicate suppression, center/radius matching, proposal recall, and false alarms per mapped area. Test lighting, blur, noise and geometry separately before assigning the observed compound-shift decline to one factor.
