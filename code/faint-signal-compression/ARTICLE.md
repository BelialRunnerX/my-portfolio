# What JPEG takes from a faint signal

A compressed image can look fine and still be worse for measurement. To see where that starts, this study put dim rings in simulated grayscale images, saved the same images at several JPEG quality settings, and measured how well three detectors could tell images with rings from images without them. It also asked how much a statistic based only on pixel brightness could tell us about that loss.

In this simulation the ring-template detector had **0.823 average precision** on uncompressed images. At JPEG quality 95 it had 0.822, nearly unchanged. At quality 75 it had 0.803, the first tested setting at which the paired interval for the drop excluded zero. At quality 30 it fell to 0.720, and at quality 10 to 0.593. The useful threshold here is for this target, generator and encoder, not a rule for scientific JPEGs.

## The same images, seven ways

Each 48 × 48 image started with a synthetic background: a brightness ramp, correlated texture, pixel noise and randomly placed small blobs. Half the images had an added ring, jittered by up to two pixels around a known center. Positive and negative images shared parent backgrounds but received different noise draws. The four nominal ring peaks were 1.4, 2.2, 3.4 and 5.4 gray levels before jitter and rounding to eight bits. The training, validation and test sets used disjoint parent backgrounds: 210, 70 and 160, with eight images per parent. The balanced test set had 1,280 images and no real scientific data.

Each test image went through its own grayscale JPEG encode and decode at quality 95, 75, 50, 30 and 10, without progressive mode or encoder optimization. The original eight-bit array was the raw control. A second control shuffled the pixels independently in each raw image, preserving its exact histogram but destroying spatial structure. [Pillow's JPEG documentation](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#jpeg) describes the encoder quality and saving options; the number is an encoder setting, not a percentage of information kept.

All detectors used the same fixed high-pass preprocessing. The template took the maximum normalized ring correlation over nine nearby positions. The two small NumPy CNNs each used a learned 3 × 3 convolution, ReLU and a dense binary scoring head on a pooled center crop. One trained on raw images; the other got the same number of images with one randomly assigned compression setting per training image, including raw. Neither saw the test parents. To compare threshold behavior, each model’s threshold was fixed using the 90th percentile of its raw negative validation scores. No thresholds were retuned after compression.

## When the signal gets harder to find

![Average precision by JPEG quality for three detectors, with raw and shuffled controls and parent-bootstrap intervals.](detectability.png)

| Condition | Template AP | Template ROC AUC | Raw-to-condition ΔAP interval | Entropy (bits/pixel) | Size (bits/pixel) |
|---|---:|---:|---:|---:|---:|
| Raw | 0.823 | 0.802 | Reference | 4.919 | 8.000 |
| JPEG 95 | 0.822 | 0.801 | −0.004 to +0.001 | 4.970 | 4.196 |
| JPEG 75 | 0.803 | 0.786 | −0.029 to −0.010 | 4.723 | 1.984 |
| JPEG 50 | 0.776 | 0.766 | −0.062 to −0.030 | 4.625 | 1.573 |
| JPEG 30 | 0.720 | 0.708 | −0.128 to −0.077 | 4.447 | 1.384 |
| JPEG 10 | 0.593 | 0.586 | −0.272 to −0.195 | 1.483 | 1.256 |
| Shuffled raw | 0.518 | 0.533 | −0.342 to −0.276 | 4.919 | 8.000 |

The intervals come from 300 seeded paired bootstrap draws of test parents, keeping each parent’s classes, contrast strata and matched variants together. They are exploratory pointwise 95% percentile intervals, not a simultaneous inference about an optimal JPEG cutoff. Average precision (AP) measures how well positives rank ahead of negatives; 0.5 is the class prevalence here. Thresholded behavior told a related but different story: the template’s raw sensitivity was 46% with a 7.5% false-positive rate, compared with 7% and 2.8% at quality 10 under the same threshold. Compression changed how the scores behaved as well as how they ranked.

The clean-trained CNN had AP 0.603 at quality 10, and the compression-mixed CNN had 0.604. Those point estimates give little reason to expect the mixed training recipe to rescue severe loss. At some moderate settings the CNNs moved less than the template from their own raw baseline, but their raw starting AP was lower. This study trained each CNN once and did not make an independent paired inferential claim comparing the two models.

Contrast made a difference: for the template, raw AP was 0.610 at the weakest contrast and 0.973 at the strongest. At quality 10 those values were 0.567 and 0.652. The weakest stratum was already hard in the raw images; no claim of a uniform drop across all contrast levels follows.

## What the histogram misses

![Bar charts contrasting marginal histogram entropy and encoded size over the same seven conditions. Raw and shuffled images have equal entropy and raw payload size.](entropy-size.png)

The histogram entropy counts uncertainty in the value of a single pixel drawn from an image. It doesn't know where the pixels go. The shuffle control makes that limitation concrete: **4.919 bits per pixel both before and after the shuffle, but template AP fell from 0.823 to 0.518.** Also, at quality 95 histogram entropy went up slightly even though the file got smaller and AP barely changed. Across the lower JPEG settings entropy and AP both fell, but the control shows why entropy cannot substitute for measuring the task.

Encoded size is a third quantity. JPEG rates include the full byte stream, with headers; raw and shuffle rates count only the eight-bit payload. For these tiny images, the headers matter. None of these quantities measures Shannon channel capacity or the mutual information between the image and the target label.

## What I’d take from this

When preserving a specific faint feature matters, test the feature rather than relying on a quality number, file size, or an entropy statistic. Compare with lossless reference images, and lock any detection threshold before looking at the compressed test data.

The rings here had a small fixed search region, and the images used one synthetic generator and one grayscale encoder configuration. The numbers are not validated for microscopy, astronomy, color images, real acquisition noise, different sizes, or another JPEG encoder. They show one way to measure loss, not which setting someone else should use.
