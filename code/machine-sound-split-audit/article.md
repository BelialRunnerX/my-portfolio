# A perfect machine-fault score that didn’t detect the fault

A spectrogram classifier appeared to detect every injected fault when short audio windows were split at random. Then the fault injection was removed without changing the labels, session identities or background. Its average precision was still **1.000**. The model could succeed by recognizing which recordings it had already heard, rather than identifying a fault.

![Average precision and test unit-cluster intervals](split-ap.svg)

The study simulates 48 virtual machines with four six-second sessions each. Machines differed in rotor speed and resonances; recordings also differed in their tonal fingerprints, background noise and benign taps. Half the sessions had low-amplitude cyclic ringdowns. Each half-second offset was mixed at two noise gains; paired variants shared the same source foreground and noise and always stayed together. Each design used 2,304 training, 1,152 validation and 1,152 test rows, 50% positive in each.

The models were logistic regression on nine simple waveform and frequency-band features and a 24-node hidden-layer classifier on a compact log-spectrogram. Both use training-only scaling. The same model configurations are used under all split designs, and thresholds use validation normals only (target ≤10% false alarms). **Random-window** partitions share all 192 parent recordings despite keeping remix twins together. **Recording holdout** is assigned before windowing and shares zero parent recordings, but includes previously seen machine identities. **Unit holdout** shares neither recordings nor virtual machines; it additionally weakens the injected fault and raises background noise. The matched-regime control keeps unit isolation but turns off that stress.

| Split | Model | AP | AUROC | False alarms | Fault recall |
|---|---|---:|---:|---:|---:|
| Random window | Scalar | 0.585 | 0.565 | 10.4% | 21.0% |
| Random window | Spectrogram | 1.000 | 1.000 | 9.7% | 100.0% |
| Held-out recording | Scalar | 0.503 | 0.447 | 10.6% | 16.7% |
| Held-out recording | Spectrogram | 0.464 | 0.496 | 10.2% | 3.5% |
| Unseen unit | Scalar | 0.542 | 0.537 | 2.4% | 6.6% |
| Unseen unit | Spectrogram | 0.418 | 0.412 | 20.7% | 4.7% |

![Validation-only threshold transfer, no-fault control and matched-regime control](controls.svg)

The no-fault control kept the random-window score at **1.000 AP**. With the same acoustic regime across units, unseen-unit spectrogram AP was still only **0.443**. The alternate seed repeated the almost-perfect window result and reduced grouped results, but its unseen-unit AP was **0.656**, illustrating seed sensitivity. The balanced reference is 0.50 AP. Intervals resample whole virtual units in 240 bootstrap draws from fixed test predictions; they do not capture model-training variation or field uncertainty. False alarms here are shares of synthetic windows, not alarm events per hour.

The repository includes the simulator, split audit, baseline and compact classifier, validation procedure, portable model outputs and figures. Neither model established reliable fault detection. This demonstrates how an evaluation can give the wrong answer if it ignores the deployment group. For real work, identify source recordings, remixes and physical devices before splitting and evaluate on unseen units or sites if that is the intended deployment. [Hitachi’s MIMII collection](https://zenodo.org/records/3384388) is a candidate for later work with confirmed group metadata; its multi-gigabyte archives were not used here.
