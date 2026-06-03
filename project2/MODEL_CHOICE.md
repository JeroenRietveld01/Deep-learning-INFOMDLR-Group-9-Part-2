# Why these 5 models, and how the pipeline holds them up

*Note for Jose and Melisa — this is the rationale I want to plug into report sections (a) and (c). Read it once; everything below maps 1:1 to the cells in `meg_decoding_colab.ipynb` and the numbers in `meg_results/`.*

## 1. Why a ladder of 5 models, not one "winner"

We genuinely do not know in advance which inductive bias matters most for 248-channel MEG with a handful of recordings per subject. The honest move is to **not bet on one architecture** and rationalise it after the fact. Instead I built five models of increasing capacity and increasing inductive bias and ran them on identical data, optimizer, schedule and seed. Then we let the intra/cross holdout decide. That is what part (a) of the brief actually asks for — a *justified* choice — and the justification we can defend is "we measured it", not "we read it in a tutorial".

The ladder is deliberate: each rung adds **one** new assumption about the signal, so we can isolate which assumption is the one carrying its weight.

## 2. The five models (one paragraph each)

- **`LogReg` — ~1 k params.** Log-variance per channel followed by a linear classifier. This is the classical BCI baseline (a CSP-style band-power surrogate). It cannot model the waveform of the signal; it just answers "is the power profile across the 248 sensors linearly separable?". Useful as a hard floor: if a deeper model can't beat this, the deeper model is not pulling its weight.

- **`MLP` — ~1 M params.** Time-pool to 32 bins, then two dense layers. No spatial bias, no temporal weight sharing — every input dimension is independent to the model. This rung tests whether brute force capacity alone can compete. Prior expectation: decent intra accuracy because the training and test distributions are close, sharp drop on cross because nothing is shared across time or sensors so it has to memorise.

- **`ShallowCNN` — ~200 k params.** One 1-D temporal convolution applied across all 248 channels jointly, then global average pool. This rung adds *temporal locality* and weight sharing in time, but immediately collapses the spatial structure. It isolates the question "does time-locality alone help?". Often this beats the MLP just because of weight sharing.

- **`EEGNet` — ~6 k params.** Lawhern et al. 2018. Three blocks: temporal conv shared across channels, depthwise spatial conv across the 248 magnetometers, separable temporal mixer. The point is that it respects **both** axes of the signal with the *smallest* parameter count of any non-trivial model in the ladder. This is our prior favourite for cross-subject precisely because of how few parameters it has.

- **`CNN_BiLSTM` — ~77 k params.** Temporal CNN front-end + spatial reduction + Bi-LSTM over time. Maximum expressiveness in our ladder. It is here to test whether longer-range time dynamics on top of a CNN feature extractor actually buy us anything on these 2-second windows.

Parameter counts ranked: `LogReg (1k) < EEGNet (6k) < CNN_BiLSTM (77k) < ShallowCNN (200k) < MLP (1M)`. Notice that capacity does **not** monotonically predict accuracy on cross — that observation is half of our argument for part (d).

## 3. Techniques in the pipeline (compact, with the "why")

- **Per-channel z-score, time-wise** — fixes the 10⁻¹⁵-Tesla magnitude problem and gives us a first level of subject invariance by removing each recording's mean and scale.
- **Stride downsampling ×8** — effective sample rate ≈ 254 Hz. Training is roughly 8× faster, and the neural rhythms that matter for the four tasks (delta through beta) are all well below the Nyquist of the downsampled signal.
- **2-second sliding windows, 50% overlap** — gives us more training samples per file and a small amount of temporal redundancy, while still keeping windows within the same file (no inter-file leakage).
- **Adam + cross-entropy, identical seed across all 5 models** — the comparison is only meaningful if everything except the architecture is held constant.
- **Early stopping on validation accuracy, patience 8** — intra training set is tiny, so unchecked training overfits aggressively.
- **File-level majority vote on top of window predictions** — what the assignment effectively evaluates on. We still report window-level numbers because they have lower variance and are more informative for debugging.
- **Cross-improvement for part (d)** — heavier dropout (0.6), `weight_decay=5e-4`, Gaussian noise on inputs, and random channel masking. Architecture, optimizer and seed kept identical to the cross baseline, so any improvement is attributable to the regularisation + augmentation, not to a different model.

## 4. Nuances I want us to actually discuss in the report

- **Smaller models often win on cross.** Look at `meg_results/model_comparison.csv`: CNN-BiLSTM is best on intra (win-acc 0.73, file-acc 0.75) but lands at the bottom on cross (mean 0.35). EEGNet at 6 k parameters ties LogReg at 1 k parameters on cross mean (~0.43). Fewer parameters = fewer chances to memorise subject-specific quirks. This is the headline story.
- **The capacity-vs-generalisation gap is visible in our own numbers.** Column `intra_minus_cross` is ≈ 0.08 for four models and **0.38 for CNN-BiLSTM**. That single column is the cleanest evidence we have for part (d) and we should put it in the report.
- **MLP has the most parameters and is mediocre everywhere.** This is the empirical refutation of "more parameters → more accuracy" for this dataset. Weight sharing matters more than raw capacity here.
- **LogReg overperforming on `cross_test3`** is not a bug. That subject's per-channel variance happens to be linearly separable for the four tasks. It does *not* generalise — same model is the worst on `cross_test1`. Take it as a reminder that 3 test subjects is a small sample.
- **Why this ladder is defensible.** Each rung adds exactly one inductive bias: none → coarse time pool → temporal locality → 2-axis EEG-style bias → sequence modelling. So the gaps between consecutive rungs tell us which assumption pays off.

## 5. How this maps to the report

| Report section | What we use from this file |
| --- | --- |
| (a) Approach + justification | Sections 1 and 2 above + parameter-count table |
| (b) Intra vs cross results | `meg_results/model_comparison.csv` + `model_comparison.png` + confusion matrices |
| (c) Hyperparameter choices | Section 3 here + the DOWNSAMPLE/DROPOUT/LR sweep already in §8 of the notebook |
| (d) Train/test gap + improvement | The `intra_minus_cross` column + the cross-improved row in `summary.csv` |
