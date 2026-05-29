# Methods

## 1. Dataset

The dataset consists of magnetoencephalography (MEG) recordings drawn from the Human Connectome Project (HCP) MEG release [1, 2], acquired with a 248-channel 4D Neuroimaging Magnes 3600 WH whole-head magnetometer system at a sampling rate of 2034 Hz. Recordings are provided as HDF5 files; each file contains a single dense matrix of shape `(248, 35624)`, corresponding to 248 sensors over approximately 17.5 seconds. There are no auxiliary metadata fields stored alongside the signal — no sensor coordinates, channel labels, or acquisition annotations are available in the files used in this work.

The classification task is four-way brain-state inference over the labels `rest`, `motor`, `story_math`, and `working_memory`. Two evaluation regimes are defined:

- **Intra-subject** — training and testing draw from the same subject, with held-out recordings forming the test set.
- **Cross-subject** — training and testing draw from disjoint subject pools. Three independent test sets (`test1`, `test2`, `test3`) each contain a different unseen subject.

The cross-subject regime in this dataset distribution contains only two training subjects and three test subjects, which is substantially smaller than the 12-train / 6-test split used in the reference work by Abdellaoui et al. [3]. This constraint dominates many of the design choices documented below.

---

## 2. Preprocessing pipeline

The preprocessing pipeline transforms each raw recording into a set of model-ready, normalized, fixed-length windows. The pipeline is deterministic, applied identically to all splits, and the resulting tensors are persisted to disk so that downstream model experiments do not have to recompute it.

### 2.1 Notch filtering

A second-order IIR notch filter centered at 60 Hz with quality factor *Q* = 30 is applied to every channel of the raw recording at the original 2034 Hz sample rate. The filter is implemented using SciPy's `iirnotch` design routine and applied via `filtfilt` for zero-phase, forward–backward filtering, which preserves the temporal alignment of neural events across channels.

The motivation is removal of power-line interference. The HCP MEG data were acquired in North America, where mains electricity oscillates at 60 Hz; the magnetometer is highly sensitive to electromagnetic radiation from this source. *Q* = 30 yields a −3 dB stopband of approximately 2 Hz around the center frequency, which is wide enough to absorb the small temporal drift of real powerline frequency (typically ±0.5 Hz) without unduly attenuating neighboring gamma-band activity [4]. Filtering is performed before downsampling so that the notch operates well within the original Nyquist limit (1017 Hz).

A more sophisticated alternative, the ZapLine method of de Cheveigné [5], removes line noise via spatial filtering without producing a spectral hole. We elected to use the simpler IIR notch on the grounds that classification accuracy in this dataset is not bandwidth-limited at 60 Hz, and the additional implementation complexity of ZapLine is not justified by the expected marginal benefit.

### 2.2 Downsampling

After notch filtering, recordings are downsampled from 2034 Hz to 250 Hz using SciPy's polyphase `resample` routine, which performs anti-aliased Fourier resampling. The downsampling factor of approximately 8× reduces per-window storage and computation by the same factor and brings the sample rate in line with that used in EEG/MEG deep-learning baselines such as EEGNet [6] and Schirrmeister et al. [7]. The chosen target rate of 250 Hz retains a Nyquist frequency of 125 Hz, which captures all conventional neural rhythms of interest (delta through high-gamma).

### 2.3 Per-window per-channel z-score normalization

Following extraction of fixed-length windows (Section 2.4), each window is normalized independently using channel-wise z-scoring. For a window `X ∈ ℝ^(C × T)`, channel `c` is transformed as:

```
X̃[c, :] = (X[c, :] − μ_c) / σ_c
```

where `μ_c` and `σ_c` are the mean and standard deviation of channel `c` computed over the window's time axis. Channels with `σ_c = 0` (truly dead sensors) are replaced with `σ_c = 1` to avoid division by zero.

Per-window normalization is preferred over per-recording or global normalization because it makes each input the network receives have an explicit, predictable scale (mean ≈ 0, standard deviation ≈ 1 per channel). This conforms to the input-distribution assumptions of EEGNet's batch-normalized blocks and reduces nuisance variance from inter-recording amplifier gain drift, head-position changes, and slow physiological drift [6]. The cost is the loss of absolute amplitude information across windows; for the four-way state-classification task, where the discriminative information lives in spatiotemporal spectral structure rather than overall power, this trade-off is favorable.

### 2.4 Windowing

Recordings are segmented into overlapping windows of 2 seconds with 50 % overlap. At 250 Hz this corresponds to 500-sample windows with a 250-sample stride, yielding approximately 16 windows per 17.5-second recording.

The 2-second window length was chosen as a compromise between three considerations. First, it captures multiple cycles of all relevant neural rhythms: ≥ 16 cycles of alpha (8–13 Hz), 8–16 cycles of theta (4–8 Hz), and 2–8 cycles of delta (1–4 Hz). Second, it allows sufficient signal context for sustained cognitive states such as working memory and story comprehension, which is generally not well represented in sub-second windows used in motor-imagery BCI work. Third, it produces enough windows per recording to act as an implicit data augmentation while keeping per-window samples reasonably independent — 50 % overlap is the standard choice in EEG/MEG deep learning [3, 6, 7] precisely because it offers a near-optimal trade-off between increased sample count and the redundancy introduced by overlap.

### 2.5 Implementation summary

The full pipeline per recording is therefore:

1. Notch filter (60 Hz, Q = 30) at 2034 Hz
2. Downsample to 250 Hz
3. Segment into overlapping windows (500 samples, 250-sample stride)
4. Per-window, per-channel z-score normalization

The output is a set of `(248, 500)` `float32` arrays, one per window, indexed by a CSV file that records each window's source subject, task, recording, and split assignment.

---

## 3. Model architectures

We evaluate two compact convolutional architectures designed specifically for EEG/MEG signals: EEGNet [6] and ShallowConvNet [7]. Both share the high-level design pattern of a temporal convolution followed by a spatial convolution that collapses the channel axis, but they differ in their downstream processing and parameter budget.

### 3.1 EEGNet

We use the EEGNet architecture of Lawhern et al. [6] as our primary classifier. EEGNet is a compact, well-validated convolutional network originally developed for EEG and broadly applicable to MEG. The full network has only ~6,500 trainable parameters at the configuration used in this work — three orders of magnitude smaller than typical computer-vision CNNs.

EEGNet processes inputs of shape `(B, 1, C, T)` (batch, channel, sensor, time) through three blocks:

**Block 1 — Temporal and spatial filtering.**
A 2D convolution with `F₁ = 8` temporal filters of kernel `(1, 125)` learns frequency-selective features along the time axis. The kernel length of 125 samples corresponds to half a second at 250 Hz, which the original paper [6] recommends as a heuristic for capturing the dominant low-frequency bands. The temporal filtering layer is followed by a depthwise convolution with kernel `(248, 1)` and depth multiplier `D = 2`, which learns `F₁·D = 16` spatial filters — one set per temporal filter. The depthwise structure ensures that each temporal-feature map gets its own spatial decomposition. Both layers are batch-normalized; the block ends in ELU activation [8], 4× temporal average pooling, and dropout.

**Block 2 — Temporal mixing via separable convolution.**
A depthwise-then-pointwise separable convolution [9] with kernel `(1, 16)` and `F₂ = 16` output channels mixes the features along the time dimension at the new reduced sample rate. This is followed by batch normalization, ELU, 8× temporal average pooling, and dropout.

**Classifier.**
After the second pool, the activation tensor is flattened and fed through a single fully connected layer to produce four logits. Softmax is implicit in the cross-entropy loss function.

The combined receptive field and the depthwise-separable design give EEGNet the property of *learning* spatial channel groupings from data rather than requiring an a priori 2D channel layout. This is essential for our setting because the dataset distribution we received contains no sensor positions; we cannot construct a topologically faithful 2D mesh of the 248 sensors, so any approach relying on such a mesh (such as the multi-view attention model of Abdellaoui et al. [3]) is not directly applicable.

### 3.2 ShallowConvNet

ShallowConvNet [7] is our second baseline. The architecture is motivated by Filter Bank Common Spatial Pattern (FBCSP) features [16], which decode neural states by learning class-discriminative spatial projections of frequency-band power. ShallowConvNet generalizes FBCSP into a fully learnable end-to-end network by parameterizing the temporal filtering, the spatial projection, and the log-band-power computation jointly.

The architecture is a single convolutional block followed by a linear classifier:

1. **Temporal convolution.** A 2D convolution with `F = 40` filters of kernel `(1, 25)` learns frequency-selective temporal features. The kernel length of 25 samples at 250 Hz spans 100 ms — long enough to characterize alpha and beta rhythms.
2. **Spatial convolution.** A 2D convolution with `F = 40` filters of kernel `(248, 1)` collapses the channel axis. Unlike EEGNet, this is a *full* (not depthwise) convolution: every output feature map is a linear combination of all 40 temporal feature maps across all 248 sensors. The two convolutions together correspond to learnable FBCSP-style features.
3. **Batch normalization.**
4. **Square activation** (`x → x²`). Combined with the subsequent mean pooling, this implements a learned analog of power computation.
5. **Average pooling** with kernel `(1, 75)` and stride `(1, 15)` reduces the temporal dimension and computes a localized mean-square average — i.e., a smoothed power estimate.
6. **Log activation** (`x → log(max(x, ε))`). The square-pool-log sequence is a soft, differentiable approximation of log-band-power features.
7. **Dropout** with probability 0.5 [17].
8. **Linear classifier** to four output logits.

ShallowConvNet is substantially larger than EEGNet at the canonical configuration: with 248 sensors and `F = 40`, the spatial convolution alone has `40 × 40 × 248 ≈ 397 K` parameters, putting total model size near 400 K — roughly two orders of magnitude larger than EEGNet (~6.5 K). On a small training set this raises the risk of overfitting; we mitigate this through identical preprocessing, augmentation, and weight decay strategies as used for EEGNet, and additionally use stronger weight decay (`5e-4` vs `1e-4`) and an extended early-stopping patience for ShallowConvNet.

The motivation for evaluating both architectures is methodological: EEGNet represents the lightweight, depthwise-separable design that minimizes parameter count; ShallowConvNet represents the inductive bias of explicit log-band-power computation. They make different assumptions about what features are discriminative for brain-state classification, and comparing them gives a fuller picture of what kind of representation works on this dataset.

### 3.3 Why EEGNet and ShallowConvNet, not the published baseline architectures

Abdellaoui et al. [3] report results on this same dataset using three architectures: AA-CascadeNet, AA-MultiviewNet, and AA-EEGNet, each augmented with self- and global-attention mechanisms. We elected not to reproduce these for the following reasons:

1. The multi-view and cascade models require a 2D sensor mesh derived from physical sensor coordinates. Those coordinates are not present in our data files, and an arbitrary mesh would scramble the spatial inductive bias the architecture is designed to exploit.
2. The attention augmentation contributes only a few percentage points of accuracy in the published evaluation [3]; we judge that this is below the noise floor of our small-sample evaluation and not worth the additional implementation and training cost.
3. EEGNet and ShallowConvNet are the two canonical baselines in EEG/MEG deep learning [10] and together span the range from minimal-parameter (EEGNet) to FBCSP-inductive-bias (ShallowConvNet); they serve as credible references against which any future architecture decisions can be measured.

### 3.3 EEGnet + LSTM

### 3.4 EEGenet + Attention

---

## 4. Training procedure

### 4.1 Optimization

The model is trained with the AdamW optimizer [11] using learning rate `1e-3`, weight decay `1e-4`, and minibatch size 64. We use cross-entropy loss without class weighting; the dataset is class-balanced (equal windows per task per split). Training proceeds for up to 60 epochs (intra) or 80 epochs (cross) with early stopping based on validation accuracy; if the validation accuracy fails to improve for 15 (intra) or 20 (cross) epochs, training halts and the model weights are reverted to the checkpoint with the best validation accuracy.

### 4.2 Validation strategy

The validation set is held out from the training data using a **file-aware split**: 15–20 % of source recordings are selected (stratified by class) and every window from those recordings is assigned to validation. The remainder is used for training. This prevents within-recording leakage from overlapping windows, which would otherwise inflate validation accuracy because adjacent windows share signal content.

For the intra-subject regime, the file-aware split is the strongest separation possible — only one subject is available, so subject-level holdout is impossible. For the cross-subject regime, we considered subject-level holdout (in which an entire subject is reserved for validation) but rejected it because the cross training set contains only two subjects; reserving one for validation would leave a single training subject and remove all subject diversity from training. We instead use file-aware validation and rely on the three independent test splits as the honest measure of cross-subject generalization.

---

## 5. Data augmentation

Initial experiments without augmentation showed severe overfitting: training accuracy reached ≥ 97 % within 30 epochs while validation and test accuracy plateaued at substantially lower values (intra test accuracy of 66 %, cross-subject mean test accuracy of 47 %). The root cause is data scarcity at the level of independent samples — although overlapping windows yield several hundred to a thousand training windows per regime, these windows are heavily correlated within each source recording, and the *effective* number of independent samples is closer to the number of recordings (24 source recordings in intra/train, 64 in cross/train).

Three lightweight augmentations were introduced to inflate the effective training-sample diversity. Each is applied stochastically and independently to every training window, while validation and test windows are kept clean.

### 5.1 Random temporal shift

Each training window is circularly shifted along the time axis by a uniformly sampled integer offset in `[−Δ, +Δ]` where `Δ = 0.2 · T` (i.e. ±20 % of the window length, equivalent to ±400 ms). This augmentation enforces approximate translation invariance and prevents the model from latching onto incidental phase relationships specific to where the window happens to align with the underlying neural events. Temporal shifting is a standard EEG/MEG augmentation [10, 12] and is essentially free at training time.

### 5.2 Additive Gaussian noise

Independent zero-mean Gaussian noise with `σ = 0.1` is added to every sample of every channel. Because the input is z-scored to unit standard deviation, this corresponds to a 10 % signal-to-noise perturbation. Additive noise injection is a well-established regularizer [13] and acts as an implicit Tikhonov regularization on the learned features [14]. It also synthesizes new training examples that the model has not seen during the current epoch, partially offsetting the small training-set size.

### 5.3 Channel dropout

For each training example, 10 % of the 248 channels are zeroed out at random for the entire window. This is the spatial analogue of standard dropout and forces the model to learn redundant, distributed representations rather than relying on small subsets of sensors. Channel dropout in particular discourages the model from overfitting to subject-specific sensor configurations — for example, a channel with idiosyncratic noise characteristics in one training subject cannot become a discriminative feature, because it disappears in 10 % of training presentations. This is closely related to the spatial dropout strategies used in deep convolutional architectures for EEG by Schirrmeister et al. [7] and to subject-invariance interventions in cross-subject MEG decoding [15].

### 5.4 Empirical effect

For EEGNet, adding the three augmentations improved intra-subject test accuracy from 66 % to 80.5 % and cross-subject mean test accuracy from 47 % to 57 %. Training curves became visibly healthier — the train/validation gap narrowed substantially, training accuracy rose more gradually, and validation accuracy continued to improve beyond the point at which the un-augmented model had already begun to overfit. The same augmentation regime is applied to ShallowConvNet.

---

## 6. Results

Final test-set accuracies for both architectures, with augmentation enabled and identical preprocessing:

| Split | EEGNet (6.5 K params) | ShallowConvNet (402 K params) |
| --- | :---: | :---: |
| `intra/test` | 80.5 % | **86.7 %** |
| `cross/test1` | 57.0 % | 53.9 % |
| `cross/test2` | 53.5 % | 31.6 % |
| `cross/test3` | 60.9 % | 44.9 % |
| **Cross mean** | **57.2 %** | 43.5 % |

ShallowConvNet outperforms EEGNet by 6 points on the intra-subject task but underperforms by 14 points on cross-subject mean accuracy, with one test split (`cross/test2`) producing near-chance accuracy of 31.6 % (chance = 25 %). Test losses on cross-subject splits are 1.5–1.8 for EEGNet versus 1.9–3.9 for ShallowConvNet, indicating that ShallowConvNet is not only less accurate but also significantly miscalibrated — it makes confident incorrect predictions on unseen subjects.

The pattern is consistent with capacity-driven subject-specific overfitting. ShallowConvNet's spatial convolution is a full (not depthwise) operation over all 248 sensors and 40 temporal feature maps, contributing approximately 397 K of the model's 402 K parameters. With only two training subjects, this parameter budget is sufficient to learn subject-identification features rather than task-discriminative features, as evidenced by ShallowConvNet's cross-validation accuracy reaching 99 % while cross-test accuracy collapses. EEGNet's depthwise spatial convolution (where each temporal filter receives an independent set of spatial weights) acts as an implicit structural regularizer against this failure mode and yields a more transferable representation. We therefore recommend EEGNet as the cross-subject model of choice on this dataset distribution, and ShallowConvNet as the architecture of choice when training and test subjects are shared.

---

## 7. Limitations

Two structural limitations of this work deserve explicit acknowledgement.

**Small subject pool.** The cross-subject training set contains only two subjects, compared to twelve in the reference work [3]. Subject-invariance is fundamentally a generalization problem over subjects, and a model trained on two subjects has insufficient evidence to disentangle subject-specific from task-specific features. The 57 % mean cross-subject accuracy is therefore best interpreted as a lower bound on what the EEGNet architecture is capable of on this task; the same architecture trained on more subjects would be expected to perform substantially better.

**No sensor topology.** The dataset distribution we received did not contain channel positions, which precluded implementation of 2D spatial-mesh approaches such as the AA-MultiviewNet of Abdellaoui et al. [3]. EEGNet learns spatial groupings from data alone, but cannot exploit the known physical layout of the sensor array to the extent that an architecture with an explicit topological prior could. Recovering the sensor positions (e.g. via the MNE-Python HCP montage) and re-evaluating with a mesh-based CNN is left as future work.

---

## References

1. Van Essen, D. C. et al. (2013). *The WU-Minn Human Connectome Project: An overview.* NeuroImage 80, 62–79.
2. Larson-Prior, L. J. et al. (2013). *Adding dynamics to the Human Connectome Project with MEG.* NeuroImage 80, 190–201.
3. Abdellaoui, I. A., García Fernández, J., Şahinli, C., & Mehrkanoon, S. (2020). *Deep brain state classification of MEG data.* arXiv:2007.00897.
4. Widmann, A., Schröger, E., & Maess, B. (2015). *Digital filter design for electrophysiological data — a practical approach.* Journal of Neuroscience Methods 250, 34–46.
5. de Cheveigné, A. (2020). *ZapLine: A simple and effective method to remove power line artifacts.* NeuroImage 207, 116356.
6. Lawhern, V. J. et al. (2018). *EEGNet: A compact convolutional neural network for EEG-based brain–computer interfaces.* Journal of Neural Engineering 15(5), 056013. (arXiv:1611.08024)
7. Schirrmeister, R. T. et al. (2017). *Deep learning with convolutional neural networks for EEG decoding and visualization.* Human Brain Mapping 38(11), 5391–5420.
8. Clevert, D.-A., Unterthiner, T., & Hochreiter, S. (2015). *Fast and accurate deep network learning by exponential linear units (ELUs).* arXiv:1511.07289.
9. Chollet, F. (2017). *Xception: Deep learning with depthwise separable convolutions.* IEEE CVPR.
10. Roy, Y. et al. (2019). *Deep learning-based electroencephalography analysis: A systematic review.* Journal of Neural Engineering 16(5), 051001.
11. Loshchilov, I., & Hutter, F. (2019). *Decoupled weight decay regularization.* ICLR.
12. Lashgari, E., Liang, D., & Maoz, U. (2020). *Data augmentation for deep-learning-based electroencephalography.* Journal of Neuroscience Methods 346, 108885.
13. Bishop, C. M. (1995). *Training with noise is equivalent to Tikhonov regularization.* Neural Computation 7(1), 108–116.
14. Sietsma, J., & Dow, R. J. F. (1991). *Creating artificial neural networks that generalize.* Neural Networks 4(1), 67–79.
15. Kostas, D., & Rudzicz, F. (2020). *Thinker invariance: enabling deep neural networks for BCI across more people.* Journal of Neural Engineering 17(5), 056008.
16. Ang, K. K., Chin, Z. Y., Zhang, H., & Guan, C. (2008). *Filter Bank Common Spatial Pattern (FBCSP) in brain-computer interface.* IEEE IJCNN, 2390–2397.
17. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). *Dropout: A simple way to prevent neural networks from overfitting.* JMLR 15, 1929–1958.
