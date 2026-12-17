# Experiment log

Every model trained or submitted during BirdCLEF+ 2026, from the first baseline on 8 April 2026 to the last submission on 30 April, with its validation and leaderboard scores. The [notebook index](../notebooks/README.md) lists the same work by notebook.

## How the scores were measured

- **Public / Private** are Kaggle leaderboard scores: macro ROC-AUC on the hidden test soundscapes. The public score was visible during the competition and the private score set the final ranking. They are the only scores that compare across every experiment.
- **Val AUROC** is macro ROC-AUC on labelled soundscape windows held out from training, at the best epoch. `train_soundscapes_labels.csv` labels 739 five-second windows in 66 one-minute files. The held-out set changed twice, so compare val scores only within one table:
  - **All 739 windows** for v1 to v3, which didn't train on soundscapes.
  - **158 windows in 14 files** for v4 to v12, which trained on the other 52 files. This split proved too small to rank models: v4 and v12 scored 0.9438 and 0.9397 on it but 0.84119 and 0.83027 on the public leaderboard.
  - **631 windows in 57 files** from v13 on. Only the 9 files needed to cover the 28 species without `train_audio` recordings go to training.

The labels file lists every window twice. The training notebooks drop the duplicates, so the counts above are unique windows.

## Final result

The best submission was the v17 CNN blended with Perch prototype scores, then multiplied by an hour, month and site prior ([`08_submission_ensemble_prior`](../notebooks/06_submission/08_submission_ensemble_prior.ipynb)): **public 0.90537, private 0.91691**, rank 2,424 of 4,095 on the final private leaderboard.

How the best public score moved:

| Submission | Public | Private | Public gain |
|---|---|---|---|
| First submission: EfficientNet-B0 trained on `train_audio` and soundscapes | 0.82365 | 0.81506 | |
| Overlapping windows (2.5-second stride) and smoothing at inference; checkpoint not recorded | 0.84358 | 0.84434 | +0.020 |
| bird_v8: stage 2 fine-tuning on pseudo-labelled windows | 0.85126 | 0.86581 | +0.008 |
| bird_v15: HGNetV2-B0, LSE head, waveform MixUp | 0.85670 | 0.86838 | +0.005 |
| bird_v17: + distillation from Perch v2 embeddings | 0.87692 | 0.88355 | +0.020 |
| Perch prototypes alone, no CNN | 0.88296 | 0.89407 | +0.006 |
| Ensemble: 0.4 × v17 + 0.6 × Perch prototype score | 0.90353 | 0.91357 | +0.021 |
| Ensemble × hour, month and site prior | 0.90537 | 0.91691 | +0.002 |

## Training runs

### First baselines (validated on all 739 windows)

| Model | Notebook | What changed | Val AUROC | Public | Private |
|---|---|---|---|---|---|
| bird_v1 | [`02_training`](../notebooks/02_stage1_supervised/02_training.ipynb) | EfficientNet-B0 on 5-second log-mel crops of `train_audio`, SpecAugment | 0.7315 | — | — |
| bird_v2 | [`02_training`](../notebooks/02_stage1_supervised/02_training.ipynb) | + MixUp, + secondary labels | 0.7901 | — | — |
| bird_v3 | [`03_training_sed`](../notebooks/02_stage1_supervised/03_training_sed.ipynb) | Attention-based sound event detection (SED) head | 0.5765 | — | — |

### Training on labelled soundscapes (validated on 158 windows)

| Model | Notebook | What changed | Val AUROC | Public | Private |
|---|---|---|---|---|---|
| bird_v4 | [`04_training_with_soundscapes`](../notebooks/02_stage1_supervised/04_training_with_soundscapes.ipynb) | + labelled soundscape windows from 52 files in training | 0.9438 | 0.84119 | 0.86234 |
| bird_v5 | [`05_training_all_windows`](../notebooks/02_stage1_supervised/05_training_all_windows.ipynb) | Every 5-second window of each file, EfficientNet-B3, focal loss | 0.7113 | — | — |
| bird_v6 | [`06_training_v5`](../notebooks/02_stage1_supervised/06_training_v5.ipynb) | BirdCLEF 2025 5th-place recipe: 256 mel bins, EfficientNet-B3 Noisy Student, warmup + cosine LR, duplicated rare classes | 0.4937 | — | — |
| bird_v7 | [`07_training_energy_windows`](../notebooks/02_stage1_supervised/07_training_energy_windows.ipynb) | Training crops sampled in proportion to their energy | 0.9358 | — | — |
| bird_v8 | [`01_pseudo_label_stage2`](../notebooks/05_stage2_self_training/01_pseudo_label_stage2.ipynb) | Stage 2: v7 labels every `train_audio` window, then fine-tune on the confident ones | 0.9305 | 0.85126 | 0.86581 |
| bird_v9 | [`02_iteration2`](../notebooks/05_stage2_self_training/02_iteration2.ipynb) | Stage 2, iteration 2: power-transformed pseudo-labels and a fresh student | 0.9068 | — | — |
| bird_v10 | [`09_sed_stage1`](../notebooks/02_stage1_supervised/09_sed_stage1.ipynb), earlier version | SED head on 20-second windows, mean pooling over time | 0.8142\* | — | — |
| bird_v11 | [`09_sed_stage1`](../notebooks/02_stage1_supervised/09_sed_stage1.ipynb) | SED head on 10-second windows, max pooling over time | 0.9018\* | — | — |
| bird_v12 | [`10_training_256mels`](../notebooks/02_stage1_supervised/10_training_256mels.ipynb) | 256 mel bins instead of 128 | 0.9397 | 0.83027 | 0.83615 |

\* Inputs longer than the 5-second labels, so not comparable with the rest.

[`08_random_offset_crop`](../notebooks/02_stage1_supervised/08_random_offset_crop.ipynb) (a new random crop offset every epoch) has no recorded result.

### Honest validation, HGNetV2 and Perch distillation (validated on 631 windows)

| Model | Notebook | What changed | Val AUROC | Public | Private |
|---|---|---|---|---|---|
| bird_v13 | [`11_training_fullsc_val`](../notebooks/02_stage1_supervised/11_training_fullsc_val.ipynb) | New validation split; species with fewer than 20 examples oversampled | 0.8205 | 0.83685 | 0.83079 |
| bird_v14 | [`12_training_hgnetv2_lse`](../notebooks/02_stage1_supervised/12_training_hgnetv2_lse.ipynb) | HGNetV2-B0 backbone, log-sum-exp (LSE) pooling head | 0.8228 | 0.83051 | 0.81133 |
| bird_v15 | [`13_training_waveform_mixup`](../notebooks/02_stage1_supervised/13_training_waveform_mixup.ipynb) | MixUp on raw audio, stronger oversampling, OneCycleLR | 0.8416 | 0.85670 | 0.86838 |
| bird_v16 | [`14_training_focal_loss`](../notebooks/02_stage1_supervised/14_training_focal_loss.ipynb) | Focal loss instead of weighted BCE | 0.6540 | — | — |
| bird_v17 | [`17_training_perch_distill`](../notebooks/02_stage1_supervised/17_training_perch_distill.ipynb) | + MSE loss pulling the CNN's embedding toward Perch v2's (weight 0.1) | **0.8424** | 0.87692 | 0.88355 |
| bird_v18 | [`18_training_perch_distill_w02`](../notebooks/02_stage1_supervised/18_training_perch_distill_w02.ipynb) | Distillation weight 0.2 | 0.8139 | — | — |
| bird_v19 | [`19_training_stopgrad_distill`](../notebooks/02_stage1_supervised/19_training_stopgrad_distill.ipynb) | Stop-gradient: distillation trains the backbone, BCE trains only the head | 0.5927 | — | — |
| bird_v20 | [`20_backbone_perch_distill`](../notebooks/02_stage1_supervised/20_backbone_perch_distill.ipynb) | Backbone trained on the distillation loss alone, 224 × 224 input | —† | — | — |
| bird_v21 | [`21_head_training`](../notebooks/02_stage1_supervised/21_head_training.ipynb) | LSE head on v20's frozen backbone | 0.6762 | — | — |
| bird_ns1 | [`05_noisy_student_iter1`](../notebooks/05_stage2_self_training/05_noisy_student_iter1.ipynb) | Noisy student: v17's recipe with every example mixed 50/50 with a pseudo-labelled soundscape window | 0.8838 | —‡ | —‡ |

† No classifier. Its embeddings reached cosine similarity 0.8288 with Perch's.

‡ Submitted only inside the ensemble with the prior, in place of v17: public 0.88560, private 0.89861, against 0.90537 and 0.91691 with v17.

[`16_training_20s_192mels`](../notebooks/02_stage1_supervised/16_training_20s_192mels.ipynb) (20-second windows, 192 mel bins) has no recorded run.

## Perch without fine-tuning

[Perch v2](https://github.com/google-research/perch) is Google's pretrained bird-sound model. It turns a 5-second clip into a 1536-dimensional embedding and scores the species it was trained on, 203 of the competition's 234.

| Approach | Notebooks | Local result | Public | Private |
|---|---|---|---|---|
| Zero-shot: Perch's own class scores, as percentile ranks | [`22_perch_soundscape_inference`](../notebooks/02_stage1_supervised/22_perch_soundscape_inference.ipynb) | Per-species AUROC on all labelled windows: median 0.953, mean 0.881 (46 species) | — | — |
| Prototypes: cosine similarity between a window's embedding and each species' mean `train_audio` embedding | [`23_perch_prototype_cosine`](../notebooks/02_stage1_supervised/23_perch_prototype_cosine.ipynb), [`24_full_segment_cache`](../notebooks/02_stage1_supervised/24_full_segment_cache.ipynb), [`06_submission_perch_cosine`](../notebooks/06_submission/06_submission_perch_cosine.ipynb) | Mean per-species AUROC 0.880 on the 47 species with `train_audio` prototypes (zero-shot ranks on the same species: 0.870) | 0.88296 | 0.89407 |
| Per-species MLP probes on Perch embeddings, after yukiZ's public baseline | [`03_perch`](../notebooks/03_perch/), [`10_submission_perch_probes`](../notebooks/06_submission/10_submission_perch_probes.ipynb) | Out-of-fold AUROC 0.936 blended at α = 0.20 (base scores alone: 0.927) | —§ | —§ |

§ Kaggle rejected the submission file as wrongly formatted, so it has no score.

The 28 species without `train_audio` recordings get prototypes from the labelled soundscape windows instead. Any local score that includes them is evaluated on the windows the prototypes came from: on those 28 species the cosine score reaches 0.988, which is why notebook 23's mean over all 75 species (0.921) overstates the method. The 47-species figure above leaves them out. The probes' out-of-fold score and the local results of the blends below include them, so they are optimistic; the leaderboard scores aren't affected.

Prototypes from every 5-second window of each recording (notebook 24) and from only the first window scored almost the same locally: 0.880 and 0.879 on the 47 species.

## Ensembles and post-processing

All of these blend a CNN (v17 unless noted) with the Perch prototype score: `α · sigmoid(CNN) + (1 − α) · cosine`. They were tuned on the labelled soundscapes and judged on the leaderboard.

| Submission | Notebook | Local evidence | Public | Private |
|---|---|---|---|---|
| Blend, α = 0.4 | [`07_submission_ensemble`](../notebooks/06_submission/07_submission_ensemble.ipynb) | Weight sweep in [`04_ensemble_alpha_exploration`](../notebooks/01_exploration/04_ensemble_alpha_exploration.ipynb) | 0.90353 | 0.91357 |
| Blend, α = 0.5 | same | | 0.90323 | 0.91360 |
| Blend × hour and site prior | [`08_submission_ensemble_prior`](../notebooks/06_submission/08_submission_ensemble_prior.ipynb) | Activity tables from pseudo-labels of all 10,658 training soundscapes ([`03_temporal_prior`](../notebooks/05_stage2_self_training/03_temporal_prior.ipynb)) | 0.90431 | 0.91607 |
| Blend × hour, month and site prior | same | | **0.90537** | **0.91691** |
| Blend + valley-fill smoothing | [`09_submission_valley_fill`](../notebooks/06_submission/09_submission_valley_fill.ipynb) | +0.0025 macro AUROC ([`07_temporal_smoothing_v2`](../notebooks/01_exploration/07_temporal_smoothing_v2.ipynb)) | 0.90419 | 0.91656 |
| ns1 blend × prior, α = 0.4 | [`08_submission_ensemble_prior`](../notebooks/06_submission/08_submission_ensemble_prior.ipynb) | ns1 val AUROC 0.8838 against 0.8424 for v17 | 0.88560 | 0.89861 |
| ns1 blend × prior, α = 0.65 | same | Re-tuned weight in [`06_alpha_calibration`](../notebooks/05_stage2_self_training/06_alpha_calibration.ipynb): 0.9377 against 0.9342 at α = 0.4 | 0.87590 | 0.88378 |

## All leaderboard submissions

All 21 submissions in date order. Kaggle runs code-competition notebooks offline on the hidden test set, so each row is one run of a submission notebook.

| Date | Notebook | Model | Public | Private |
|---|---|---|---|---|
| 8 Apr | [`01_submission`](../notebooks/06_submission/01_submission.ipynb) | EfficientNet-B0 from [`04_training_with_soundscapes`](../notebooks/02_stage1_supervised/04_training_with_soundscapes.ipynb), first run | 0.82365 | 0.81506 |
| 13 Apr | [`02_submission`](../notebooks/06_submission/02_submission.ipynb) | 2.5-second stride and smoothing; which checkpoint wasn't recorded | 0.84358 | 0.84434 |
| 13 Apr | [`02_submission`](../notebooks/06_submission/02_submission.ipynb) | A second version; checkpoint not recorded | 0.83979 | 0.84919 |
| 14 Apr | [`03_submission`](../notebooks/06_submission/03_submission.ipynb) | bird_v8 | 0.85126 | 0.86581 |
| 14 Apr | [`03_submission`](../notebooks/06_submission/03_submission.ipynb) | bird_v4 | 0.84119 | 0.86234 |
| 14 Apr | [`03_submission`](../notebooks/06_submission/03_submission.ipynb) | bird_v12 | 0.83027 | 0.83615 |
| 15 Apr | [`03_submission`](../notebooks/06_submission/03_submission.ipynb) | bird_v13 | 0.83685 | 0.83079 |
| 15 Apr | [`04_submission`](../notebooks/06_submission/04_submission.ipynb) | bird_v14 | 0.83051 | 0.81133 |
| 15 Apr | [`04_submission`](../notebooks/06_submission/04_submission.ipynb) | bird_v15 | 0.85670 | 0.86838 |
| 20 Apr | [`05_submission`](../notebooks/06_submission/05_submission.ipynb) | bird_v17 | 0.87692 | 0.88355 |
| 23 Apr | [`06_submission_perch_cosine`](../notebooks/06_submission/06_submission_perch_cosine.ipynb) | Perch prototypes, an earlier prototype file | 0.87949 | 0.89350 |
| 24 Apr | [`06_submission_perch_cosine`](../notebooks/06_submission/06_submission_perch_cosine.ipynb) | Perch prototypes | 0.88296 | 0.89407 |
| 24 Apr | [`07_submission_ensemble`](../notebooks/06_submission/07_submission_ensemble.ipynb) | v17 + Perch, α = 0.4 | 0.90353 | 0.91357 |
| 24 Apr | [`07_submission_ensemble`](../notebooks/06_submission/07_submission_ensemble.ipynb) | v17 + Perch, α = 0.5 | 0.90323 | 0.91360 |
| 27 Apr | [`08_submission_ensemble_prior`](../notebooks/06_submission/08_submission_ensemble_prior.ipynb) | v17 + Perch × site and hour prior: the notebook failed on the hidden test set | — | — |
| 27 Apr | [`08_submission_ensemble_prior`](../notebooks/06_submission/08_submission_ensemble_prior.ipynb) | v17 + Perch × hour and site prior | 0.90431 | 0.91607 |
| 27 Apr | [`08_submission_ensemble_prior`](../notebooks/06_submission/08_submission_ensemble_prior.ipynb) | v17 + Perch × hour, month and site prior (best) | **0.90537** | **0.91691** |
| 28 Apr | [`08_submission_ensemble_prior`](../notebooks/06_submission/08_submission_ensemble_prior.ipynb) | ns1 + Perch × prior, α = 0.4 | 0.88560 | 0.89861 |
| 28 Apr | [`09_submission_valley_fill`](../notebooks/06_submission/09_submission_valley_fill.ipynb) | v17 + Perch + valley-fill smoothing | 0.90419 | 0.91656 |
| 28 Apr | [`08_submission_ensemble_prior`](../notebooks/06_submission/08_submission_ensemble_prior.ipynb) | ns1 + Perch × prior, α = 0.65 | 0.87590 | 0.88378 |
| 30 Apr | [`10_submission_perch_probes`](../notebooks/06_submission/10_submission_perch_probes.ipynb) | Perch prototypes + MLP probes: rejected for a wrongly formatted submission file | — | — |

## Lessons learned

- **Validation needs enough held-out data.** The first soundscape split held out 158 windows covering 34 species, and its scores ran about 0.10 above the leaderboard. It put v4 and v12 0.004 apart; the leaderboard put them 0.011 apart. With 631 held-out windows (notebook 11) the gap fell to 0.016, and local and public scores moved in the same direction for v13, v15 and v17.
- **Small validation gains didn't transfer.** v14 gained 0.002 on validation and lost 0.006 public and 0.019 private. ns1 gained 0.041 on validation and lost 0.020 public inside the ensemble. Its pseudo-labels came from the v17 + Perch ensemble, whose prototypes for the 28 soundscape-only species were built from the labelled windows, so part of its validation gain may be leakage.
- **Perch was the biggest lever.** Distilling its embeddings into the CNN added 0.020 public (v15 → v17). Its prototypes alone, with no training at all, beat the best CNN.
- **The CNN and Perch are complementary.** Blending them added 0.021 public over the better of the two, so they make different mistakes.
- **Post-processing helped a little and cost no training.** The hour, month and site prior added 0.0018 public and 0.0033 private; valley-fill smoothing added 0.0007 and 0.0030.
- **Many reasonable ideas made things worse:** SED heads on EfficientNet-B0 (only 10 time steps left after downsampling), 256 mel bins, EfficientNet-B3, focal loss (v5, v16), a stronger distillation weight (v18), stop-gradient distillation (v19) and a separately distilled backbone (v21).

## Mid-competition review (15 April 2026)

At LB 0.851 (bird_v8), with the public Perch-based baseline at 0.928, a review of the forum and public notebooks showed the gap was structural rather than a matter of tuning:

1. **Backbone**: forum consensus was that EfficientNet's MBConv blocks learn poorly on mel spectrograms, and most strong entries used HGNetV2-B0.
2. **Head**: global average pooling + linear was the weakest head in published ablations; LSE pooling was consistently better.
3. **No Perch**: Google's Perch v2 model (frozen embeddings, distillation) was the dominant approach.
4. **No free post-processing gains**: time-shift TTA, site/time priors and temporal smoothing were all unused.
5. **Unreliable validation**: v4 and v12 scored almost the same locally (0.9438 and 0.9397) but 0.011 apart on the LB (0.841 vs 0.830).

The experiments that followed tackled these one at a time: honest validation (v13), HGNetV2 + LSE (v14), waveform MixUp + OneCycleLR (v15), Perch distillation (v17), Perch prototypes and the CNN + Perch ensemble, then site and time priors and smoothing. Together they took the public LB from 0.851 to 0.905.

## Checkpoint names

Model versions follow this log, not the notebook numbers: for example, notebook 13 trains bird_v15. A few names don't line up:

- bird_v1 and bird_v2 are saved as `bird_cnn_best.pt`, and bird_v3 as `bird_sed_best.pt`.
- [`08_random_offset_crop`](../notebooks/02_stage1_supervised/08_random_offset_crop.ipynb) and [`01_pseudo_label_stage2`](../notebooks/05_stage2_self_training/01_pseudo_label_stage2.ipynb) both save `bird_v8_best.pt`. The stage 2 model is the bird_v8 in this log.
- [`14_training_focal_loss`](../notebooks/02_stage1_supervised/14_training_focal_loss.ipynb) and [`16_training_20s_192mels`](../notebooks/02_stage1_supervised/16_training_20s_192mels.ipynb) both save `bird_v16_best.pt`. The focal-loss model is the bird_v16 in this log.
- The submitted bird_v15 scored 0.8416 on validation. The `bird_v15_best.pt` kept locally is from a later re-run that reached 0.8035.
- The first submission loads a checkpoint named `bird_v3_best.pt` that its notes attribute to notebook 04. It is not the SED model this log calls bird_v3.

## Sources

Public work these experiments built on:

- **Perch v2** by [Google Research](https://github.com/google-research/perch): the pretrained bird-sound model. Local runs use the ONNX export [`justinchuby/Perch-onnx`](https://huggingface.co/justinchuby/Perch-onnx) on Hugging Face, and the submission notebooks use the Kaggle dataset [`rishikeshjani/perch-onnx-for-birdclef-2026`](https://www.kaggle.com/datasets/rishikeshjani/perch-onnx-for-birdclef-2026).
- **yukiZ**, [Perch + ProtoSSM + ResidualSSM baseline](https://www.kaggle.com/code/hideyukizushi/bird26-reproduce-perch-proto-residualssm-inf-train) (public LB 0.928): the strategy reimplemented in [`03_perch`](../notebooks/03_perch/).
- **hengck23**, [Perch v2 stop-gradient distillation](https://www.kaggle.com/code/hengck23/onnx-distill-prechv2-stop-lse-4fold): the basis for [`19_training_stopgrad_distill`](../notebooks/02_stage1_supervised/19_training_stopgrad_distill.ipynb).
- **Tawara**, [HGNetV2-B0 baseline training](https://www.kaggle.com/code/ttahara/birdclef-2026-hgnetv2-b0-baseline-training): the backbone and LSE-head choice in [`12_training_hgnetv2_lse`](../notebooks/02_stage1_supervised/12_training_hgnetv2_lse.ipynb).
- **Nikita Babych**, [BirdCLEF 2025 1st-place solution](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n): the noisy-student recipe and power-transformed pseudo-labels in [`05_stage2_self_training`](../notebooks/05_stage2_self_training/).
- **NOIR team**, [BirdCLEF 2025 5th-place solution](https://www.kaggle.com/competitions/birdclef-2025/writeups/noir-5th-place-solution-self-distillation-is-all-y): the improvements tried in [`06_training_v5`](../notebooks/02_stage1_supervised/06_training_v5.ipynb) and the 2.5-second inference stride.
