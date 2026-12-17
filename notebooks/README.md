# Notebooks

All 51 notebooks from the competition, grouped by stage. Each one starts with its goal, what it builds on and its result. The [experiment log](../docs/experiment-log.md) has the same results in the order they were run, with every leaderboard submission.

**Scores.** *Val AUROC* is macro ROC-AUC on labelled soundscape windows held out from training. Values marked \* come from the small 158-window split used for v4 to v12, which ran about 0.10 above the leaderboard; compare them only with each other ([details](../docs/experiment-log.md#how-the-scores-were-measured)). *Public* and *Private* are Kaggle leaderboard scores.

## The path to the best submission

1. [`17_training_perch_distill`](02_stage1_supervised/17_training_perch_distill.ipynb) trains bird_v17, an HGNetV2-B0 CNN that also learns to match Perch v2's embeddings.
2. [`24_full_segment_cache`](02_stage1_supervised/24_full_segment_cache.ipynb) embeds every 5-second window of the training recordings with Perch, and [`23_perch_prototype_cosine`](02_stage1_supervised/23_perch_prototype_cosine.ipynb) averages them into one prototype per species.
3. [`01_generate_pseudo_labels`](04_pseudo_labeling/01_generate_pseudo_labels.ipynb) scores all 10,658 training soundscapes with the CNN + Perch blend, and [`03_temporal_prior`](05_stage2_self_training/03_temporal_prior.ipynb) turns those scores into each species' activity by hour, month and site.
4. [`08_submission_ensemble_prior`](06_submission/08_submission_ensemble_prior.ipynb) runs on Kaggle: 0.4 × v17 + 0.6 × prototype similarity, multiplied by the activity prior. Public 0.90537, private 0.91691.

## `01_exploration`: data and post-processing analysis

| Notebook | Question | Result |
|---|---|---|
| [`01_temporal_exploration`](01_exploration/01_temporal_exploration.ipynb) | When and where do species call: hour, month, site? | Plots; the idea became the temporal prior |
| [`02_mel_parameter_exploration`](01_exploration/02_mel_parameter_exploration.ipynb) | How do `n_fft`, `hop_length` and `n_mels` change the spectrogram? | 128 mel bins, `n_fft` 2048, hop 512: a 128 × 312 image per 5-second clip |
| [`03_perch_localisation`](01_exploration/03_perch_localisation.ipynb) | Where in a recording does Perch hear the labelled species? | Confidence-over-time plots and per-file coverage |
| [`04_ensemble_alpha_exploration`](01_exploration/04_ensemble_alpha_exploration.ipynb) | What blend weight α for the v17 CNN and Perch prototypes? | α = 0.4, submitted at public 0.90353, private 0.91357 |
| [`05_temporal_exploration_on_pseudo_labels`](01_exploration/05_temporal_exploration_on_pseudo_labels.ipynb) | Activity patterns in pseudo-labels for all 10,658 soundscapes | Per-species activity profiles |
| [`06_temporal_smoothing`](01_exploration/06_temporal_smoothing.ipynb) | Smooth scores over neighbouring windows, sized by autocorrelation | Not recorded; superseded by [`05_stage2_self_training/04`](05_stage2_self_training/04_temporal_smoothing.ipynb) |
| [`07_temporal_smoothing_v2`](01_exploration/07_temporal_smoothing_v2.ipynb) | Fill only the dips between confident detections (valley-fill) | +0.0025 macro AUROC locally; public 0.90419, private 0.91656 |

## `02_stage1_supervised`: CNN training and Perch experiments

| Notebook | Model | Idea | Val AUROC | Public | Private |
|---|---|---|---|---|---|
| [`01_audio_exploration`](02_stage1_supervised/01_audio_exploration.ipynb) | | Load and listen to `train_audio`, train a first CNN end to end | not recorded | | |
| [`02_training`](02_stage1_supervised/02_training.ipynb) | v1, v2 | EfficientNet-B0 on log-mel crops, then + MixUp and secondary labels | 0.7315, 0.7901 | | |
| [`03_training_sed`](02_stage1_supervised/03_training_sed.ipynb) | v3 | Attention-based sound event detection (SED) head | 0.5765 | | |
| [`04_training_with_soundscapes`](02_stage1_supervised/04_training_with_soundscapes.ipynb) | v4 | + labelled soundscape windows in training | 0.9438\* | 0.84119 | 0.86234 |
| [`05_training_all_windows`](02_stage1_supervised/05_training_all_windows.ipynb) | v5 | Every window, EfficientNet-B3, focal loss | 0.7113\* | | |
| [`06_training_v5`](02_stage1_supervised/06_training_v5.ipynb) | v6 | BirdCLEF 2025 5th-place recipe | 0.4937\* | | |
| [`07_training_energy_windows`](02_stage1_supervised/07_training_energy_windows.ipynb) | v7 | Training crops sampled by energy | 0.9358\* | | |
| [`08_random_offset_crop`](02_stage1_supervised/08_random_offset_crop.ipynb) | | A new random crop offset every epoch | not recorded | | |
| [`09_sed_stage1`](02_stage1_supervised/09_sed_stage1.ipynb) | v10, v11 | SED head on 20- and 10-second windows | not comparable | | |
| [`10_training_256mels`](02_stage1_supervised/10_training_256mels.ipynb) | v12 | 256 mel bins | 0.9397\* | 0.83027 | 0.83615 |
| [`11_training_fullsc_val`](02_stage1_supervised/11_training_fullsc_val.ipynb) | v13 | 631-window validation set, rare species oversampled | 0.8205 | 0.83685 | 0.83079 |
| [`12_training_hgnetv2_lse`](02_stage1_supervised/12_training_hgnetv2_lse.ipynb) | v14 | HGNetV2-B0 backbone, LSE pooling head | 0.8228 | 0.83051 | 0.81133 |
| [`13_training_waveform_mixup`](02_stage1_supervised/13_training_waveform_mixup.ipynb) | v15 | MixUp on raw audio, OneCycleLR | 0.8416 | 0.85670 | 0.86838 |
| [`14_training_focal_loss`](02_stage1_supervised/14_training_focal_loss.ipynb) | v16 | Focal loss | 0.6540 | | |
| [`16_training_20s_192mels`](02_stage1_supervised/16_training_20s_192mels.ipynb) | | 20-second windows, 192 mel bins | no recorded run | | |
| [`17_training_perch_distill`](02_stage1_supervised/17_training_perch_distill.ipynb) | **v17** | + distillation toward Perch v2 embeddings | **0.8424** | **0.87692** | **0.88355** |
| [`18_training_perch_distill_w02`](02_stage1_supervised/18_training_perch_distill_w02.ipynb) | v18 | Distillation weight 0.2 instead of 0.1 | 0.8139 | | |
| [`19_training_stopgrad_distill`](02_stage1_supervised/19_training_stopgrad_distill.ipynb) | v19 | Stop-gradient distillation | 0.5927 | | |
| [`20_backbone_perch_distill`](02_stage1_supervised/20_backbone_perch_distill.ipynb) | v20 | Backbone trained on the distillation loss alone | no classifier | | |
| [`21_head_training`](02_stage1_supervised/21_head_training.ipynb) | v21 | Classification head on v20's backbone | 0.6762 | | |
| [`22_perch_soundscape_inference`](02_stage1_supervised/22_perch_soundscape_inference.ipynb) | | Perch zero-shot on the labelled soundscapes | median per-species 0.953 | | |
| [`23_perch_prototype_cosine`](02_stage1_supervised/23_perch_prototype_cosine.ipynb) | | Cosine similarity to per-species Perch prototypes | 0.880 on 47 species | 0.88296 | 0.89407 |
| [`24_full_segment_cache`](02_stage1_supervised/24_full_segment_cache.ipynb) | | Perch embeddings for every 5-second window | embedding cache | | |

There is no notebook 15. Notebook 23's leaderboard scores come from its submission, [`06_submission_perch_cosine`](06_submission/06_submission_perch_cosine.ipynb).

## `03_perch`: reimplementing a public Perch baseline

A rebuild of [yukiZ's Perch + ProtoSSM notebook](https://www.kaggle.com/code/hideyukizushi/bird26-reproduce-perch-proto-residualssm-inf-train) (public 0.928), which puts small per-species models on top of Perch.

| Notebook | Idea | Result |
|---|---|---|
| [`01_extract_features`](03_perch/01_extract_features.ipynb) | Map competition species to Perch classes; cache Perch features for the labelled soundscapes | 203 of 234 species map to a Perch class |
| [`02_train_mlp_probes`](03_perch/02_train_mlp_probes.ipynb) | Per-species MLP probes on Perch embeddings, cross-validated by recording | Out-of-fold AUROC 0.936 at α = 0.20 |
| [`03_base_scores`](03_perch/03_base_scores.ipynb) | Prototype base scores and a per-species prior for the probes | Inputs for the probes |
| [`04_kaggle_inference`](03_perch/04_kaggle_inference.ipynb) | The full pipeline on the test soundscapes | 0.9782 in-sample. Its Kaggle version, [`10_submission_perch_probes`](06_submission/10_submission_perch_probes.ipynb), was rejected as wrongly formatted |

## `04_pseudo_labeling`

| Notebook | Idea | Result |
|---|---|---|
| [`01_generate_pseudo_labels`](04_pseudo_labeling/01_generate_pseudo_labels.ipynb) | Score every window of all 10,658 training soundscapes with the v17 + Perch blend | 127,896 scored windows for the temporal prior and noisy-student training |

## `05_stage2_self_training`: pseudo-labels, priors and smoothing

| Notebook | Idea | Result |
|---|---|---|
| [`01_pseudo_label_stage2`](05_stage2_self_training/01_pseudo_label_stage2.ipynb) | bird_v8: fine-tune v7 on its own confident pseudo-labelled windows | Val 0.9305\*; public 0.85126, private 0.86581 |
| [`02_iteration2`](05_stage2_self_training/02_iteration2.ipynb) | bird_v9: power-transformed pseudo-labels, fresh student | Val 0.9068\* |
| [`03_temporal_prior`](05_stage2_self_training/03_temporal_prior.ipynb) | Weight each species' score by its activity at that hour, month and site | Part of the best submission: public 0.90537, private 0.91691 |
| [`04_temporal_smoothing`](05_stage2_self_training/04_temporal_smoothing.ipynb) | Smooth over neighbouring windows with a per-species activity threshold | −0.001 macro AUROC locally |
| [`05_noisy_student_iter1`](05_stage2_self_training/05_noisy_student_iter1.ipynb) | bird_ns1: every example mixed with a pseudo-labelled soundscape window | Val 0.8838, yet worse in the ensemble: public 0.88560, private 0.89861 |
| [`06_alpha_calibration`](05_stage2_self_training/06_alpha_calibration.ipynb) | Re-tune the blend weight for ns1 | α = 0.65 locally; worse on the leaderboard (public 0.87590) |

## `06_submission`: Kaggle inference notebooks

| Notebook | What it submits | Public | Private |
|---|---|---|---|
| [`01_submission`](06_submission/01_submission.ipynb) | EfficientNet-B0, first submission | 0.82365 | 0.81506 |
| [`02_submission`](06_submission/02_submission.ipynb) | Settings read from the checkpoint, 2.5-second stride, smoothing | 0.84358 | 0.84434 |
| [`03_submission`](06_submission/03_submission.ipynb) | Smoothing after aggregation; used for v8, v4, v12 and v13 | 0.85126 | 0.86581 |
| [`04_submission`](06_submission/04_submission.ipynb) | HGNetV2 + LSE models: v14 and v15 | 0.85670 | 0.86838 |
| [`05_submission`](06_submission/05_submission.ipynb) | bird_v17 | 0.87692 | 0.88355 |
| [`06_submission_perch_cosine`](06_submission/06_submission_perch_cosine.ipynb) | Perch prototypes alone, no CNN | 0.88296 | 0.89407 |
| [`07_submission_ensemble`](06_submission/07_submission_ensemble.ipynb) | 0.4 × v17 + 0.6 × Perch prototype score | 0.90353 | 0.91357 |
| [`08_submission_ensemble_prior`](06_submission/08_submission_ensemble_prior.ipynb) | The ensemble × hour, month and site prior | **0.90537** | **0.91691** |
| [`09_submission_valley_fill`](06_submission/09_submission_valley_fill.ipynb) | The ensemble + valley-fill smoothing | 0.90419 | 0.91656 |
| [`10_submission_perch_probes`](06_submission/10_submission_perch_probes.ipynb) | Perch prototypes + MLP probes | rejected | |

Where a notebook was submitted more than once, the table shows the run with the best public score; the experiment log lists [every submission](../docs/experiment-log.md#all-leaderboard-submissions).

## Running the notebooks

1. Download the competition data into `data/raw/`, as described in [`data/README.md`](../data/README.md).
2. From the repository root, install the project with the notebook extras: `pip install -e ".[notebooks]"`.
3. Start Jupyter from the notebook's own folder: paths such as `../../data/raw` are relative to it.

Each notebook builds the caches it needs in `data/processed/` and saves its checkpoints in `models/`. Notebooks 17 and 23 import the shared [`birdclef`](../src/birdclef/) package; the others keep their code inline, as they were run. The `06_submission` notebooks and `03_perch/04_kaggle_inference` are written for Kaggle's offline runtime.

Version numbers (bird_vN) follow the experiment log, not the notebook numbers, and a few checkpoint names collide; see [Checkpoint names](../docs/experiment-log.md#checkpoint-names).
