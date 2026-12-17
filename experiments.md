# BirdCLEF+ 2026 — Experiment Log

The scoring-tracker agent maintains this file. Add a row every time a model is submitted to Kaggle or evaluated locally.

## Score Table

| # | Notebook | Model | Stage | N_MELS | Key differences from prior | Local AUROC | LB AUROC | Notes |
|---|----------|-------|-------|--------|---------------------------|-------------|----------|-------|
| 1 | 02_training | bird_v1 | 1 | 128 | Baseline EfficientNet-B0, SpecAugment only, single-label | 0.7315 | — | Interrupted at epoch 11; no LB submission |
| 2 | 02_training | bird_v2 | 1 | 128 | +MixUp (Beta(1,1), λ≥0.5), +secondary labels | 0.7901 | — | LR reduced at epoch ~10, AUROC surged |
| 3 | 03_training_sed | bird_v3 | 1 | 128 | +SED head (AttentionHead), dual supervision (0.5×clip + 0.5×frame_max) | 0.5765 | — | FAILED — EfficientNet-B0 collapses 312 frames → 10 time steps, too few for attention. Early-stopped ~ep12 |
| 4 | 04_training_with_soundscapes | bird_v4 | 1 | 128 | +Soundscape training data (80/20 file-level split), mels_v2 | 0.9438 | **0.841** | Local AUROC inflated by data leak (val from same files as train). LB is the honest score |
| 5 | 07_training_energy_windows | — | 1 | 128 | Energy-based window selection | — | — | Results unknown |
| 6 | 08_training_* | bird_v8 | 2 | 128 | Stage 2 fine-tuned (pseudo-labels / Stage 2 refinement) | — | **0.851** | Best LB score so far |
| 7 | 09_sed_stage1 | bird_v11 | 1 | 128 | 10s windows, SED head (max pool over time), 20 time steps | 0.9018 | — | Broken val metric: 10s loaded but label covers only 5s. Train/test mismatch (10s train, 5s test). Local score unreliable |
| 8 | 10_training_256mels | bird_v12 | 1 | 256 | N_MELS=256, new mels_v3 cache | 0.9438 | **0.830** | 256 mels HURT vs 128 mels. Same inflated local AUROC (data leak). LB shows -0.011 vs v4 |
| 9 | 11_training_fullsc_val | bird_v13 | 1 | 128 | Fixed val leak (all different soundscape files go to val), +oversampling (MIN_EXAMPLES=20), ~1200+ val segs | **0.8205** (ep14/20) | **0.836** | Honest, leak-free val (~1200+ segs). Peaked ep14, degraded to 0.8059 by ep20 (slight overfit). Local↔LB gap only 0.016 (vs 0.103 in v4) — validation fix confirmed working. |
| 10 | 12_training_hgnetv2_lse | bird_v14 | 1 | 128 | Backbone: EfficientNet-B0 → HGNetV2-B0 (`hgnetv2_b0.ssld_stage2_ft_in1k`); head: GAP+Linear → LSE Pooling (r=10, pool W then H). Same oversampling, honest val | **0.8224** (52 species, 20 ep / patience=7) | — | +0.0019 vs v13 (marginal). Class AUROC: Aves 0.886 (+0.020), Insecta 0.848 (−0.007), Reptilia 0.809 (−0.123, 1 species), Amphibia 0.748 (+0.004), Mammalia 0.602 (−0.104, 3 species). Worst: species 24321 (0.287, 7 train examples). Awaiting LB submission to confirm. |
| 11 | 13_training_waveform_mixup | bird_v15 | 1 | 128 | Waveform MixUp (raw audio before mel), stronger oversampling (HIGH_PRIORITY_MIN=50, two-pass), OneCycleLR replacing ReduceLROnPlateau, cached waveform .npy | **0.8416** (ep14/30, early stopped ep21) | **0.856** | Peaked ep14, patient=7, stopped ep21. Local↔LB gap = 0.014. Submitted via submission nb04. |
| 12 | 17_training_perch_distill | bird_v17 | 1 | 128 | +Perch knowledge distillation: MSE loss between student GAP embeddings and pre-computed Perch v2 embeddings (DISTILL_WEIGHT=0.1). Model adds `emb_proj` linear layer (in_feats→1280). Everything else same as v15. | **0.8424** (best local) | **0.876** | **New record LB +0.020 vs v15.** Distillation from Perch v2 (203/234 species covered) provides meaningful signal even at low DISTILL_WEIGHT=0.1. Submitted via submission nb05. |
| 13 | 06_submission_perch_cosine | Perch cosine (no CNN) | — | — | Pure Perch prototype cosine similarity. No CNN. 2.5s stride, overlap-averaged per segment. Prototypes built from train_audio + soundscape fill-ins (234 species). | 0.8836 (cosine per-species mean, nb23) | **0.882** | **PB at time.** Perch cosine alone outperforms the v17 CNN. Suggests Perch embeddings have strong discriminative power on their own. |
| 14 | 07_submission_ensemble | Ensemble α=0.4 (v17 + Perch cosine) | — | — | `0.4 × v17_sigmoid + 0.6 × cosine_sim`. 2.5s stride, overlap-mask aggregation. Same Perch prototypes as nb06. | — | **0.903** | **New PB +0.021 vs nb06.** Blending CNN logits with cosine similarity gives a large jump. α=0.4 chosen empirically. |

## Best Results Summary

| Metric | Value | Model | Notes |
|--------|-------|-------|-------|
| Best LB AUROC | **0.903** | Ensemble α=0.4 (nb07) | v17 CNN + Perch cosine blend. Previous best: 0.882 (Perch cosine, nb06) |
| Best honest local AUROC | **0.8424** | bird_v17 | Best val AUROC during training. Local↔LB gap ≈ 0.034 |
| Best inflated local AUROC | 0.9438 | bird_v4, bird_v12 | Do not trust for model comparison |

## Lessons Learned

- **Local val leak**: nb04's 80/20 split within same soundscape files inflated local AUROC by ~0.10. nb11 fixed this.
- **256 mels hurt**: For 5s + hop_length=512, finer frequency resolution doesn't help. Would need 20s windows + hop~1252 to pair correctly.
- **EfficientNet-B0 SED**: Backbone compresses 312 frames → 10 time steps via aggressive spatial downsampling. SED needs either 10s windows (→ 20 time steps) or a less aggressive backbone. nb09's SED with 10s also had broken val metric and train/test domain mismatch.
- **224×224 resize**: Unnecessary. EfficientNet-B0 has AdaptiveAvgPool2d(1,1) — accepts any input size. BirdCLEF 2024 1st place explicitly tested it, found "negligible change."
- **v13 is the true baseline**: 0.8205 AUROC on ~1200+ soundscape segments with no val leak. This is the honest floor for comparing all future models. Previous 0.9438 local AUROC (v4/v12) was entirely artefact of the data leak.
- **v13 confirms the validation fix works**: local↔LB gap is only 0.016 (0.8205 local vs 0.836 LB), vs 0.103 gap in v4. Honest validation is now tracking LB reliably.
- **HGNetV2-B0 + LSE Pooling vs EfficientNet-B0 + GAP**: Only +0.0019 local AUROC gain (v14 vs v13). Architectural changes delivered marginal improvement on Stage 1; LB submission needed to confirm. Low-data species (≤7 examples) remain the weak point regardless of pooling strategy.
- **Waveform MixUp + OneCycleLR + stronger oversampling (v15)**: Combined changes pushed LB from 0.836 (v13) to 0.856 (v15), a +0.020 jump. Stage 1 now beats previous Stage 2 best (bird_v8 0.851).
- **Perch knowledge distillation (v17)**: Adding MSE distillation loss toward Perch v2 embeddings pushed LB from 0.856 (v15) to 0.876 (v17), another +0.020 jump. DISTILL_WEIGHT=0.1 was enough to help despite the very small distill loss (~0.0009). Trying DISTILL_WEIGHT=1.0 may push further.
- **Perch cosine alone beats v17 CNN (0.882 vs 0.876)**: Pure prototype cosine similarity with 2.5s-stride overlap averaging outperforms the trained CNN. The Perch model is extraordinarily strong out of the box.
- **Ensemble α=0.4 (v17 + cosine) is the current best (0.903 LB)**: Blending even a modest CNN signal (0.4 weight) with cosine similarity gave +0.021 over cosine alone. The two scores are complementary — cosine captures fine-grained prototype similarity while v17 has been calibrated on soundscape data. Exploring other α values (via exploration/04) may push further.

## Active Experiments

| Model | Status | Notebook | Started | ETA |
|-------|--------|----------|---------|-----|
| bird_v17 | ✅ Complete — LB 0.876 | 17_training_perch_distill | 2026-04-20 | Done |
| Perch cosine | ✅ Complete — LB 0.882 (new PB) | 06_submission_perch_cosine | 2026-04-24 | Done |
| Ensemble α=0.4 | ✅ Complete — LB 0.903 (new PB) | 07_submission_ensemble | 2026-04-24 | Done |
