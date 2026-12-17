# BirdCLEF+ 2026 — Forum Insights

> Maintained by the `forum-crawler` agent. Each crawl appends a dated section below.
> Run the forum-crawler agent to populate this file with community findings.

---

## [2026-04-20] Deep Dive: Google Perch v2 — All Community Findings

### How People Are Using Perch (Integration Modes)

#### Mode A: Frozen Perch at Inference Time (Direct)
- Run Perch ONNX on test soundscapes, use its output `logits` + `embedding` (1536-dim) directly.
- **yukiZ LB 0.928 pipeline**: Perch ONNX runs at inference, extracts `logits` AND `embedding` per 5s window. Then: ProtoSSM + ResidualSSM + MLP probes trained on the embeddings with temporal features + priors. Perch is the backbone at test time.
- **Tucker Arrants**: Frozen Perch embeddings → simple clustering on embeddings + metadata → **LB 0.925**. "No deep learning at all." The learned pool + GRU he initially used was overkill.
- **hengck23 direct ONNX**: Perch spatial embeddings (shape: `[B, 16, 4, 1536]`) → MLP only → **LB 0.885**. [Notebook](https://www.kaggle.com/code/hengck23/perch2-onnx-direct-lse-256-4fold)
- **Waterjoe** extracted Perch embeddings → trained small network on top → **slight decrease** vs raw Perch logits. Naive head-only fine-tuning can degrade Perch's zero-shot quality.

#### Mode B: Stop-Gradient Perch Distillation into timm Backbone (Training-Time Only)
Perch runs during training to generate soft embedding targets; the timm backbone learns to reproduce them (MSE loss), with Perch frozen / gradients stopped. At inference, only the timm backbone runs (fast).

- **hengck23** ([distillation notebook](https://www.kaggle.com/code/hengck23/onnx-distill-prechv2-stop-lse-4fold)):
  - Without stop gradient: **LB 0.889** (local CV better but LB worse)
  - With stop gradient (training only): **LB 0.896** on 35k clips + 66 soundscapes
  - Mechanism: decreasing MSE over training acts like "embedding + decreasing noise" augmentation, smoothing the BCE loss landscape for the classification head.
- **EliKal**: 10 epochs KD with KLD loss → 12 epochs standard training + spectrogram MixUp → **LB 0.909** (all 4 backbones within 0.003 of each other with KD vs ~0.02 spread without)

#### Mode C: Online Distillation via ONNX Inside PyTorch Training
hengck23 wrapped the ONNX model with direct CUDA IO binding so it runs in the same training loop without CPU-GPU round trips. The ONNX model provides targets during training.

- Code: `ort.InferenceSession` with `CUDAExecutionProvider` + `session.run_with_iobinding()`
- Enables real-time distillation without pre-caching embeddings.
- [Thread](https://www.kaggle.com/competitions/birdclef-2026/discussion/685318) has full working code.

#### Mode D: Differentiable PyTorch Perch (ONNX → PyTorch weights)
- hengck23 converted the ONNX weights into a native PyTorch model: [pytorch-differentiable-perchv2](https://www.kaggle.com/code/hengck23/pytorch-differentiable-perchv2)
- Lixin73 verified: cosine similarity between ONNX and PyTorch embeddings = **0.9999999999995**, MAE = 7.8e-08. Numerically equivalent.
- Enables backprop through Perch (end-to-end fine-tuning). No reported LB results yet.

---

### Reported Scores by Perch Usage Mode

| Competitor | Mode | LB | Notes |
|---|---|---|---|
| yukiZ | A (Perch at inference) | **0.928** | Perch ONNX + ProtoSSM + ResidualSSM + priors, 23 min |
| Tucker Arrants | A (frozen embeddings) | **0.925** | Clustering + metadata only — no deep learning |
| Tucker Arrants | A (frozen embed + GRU) | 0.910 | Learned pool + GRU (overkill vs clustering) |
| hengck23 | B (stop-gradient KD) | 0.896 | 35k clips + 66 soundscapes only |
| EliKal | B (KLD distillation) | 0.909 | 10ep KD → 12ep finetune, 4 backbones tested |
| hengck23 | B (without stop grad) | 0.889 | CV better than 0.896 but LB worse |
| hengck23 | A (direct ONNX + MLP) | 0.885 | Perch spatial embed → MLP only |
| Salman Ahmed | None (pure SED) | 0.921–0.932 | No KD at all, wave MixUp only |
| Konstantin Dmitriev | A (direct) | 0.825 | Raw Perch zero-shot, TFLite, ~90 min |

**Key insight from hengck23**: `LB 0.92+ = Perch2 embeddings + proxy classes + temporal features + PCA`. Another +0.01 from priors + state space models + per-class normalization.

---

### Inference Speed

| Method | Approx. Time | Notes |
|---|---|---|
| TFLite Perch (original) | ~90 min | Just fits in 90-min limit; frequent timeouts |
| ONNX Perch (CPU, 4 threads) | **~23 min** | 4x speedup; yukiZ confirmed no timeout |
| GPU ONNX Perch | ~13 min | DaylightH achieved **LB 0.926** in 13 min |

ONNX precision vs TFLite: matches to 5+ decimal places. Tiny floating-point differences from operator fusion and library differences (MKL vs Eigen) but negligible for LB.

---

### Distillation Architecture Details

**What to distill from Perch:**
- `embedding` output: shape `[B, 1536]` — the global clip embedding
- `spatial_embedding` output: shape `[B, 16, 4, 1536]` — temporally and frequency-resolved
- hengck23 open questions (unanswered): "What to distill? logit? embedding or spatial embedding or all?"

**ONNX Split technique (SpecAugment compatibility):**
hengck23 splits the Perch ONNX into two sub-graphs so SpecAugment can be applied to the intermediate spectrogram:
```python
utils.extract_model("perch.onnx", "wave_to_spect.onnx",
    input_names=["inputs"], output_names=["spectrogram"])
utils.extract_model("perch.onnx", "spect_to_latent.onnx",
    input_names=["spectrogram"], output_names=["..."])
```
**Open concern** (Aic): applying SpecAugment masks to spectrograms before passing to `spect_to_latent` may destabilize MSE distillation loss because Perch targets were trained on clean specs. No resolution reported.

**Each intermediate EfficientNetB3 layer** can also be distilled — mentioned but no results.

---

### Known Pitfalls & Limitations

1. **Perch covers only 203/234 species** — 31 missing (all 25 insect sonotypes + some amphibians). For these, Perch provides zero signal. Only timm-based models or proxy approaches can handle them.
2. **Backbone diversity collapses with KD**: EliKal found KD models have cosine similarity ~0.67 vs ~0.5 without KD. Ensembling KD + non-KD models likely more beneficial than ensembling multiple KD models.
3. **Without stop gradient, CV > LB**: hengck23 notes that without stop-gradient the model overfits to validation in a way that hurts test generalization. Stop gradient is critical.
4. **Naive head fine-tuning can degrade performance**: Waterjoe extracted embeddings and trained a small network → got "slight decrease" vs raw Perch. Embedding space geometry matters; you can't always just bolt a new head on.
5. **TFLite timeout risk**: The original TFLite Perch frequently hits the 90-min limit. ONNX is strongly recommended.
6. **Proxy classes for missing species**: yukiZ's pipeline uses proxy Perch class indices to cover the 31 species Perch doesn't know. The `proxy_reduce="max"` strategy across related class logits is used for frogs.

---

### Actionable for Our Distillation Notebooks

1. **We're on the right track**: Our `18_training_perch_distill_w05.ipynb` (distill weight 0.5) aligns with what the community is doing. The stop-gradient approach is validated at LB 0.896.
2. **Validate stop-gradient is ON**: Without it, hengck23 got LB 0.889 vs 0.896 with it. Our `w05` suffix suggests weight 0.5 on distillation loss — confirm stop-gradient is also applied.
3. **Target the `embedding` output (1536-dim)**, not just logits. Spatial embeddings `[B, 16, 4, 1536]` offer more fine-grained distillation signal but haven't shown confirmed LB improvements in threads yet.
4. **Use ONNX Perch** (`justinchuby/Perch-onnx`) for training — same CUDA IO binding approach, avoids TF dependency in training loop.
5. **Don't ensemble multiple KD models** — diversity collapses (cosine sim ~0.67). Ensemble one KD model + one non-KD model for better diversity.
6. **For Perch-missing species (insects/sonotypes)**: Our non-KD SED model is essential. Don't distill-only — the 31 species that Perch can't cover need a backbone that can learn from soundscape labels.
7. **KLD loss vs MSE loss for distillation**: EliKal uses KLD (on logits distribution). hengck23 uses MSE (on embedding vectors). Both valid; KLD on logits is simpler; MSE on embeddings is hengck23's recommendation.

### Threads Read
- [Warping Perch v2 in PyTorch](https://www.kaggle.com/competitions/birdclef-2026/discussion/685318) — ONNX wrapper code, stop-gradient KD results, differentiable PyTorch conversion
- [Google Perch model is quite good as a baseline](https://www.kaggle.com/competitions/birdclef-2026/discussion/681000) — Konstantin's 0.825 zero-shot baseline; embedding distillation strategy discussion; pitfalls
- [What is your best single model LB score?](https://www.kaggle.com/competitions/birdclef-2026/discussion/683791) — Tucker 0.925 with clustering-only on Perch; EliKal 0.909 with KD; Perch as diagnostic baseline
- [Sharing baseline LB.928](https://www.kaggle.com/competitions/birdclef-2026/discussion/686457) — yukiZ's full Perch-at-inference pipeline; ONNX speedup from 90min to 23min
- [Tricks in BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026/discussion/684148) — hengck23 framework for comparing Perch vs timm baselines; domain shift analysis

---

## [2026-04-15] Crawl summary

### LB Score Landscape

| Competitor | LB Score | Setup |
|---|---|---|
| Boredom (1st) | **0.947+** | Single model, ~13min inference |
| Boredom (1st) | 0.922 | Single model/fold, no unlabeled data, no pseudo-labels |
| Tom (7th) | 0.938 | Claude-Code agent, CLAP+Perch, iterative pipeline |
| Salman Ahmed (18th) | 0.932 | Ensemble of 4 SED models, 20s windows, no KD |
| yukiZ (63rd) | **0.928** | Public baseline: Perch + ProtoSSM + ResidualSSM + priors |
| Ali Ozan (4th) | 0.925 | Single model, no unlabeled data |
| Salman Ahmed (18th) | 0.923 | 2-model ensemble + site/time priors |
| Salman Ahmed (18th) | 0.921 | Single SED model, mixup on waves, CE loss |
| Tucker Arrants | 0.920 | Frozen Perch + GRU (also achieved w/ simple clustering!) |
| EliKal | 0.909 | EfficientNet-B0 + Perch KD, 12 epochs |
| Salman Ahmed (18th) | 0.908 | Single SED EfficientNet-B0, 10s, mixup on waves |
| Murilo | 0.906 | HGNetV2-B0 + LSEHead + BCE, no KD |
| hengck23 | 0.896 | CNN only w/ long context (no Perch) |
| Tawara | 0.888 | HGNetV2-B0 + LSEHead + TTA (public baseline) |
| hengck23 | 0.885 | Perch ONNX spatial embeddings + MLP direct |
| **Us** | **0.851** | **EfficientNet-B0 + Stage 2 pseudo-labels** |

**Ceiling estimates**: ~0.94–0.945 without unlabeled data (per 1st place). Only 203/234 species in Perch, so Perch-only ceiling is ~0.94. 6 rare classes disproportionately hurt LB by ~0.015.

### Key Findings

#### 1. Architectures & Backbones
- **HGNetV2-B0** (`hgnetv2_b0.ssld_stage2_ft_in1k`) is the community-standard backbone — used by Tawara's widely-forked baseline, hengck23, Murilo, and others. Consistently outperforms EfficientNet-B0 on this task.
- **EfficientNet-B0 MBConvs underperform** for mel spectrograms according to Salman Ahmed (18th): "MBConvs from EfficientNets are not learning that well compared to other architectures."
- **Google Perch v2** is the dominant foundation — predicts 203/234 species out of the box (LB 0.825 zero-shot). Top solutions build on Perch embeddings (1536-dim) with lightweight heads.
- **eca_nfnet_l0** noted by yukiZ as high-accuracy single model backbone (but incompatible with OpenVINO Conv-BN fusion).
- Backbone matters less with Perch KD: EliKal reports only ~0.003 spread across EfficientNet-B0/B3/DINOv3-small/ConvNeXt-small when all use Perch distillation.

#### 2. Heads & Pooling
- **LSE (Log-Sum-Exp) pooling** is the consensus best head — consistently better than GAP or attention SED head on LB despite sometimes worse local CV.
  - `lse_pool(x, dim=1, r=10.0)` — `logsumexp(r*x) / r - log(T)/r`
  - Tawara ablation: Linear 0.856 → AttnSED 0.863 → **LSEHead 0.884** (+0.028 over linear)
  - hengck23 ablation: GAP 0.860, LSE 0.876, time-gated SED 0.851
- **Framewise max** with attention also works well (Salman uses CE on clipwise + framewise-max)

#### 3. Augmentation
- **Waveform MixUp** (not spectrogram MixUp) — multiple top competitors confirm this works better. Salman (0.921 single model): "I mixup waves rather than spectrograms."
- **MixUp alpha=1.0** with theta=0.8 probability (Tawara's baseline)
- **Pink Noise** and **Time Stretch** on raw waveforms — yukiZ notes these were effective in past BirdCLEF solutions and contributed to CV/LB improvements.
- **No heavy augmentation needed** — Salman's 0.908 used "no other augmentation" besides wave mixup.

#### 4. Training Tricks
- **CrossEntropy loss** (not just BCE) — Salman uses CE loss with sigmoid at inference, trains on clipwise + framewise max. Notes: "too many epochs make model too confident, hurts AUC."
- **BCE with LSE head** also strong — Tawara's best config.
- **20 epochs is the sweet spot** — Tawara uses 20 epochs, Salman uses 20-25 epochs.
- **OneCycleLR** schedule: max_lr=5e-4, min_lr=5e-6, warmup_epoch=5 (Tawara)
- **AdamW** optimizer: lr=5e-4, weight_decay=1e-4
- **Longer training windows matter**: Salman's jump from 10s (0.908) to 20s (0.922 single) shows context helps — especially for insects/amphibians.
- **Stop-gradient Perch distillation** — hengck23: distill Perch embeddings into your backbone with MSE loss but stop gradients through Perch. Acts as regularization. LB 0.889-0.896 with small data.
- **Soundscape crop strategy**: Cut soundscapes into intervals of same labels, random crop from there (vs. fixed 5s grid). hengck23: 0.848 → 0.859 improvement.

#### 5. Preprocessing
- **Sample rate**: 32,000 Hz (universal)
- **Mel params** (Tawara's baseline): n_fft=2048, win_length=626, hop_length=313, f_min=20, n_mels=256, power=2.0, mel_scale='htk', top_db=80
- **Output shape**: 256×256 mel spectrogram
- **Pre-convert .ogg → .wav** for 5-10x faster training data loading. Use `soundfile.read()` with partial reads for random 5s crops.
- **3-channel input**: Repeat mono mel to RGB for pretrained ImageNet backbones.

#### 6. Post-Processing & Ensembling
- **Site/time priors** — Prior table of species probabilities by site and hour. Salman: 0.917 → 0.923 with priors (+0.006).
- **Time-shift TTA** — 2.5s shift (from BirdCLEF 2025 5th-place). Tawara: 0.884 → 0.888 with TTA.
- **Temporal smoothing** — Labels come in long continuous blocks. Leveraging temporal consistency of predictions across 12 windows in a soundscape file.
- **4-fold ensembling** with StratifiedGroupKFold (SGKF) with binning for rare classes.
- **OpenVINO conversion** — 2x inference speedup over PyTorch. Tawara benchmark: Torch ~2.5min, OpenVINO ~1.1min for 600 files. Slight precision loss but acceptable.
- **ONNX Perch** — hengck23 recommends ONNX version from HuggingFace (`justinchuby/Perch-onnx`). Inference drops from 90min to 23min.

#### 7. Perch v2 Ecosystem (THE dominant approach)
- Perch predicts 203/234 species. Missing ~31 species (insects, some sonotypes).
- **Approach A**: Frozen Perch embeddings + lightweight head (MLP/GRU/clustering). LB 0.92+ achievable.
- **Approach B**: Perch KD into timm backbone (distill embedding space). Enables custom augmentation + faster inference.
- **Approach C**: Perch + ProtoSSM + ResidualSSM + MLP probes + priors. yukiZ's 0.928 baseline.
- hengck23 estimates: `LB 0.92+ = Perch embeddings + proxy classes + temporal features + PCA`. The remaining +0.01 comes from priors + state space models + per-class normalization.

#### 8. Validation Strategy Insights
- CV-LB correlation is **notoriously poor** in this competition — many confirm this.
- **GroupKFold on site** is overly harsh because test set shares sites with training.
- Suggested dual validation: Val-A (held-out recordings from seen sites) + Val-B (held-out entire site).
- Soundscape-based validation (using train_soundscapes) correlates better with LB than clip-only CV.
- Monitor per-class AUC, logit std, and split metrics for rare vs. common classes.

### Shared Public Notebooks & Datasets
- [yukiZ LB 0.928 baseline](https://www.kaggle.com/code/hideyukizushi/bird26-reproduce-perch-proto-residualssm-inf-train) — Perch + ProtoSSM + ResidualSSM, includes model weights
- [Tawara HGNetV2-B0 training](https://www.kaggle.com/code/ttahara/birdclef-2026-hgnetv2-b0-baseline-training) — Clean SED training pipeline, widely forked
- [Tawara HGNetV2-B0 inference](https://www.kaggle.com/code/ttahara/birdclef-2026-hgnetv2-b0-baseline-inference) — Paired inference notebook
- [hengck23 Perch ONNX direct](https://www.kaggle.com/code/hengck23/perch2-onnx-direct-lse-256-4fold) — Perch embeddings + LSE + 4-fold
- [hengck23 Perch ONNX distillation](https://www.kaggle.com/code/hengck23/onnx-distill-prechv2-stop-lse-4fold) — Stop-gradient KD from Perch
- [hengck23 PyTorch differentiable Perch](https://www.kaggle.com/code/hengck23/pytorch-differentiable-perchv2) — ONNX→PyTorch with weights
- [Tawara .ogg→.wav datasets](https://www.kaggle.com/datasets/ttahara/birdclef2026-train-audio-wav-00) — Pre-converted for fast loading (4 dataset parts)
- [Tawara inference speed comparison](https://www.kaggle.com/code/ttahara/birdclef-2026-torch-v-s-openvino-in-infer-speed) — Torch vs JIT vs OpenVINO benchmarks
- [Perch ONNX model](https://huggingface.co/justinchuby/Perch-onnx) — HuggingFace, GPU-compatible ONNX

### Actionable for Us
1. **Switch backbone from EfficientNet-B0 to HGNetV2-B0** — Community consensus it's better for mel spectrograms. Tawara's baseline is a clean recipe to follow.
2. **Add LSE pooling head** — Consistent +0.02-0.03 LB over linear/GAP heads. Simple to implement.
3. **Switch to waveform MixUp** — Multiple top competitors confirm this outperforms spectrogram MixUp.
4. **Train on longer windows (10-20s)** — Salman's 20s training gets 0.922 single model vs 0.908 at 10s.
5. **Investigate Perch v2 knowledge distillation** — This is the single biggest technique gap. Even frozen Perch embeddings + simple head = 0.92+. Stop-gradient distillation into a timm backbone would give us Perch-level accuracy with fast inference.
6. **Add site/time priors** as post-processing — Free +0.006 LB.
7. **Add 2.5s time-shift TTA** at inference — Free +0.004 LB.

### Threads Read
- [Sharing baseline LB.928](https://www.kaggle.com/competitions/birdclef-2026/discussion/686457) — yukiZ's Perch+ProtoSSM+ResidualSSM baseline with ONNX speedup and SGKF validation
- [What is your best single model LB score?](https://www.kaggle.com/competitions/birdclef-2026/discussion/683791) — Score comparison thread; 1st place reports 0.947+ single model, extensive technique sharing
- [HGNetV2-B0 Baseline training](https://www.kaggle.com/competitions/birdclef-2026/discussion/683822) — Tawara's clean training recipe with ablations across 4 head types
- [Tricks in BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026/discussion/684148) — hengck23's analysis of temporal label structure, domain shift, rare class impact
- [Google Perch model baseline](https://www.kaggle.com/competitions/birdclef-2026/discussion/681000) — Perch v2 zero-shot 0.825, discussion of embedding distillation strategy
- [Warping Perch v2 in PyTorch](https://www.kaggle.com/competitions/birdclef-2026/discussion/685318) — ONNX wrapper for Perch, stop-gradient distillation results, now fully differentiable PyTorch version
- [Claude-Code Results](https://www.kaggle.com/competitions/birdclef-2026/discussion/681146) — Tom's agent-driven approach reaching 0.938, progressive pipeline building
- [Inference Speed: Torch vs OpenVINO](https://www.kaggle.com/competitions/birdclef-2026/discussion/689012) — Tawara's benchmark showing OpenVINO is 2x faster than PyTorch
- [Welcome thread](https://www.kaggle.com/competitions/birdclef-2026/discussion/680383) — Host confirms ~600 test soundscapes, site overlap between train/test, no lat/lon provided

---

## [2026-04-15] Deep Dive: train_soundscapes_labels.csv Duplicate Rows

### Key Findings

#### 1. The Duplicate Claim is TRUE — But It's True-Duplicate Rows
The thread ([OpPrime, discussion/683879](https://www.kaggle.com/competitions/birdclef-2026/discussion/683879)) claims: `train_soundscapes_labels.csv` has 1,478 rows but only 739 unique segments, with every labeled row duplicated exactly twice.

**Verified against actual CSV data.** The first 24 data rows of the file show this clearly:
- Rows 1–12: `BC2026_Train_0039_S22_20211231_201500.ogg`, segments 00:00–01:00, with full species labels
- Rows 13–24: **Exact bitwise duplicates** of rows 1–12 — same filename, same start/end, same primary_label string

#### 2. What Causes the Duplicates
These are NOT the result of multi-species labels expanding into separate rows. The `primary_label` column in `train_soundscapes_labels.csv` already uses semicolons to pack all species into a single row per segment (e.g., `22961;23158;24321;517063;65380`). The entire file appears to have been concatenated with itself during data preparation — it is a pure artifact/bug, not meaningful data.

**This is distinct from `train.csv`** where `primary_label` is a single species code. In `train_soundscapes_labels.csv`, `primary_label` is a semicolon-separated multi-species string.

#### 3. The Recommended Fix
Drop duplicates by the (filename, start, end) combination — keeping the first occurrence is safe because the duplicate rows have identical primary_label values:
```python
soundscape_labels = soundscape_labels.drop_duplicates(subset=['filename', 'start', 'end'])
# Results in 739 unique segments (correct)
```

#### 4. Does Our Code Handle This Correctly?
The line from `11_training_fullsc_val.ipynb`:
```python
soundscape_labels = soundscape_labels.drop_duplicates(subset=['filename', 'start', 'end'])
```
**✅ This is correct.** It deduplicates on the right key and, since the duplicate rows have identical labels, nothing meaningful is lost. It does NOT over-drop: there are no cases where two rows share (filename, start, end) with *different* `primary_label` values — confirmed by the raw CSV.

#### 5. Other Thread Observations (OpPrime, discussion/683879)
- **"Invisible 28"**: 28 target species have zero focal audio in `train_audio`. Includes all 25 Insect Sonotypes + 3 Amphibians. Their only training signal comes from `train_soundscapes_labels.csv`. This makes the soundscape labels doubly important and deduplication correctness even more critical for those classes.
- **Taxonomic flip**: `train_audio` is 97.9% Aves, but soundscape labels are dominated by Amphibia (4,174 mentions) and Insecta (1,136) vs Birds (824). Models trained only on `train_audio` are heavily biased toward birds.
- **Sonotypes ≠ Species**: Insect targets are acoustic sonotypes (defined by pulse pattern/frequency), not species. Worth noting when interpreting per-class metrics for insects.

### Actionable for Us
- The `drop_duplicates` call is correct and essential — without it, every validation batch sees each segment twice, inflating dataset size to 1,478 and causing the model to effectively over-fit on duplicate validation examples. **Our code already handles this correctly.**
- Double-check that downstream code splits `primary_label` on `;` before one-hot encoding — the multi-label semicolon format is easy to miss if you're used to `train.csv` where `primary_label` is a single code.
- The "Invisible 28" species (all insects + 3 amphibians) have **no training audio** except soundscapes. For all 28, `train_soundscapes_labels.csv` is the sole source of training signal — losing those rows to incorrect deduplication would be catastrophic for those classes.

---

## [2026-04-16] BirdCLEF 2025 — Amphibia & Non-Bird Handling

### Context
BirdCLEF 2025 was the first edition to include Amphibia, Insecta, and Mammalia alongside Aves — making it the direct predecessor to BirdCLEF 2026. The findings below are drawn from the top-5 solution writeups and high-vote discussion threads.

---

### 1. Non-Bird Species: Amphibians and Insects

**1st place (Nikita Babych) — dedicated sub-model:**
- Trained a *separate* EfficientNet-B0 model exclusively on Amphibia + Insecta species. That model saw 700 species total (vs. the 206 competition targets), built from competition `train_audio` + Xeno-Canto samples ≤ 60 seconds.
- Motivation: the model would learn richer, more representative features for those groups by seeing far greater species diversity within the groups.
- Key constraint: minimum samples per species = **1** (raising it to 5 **drastically dropped scores** — sparse classes must not be excluded).
- The dedicated model added **+0.002–0.003 LB** when ensembled with the main models.
- XC data breakdown for the dedicated model: Insecta = 16,218 samples from 544 extra species; Amphibia = 979 samples from 113 extra species.

**Insect family-level labels are effectively species-level:**
- Competition had family-level labels (`Cicadidae`, `Gryllidae`, `Tettigoniidae`) mixed with species-level labels. Experiments showed these family labels map to *specific* species in the Middle Magdalena Valley, not the whole family.
- Adding `Tettigoniidae` as a secondary label for all Tettigoniidae species *worsened* results.
- Solution: download Gryllidae/Tettigoniidae samples from XC, assign *unique new species labels* per sample, and train on those — this **improved** scores. Treating them as family-level negatives hurt; treating them as distinguishable species helped.

---

### 2. Domain Gap: Isolated Recordings vs. Multi-Species Soundscapes

The domain gap was universally identified as the single biggest challenge in 2025.

**Pseudo-labeling / Noisy Student (1st, 2nd, 5th place all used this):**
- Supervised-only baseline: ~0.84–0.872 LB.
- After 1 pseudo-labeling iteration (using model predictions on `train_soundscapes`): jumps to **0.89–0.895**.
- After 2–4 iterations: **0.90–0.93**.
- The key insight: pseudo-labeling forces the model to learn soundscape domain features, bridging the recording-vs-soundscape gap.

**1st place — MixUp of focal audio + pseudo-labeled soundscapes:**
- Each training sample was mixed (at weight 0.5) with a randomly drawn pseudo-labeled soundscape chunk. Blending weight must be near 0.5 — asymmetric weights often suppress the meaningful signal in the noisy soundscape.
- Ratio of pseudo-mixed samples per batch: 100% (every labeled sample mixed with a pseudo-labeled soundscape) gave the best LB. Ablation:

| Pseudo mix ratio | LB |
|---|---|
| 0.0 (supervised only) | 0.872 |
| 0.25 | 0.883 |
| 0.50 | 0.887 |
| 0.75 | 0.890 |
| 1.00 | 0.898 |

**2nd place — pseudo-label quality filtering:**
- Keep only soundscape segments where `max_prob > 0.5`, set all probabilities `< 0.1` to zero before using as soft labels.
- Sampling strategy: with probability 0.4, replace a training sample with a pseudo-labeled soundscape sample of the same class (keeping class balance intact while injecting soundscape domain data).

**5th place — self-distillation on `train_audio` only first:**
- Before touching soundscapes, ran 4–5 rounds of self-distillation purely on `train_audio` to enrich secondary labels. Many secondary calls were present in recordings but unlabeled — the teacher model recovered them.
- Pseudo-label mixing formula:
  ```python
  alpha = 0.7
  pseudo_labels = pseudo_labels * (pseudo_labels > 0.3) + pseudo_labels**2
  pseudo_labels = torch.clamp(pseudo_labels, 0.0, 1.0)
  labels = alpha * pseudo_labels + (1 - alpha) * labels
  ```
- Then added `train_soundscapes` in stage 3, mixing at 1:1 ratio per batch.

**Input duration matters for non-bird species:**
- Amphibia and Insecta have *long, repetitive calls* — a distinctive feature models can exploit, but only if the input window is long enough.
- 1st place ablation (ensemble of 5 EfficientNet-B0 SED models):

| Chunk duration | LB |
|---|---|
| 5 sec | 0.842 |
| 10 sec | 0.864 |
| 15 sec | 0.870 |
| 20 sec | 0.872 |
| 30 sec | 0.872 |

- **20 seconds** was the sweet spot — more temporal context helps frog/insect calls, but beyond 20 sec gives no additional gain and increases inference cost.

**2nd place confirmed**: "big domain shift between soundscapes and train data" — Araik Tamazian (40th place) also noted this in discussions.

---

### 3. Class Imbalance: Birds vs. Non-Bird Species

**Sampling strategies that worked (2nd place):**
- **Balanced sampling**: weight each class inversely proportional to its frequency.
- **Squared-root balanced**: `weight = (count / total)^(-0.5)` — softer than full balancing, avoids over-weighting tiny classes.
- **Upsampling**: repeat samples for classes with fewer than 100 samples until they reach 100. Used *in combination* with balanced sampling in the final ensemble.
- Ended up ensembling models trained under different sampling strategies (diversity helped).

**1st place — CrossEntropy handles imbalance better than BCE:**
- CE (softmax-based) pushes down the logit of the overrepresented class when a rare class gets a low score. This prevents the dominant bird classes from accumulating excessive logit mass at the expense of rare amphibians/insects.
- BCE/Focal gave similar results only when LR and epochs were carefully tuned. CE was slightly better and more robust.
- **Did NOT normalize multi-label targets to sum to 1** — harder samples (more positive labels) should contribute more loss.
- MixUp label strategy: take the **element-wise maximum** of the two label vectors (not a weighted average). This preserves all positive signals from both samples.

**2nd place used Focal + BCE combined:**
- `loss = focal_loss + bce_loss` (simple sum). Label smoothing = 0.005.

**5th place used Focal Loss (gamma=2) only.**

**Key observation**: no single loss dominates — CE, Focal, and Focal+BCE all appeared in top solutions. The shared thread between all: some form of **class balancing in the dataloader** mattered more than the loss function choice.

---

### 4. Augmentations for Non-Bird Species

**No augmentation-specific to frog/insect calls was identified.** The strategies used were general and applied to all species:

- **MixUp on raw audio** (all top solutions) — mixing at the waveform level before mel conversion.
- **Sumix** (5th place, cited from BirdCLEF 2023): mixing mel spectrograms weighted by signal power.
- **SpecAugment** (FrequencyMasking + TimeMasking) — used by 5th place; 2nd place kept it on despite slight CV degradation because LB improved.
- **FilterAugment** (5th place, from DCASE 2021 paper arxiv:2110.03282) — random frequency-response filtering.
- **Resampling + Gain** (5th place) — simulates different recording conditions/distances.
- **Stochastic Depth** (`drop_path_rate=0.15`) during pseudo-label training — 1st place found +0.005 LB. NOT helpful in supervised-only stage.
- Applying augmentation on raw waveforms (e.g. denoising, pitch shift) generally **hurt** performance across multiple competitors.

**Important negative finding:** 1st place tried removing human voice from CSA recordings (VAD filtering) and it **worsened** results. Hypothesis: underrepresented species recordings are so noisy that removing the "human voice" also removes surrounding context and leaves only fragmentary calls that are indistinguishable from other species' partial calls. (5th place applied manual VAD cleaning for ~2,000 files and found it beneficial for their pipeline — the difference may be that they did it manually and kept partial calls that were clearly animal sounds.)

---

### 5. External Data (Xeno-Canto)

**For non-bird species specifically:**
- Xeno-Canto was critical for Amphibia and Insecta — 2025 had very few amphibian samples in `train_audio`.
- 1st place: downloaded 16,218 Insecta + 979 Amphibia samples from XC for the dedicated sub-model. Cap of 200 samples/species, only files ≤ 60 seconds.
- For the main bird model: XC data for target bird species (5,480 samples, 500/species max) — used in **one model only** as it generally worsened results on the main ensemble.
- 2nd place: XC data gave a minor boost for one partner's pipeline but not the other's. Not a reliable win.
- Quan Vu (41st): manually compiled a dataset of rare-class recordings from the internet (including XC) — [dataset link](https://www.kaggle.com/datasets/quan0095/birdclef-2025-crawl-dataset). License compliance was raised as a concern; CC BY-NC-ND does not permit derivative works.

**For 2026:** Given that BirdCLEF 2026 again has amphibians/insects with minimal `train_audio`, a dedicated XC-augmented sub-model for those taxa is a strongly validated approach.

---

### 6. Mel Spectrogram Parameters for Non-Bird Species

**1st place (winning parameters for 20-sec input):**
```
sample_rate: 32000, mel_bins: 224, fmin: 0, fmax: 16000
n_fft: 4096, hop_size: 1252, top_db: 80.0
→ Image size: (3, 224, 512)
```
- `mel_bins: 224` (vs. typical 128) was important specifically for species with **narrow-frequency-range calls** — amphibians and insects often occupy narrow bands. More mel bins = finer frequency resolution.
- `n_fft: 4096` (vs. 2048) — wider FFT window for better frequency resolution, at the cost of time resolution. Worth it for species with tonal, narrow-band calls.
- `fmin: 0` (vs. typical 40 Hz) — minor impact but captures very low-frequency calls.

**5th place (10-sec input):**
```
sample_rate: 32000, mel_bins: 192, fmin: 20, fmax: 15000
window_size: 2048, hop_size: 768
→ log(melspec + 1e-6) normalization
```

---

### Actionable for Us

1. **Dedicated Amphibia+Insecta sub-model**: Train a separate EfficientNet-B0 SED model on all available Amphibia and Insecta species from XC, with no minimum-sample threshold (min=1). Ensemble its predictions into the main model. Expected gain: +0.002–0.003.
2. **Increase mel_bins to 192–224**: Our current 128 may be insufficient for the narrow-band calls of frogs and insects. The "Invisible 28" species live in the soundscapes — better spectral resolution helps the model distinguish them.
3. **20-second input window**: Even if we stick with 5-sec inference windows, training on 20-sec chunks (with SED frame-level predictions) substantially improves detection of temporally-repetitive amphibian/insect calls.
4. **Pseudo-labeling is non-negotiable for domain gap**: Without it, supervised training on `train_audio` (97.9% birds) will produce a model that is effectively blind to soundscape-dominant taxa. First iteration alone is worth ~+0.02–0.03 LB.
5. **Use CrossEntropy or Focal+BCE, with balanced/upsampled dataloader**: Loss function matters less than sampler. Ensure rare non-bird classes reach at least 100 samples per epoch via upsampling.
6. **Do not apply VAD/denoising to `train_audio` automatically**: It hurt the 1st place model. If cleaning is needed, do it manually for the worst offenders.
7. **MixUp label merging = element-wise max, not weighted average**: This is the correct way to handle multi-hot labels in MixUp — both species are "present" in the mixed clip.

---

### Threads Read
- [1st Place: Multi-Iterative Noisy Student Is All You Need](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n) — Nikita Babych. Dedicated Amphibia/Insecta model, iterative pseudo-labeling with MixUp, CE loss, 20-sec input, 224 mel bins.
- [2nd Place: Journey Down the Rabbit Hole of Pseudo Labels](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab) — Volodymyr + vialactea. Xeno-Canto pretraining, pseudo-label quality filtering, Focal+BCE, balanced/upsampling samplers.
- [5th Place: Self-Distillation is All You Need](https://www.kaggle.com/competitions/birdclef-2025/writeups/noir-5th-place-solution-self-distillation-is-all-y) — Team Noir. Manual audio cleaning, iterative self-distillation on `train_audio` before soundscapes, FocalLoss gamma=2, FilterAugment.
- [Recipe to Public LB 0.872](https://www.kaggle.com/competitions/birdclef-2025/discussion/573066) — Salman Ahmed (26th). FocalBCE = sum of both losses; melspec parameters highly impactful; CAM analysis revealed models learning human voice as class features when CSA recordings are unfiltered.
- [Additional dataset for rare classes](https://www.kaggle.com/competitions/birdclef-2025/discussion/570760) — Quan Vu (41st). Manually curated XC/internet dataset for species with <5 samples. License compliance notes.
- [Summary of Techniques from Past Top Solutions (2024)](https://www.kaggle.com/competitions/birdclef-2025/discussion/572928) — Devasy Patel23. Cross-competition technique table; domain shift, pseudo-labeling, and ensembling confirmed as universal constants.
- [Unstable Experiments and Key Early Takeaways](https://www.kaggle.com/competitions/birdclef-2025/discussion/570402) — Salman Ahmed. n_fft=2048 best; EfficientNet-B0 and ECA-NfNet-L1 outperform larger/different models; checkpoint averaging stabilizes highly imbalanced class training.

### Threads Read
- [5 dataset observations in the 2026 Pantanal Data](https://www.kaggle.com/competitions/birdclef-2026/discussion/683879) — OpPrime catalogues structural quirks: duplicate labels file, invisible 28 species, taxonomic skew in soundscapes, sonotype semantics, spatial metadata

---

## Amphibia Deep-Dive (2026-04-16)

### Context
Our current model (bird_v14/v15) scores Amphibia AUROC ~0.748 — our weakest non-singleton taxon class. This section aggregates everything from the 2026 forum and 2025 retrospectives that is specifically actionable for closing that gap.

---

### 1. Why Amphibia Is Hard in This Competition

**The data distribution fundamentally disfavours frogs:**
- `train_audio` is **97.9% Aves** by sample count. Frog calls are a tiny fraction of focal recordings.
- In `train_soundscapes_labels.csv` (after deduplication), Amphibia has **4,174 label mentions** — more than any other taxon, including birds (824 mentions). This inversion means our model is trained primarily on bird audio but tested heavily on soundscape windows dominated by frogs.
- **3 Amphibia species are "Invisible"**: they have zero focal training audio; their only training signal is the 739 unique soundscape segments. Any soundscape-vs-clip class weight imbalance directly suppresses these 3 species.
- The competition's frog specialist host (Larissa Sugai) researches South American signaling assemblages — the Amphibia labels are carefully curated and genuinely challenging.

**Perch v2 covers frogs but not all of them:**
- Perch predicts 203/234 species: "all Aves and most of Amphibia" (Konstantin Dmitriev, discussion/681000). The uncovered ~31 species include insects + *some Amphibia*.
- A forum comment from Sarthak (discussion/684148): *"perch is only good at predicting 203 species out of 234, so what about 31 species [including some frogs]?"* — hengck23 confirms: *"There is always external data (lots of it)"* and per-class probing.

**Rare-class instability amplifies the gap:**
- hengck23 (discussion/684148): *"because the validation samples are scarce in some classes, you can see the AUC swing quite a lot"* — rare-class AUROC changes dramatically with different seeds/fold splits. Our 0.748 likely has high variance; a single fold may be pulling it down.
- His bug analysis revealed 6 rare training classes that disproportionately hurt overall LB by **~0.015**. Some of these are Amphibia. Zeroing those predictions caused LB to drop from 0.849 to 0.834.

---

### 2. Frog Proxy Scores — A Direct Technique from the LB 0.928 Baseline

**This is the single most specific Amphibia technique found in the forum.**

In yukiZ's LB 0.928 baseline (discussion/686457), the inference code contains:
```python
# Selected frog proxies
for pos, bc_idx_arr in selected_proxy_pos_to_bc.items():
    sub = logits[:, bc_idx_arr]
    if proxy_reduce == "max":
        proxy_score = sub.max(axis=1)
    elif proxy_reduce == "mean":
        proxy_score = sub.mean(axis=1)
    scores[batch_row_start:write_row, pos] = proxy_score.astype(np.float32)
```

**What this does**: For Amphibia species NOT in Perch's 203 covered classes, it uses the **max (or mean) of Perch logits from acoustically-related species** as a proxy prediction. The mapping `selected_proxy_pos_to_bc` links each uncovered frog class to a set of Perch species indices whose logits act as surrogates.

**Why it works**: Conspecific and phylogenetically close frog species often share call frequency ranges, temporal patterns, and harmonic structures. If species A's calls are acoustically similar to species B (which Perch knows), Perch's logit for B is a noisy-but-valid proxy for A.

**Actionable steps**:
1. Identify which of our 234 classes are NOT in Perch's 203 covered species — these are the frog species with zero Perch signal that get `0.0` from the frozen model.
2. For each uncovered frog class, find 2–5 acoustically similar Perch-covered species (using Xeno-Canto spectrograms, taxonomic proximity, or BirdNET embeddings).
3. Set proxy score = `max(perch_logits[similar_species])` during inference.
4. Treat the proxy score as an additional input feature to the per-class MLP probe (yukiZ's ProtoSSM/ResidualSSM approach).

---

### 3. Mel Spectrogram Parameters for Frog Calls

**Frog calls are tonally very different from bird calls:**
- Most anuran advertisement calls are **narrowband and tonal**: concentrated in 200 Hz–5 kHz, with strong harmonic structure and high periodicity.
- Standard mel configs (n_mels=128, n_fft=2048) create wide mel bins in the 0–4 kHz range where frogs live, potentially merging the fundamental and 1st harmonic into a single bin.

**2025 1st-place finding (directly applicable)**: increasing mel resolution specifically helped non-bird species:
```
n_mels: 224 (vs. 128/256 typical)
n_fft: 4096 (vs. 2048 typical) 
fmin: 0
fmax: 16000
```
- Wider FFT window (`n_fft=4096`) gives **finer frequency resolution** at the cost of temporal resolution — good for tonal/narrowband species, but less critical for birds with complex temporal patterns.
- Our current config uses `n_mels=256, n_fft=2048` — we have good mel resolution already, but the FFT window width may be limiting frequency discrimination for the frog fundamental frequency.

**Potential experiment**: train a frog-specialised branch with `n_fft=4096, fmin=100, fmax=8000` — this concentrates the spectrogram's resolution in the frequency range most diagnostic for Amphibia.

---

### 4. Input Duration & Temporal Context

**2025 ablation shows frogs specifically benefit from longer windows** (Nikita Babych 1st place writeup):
- Frog advertisement calls are **repetitive and periodic** — a single pulse may be ambiguous, but 3–5 repetitions are species-diagnostic. 5-second windows often capture only 1–2 pulses for many species.
- 20-second windows gave the best LB for the ensemble. The gain from 5→10 sec (+0.022 LB) and 10→20 sec (+0.006 LB) both occurred with non-bird species as the primary driver.

**For our architecture**: we train on 5-sec windows but stack them into a SED model. A straightforward extension: during training, randomly draw longer clips (10–20 sec) and use the SED head's temporal pooling to aggregate across them. The LSE head already handles variable-length inputs gracefully.

---

### 5. Dedicated Amphibia Sub-Model (Validated in 2025)

**2025 1st-place (Nikita Babych) ran a dedicated Amphibia+Insecta sub-model:**
- Separate EfficientNet-B0 SED model trained exclusively on non-bird species.
- Added 979 Xeno-Canto Amphibia samples from **113 extra species** (beyond competition targets) — the diversity signal helped the model learn generalizable frog features.
- **Critical constraint**: minimum samples/species = 1. Raising to 5 dropped scores dramatically because rare species must not be excluded.
- Ensemble contribution: **+0.002–0.003 LB**.

**For BirdCLEF 2026**: The Pantanal is a South American wetland. The most relevant external Amphibia datasets are:
- **AnuraSet** — Brazilian anuran recordings (Atlantic Forest, adjacent to Pantanal), semi-automated labels, ~27k recordings across 42 species. Available at [github.com/soundclim/anuraset](https://github.com/soundclim/anuraset). Geographically the closest publicly available frog dataset.
- **MLSP 2013 Frog Dataset** — Historical Kaggle competition dataset (northeast Queensland), 10 species, good for pretraining general frog feature detectors despite geographic mismatch.
- **FrogID** — Australian Museum, 40k+ recordings, good for diversity but geographic mismatch with Pantanal species.
- **iNaturalist / Xeno-Canto Amphibia records** — Filter by South American location and quality A/B for best match.

No forum competitor in 2026 has explicitly claimed to use AnuraSet yet — this could be a meaningful advantage.

---

### 6. Ecological Priors for Frogs

**hengck23's trick #2** (discussion/684148): *"ecological prior: ask ChatGPT to search internet to find species sleep time and interval … and calling habits etc."*

Frogs have well-characterised diel activity patterns:
- Most Pantanal anurans are **nocturnal or crepuscular** — peak calling after sunset and before sunrise.
- Calling is often **chorusing behaviour**: multiple individuals of the same species call simultaneously, leading to characteristic temporal clustering in soundscapes.
- The competition's hour-of-day metadata (`UTC` in filenames) can be used to build an **Amphibia-specific time prior**: dramatically down-weight frog class predictions for mid-day windows (e.g., 10:00–16:00 UTC-4 = 06:00–12:00 local).

**yukiZ's LB 0.928 baseline already uses site/time priors** — but these are generic per-species priors. A frog-specific prior that more aggressively weights nocturnal hours could boost Amphibia AUROC while keeping bird performance intact.

---

### 7. Class Imbalance Strategies That Help Rare Classes

**Validated strategies from 2025 (discussion thread summary):**
- **Squared-root balanced sampling**: `weight ∝ (count)^(-0.5)` — softer than full inverse-frequency, less likely to over-fit noisy rare-class examples.
- **Upsampling to minimum count**: repeat all species with fewer than 100 soundscape-window appearances until they reach 100. The 3 invisible Amphibia species and other rare frogs would benefit directly.
- **StratifiedGroupKFold with binning for rare classes** (yukiZ's LB 0.928): uses `np.argmax` on multi-hot labels to find the dominant class, bins classes with `count < n_splits` together to prevent empty folds. This stops Amphibia from getting dropped from folds entirely.
  ```python
  rare_classes = unique_classes[counts < n_splits]
  y_strat[np.isin(y_strat, rare_classes)] = -1  # bin rares together
  sgkf = StratifiedGroupKFold(n_splits=n_splits, ...)
  ```
- **Focal Loss (gamma=2)** down-weights easy bird examples, pushing the gradient onto the hard (rare frog) examples where the model is uncertain. 5th place 2025 used this exclusively.
- **pos_weight in BCE**: set `pos_weight` proportional to the negative:positive ratio per class. For a class appearing in only 3% of windows, `pos_weight = 97/3 ≈ 32`. This prevents the gradient from being dominated by bird negatives.

---

### 8. Per-Class AUROC Monitoring & Submission Probing

**hengck23's recommended workflow for diagnosing class gaps** (discussion/684148):
> *"Make a CSV of label count for train/valid samples and AUC for audio and soundscape source files. Show this to your AI and ask for analysis and improvement points."*
> *"The LB metric is macro ROC, so you can probe LB by submitting with only specific classes filled in (others zeroed). This lets you estimate per-taxon contribution."*

**Practical probing strategy for Amphibia**:
1. Submit a version where all non-Amphibia classes are set to the global mean prediction — this isolates how much Amphibia is contributing to/detracting from the overall score.
2. Submit with Amphibia classes zeroed (0.5 = random baseline) — the LB delta measures the Amphibia penalty.
3. Try the frog proxy score substitution (§2) and probe to measure direct impact.

---

### Actionable Summary (Prioritised by Expected Impact)

| Priority | Technique | Estimated Gain | Effort |
|---|---|---|---|
| **1** | Implement **frog proxy scores** for Perch-uncovered Amphibia species (identify uncovered classes, map to acoustically similar Perch species, use max logit as proxy) | +0.005–0.010 Amphibia AUROC | Low |
| **2** | **Time-of-day prior** specific to Amphibia: sharply down-weight frog predictions in daytime windows (local 06:00–12:00) | +0.003–0.007 overall | Low |
| **3** | **Upsampling + StratifiedGroupKFold with rare-class binning**: ensure the 3 invisible Amphibia species appear in every fold | Prevents ~0.010–0.020 AUROC variance | Low |
| **4** | **20-second training windows with SED**: longer temporal context helps repetitive frog advertisement calls | +0.010–0.015 Amphibia AUROC | Medium |
| **5** | **Increase n_fft to 4096** for a frog-specialised model branch or spectrogram variant; keeps `n_mels=256` but widens frequency resolution | Unknown; 2025 result supports this | Medium |
| **6** | **Dedicated Amphibia sub-model** trained on competition frogs + AnuraSet (Brazilian frogs, geographically closest) with minimum 1 sample/species | +0.002–0.005 overall LB | High |
| **7** | **Focal Loss (gamma=2) or `pos_weight`-scaled BCE** specifically for Amphibia head (or for the full model to rebalance away from bird dominance) | Marginal if upsampling already used | Low |

---

### Threads Read
- [Tricks in BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026/discussion/684148) — hengck23: rare-class AUROC instability, 6-class LB penalty of ~0.015, ecological priors for calling habits, per-class AUC monitoring approach
- [Sharing baseline LB.928](https://www.kaggle.com/competitions/birdclef-2026/discussion/686457) — yukiZ: **frog proxy score** code (`selected_proxy_pos_to_bc`), SGKF with rare-class binning, site/time priors
- [Google Perch model baseline](https://www.kaggle.com/competitions/birdclef-2026/discussion/681000) — Perch covers all Aves + most Amphibia; ~31 species (including some frogs) not covered zero-shot
- [Warping Perch v2 in PyTorch](https://www.kaggle.com/competitions/birdclef-2026/discussion/685318) — ONNX/PyTorch distillation; Sarthak/hengck23 exchange confirms some frogs outside Perch coverage; external data strongly encouraged
- [Soundscape Adaptation](https://www.kaggle.com/competitions/birdclef-2026/discussion/690887) — hengck23: train domain-discriminative binary classifier on soundscapes for background augmentation selection
- [5 dataset observations](https://www.kaggle.com/competitions/birdclef-2026/discussion/683879) — 3 invisible Amphibia species confirmed; soundscape Amphibia label dominance (4,174 mentions)
- [BirdCLEF 2025 1st Place Writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n) — dedicated Amphibia sub-model, 979 XC frog samples, 20-sec windows, 224 mel bins, n_fft=4096
- [BirdCLEF 2025 2nd Place Writeup](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab) — balanced sampling strategies, squared-root weighting, upsampling to min 100

---

## 2026-04-16 — 2025 Forum Deep-Dive

**Goal**: Extract the exact replicable techniques from 2025 top solutions that map to our 2026 targets of 0.89+ (Stage 1) and 0.92+ (Stage 2).

---

### Context: Where the Competition Stands Now (2026-04-16)

| Competitor | LB | Notes |
|---|---|---|
| Boredom (1st) | **0.947+** | Single model, ~13min, details unknown |
| Ali Ozan (4th) | 0.925 | Single model, no unlabeled data |
| Tom (5th) | 0.938 (ensemble) | Claude-Code agent approach |
| Salman Ahmed (18th) | **0.932** | 4×SED, 20s windows, CE+sigmoid, no KD |
| Salman Ahmed (18th) | 0.921 | Single SED, 10s, waveform MixUp, CE loss |
| **Us (bird_v15)** | **0.856** | Stage 1, EfficientNet-B0 |

**Key insight**: The community ceiling *without* unlabeled data or pseudo-labels is estimated at **0.94–0.945**. Top single models without pseudo-labeling already reach 0.921–0.925. This confirms our Stage 1 target of 0.89+ is reachable with architectural and training improvements, without any pseudo-labeling.

---

### Part 1: Stage 1 (Supervised) — Path from 0.856 → 0.89+

**These are changes to our current supervised-only pipeline, in decreasing confidence of impact.**

#### 1A. Input Duration: 10s → 20s (Highest Confidence)

2025 1st place ablation — ensemble of 5 EfficientNet-B0 SED models, identical architecture, only chunk duration changed:

| Duration | LB (2025) |
|---|---|
| 5s | 0.842 |
| 10s | 0.864 |
| 15s | 0.870 |
| **20s** | **0.872** |
| 30s | 0.872 |

**We are at 0.856 with B0. Moving from 5s to 10-20s training chunks should directly add +0.015–0.022 LB.** This is the single highest-ROI change — confirmed by both 2025 1st place and Salman Ahmed's 2026 result (0.908 at 10s, 0.921 at 10s with CE+other tuning).

**Why it helps non-bird species specifically**: Amphibia advertisement calls are repetitive and tonal — a single 5s clip may contain 1–2 pulses, insufficient to distinguish species. 20s captures 5–10 repetition periods, which are the species-diagnostic feature.

**Implementation note** (1st place): proportionally scale `hop_length` when increasing chunk size to keep the image width manageable. At 20s: `hop_size=1252` → image `(3, 224, 512)`.

#### 1B. Mel Spectrogram Parameters (High Confidence)

Salman Ahmed (26th in 2025): *"I was able to get scores from 0.810 to 0.859 just by changing the melspec parameters."* — This is one of the most impactful single-variable changes available.

**2025 1st place final mel parameters:**
```python
MelSpectrogram(
    sample_rate=32000, n_mels=224, fmin=0, fmax=16000,
    n_fft=4096, hop_length=1252, top_db=80.0
)
# → image shape (3, 224, 512) for 20s input
```

**Why n_mels=224 and n_fft=4096**: narrow-frequency-range species (frogs, crickets) occupy 200–4000 Hz. Standard 128 mel bins spread this range across only ~30 bins; 224 bins give 3× resolution. Larger n_fft gives finer frequency resolution at the cost of temporal resolution — worth it for tonal non-bird species.

**Our current config**: n_mels=256, n_fft=2048. We have good mel bin count but may be sacrificing frequency resolution with a smaller FFT window.

**Experiment**: try `n_fft=4096, hop_length=hop_length*2` to compensate for doubled FFT size while keeping image dimensions consistent.

#### 1C. Loss Function: CE with Sigmoid at Inference (Medium-High Confidence)

**2025 1st place finding** — CE (multi-label cross-entropy with unnormalised labels) handles class imbalance better than BCE/Focal for the specific reason that softmax competition between overrepresented bird classes and rare non-bird classes creates a natural penalty on confident bird predictions when a frog is positive.

- Labels are NOT normalised to sum to 1 — harder samples (more simultaneous species) contribute more total loss.
- MixUp label merging: **element-wise maximum** of the two label vectors (not a weighted average).
- At inference: use sigmoid, not softmax — per-class probabilities should be independent.

**Salman Ahmed confirms this for 2026**: *"CE loss but Sigmoid at Infer"* → 0.921 single model.

**Our current setup**: BCE loss. Switching to CE should be a straightforward code change with meaningful impact.

#### 1D. Waveform MixUp vs. Spectrogram MixUp (Medium-High Confidence)

**Multiple 2026 top competitors confirm waveform MixUp is better:**
- Salman Ahmed (0.921 single model): *"I mixup waves rather than spectrograms."*
- 2025 1st place: used raw audio MixUp at blending weight exactly 0.5 (constant, not sampled from Beta). Beta distribution with low parameters caused very asymmetric blending that suppressed quiet signals.

**Critical implementation detail for waveform MixUp:**
1. Normalise both waveforms by absmax before mixing: `wave = wave / (np.abs(wave).max() + 1e-6)`
2. Use constant blending weight 0.5 (not Beta-sampled) — asymmetric weights can obliterate the quieter signal.
3. Left-pad shorter clips with zeros before mixing to ensure right-side overlap (2025 1st place):

```python
def pad_wave_left(wave, expected_len):
    if len(wave) >= expected_len:
        return wave[:expected_len]
    pad_len = expected_len - len(wave)
    return np.pad(wave, (pad_len, 0))  # left-pad with zeros
```

**Alexander Gremyakov (2026 forum)** confirms: his waveform MixUp initially hurt LB because he didn't normalise the waves equally — the quiet one was obliterated.

#### 1E. Backbone: Consider HGNetV2-B0 or ECA-NfNet-L0 (Medium Confidence)

Salman Ahmed (2026): *"Efficientnet B0 didn't help… MBConvs from EfficientNets are not learning that well, compared to other architectures."*

- **HGNetV2-B0**: community-standard backbone in 2026, consistently better than EfficientNet-B0 on this task.
- **eca_nfnet_l0**: used in 2025 1st place (iterations 2–4) and 2nd place. Often neck-and-neck with EfficientNetV2-s but complements it well in ensembles.

**Risk**: switching backbone mid-competition means re-tuning mel params, LR, and epochs. May be better saved for Stage 2.

#### 1F. Stochastic Depth (Medium Confidence — pseudo-labeling only)

2025 1st place: `drop_path_rate=0.15` applied **only during pseudo-label training**, not supervised training.
- Boost: up to **+0.005 LB** for some models in pseudo-labeling stage.
- Did NOT help in supervised-only training — the regularisation benefit is specific to the noisy-student self-training setup.

---

### Part 2: Stage 2 (Pseudo-Labeling) — Path from 0.89 → 0.92+

**This is the path to our 0.92+ target. All top 2025 solutions used pseudo-labeling. Without it, the 2025 ceiling was ~0.872.**

#### 2A. The Core Recipe (Validated by 1st, 2nd, 5th Place)

**Step 1**: Train supervised Stage 1 model (0.856–0.87 range for us currently).

**Step 2**: Run inference on all `train_soundscapes` (unlabeled). Store per-5s-window predictions.

**Step 3**: Filter and clean pseudo-labels:
- Keep only segments where `max_prob > 0.5` (2nd place). This ensures the pseudo-labels are confident before use as training signal.
- Zero out all probabilities below 0.1: `pseudo_labels[pseudo_labels < 0.1] = 0`

**Step 4**: Train with mixed batches — every training sample is MixUp'd with a randomly sampled pseudo-labeled soundscape chunk:
- **MixUp ratio = 1.0** (every labeled sample mixed with a pseudo-labeled sample) — 2025 1st place ablation:

| Pseudo mix ratio | LB |
|---|---|
| 0.0 (supervised only) | 0.872 |
| 0.25 | 0.883 |
| 0.50 | 0.887 |
| 0.75 | 0.890 |
| **1.00** | **0.898** |

- Blending weight = **constant 0.5** (not Beta-sampled). 
- Labels: element-wise maximum of labeled + pseudo label vectors.
- Epochs: 25–35 (more than Stage 1's 15).
- Add `drop_path_rate=0.15` (Stochastic Depth) in this stage.

**Step 5**: Weight pseudo-labeled soundscapes by their label confidence:
- Use `WeightedRandomSampler` with weight = `sum of max label probabilities` within each soundscape.
- Soundscapes with higher label sums are more accurately pseudo-labeled; sample them more frequently.
- This prevents near-zero-signal soundscapes from polluting the training.

**Expected gain after iteration 1**: **0.872 → ~0.898** (2025 1st place).

#### 2B. Multi-Iterative Pseudo-Labeling (0.898 → 0.93)

Run 4 iterations. At each iteration, use the current best model ensemble to re-generate pseudo-labels on the soundscapes, then retrain. The trick that makes iteration 2+ work:

**Power transform for label denoising:**
```python
# Apply before using pseudo-labels in training
# Power > 1 sharpens confident predictions, suppresses uncertain noise
pseudo_labels = pseudo_labels ** power_exponent
# Exponent schedule used by 2025 1st place:
# Iter 1: power=1.0 (no transform)  → LB 0.909
# Iter 2: power=1/0.65              → LB 0.918
# Iter 3: power=1/0.55              → LB 0.927
# Iter 4: power=1/0.60              → LB 0.930
```

**Why this works**: Without the power transform, iterating with noisy pseudo-labels accumulates error (models start memorising soundscape noise). The power transform preserves high-confidence signals while forcing low-confidence pseudo-labels toward zero. This is equivalent to soft temperature scaling applied to probabilities rather than logits.

**2nd place alternative** (simpler but similar in effect):
```python
alpha = 0.7
pseudo_labels = pseudo_labels * (pseudo_labels > 0.3) + pseudo_labels**2
pseudo_labels = torch.clamp(pseudo_labels, 0.0, 1.0)
labels = alpha * pseudo_labels + (1 - alpha) * original_labels
```

**Model diversity across iterations** — 2025 1st place expanded the ensemble at later iterations:
- Iter 1: EfficientNet-B0, RegNetY-8
- Iter 2: add EfficientNet-B3, RegNetY-16
- Iter 3–4: add EfficientNet-B4, ECA-NfNet-L0

The insight: diverse backbones make the ensemble predictions more reliable as pseudo-label sources, and models trained on the same pseudo-labels but with different architectures form a stronger ensemble.

#### 2C. Self-Distillation on Train Audio First (5th Place Approach — orthogonal to soundscape pseudo-labeling)

**Team Noir's insight**: many `train_audio` recordings contain unlabeled secondary species. Before using soundscapes at all, enrich the training audio labels by iterative self-distillation:
- Train Stage 1 model → use as teacher → re-label `train_audio` with mixed labels:
  ```python
  alpha = 0.7
  pseudo_labels = pseudo_labels * (pseudo_labels > 0.3) + pseudo_labels**2
  labels = alpha * pseudo_labels + (1 - alpha) * original_labels
  ```
- Repeat 4–5 times. LB trajectory: 0.839 → 0.863 → 0.879 → 0.883 → 0.905.
- Only then add `train_soundscapes` (Stage 3): LB → 0.915–0.921 for single model.

**Advantage**: enriches `train_audio` secondary labels using existing data — no soundscape domain gap in this step. The improved audio labels then make soundscape pseudo-labeling more effective in the next stage.

#### 2D. Post-Processing Boosts (Validated in 2025 and 2026)

**File-level prediction scaling** (2nd place, +0.005–0.010):
```python
def postprocessing(input_df, top=1):
    only_probs = input_df.iloc[:, 1:].values
    N, F = only_probs.shape
    only_probs = only_probs.reshape((N//12, 12, F))  # 12 windows per file
    # Scale by top prediction strength for this species in this file
    mean_ = np.mean(np.sort(only_probs, axis=1)[:, -top:], axis=1, keepdims=True)
    only_probs *= mean_
    input_df.iloc[:, 1:] = only_probs.reshape((N, F))
    return input_df
```
This boosts consistently-strong predictions and suppresses one-off false positives within a file, without affecting within-file ranking.

**Overlapping window TTA / sliding window inference** (1st place, +0.002–0.003):
- Run inference on 20s chunks with overlapping stride (e.g., 5s stride → each 5s window is predicted 4 times from different context positions).
- Average all predictions for each 5s window.
- Acts as TTA because the model sees each frame with different surrounding context.

**Temporal smoothing** (1st and 5th place):
- 1st place: `[0.1, 0.2, 0.4, 0.2, 0.1]` smoothing kernel over consecutive framewise predictions.
- 5th place: `[0.1, 0.8, 0.1]` kernel.

**Delta-shift TTA** (1st place, from 2023 2nd-place solution):
- Run inference at time offsets (+Δt, 0, −Δt) and average. The 1st place used this as a standard part of the inference pipeline.

---

### Part 3: Amphibia-Specific Findings (2025 Validated)

**Summary of techniques from 2025 with direct Amphibia relevance:**

1. **Dedicated Amphibia+Insecta sub-model**: EfficientNet-B0 trained exclusively on non-bird species from XC (979 frog + 16k insect samples, min=1 sample/species). Ensembling added **+0.002–0.003 LB**. The key is species *diversity*, not sample count.

2. **Wider mel bins**: `n_mels=224, n_fft=4096` gave measurably better discrimination for narrow-frequency-range species. Frog calls live in 200–5000 Hz — fine frequency resolution in that band matters.

3. **Longer input windows**: The majority of the 5s→10s gain (+0.022 LB) was driven by non-bird species. Amphibia require ≥3 call repetitions to distinguish species; 5s is typically insufficient.

4. **Do NOT apply VAD denoising to `train_audio`**: 1st place confirmed this worsened results. The context around frog calls (ambient sound, other species) is part of what distinguishes species in the soundscape domain.

5. **Xeno-Canto Amphibia diversity** beats adding more samples of competition species. The 113 *extra* XC frog species taught the model general frog acoustic features.

6. **Family-level Insect labels (and by extension Amphibia sonotypes) map to species**. For 2026, the Insect sonotypes should be treated as species-level labels, not family aggregates. Treating them as multi-species families in training worsened 2025 results.

---

### Part 4: 2026-Specific Techniques Not Available in 2025

**Perch v2 Knowledge Distillation** — the most differentiating available technique:
- Perch v2 is a 1536-dim audio foundation model pre-trained on 200M+ bird recordings. In 2025, nothing like this existed.
- In 2026: frozen Perch embeddings + simple MLP/GRU head → LB 0.920+ with near-zero training effort.
- For our SED pipeline: distill Perch into our backbone using MSE on embeddings with **stop gradient through Perch** (hengck23). This smooths the loss landscape (acts as regularisation) and allows spectrogram augmentation during training.
- `perch_v2_no_dft.onnx` from `justinchuby/Perch-onnx` on HuggingFace — GPU-compatible, inference in 13min.

**Site/Time Priors**: available in 2026 via soundscape filename metadata. Salman's +0.006 gain from priors is free post-processing. Not applicable in 2025 (different soundscape structure).

**PerchV2 proxy species for uncovered classes**: the frog proxy code from yukiZ's 0.928 baseline maps Perch's known species logits to Perch-unknown species. Specific to 2026's 234-species taxonomy.

---

### Consolidated Roadmap to Hit Our Targets

#### Target: 0.89+ LB (Stage 1 only)

| Step | Change | Expected Impact | Source |
|---|---|---|---|
| 1 | Switch to **20s training windows** with proportional hop scaling | +0.015–0.020 | 2025 1st place ablation |
| 2 | Switch loss to **CE with sigmoid at inference** | +0.005–0.010 | 2025 1st place, 2026 Salman |
| 3 | **Waveform MixUp** at constant weight 0.5, normalize both waves by absmax, left-pad shorter clips | +0.005–0.010 | 2025/2026 confirmed |
| 4 | Increase **n_fft to 4096** (keep n_mels=256), adjust hop_length to maintain image dimensions | +0.003–0.008 | 2025 1st place mel tuning |
| 5 | Add labeled soundscapes as training data (we may already do this) | +0.005 | 2026 Salman confirmed |
| **Total** | | **+0.028–0.048** → ~0.884–0.904 | |

#### Target: 0.92+ LB (Stage 2 with pseudo-labeling)

| Step | Change | Expected Impact | Source |
|---|---|---|---|
| A | **1× pseudo-labeling iteration** (filter max_prob>0.5, zero <0.1, mix ratio 1.0) | +0.026 (0.872→0.898) | 2025 1st place exact ablation |
| B | **Self-distillation on train_audio** first (4–5 rounds) | +0.02–0.03 | 2025 5th place trajectory |
| C | **3–4 iterative pseudo-labeling** with power transform schedule | +0.015–0.030 | 2025 1st place (→0.930) |
| D | **Post-processing**: file-level scaling + temporal smoothing | +0.005–0.010 | 2025 2nd place (+0.01) |
| E | **Overlapping window TTA** at inference | +0.002–0.003 | 2025 1st place |
| F | **Backbone diversity** in ensemble: add eca_nfnet_l0 and EfficientNetV2-S | +0.005 | 2025 top-5 confirmed |
| **Total cumulative** | | →**0.92–0.95** range | |

---

### Key Negatives (What NOT to Do)

- **Do not remove/zero pseudo-labeled soundscapes without confidence filtering** — including noisy ones destroys the signal and crashed LB to 0.74 in the "LB stuck at 0.865" thread.
- **Do not use Beta-distributed MixUp weights** (e.g., alpha=0.4 Beta) — asymmetric blending near 0.0 or 1.0 obliterates the quieter sample. Use constant 0.5.
- **Do not apply waveform augmentations** (pitch shift, time stretch, denoising) — universally found to hurt or have no benefit. Spectrogram augmentations work; raw waveform augmentation beyond MixUp and gain does not.
- **Do not skip label filtering** before pseudo-labeling iterations — each iteration compounds error. The power transform or soft-threshold filter is essential for stable multi-iteration improvement.
- **Do not train for too many epochs** in Stage 1 — models become overconfident, hurting AUC. Salman: 20-25 epochs is the sweet spot with CE loss.

---

### Threads Read (This Crawl Session)
- [1st Place Writeup (2025)](https://www.kaggle.com/competitions/birdclef-2025/writeups/nikita-babych-1st-place-solution-multi-iterative-n) — Nikita Babych: complete ablation tables, exact pseudo-label MixUp recipe, power transform schedule, Stochastic Depth, mel parameters, dedicated Amphibia model
- [2nd Place Writeup (2025)](https://www.kaggle.com/competitions/birdclef-2025/writeups/volodymyr-vialactea-2nd-place-journey-down-the-rab) — Volodymyr + vialactea: XC pretraining (+0.03 LB boost), confidence filtering, file-level postprocessing code, ablation speedrun table
- [5th Place Writeup (2025)](https://www.kaggle.com/competitions/birdclef-2025/writeups/noir-5th-place-solution-self-distillation-is-all-y) — Team Noir: self-distillation on train_audio before soundscapes, pseudo-label mixing formula, complete LB trajectory table across 3 stages, GitHub training code available
- [Recipe to Public LB 0.872 (2025)](https://www.kaggle.com/competitions/birdclef-2025/discussion/573066) — Salman Ahmed: FocalBCE = sum of both, mel params impact 0.810→0.859, CAM analysis, ensemble of 4 models 0.872
- [What is your best single model LB score? (2026)](https://www.kaggle.com/competitions/birdclef-2026/discussion/683791) — 2026 community benchmark; 1st place 0.947+; Salman 0.921 single (10s CE waveform mixup); hengck23 0.896 CNN-only with temporal context
- [LB stuck at 0.865 (2026)](https://www.kaggle.com/competitions/birdclef-2026/discussion/691539) — Common failure modes: waveform MixUp without normalization, longer inputs without hop adjustment, pseudo-labeling with weak base model
- [Warping Perch v2 in PyTorch (2026)](https://www.kaggle.com/competitions/birdclef-2026/discussion/685318) — hengck23: ONNX wrapper, stop-gradient distillation, differentiable PyTorch version of Perch v2
