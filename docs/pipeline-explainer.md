# How bird_v17 learns from Perch

> A visual walk through [`17_training_perch_distill`](../notebooks/02_stage1_supervised/17_training_perch_distill.ipynb), the notebook that trains bird_v17, the CNN in the best submissions. The model and the loss are in [`src/birdclef/models.py`](../src/birdclef/models.py).

---

## The Big Picture: Two Phases

```mermaid
flowchart LR
    subgraph PHASE1["Phase 1 — Run Once (Pre-computation)"]
        A[("🎵 Audio files\n35,549 .ogg files")] --> B["Perch v2\n(Google's expert model)"]
        B --> C[("💾 Cached embeddings\n.npy files on disk\none per audio file")]
    end

    subgraph PHASE2["Phase 2 — Training (30 epochs)"]
        D[("💾 Cached embeddings")] --> F
        E[("🎵 Audio files")] --> F["Training loop\nHGNetV2-B0\n(our model)"]
        F --> G["bird_v17_best.pt\n(saved checkpoint)"]
    end

    PHASE1 --> PHASE2
```

**Why two phases?** Perch is slow (about 2–5 hours on a CPU for all files). By caching its output once, training can reuse those cached numbers every epoch without re-running Perch.

---

## Phase 1 in Detail — What is Perch doing?

Perch is Google's bird audio model, trained on millions of expert-labelled recordings. It listens to 5 seconds of audio and produces a **1536-dimensional embedding** — a list of 1536 numbers that encode "what does this audio sound like?".

```
5 seconds of audio (160,000 samples)
           │
           ▼
    ┌─────────────┐
    │   Perch v2  │  ← Google's model, frozen, never learns
    │   (ONNX)    │
    └─────────────┘
           │
           ▼
  [0.23, -1.1, 0.87, ..., 0.44]
   ←────── 1536 numbers ──────►
   
   saved as: perch_embeddings/train_audio/ashgre1/XC12345.npy
```

We do this for all 35,549 training audio files. Perch understands 203 of our 234 species from its own training. Think of it as a very knowledgeable expert whose "opinion" (the embedding) we want our model to learn from.

---

## What Does "B" Mean in Tensor Shapes?

Throughout this document you'll see shapes like `[B × 234]` or `[B × 1536]`. **B is the batch size** — the number of audio clips processed together in one forward pass (32 locally, 64 on Kaggle).

Processing in batches is more efficient than one clip at a time because the GPU can do all 32 in parallel. After training is done, the batch dimension disappears — at inference you can run one clip at a time if you want.

```
[B × 234]  =  [32 clips × 234 species]  =  a grid of 32 rows, 234 columns
                                            each cell = probability of that species
                                            in that clip
```

---

## What is a 3 × 128 × 312 Image?

Before audio is fed to the model it is converted to a **mel spectrogram** — a visual picture of sound. The three numbers describe its shape:

```
     3  ← channels (like RGB in a photo — but here all 3 are identical copies
     │    of the same grayscale spectrogram, needed because HGNetV2 was
     │    pretrained on colour photos and expects 3 channels)
     │
   128  ← frequency bins (height of the image)
     │    mel scale: 128 frequency "buckets" from low to high pitch
     │
   312  ← time frames (width of the image)
            5 seconds ÷ hop_length of 512 samples ≈ 312 time steps
```

So visually:

```
high freq  ┌──────────────────────────────────────────┐
           │  ░░░░▒▒▒▒░░░░░░▒▒▒▒▒░░░░░░░░░░░░░░░░░░  │
           │  ░░▒▒▒▒▒▒▒░░░▒▒▒▒▒▒▒░░░▒▒░░░░░░░░░░░░  │
           │  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  │
 low freq  └──────────────────────────────────────────┘
            ←──────────── 5 seconds ─────────────────►

  Bright patches = loud frequencies at that moment in time
  (this is what a bird call looks like)
```

---

## Phase 2 in Detail — The Training Loop

Each training step looks like this:

```
  💾 Cached Perch emb                                                     
  (loaded from .npy,                                                      
   pre-computed in Phase 1)                                               
         │                                                                
         │  [B × 1536]  perch_emb  ◄── this comes from DISK, not the model
         │                                                                
┌────────┼────────────────────────────────────────────────────────────────┐
│        │  ONE BATCH (32 audio clips)                                    │
│        │                                                                │
│  Audio clip  ──►  Mel spectrogram  ──►  [3 × 128 × 312 image]          │
│                                                 │                       │
│                                                 ▼                       │
│                                        ┌──────────────┐                │
│                                        │  HGNetV2-B0  │  ← our model   │
│                                        │  (backbone)  │    learns!     │
│                                        └──────────────┘                │
│                                          │           │                  │
│                                          ▼           ▼                  │
│                                     LSE pooling    GAP pooling          │
│                                          │           │                  │
│                                          ▼           ▼                  │
│                                     [B × 234]    [B × 1536]            │
│                                     logits       student_emb            │
│                                          │           │   ▲              │
│                              ┌───────────┘           │   │ compare      │
│                              ▼                       ▼   │              │
│                         BCE Loss                  MSE Loss ◄────────────┼── perch_emb (from cache above)
│                    (are we predicting          (how far is              │
│                     the right species?)       student from Perch?)      │
│                              │                       │                  │
│                              └──────────┬────────────┘                  │
│                                         ▼                               │
│                              total loss = BCE + 0.1 × MSE               │
│                                         │                               │
│                                   backprop + update weights             │
│                                   (only HGNetV2 changes —               │
│                                    Perch cache never changes)           │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## The Two Loss Terms Explained

### Loss 1 — BCE (Binary Cross-Entropy): "Did you predict the right species?"

```
Prediction:  [0.9,  0.1,  0.05, 0.8, ...]   ← our model's sigmoid outputs
True label:  [1.0,  0.0,  0.0,  1.0, ...]   ← ground truth from train.csv

BCE penalises the gap between these two vectors.
High score = confident and correct.
Low score  = wrong or uncertain.
```

### Loss 2 — Distillation MSE: "Do your internal features match Perch's?"

```
student_emb:  [0.23, -1.1, 0.87, ..., 0.44]   ← our model's internal features (1536 numbers)
perch_emb:    [0.21, -0.9, 0.91, ..., 0.41]   ← Perch's cached answer (loaded from .npy)

Both are L2-normalised first (scaled to length 1.0), then we measure distance.
This stops our model gaming the loss by just making big numbers.

MSE penalises the difference. This nudges our model to "think like Perch" internally,
even though our model is much smaller and faster.
```

### Combined:

$$\text{Total Loss} = \underbrace{\text{BCE}(\text{logits}, \text{labels})}_{\text{"predict species correctly"}} + 0.1 \times \underbrace{\text{MSE}(\hat{e}_{student}, \hat{e}_{perch})}_{\text{"think like Perch internally"}}$$

The `0.1` weight means distillation is a gentle nudge — 10× weaker than classification. Doubling it to 0.2 (bird_v18) lowered validation AUROC from 0.8424 to 0.8139.

---

## Model Architecture: HGNetV2-B0 with Two Heads

```
Input mel spectrogram
[batch × 3 × 128 × 312]
         │
         ▼
┌─────────────────────────────────────────────┐
│           HGNetV2-B0 Backbone               │
│   (pretrained on ImageNet, fine-tuned)       │
│                                             │
│   128×312 → 32×78 → 16×39 → 8×20 → 4×10    │
│   (series of convolutions, reducing size)   │
└─────────────────────────────────────────────┘
         │
         │  feature map [batch × 2048 × 4 × 10]
         │  (grid of rich audio features)
         │
    ┌────┴────┐
    │         │
    ▼         ▼
  LSE         GAP
 pooling    pooling
    │         │
    │         │  (average all spatial positions)
    │         │
    ▼         ▼
 Linear     Linear
 (234)      (1536)
    │         │
    ▼         ▼
 logits    student_emb
[B×234]    [B×1536]
    │         │
    ▼         ▼
  BCE       MSE vs
  loss    Perch emb
```

**What is pooling?** After the backbone, we have a feature map — a grid of numbers that describes different parts of the spectrogram (different frequency ranges, different moments in time). "Pooling" collapses this whole grid down to a single vector. We need to do this before we can make a prediction.

**GAP — Global Average Pool**
```
Feature map (grid):          GAP result (one number per channel):

  3   5   2   4               average = (3+5+2+4+1+6+3+5) / 8 = 3.6
  1   6   3   5         ──►   [3.6, ...]

Every cell gets equal weight. Good for describing the whole clip overall.
Matches how Perch works — it also averages across time.
```

**LSE — LogSumExp Pool**
```
Feature map (grid):          LSE result:

  3   5   2   4               dominated by the peak (6)
  1   6   3   5         ──►   [≈5.8, ...]

Larger values dominate. Good for detecting brief, loud calls —
even if a bird only calls for 0.2 seconds out of 5, LSE will catch it.
```

In plain terms: **GAP asks "what's typical across the whole clip?"** while **LSE asks "what's the loudest/most prominent thing that happened?"** Using LSE for classification and GAP for matching Perch gives us the best of both worlds.

---

## What is MixUp?

Before the mel spectrogram is fed to the model, two audio clips are blended:

```
Audio clip A:  ██████████████████  (a Keel-billed Toucan)
Audio clip B:  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓  (a Jabiru Stork)

Mixed audio:   ████▓███▓███▓█▓███  (70% A + 30% B)
Mixed label:   [0.7 × label_A + 0.3 × label_B]
Mixed Perch:   [0.7 × perch_A + 0.3 × perch_B]   ← consistent!
```

This forces the model to be robust — it must handle overlapping bird calls, which is exactly what happens in real soundscapes.

---

## What Happens at Inference (Submission)?

```
Test soundscape (5-second window)
         │
         ▼
  Mel spectrogram
         │
         ▼
  HGNetV2-B0 backbone
         │
         ├── LSE head ──► logits ──► sigmoid ──► [0.0–1.0 per species]
         │
         └── (distillation head discarded — not needed)
```

Perch is **never called at inference time**. The student (HGNetV2) has already learned from Perch during training. The submission only uses the fast, small HGNetV2 model.

That is how v17 was submitted on its own ([`05_submission`](../notebooks/06_submission/05_submission.ipynb)). The best submissions run Perch at inference as well, to blend v17's scores with Perch prototype scores (see the [experiment log](experiment-log.md#ensembles-and-post-processing)).

---

## Summary: Why Does This Work?

| Component | Role |
|-----------|------|
| **Perch embeddings (cached)** | Rich acoustic knowledge from millions of labelled recordings — acts as a wise teacher |
| **MSE distillation loss** | Forces our model's internal representations to match the teacher, even for species with few training examples |
| **BCE loss** | Keeps the model focused on the actual classification task |
| **MixUp** | Teaches robustness to overlapping calls |
| **SpecAugment** | Teaches robustness to missing frequency/time bands |
| **LSE pooling** | Sensitive to brief, localised bird calls |
| **Frozen teacher** | Perch never changes: its embeddings are computed once and cached. Only HGNetV2 learns |

---

## Result

| Model | Distillation weight | Val AUROC | Public | Private |
|-------|---------------------|-----------|--------|---------|
| bird_v15 | none | 0.8416 | 0.85670 | 0.86838 |
| **bird_v17** | 0.1 | **0.8424** | **0.87692** | **0.88355** |
| bird_v18 | 0.2 | 0.8139 | — | — |

Validation AUROC peaked at epoch 19. The distillation loss stayed tiny next to BCE (about 0.0009), and validation AUROC barely moved, yet v17 scored 0.020 higher than v15 on the public leaderboard. A stronger weight (v18) did worse. v17 is the CNN in every top submission; the [experiment log](experiment-log.md) has the full history.
