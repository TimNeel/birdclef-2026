# BirdCLEF+ 2026 — Concepts Explained

Short explanations of the ML concepts this project uses.

---

## Knowledge Distillation

**One-line summary**: A big, powerful model (the *teacher*) teaches a smaller, faster model (the *student*) to be smarter than it could become on its own.

### How it works

Normally, a model learns only from labelled data:

```
Audio → Student → prediction → compare to ground-truth label → update weights
```

With distillation, a second signal is added from the teacher:

```
Audio → Teacher (frozen) → embedding / soft output
Audio → Student           → embedding + prediction

Loss = task_loss(prediction, labels)
     + distill_weight × similarity_loss(student_output, teacher_output)
```

The student now has two teachers:
1. **The dataset labels** — what species are present
2. **The teacher model** — how a well-trained model *represents* audio internally

### nb17 specifically (Perch distillation)

- **Teacher**: Google Perch v2 — a large model trained on millions of expert-labelled bird recordings
- **Student**: HGNetV2-B0 — our fast, competition-sized model
- **What is transferred**: Perch's 1536-dim *embedding vectors* (not its class predictions)
- **Loss term**: `MSE(normalize(student_emb), normalize(perch_emb))`
- **Why normalize**: Normalising to unit length before MSE is equivalent to minimising cosine distance. It forces the student to match the *direction* of Perch's embedding, not just its scale.
- **Perch is frozen**: gradients never flow through it. It is pre-run once per file and results cached as `.npy`.
- **At inference**: only HGNetV2 runs. Perch is never called again. Distillation is a training-time-only technique. (The best submissions still run Perch, to blend in its prototype scores.)

### Analogy

Think of Perch as an expert ornithologist who has listened to millions of recordings. Rather than making HGNetV2 learn everything from scratch, we say: *"when you hear this recording, your internal representation should feel similar to what the expert thinks."* The expert never tells us the answer directly — it shares how it *thinks about* the audio.

### Why it helps

- Perch already recognises 203 of our 234 species; a public zero-shot Perch baseline scored about 0.825 on the leaderboard
- Its embedding space organises sounds so similar species are geometrically close together
- By pulling HGNetV2's feature space toward this organisation, HGNetV2 inherits Perch's acoustic understanding as a *prior*, then refines it with our labelled data

### Key config knob: `DISTILL_WEIGHT`

| Value | Model | Val AUROC |
|-------|-------|-----------|
| 0.0 | bird_v15: no distillation | 0.8416 |
| 0.1 | bird_v17: distillation nudges but doesn't dominate | **0.8424** |
| 0.2 | bird_v18 | 0.8139 |
| 1.0 with stop-gradient | bird_v19: distillation alone trains the backbone | 0.5927 |

0.1 also gave the best leaderboard score: public 0.87692, against 0.85670 without distillation.

---

## AUROC (Area Under the ROC Curve)

**One-line summary**: The probability that the model ranks a random positive example higher than a random negative example.

### The ROC curve

Plots two rates at every possible classification threshold:
- **Y-axis — True Positive Rate (Recall)**: of all actual positives, what fraction did you catch?
- **X-axis — False Positive Rate**: of all actual negatives, what fraction did you wrongly flag?

### Score interpretation

| Score | Meaning |
|-------|---------|
| 1.0 | Perfect — model always ranks a real positive above a negative |
| 0.5 | Random chance |
| < 0.5 | Worse than random |

### Why it's used in BirdCLEF

The competition cares about *ranking* (how well you separate present vs. absent species) rather than a single hard threshold. AUROC measures that directly and is threshold-agnostic, which matters when predicting probabilities for 234 species across thousands of 5-second windows.

---

## LSE (Log-Sum-Exp) Pooling

**One-line summary**: A "soft maximum" over time frames — finds where the bird is most active without being fooled by a single noisy spike.

### Formula

$$\text{LSE}(x_1, \ldots, x_T) = \frac{1}{r} \log\left(\frac{1}{T} \sum_{t=1}^{T} e^{r \cdot x_t}\right)$$

where $r$ is a temperature parameter (typically 10 in our code).

### Comparison

| Pooling | Behaviour |
|---------|-----------|
| **Mean** | Averages all frames equally — dilutes short calls |
| **Max** | Takes the loudest frame — sensitive to noise spikes |
| **LSE** | Soft maximum — heavily weights the highest frames, stays smooth |

As $r \to \infty$, LSE → max. As $r \to 0$, LSE → mean. At $r=10$ it's a well-calibrated soft max.

### Why it matters for BirdCLEF

A bird call might only occupy 1–2 seconds of a 5-second window. Mean pooling dilutes that signal across silent frames. LSE naturally finds and emphasises the active frames.

Forum data: Tawara ablation showed Linear 0.856 → AttnSED 0.863 → **LSEHead 0.884** (+0.028 over linear).

---

## ProtoSSM / ResidualSSM (yukiZ's 0.928 baseline)

**One-line summary**: A sequence model stacked on top of frozen Perch embeddings that classifies by comparing windows to learned *species prototypes*.

### The pipeline

```
Raw audio (5s window)
    ↓
Perch v2 (frozen) → 1536-dim embedding per window
    ↓
ProtoSSM  — learns prototype embeddings per species, classifies by similarity
    ↓
ResidualSSM — refines with a residual (skip-connection) SSM block
    ↓
MLP probe per species → probability
    ↓
Site/time priors (post-processing)
```

### What is an SSM?

A **State Space Model** is an alternative to Transformers for processing sequences. It is more memory-efficient and better at long sequences. Used here to process the sequence of 5s windows in a soundscape with temporal context rather than treating each window independently.

### Why it achieves 0.928

Perch already knows bird acoustics deeply. The SSM never needs to learn low-level audio features — it only needs to learn *which regions of Perch's embedding space* correspond to each species, a much simpler problem.

### Trade-off vs. nb17 distillation

| | Perch + ProtoSSM | nb17 KD |
|---|---|---|
| Perch at inference | ✅ Yes — runs on every window | ❌ No — trained away |
| Inference speed | Slow (Perch is large) | Fast (HGNetV2 only) |
| Ceiling | ~0.928+ | Lower, but faster |
| Kaggle time limit friendly | Borderline | Yes |

---

## Waveform MixUp

**One-line summary**: Blend two raw audio clips together before computing the mel spectrogram, with labels blended by the same ratio.

### How it works

```python
lam = Beta(alpha=1.0, alpha=1.0)   # random blend ratio, clamped to [0.5, 1.0]
mixed_wave = lam * wave1 + (1 - lam) * wave2
mixed_label = lam * label1 + (1 - lam) * label2
```

The mel is then computed from the mixed waveform — this is physically more realistic than blending two spectrograms because it correctly models how two sound sources overlap in air.

### Why waveform, not spectrogram?

Spectrogram MixUp blends pixel values of two images. Waveform MixUp blends the actual audio signals, which is how sounds actually co-occur in nature. Multiple top competitors (Salman Ahmed 0.921, Tawara 0.884) confirmed waveform is better.

---
