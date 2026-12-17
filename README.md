# BirdCLEF+ 2026: recognising wildlife in Pantanal soundscapes

[![CI](https://github.com/TimNeel/birdclef-2026/actions/workflows/ci.yml/badge.svg)](https://github.com/TimNeel/birdclef-2026/actions/workflows/ci.yml)

My solution to [BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026), a Kaggle competition to recognise 234 species of birds, amphibians, insects, mammals and reptiles in one-minute field recordings from the Pantanal wetlands in Brazil, and the full story of how I got there.

**Final result: private ROC-AUC 0.91691 (public 0.90537), rank 2,424 of 4,095 teams.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/leaderboard-dark.png">
  <img alt="Step chart of the public leaderboard score of every submission from 8 to 30 April 2026. The best score rises from 0.824 for an EfficientNet-B0 baseline to 0.905, with the largest jumps from overlapping windows, Perch distillation and blending the CNN with Perch prototypes." src="docs/figures/leaderboard-light.png">
</picture>

## In short

- **The task:** for every 5-second window of the hidden test soundscapes, predict which of the 234 species are calling, scored by macro ROC-AUC. Predictions run in a Kaggle notebook: CPU only, no internet, at most 90 minutes.
- **The difficulty:** 98% of the 35,549 labelled training recordings are birds, but two-thirds of the labels in the soundscapes are amphibians, and 28 species have no training recordings at all. Of the 10,658 training soundscapes, only 66 are labelled.
- **The final pipeline:** a CNN that learned from Google's Perch v2 model, blended with Perch's own embedding similarity, then weighted by when and where each species usually calls.

```mermaid
flowchart LR
    A["Test soundscape,<br/>5-second windows"] --> B["HGNetV2-B0 CNN,<br/>distilled from Perch"]
    A --> C["Perch v2<br/>embedding"]
    C --> D["Cosine similarity to<br/>234 species prototypes"]
    B -->|"× 0.4"| E(("+"))
    D -->|"× 0.6"| E
    E --> F["× hour, month and<br/>site prior"]
    F --> G["Score for each<br/>species and window"]
```

- **What made the difference:** Perch v2, first as a teacher for my CNN and then on its own; blending two models that make different mistakes; and a validation set I could trust. Many published tricks did nothing for me (see [what didn't work](#what-didnt-work)).

The repository holds all [51 notebooks](notebooks/README.md), grouped by stage, a [shared package](src/birdclef/) with tests, and an [experiment log](docs/experiment-log.md) with every model and all 21 submissions.

## How I got there

The steps below follow the order I worked in. Model names (bird_v1 to bird_v21, bird_ns1) match the [experiment log](docs/experiment-log.md).

### 1. A first baseline (1–8 April): 0.824

I started by listening to recordings and comparing spectrogram settings; most of my models used a 128 × 312 log-mel image per 5-second clip. A first look at when and where species call came back later as the prior in step 7.

The baseline was an EfficientNet-B0 trained on crops of the training recordings and validated on the 739 labelled soundscape windows, the closest thing to the test data. It reached validation AUROC 0.7315, and 0.7901 with MixUp and secondary labels. An attention-based sound event detection (SED) head failed (0.5765): EfficientNet-B0 shrinks the 312 time frames to 10, too few to attend over.

Adding the labelled soundscapes to training (bird_v4) gave the 28 species without recordings their first examples, so validation moved to 14 held-out soundscape files (158 windows). The first submission needed its own inference notebook, since Kaggle runs predictions offline on CPUs. It scored **0.82365** public.

Notebooks: [`01_audio_exploration`](notebooks/02_stage1_supervised/01_audio_exploration.ipynb), [`02_mel_parameter_exploration`](notebooks/01_exploration/02_mel_parameter_exploration.ipynb), [`01_temporal_exploration`](notebooks/01_exploration/01_temporal_exploration.ipynb), [`02_training`](notebooks/02_stage1_supervised/02_training.ipynb), [`03_training_sed`](notebooks/02_stage1_supervised/03_training_sed.ipynb), [`04_training_with_soundscapes`](notebooks/02_stage1_supervised/04_training_with_soundscapes.ipynb), [`01_submission`](notebooks/06_submission/01_submission.ipynb)

### 2. A week of small changes (9–14 April): 0.851

With a baseline in place, I tried ideas from earlier BirdCLEF competitions:

- **Inference:** predicting on overlapping windows (a 2.5-second stride) and smoothing over neighbouring windows gained **+0.020** public (0.84358) without any retraining.
- **Weak labels:** a training recording's label says which species is in the file, not when it calls. Energy-weighted crops (bird_v7) and random crop offsets went after that during training. Then the model labelled every 5-second window of the training recordings, and fine-tuning on the confident windows (bird_v8) reached **0.85126**.
- **Bigger or different models:** EfficientNet-B3 with focal loss on every window (bird_v5), the BirdCLEF 2025 5th-place recipe (bird_v6), a second self-training round (bird_v9), SED heads on 10- and 20-second windows (bird_v10, bird_v11) and 256 mel bins (bird_v12) were all worse, or not comparable.

**The obstacle:** my validation couldn't tell me which changes were real. Its scores ran about 0.10 above the leaderboard, and it ranked bird_v8 below bird_v4 (0.9305 against 0.9438) when the leaderboard put it 0.010 above. Of the eight models I trained that week, only bird_v8 moved the leaderboard.

Notebooks: [`02_submission`](notebooks/06_submission/02_submission.ipynb), [`05_training_all_windows`](notebooks/02_stage1_supervised/05_training_all_windows.ipynb), [`06_training_v5`](notebooks/02_stage1_supervised/06_training_v5.ipynb), [`07_training_energy_windows`](notebooks/02_stage1_supervised/07_training_energy_windows.ipynb), [`08_random_offset_crop`](notebooks/02_stage1_supervised/08_random_offset_crop.ipynb), [`01_pseudo_label_stage2`](notebooks/05_stage2_self_training/01_pseudo_label_stage2.ipynb), [`02_iteration2`](notebooks/05_stage2_self_training/02_iteration2.ipynb), [`09_sed_stage1`](notebooks/02_stage1_supervised/09_sed_stage1.ipynb), [`10_training_256mels`](notebooks/02_stage1_supervised/10_training_256mels.ipynb), [`03_submission`](notebooks/06_submission/03_submission.ipynb)

### 3. Stepping back (15 April)

At 0.851 I was far behind a public Perch-based notebook at 0.928, so I went through the forum and the strongest public notebooks and compared them with my pipeline. The gap was structural, not a matter of tuning:

1. **Validation:** 158 windows from 14 files couldn't rank models.
2. **Backbone:** most strong entries used HGNetV2-B0, not EfficientNet.
3. **Head:** log-sum-exp (LSE) pooling beat average pooling + linear in published comparisons.
4. **Perch:** Google's pretrained bird-sound model was behind most top scores, and I wasn't using it.
5. **Post-processing:** I wasn't using the site and time priors others reported as free gains.

The forum also pointed out that the soundscape labels file lists every window twice: 1,478 rows, 739 windows. My plan was to fix validation first, then the backbone and head, then bring in Perch.

### 4. Validation I could trust, and a stronger CNN (15–17 April): 0.857

- **A new validation split** (bird_v13): only the 9 soundscape files needed to cover the 28 species without recordings stay in training, and the other 57 files (631 windows) are held out. Local scores fell from 0.94 to 0.82, but now sat within 0.016 of the leaderboard.
- **HGNetV2-B0 with an LSE head** (bird_v14): +0.002 locally but −0.006 public, where the forum had reported gains of up to 0.03.
- **Waveform MixUp** (mixing raw audio before the spectrogram), stronger oversampling of rare species and a one-cycle learning-rate schedule on top (bird_v15): validation 0.8416 and public **0.85670**, the first CNN to beat the self-trained bird_v8.
- **Focal loss** (bird_v16) collapsed validation to 0.6540. A notebook for 20-second windows and 192 mel bins, suggested on the forum for frog and insect calls, never got a recorded run.

Notebooks: [`11_training_fullsc_val`](notebooks/02_stage1_supervised/11_training_fullsc_val.ipynb), [`12_training_hgnetv2_lse`](notebooks/02_stage1_supervised/12_training_hgnetv2_lse.ipynb), [`13_training_waveform_mixup`](notebooks/02_stage1_supervised/13_training_waveform_mixup.ipynb), [`14_training_focal_loss`](notebooks/02_stage1_supervised/14_training_focal_loss.ipynb), [`16_training_20s_192mels`](notebooks/02_stage1_supervised/16_training_20s_192mels.ipynb), [`04_submission`](notebooks/06_submission/04_submission.ipynb)

### 5. Learning from Perch (20–23 April): 0.877

[Perch v2](https://github.com/google-research/perch) is Google's pretrained bird-sound model. It turns 5 seconds of audio into a 1536-dimensional embedding and has its own classes for 203 of the 234 species. I first used it as a teacher: cache its embeddings for every training recording, and add a loss that pulls my CNN's embedding toward Perch's. The CNN learns from Perch but stays small and fast at prediction time. The [pipeline explainer](docs/pipeline-explainer.md) walks through it.

- With the distillation loss at weight 0.1 (bird_v17), validation barely moved (0.8424 against 0.8416), but the public score jumped **+0.020** to 0.87692.
- Everything that leaned harder on Perch did worse: weight 0.2 (bird_v18, 0.8139); stop-gradient distillation from a public notebook, where only the distillation loss trains the backbone (bird_v19, 0.5927); and a backbone trained on the distillation loss alone (bird_v20, cosine similarity 0.83 with Perch after 80 epochs) with a new head on top (bird_v21, 0.6762).

After four attempts to copy Perch into my own network, the obvious question was how well Perch does on its own.

Notebooks: [`17_training_perch_distill`](notebooks/02_stage1_supervised/17_training_perch_distill.ipynb), [`18_training_perch_distill_w02`](notebooks/02_stage1_supervised/18_training_perch_distill_w02.ipynb), [`19_training_stopgrad_distill`](notebooks/02_stage1_supervised/19_training_stopgrad_distill.ipynb), [`20_backbone_perch_distill`](notebooks/02_stage1_supervised/20_backbone_perch_distill.ipynb), [`21_head_training`](notebooks/02_stage1_supervised/21_head_training.ipynb), [`05_submission`](notebooks/06_submission/05_submission.ipynb)

### 6. Perch on its own, then the blend (23–24 April): 0.904

- **Zero-shot:** Perch's own class scores, with no training at all, already separated most species in the labelled windows: median per-species AUROC 0.953.
- **Prototypes:** average the Perch embeddings of each species' recordings into a prototype, then score each window by its cosine similarity to every prototype. This works for any species with examples, including those Perch has no class for; the 28 species without recordings got prototypes from the labelled soundscape windows. On the 47 species with recordings it scored 0.880 locally, against 0.870 for zero-shot. Submitted alone, it scored **0.88296** public, better than any CNN I had trained.
- **The blend:** 0.4 × the v17 CNN + 0.6 × prototype similarity, with the weight taken from a sweep on the labelled windows, scored **0.90353**: +0.021 over the better of the two on its own.

Notebooks: [`22_perch_soundscape_inference`](notebooks/02_stage1_supervised/22_perch_soundscape_inference.ipynb), [`03_perch_localisation`](notebooks/01_exploration/03_perch_localisation.ipynb), [`23_perch_prototype_cosine`](notebooks/02_stage1_supervised/23_perch_prototype_cosine.ipynb), [`24_full_segment_cache`](notebooks/02_stage1_supervised/24_full_segment_cache.ipynb), [`06_submission_perch_cosine`](notebooks/06_submission/06_submission_perch_cosine.ipynb), [`04_ensemble_alpha_exploration`](notebooks/01_exploration/04_ensemble_alpha_exploration.ipynb), [`07_submission_ensemble`](notebooks/06_submission/07_submission_ensemble.ipynb)

### 7. Learning from the unlabelled soundscapes (24–28 April): 0.905

Only 66 of the 10,658 training soundscapes are labelled. I used the blend as a teacher and scored every window of all of them: 127,896 windows of pseudo-labels.

- **A time and place prior:** from the pseudo-labels, how active each species is at each hour, month and site, relative to its average. Multiplying the blend's scores by these factors, softened, gave the best submission: public **0.90537**, private **0.91691**. The first version crashed on Kaggle's hidden test set, and an hour-and-site version scored 0.90431.
- **Smoothing over time:** my first two attempts didn't help; the second lowered local AUROC by 0.001. Filling only the dips between confident detections ("valley-fill") gained 0.0025 locally and scored 0.90419 public without the prior. I never submitted it together with the prior.

Notebooks: [`01_generate_pseudo_labels`](notebooks/04_pseudo_labeling/01_generate_pseudo_labels.ipynb), [`05_temporal_exploration_on_pseudo_labels`](notebooks/01_exploration/05_temporal_exploration_on_pseudo_labels.ipynb), [`03_temporal_prior`](notebooks/05_stage2_self_training/03_temporal_prior.ipynb), [`08_submission_ensemble_prior`](notebooks/06_submission/08_submission_ensemble_prior.ipynb), [`06_temporal_smoothing`](notebooks/01_exploration/06_temporal_smoothing.ipynb), [`04_temporal_smoothing`](notebooks/05_stage2_self_training/04_temporal_smoothing.ipynb), [`07_temporal_smoothing_v2`](notebooks/01_exploration/07_temporal_smoothing_v2.ipynb), [`09_submission_valley_fill`](notebooks/06_submission/09_submission_valley_fill.ipynb)

### 8. Self-training and a last attempt (28–30 April)

- **Noisy student** (bird_ns1), following the BirdCLEF 2025 winner: a v17-style model trained with every example mixed 50/50 with a pseudo-labelled soundscape window. Validation jumped from 0.8424 to 0.8838, but in the blend the public score fell from 0.90537 to 0.88560, and re-tuning the blend weight for it made things worse (0.87590). A likely reason is leakage: the pseudo-labels came from a blend whose prototypes for the 28 species without recordings were built from the labelled windows, which are also my validation windows.
- **Per-species probes on Perch:** a reimplementation of yukiZ's public 0.928 notebook, which adds a small MLP per species on top of Perch embeddings and prototype scores. Out-of-fold AUROC rose from 0.927 to 0.936, but on 30 April Kaggle rejected the submission file as wrongly formatted. That was my last submission.

Notebooks: [`05_noisy_student_iter1`](notebooks/05_stage2_self_training/05_noisy_student_iter1.ipynb), [`06_alpha_calibration`](notebooks/05_stage2_self_training/06_alpha_calibration.ipynb), the four [`03_perch`](notebooks/03_perch/) notebooks, [`10_submission_perch_probes`](notebooks/06_submission/10_submission_perch_probes.ipynb)

## What didn't work

| Idea | Model | Result |
|---|---|---|
| SED head on 5-second clips | bird_v3 | Val 0.5765, against 0.7901 without it: EfficientNet-B0 leaves only 10 time steps |
| EfficientNet-B3 on every window, with focal loss | bird_v5 | Val 0.7113, against 0.9438 for bird_v4 |
| The BirdCLEF 2025 5th-place recipe | bird_v6 | Val 0.4937, best at the first epoch |
| A second self-training round | bird_v9 | Val 0.9068, against 0.9305 for the first round |
| 256 mel bins instead of 128 | bird_v12 | Public 0.83027, against 0.84119 for bird_v4 |
| HGNetV2-B0 with an LSE head, on its own | bird_v14 | Public 0.83051, against 0.83685, despite +0.002 locally |
| Focal loss | bird_v16 | Val 0.6540, against 0.8416 |
| Stronger, stop-gradient or backbone-only distillation | bird_v18 to v21 | Val 0.8139, 0.5927 and 0.6762, against 0.8424 for bird_v17 |
| Prototypes from every window of each recording instead of the first | | 0.880 against 0.879 locally |
| Noisy student | bird_ns1 | Public 0.88560 in the blend, against 0.90537, despite +0.041 locally |
| Smoothing sized by each species' autocorrelation | | −0.001 locally |

## Lessons

1. **Build validation you can trust before anything else.** For a week I tuned against 158 windows that couldn't rank models. Even the larger split had limits: it preferred bird_v14, which lost on the leaderboard, and it rewarded bird_ns1, probably for leakage.
2. **Start from the strongest pretrained model.** Perch prototypes, with no training, beat three weeks of CNN work. Next time I'd start from a pretrained model's embeddings and train only what it can't do.
3. **Read the forum and public notebooks early.** The 15 April review set the direction for everything that worked afterwards; I'd do it in the first days.
4. **Test published tricks one at a time.** An HGNetV2 backbone with an LSE head, 256 mel bins and stop-gradient distillation had all worked for others and did nothing, or harm, here.
5. **Blend models that differ.** The CNN + Perch blend gained 0.021 over the better of the two, as much as any single change to the CNN.
6. **Check the submission file before the last day.** My final experiment never got a score because of its file format.

## Repository

```
├── notebooks/                    51 notebooks, grouped by stage (index in notebooks/README.md)
│   ├── 01_exploration/           data and post-processing analysis
│   ├── 02_stage1_supervised/     CNN training and Perch experiments
│   ├── 03_perch/                 reimplementation of a public Perch baseline
│   ├── 04_pseudo_labeling/       pseudo-labels for the unlabelled soundscapes
│   ├── 05_stage2_self_training/  self-training, priors and smoothing
│   └── 06_submission/            Kaggle inference notebooks
├── src/birdclef/                 shared code: audio, datasets, models, Perch, metrics
├── tests/                        unit tests for src/birdclef
├── docs/                         experiment log, explainers and the chart above
├── data/                         competition data and caches, not in git (see data/README.md)
└── models/                       checkpoints, not in git (see models/README.md)
```

The notebooks are kept as they ran, with outputs cleared. Each starts with its goal, what it builds on and its result, and the [notebook index](notebooks/README.md) lists them all with their scores. The two behind the final pipeline, 17 (the CNN) and 23 (the prototypes), use the shared package; the others keep their code inline.

- [Experiment log](docs/experiment-log.md): every model and submission, with validation and leaderboard scores.
- [How bird_v17 learns from Perch](docs/pipeline-explainer.md): a visual walk through the distillation notebook.
- [Concepts](docs/concepts.md): short explanations of the techniques used.

## Running it

Requires Python 3.12 or later.

```bash
git clone https://github.com/TimNeel/birdclef-2026.git
cd birdclef-2026
python -m venv .venv && source .venv/bin/activate
pip install -e ".[notebooks,dev]"
pytest
```

Download the competition data as described in [`data/README.md`](data/README.md), then open each notebook with its own folder as the working directory: paths such as `../../data/raw` are relative to it. The training notebooks use a CUDA GPU or Apple's MPS when available, and the `06_submission` notebooks are written for Kaggle's offline runtime. To redraw the chart, run `python docs/figures/plot_leaderboard.py`.

## Credits

This work builds on public work by others, listed with links in the [experiment log](docs/experiment-log.md#sources):

- **Perch v2** by Google Research, used through ONNX exports shared by justinchuby (Hugging Face) and rishikeshjani (Kaggle).
- **yukiZ** (Perch + ProtoSSM baseline), **hengck23** (stop-gradient distillation) and **Tawara** (HGNetV2-B0 baseline), from their public Kaggle notebooks.
- **Nikita Babych** (BirdCLEF 2025 1st place: noisy student) and the **NOIR team** (BirdCLEF 2025 5th place).

## License

The code is released under the [MIT License](LICENSE). The competition data isn't included; it is covered by the competition's rules.
