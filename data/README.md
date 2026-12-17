# Data

Git doesn't track anything in this folder except this README. The competition audio and the caches built from it add up to about 120 GB. This file describes the layout the notebooks expect.

## `raw/`: competition data

Download the [BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026) data with the [Kaggle CLI](https://github.com/Kaggle/kaggle-api) (accept the competition rules on Kaggle first), then unzip it here:

```bash
kaggle competitions download -c birdclef-2026 -p data/raw
unzip data/raw/birdclef-2026.zip -d data/raw && rm data/raw/birdclef-2026.zip
```

```
raw/
├── train.csv                     # 35,549 focal recordings: species, secondary labels, location, rating
├── taxonomy.csv                  # the 234 target species and their class
├── train_audio/                  # the focal recordings (.ogg, 32 kHz), one folder per species (206 species)
├── train_soundscapes/            # 10,658 one-minute field recordings from the Pantanal, Brazil
├── train_soundscapes_labels.csv  # species heard in each 5-second segment, for 66 of the soundscapes (every row appears twice)
├── test_soundscapes/             # empty: Kaggle fills it when it runs a submission notebook
├── sample_submission.csv
└── recording_location.txt
```

The 234 species are 162 birds, 35 amphibians, 28 insects, 8 mammals and 1 reptile. 28 of them (25 insects and 3 amphibians) have no focal recordings and appear only in the labelled soundscapes.

## `processed/`: built by the notebooks

Each notebook builds the caches it needs on its first run and reuses them after that, so this folder fills up as the notebooks run.

| Path | Built by | Contents |
|---|---|---|
| `mels/` | [`01_audio_exploration`](../notebooks/02_stage1_supervised/01_audio_exploration.ipynb) | First log-mel cache, one `.npy` per recording |
| `mels_128mel_2048fft_512hop/` | [`02_training`](../notebooks/02_stage1_supervised/02_training.ipynb), then reused by most training notebooks | Main 128-bin log-mel cache: `train/` (per species) and `soundscape_segments/` (5-second soundscape segments). From [`13_training_waveform_mixup`](../notebooks/02_stage1_supervised/13_training_waveform_mixup.ipynb) on it also has `train_wav/`: decoded waveforms for waveform MixUp |
| `mels_256mel_2048fft_512hop/` | [`06_training_v5`](../notebooks/02_stage1_supervised/06_training_v5.ipynb), [`10_training_256mels`](../notebooks/02_stage1_supervised/10_training_256mels.ipynb) | 256-bin variant |
| `mels_192mel_4096fft_625hop/` | [`16_training_20s_192mels`](../notebooks/02_stage1_supervised/16_training_20s_192mels.ipynb) | 192-bin variant for 20-second windows |
| `mels_224mel_716hop/` | [`20_backbone_perch_distill`](../notebooks/02_stage1_supervised/20_backbone_perch_distill.ipynb), reused by [`21_head_training`](../notebooks/02_stage1_supervised/21_head_training.ipynb) | 224 × 224 mels for backbone distillation |
| `perch_onnx/` | Downloaded from Hugging Face ([`justinchuby/Perch-onnx`](https://huggingface.co/justinchuby/Perch-onnx)) by [`17_training_perch_distill`](../notebooks/02_stage1_supervised/17_training_perch_distill.ipynb) and later notebooks | Google's Perch v2 bird-sound model as ONNX (`perch_v2.onnx`, 390 MB) and its label list |
| `perch_embeddings/` | [`17_training_perch_distill`](../notebooks/02_stage1_supervised/17_training_perch_distill.ipynb) (`train_audio/`, `soundscape_segments/`), [`24_full_segment_cache`](../notebooks/02_stage1_supervised/24_full_segment_cache.ipynb) (`train_audio_segments/`) | Cached Perch embeddings: distillation targets and prototype inputs |
| `perch_features/` | The four [`03_perch`](../notebooks/03_perch/) notebooks | Perch features of the labelled soundscapes, MLP-probe out-of-fold predictions and base scores |
| `perch_soundscape_ranks.csv`, `perch_soundscape_eval.png` | [`22_perch_soundscape_inference`](../notebooks/02_stage1_supervised/22_perch_soundscape_inference.ipynb) | Zero-shot Perch scores on the labelled soundscapes |
| `perch_prototypes.npz`, `perch_soundscape_cosine.csv`, `perch_combined_scores.csv`, `perch_combined_eval.png` | [`23_perch_prototype_cosine`](../notebooks/02_stage1_supervised/23_perch_prototype_cosine.ipynb) | Per-species Perch prototypes and cosine-similarity scores |
| `pseudo_labels/` | [`01_generate_pseudo_labels`](../notebooks/04_pseudo_labeling/01_generate_pseudo_labels.ipynb) (`cache/`, `train_soundscapes_ensemble_a04.csv`), then the temporal-prior, smoothing and calibration notebooks in [`05_stage2_self_training`](../notebooks/05_stage2_self_training/) and [`01_exploration`](../notebooks/01_exploration/) | Pseudo-labels for all train soundscapes, plus the temporal priors and smoothed versions built on them |
| `temporal_smoothing_v2.json` | [`07_temporal_smoothing_v2`](../notebooks/01_exploration/07_temporal_smoothing_v2.ipynb) | Chosen temporal-smoothing parameters |
