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
├── train_soundscapes_labels.csv  # species heard in each 5-second segment, for 66 of the soundscapes
├── test_soundscapes/             # empty: Kaggle fills it when it runs a submission notebook
├── sample_submission.csv
└── recording_location.txt
```

The 234 species are 162 birds, 35 amphibians, 28 insects, 8 mammals and 1 reptile. 28 of them (25 insects and 3 amphibians) have no focal recordings and appear only in the labelled soundscapes.

## `processed/`: built by the notebooks

Each notebook builds the caches it needs on its first run and reuses them after that, so this folder fills up as the notebooks run.

| Path | Built by | Contents |
|---|---|---|
| `mels/` | `stage1/01_audio_exploration` | First log-mel cache, one `.npy` per recording |
| `mels_128mel_2048fft_512hop/` | `stage1/02_training`, then reused by most training notebooks | Main 128-bin log-mel cache: `train/` (per species) and `soundscape_segments/` (5-second soundscape segments). From `stage1/13` on it also has `train_wav/`: decoded waveforms for waveform MixUp |
| `mels_256mel_2048fft_512hop/` | `stage1/06_training_v5`, `stage1/10_training_256mels` | 256-bin variant |
| `mels_192mel_4096fft_625hop/` | `stage1/16_training_20s_192mels` | 192-bin variant for 20-second windows |
| `mels_224mel_716hop/` | `stage1/20_backbone_perch_distill`, reused by `stage1/21` | 224 × 224 mels for backbone distillation |
| `perch_onnx/` | Downloaded from Hugging Face ([`justinchuby/Perch-onnx`](https://huggingface.co/justinchuby/Perch-onnx)) by `stage1/17` and later | Google's Perch v2 bird-sound model as ONNX (`perch_v2.onnx`, 390 MB) and its label list |
| `perch_embeddings/` | `stage1/17_training_perch_distill` (`train_audio/`, `soundscape_segments/`), `stage1/24_full_segment_cache` (`train_audio_segments/`) | Cached Perch embeddings: distillation targets and prototype inputs |
| `perch_features/` | `perch/01`–`perch/04` | Perch features of the labelled soundscapes, MLP-probe out-of-fold predictions and base scores |
| `perch_soundscape_ranks.csv`, `perch_soundscape_eval.png` | `stage1/22_perch_soundscape_inference` | Zero-shot Perch scores on the labelled soundscapes |
| `perch_prototypes.npz`, `perch_soundscape_cosine.csv`, `perch_combined_scores.csv`, `perch_combined_eval.png` | `stage1/23_perch_prototype_cosine` | Per-species Perch prototypes and cosine-similarity scores |
| `pseudo_labels/` | `pseudo_labeling/01` (`cache/`, `train_soundscapes_ensemble_a04.csv`), then `stage2/03`, `stage2/04`, `stage2/06`, `exploration/05` and `exploration/06` | Pseudo-labels for all train soundscapes, plus the temporal priors and smoothed versions built on them |
| `temporal_smoothing_v2.json` | `exploration/07_temporal_smoothing_v2` | Chosen temporal-smoothing parameters |
