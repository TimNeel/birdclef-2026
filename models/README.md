# Models

Git doesn't track the checkpoints (about 6.5 GB). The notebooks save them here:

| File | Written by | Contents |
|---|---|---|
| `bird_v{N}_best.pt` | The training notebooks in [`02_stage1_supervised`](../notebooks/02_stage1_supervised/) and [`04_stage2_self_training`](../notebooks/04_stage2_self_training/) | Weights from the epoch with the best validation AUROC, plus `epoch`, `auroc`, `num_classes` and the `species_to_idx` mapping |
| `bird_v{N}_epoch{E}.pt` | Same | Snapshots taken during training |
| `bird_v{N}_val_summary.json` | [`11_training_fullsc_val`](../notebooks/02_stage1_supervised/11_training_fullsc_val.ipynb) and later | Validation summary: overall and per-class AUROC |
| `bird_ns1_*.pt` | [`05_noisy_student_iter1`](../notebooks/04_stage2_self_training/05_noisy_student_iter1.ipynb) | Noisy-student model trained on pseudo-labels |
| `stage2_pseudo_labels.pkl`, `iter2_pseudo_labels.pkl` | [`01_pseudo_label_stage2`](../notebooks/04_stage2_self_training/01_pseudo_label_stage2.ipynb), [`02_iteration2`](../notebooks/04_stage2_self_training/02_iteration2.ipynb) | Cached pseudo-labelled training examples |

The CNN in the best leaderboard submissions is `bird_v17_best.pt`, trained by [`17_training_perch_distill`](../notebooks/02_stage1_supervised/17_training_perch_distill.ipynb). Version numbers follow the [experiment log](../docs/experiment-log.md), not the notebook numbers: for example, [`13_training_waveform_mixup`](../notebooks/02_stage1_supervised/13_training_waveform_mixup.ipynb) trains `bird_v15`. A few checkpoint names collide; see [Checkpoint names](../docs/experiment-log.md#checkpoint-names).

## Running the submission notebooks on Kaggle

Kaggle runs submission notebooks offline, so everything they load beyond the competition data has to be attached as a Kaggle dataset. The notebooks point to datasets under my username, `timneel`. To submit them yourself, upload each file below as a dataset of your own and change the username in the notebook's paths.

| Dataset | File | Built by | Used by |
|---|---|---|---|
| `bird-v17-best` (`birdclef-v17` in 07) | `models/bird_v17_best.pt` | [`17_training_perch_distill`](../notebooks/02_stage1_supervised/17_training_perch_distill.ipynb) | 07, 08, 09 |
| `perch-prototypes` | `data/processed/perch_prototypes.npz` | [`23_perch_prototype_cosine`](../notebooks/02_stage1_supervised/23_perch_prototype_cosine.ipynb) | 06, 07, 08, 09 |
| `birdclef-enrichment` | `data/processed/pseudo_labels/temporal_enrichment.npz` | [`03_temporal_prior`](../notebooks/04_stage2_self_training/03_temporal_prior.ipynb) | 08 |
| `birdclef-smoothing` | `data/processed/temporal_smoothing_v2.json` | [`07_temporal_smoothing_v2`](../notebooks/01_exploration/07_temporal_smoothing_v2.ipynb) | 09 |

Perch itself comes from the public dataset [`rishikeshjani/perch-onnx-for-birdclef-2026`](https://www.kaggle.com/datasets/rishikeshjani/perch-onnx-for-birdclef-2026), which you can attach as it is. The earlier submission notebooks, 01 to 05, load their CNN checkpoint the same way; the dataset path is in each notebook's configuration cell.
