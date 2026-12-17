# Models

Git doesn't track the checkpoints (about 6.5 GB). The notebooks save them here:

| File | Written by | Contents |
|---|---|---|
| `bird_v{N}_best.pt` | The training notebooks in [`02_stage1_supervised`](../notebooks/02_stage1_supervised/) and [`05_stage2_self_training`](../notebooks/05_stage2_self_training/) | Weights from the epoch with the best validation AUROC, plus `epoch`, `auroc`, `num_classes` and the `species_to_idx` mapping |
| `bird_v{N}_epoch{E}.pt` | Same | Snapshots taken during training |
| `bird_v{N}_val_summary.json` | [`11_training_fullsc_val`](../notebooks/02_stage1_supervised/11_training_fullsc_val.ipynb) and later | Validation summary: overall and per-class AUROC |
| `bird_ns1_*.pt` | [`05_noisy_student_iter1`](../notebooks/05_stage2_self_training/05_noisy_student_iter1.ipynb) | Noisy-student model trained on pseudo-labels |
| `stage2_pseudo_labels.pkl`, `iter2_pseudo_labels.pkl` | [`01_pseudo_label_stage2`](../notebooks/05_stage2_self_training/01_pseudo_label_stage2.ipynb), [`02_iteration2`](../notebooks/05_stage2_self_training/02_iteration2.ipynb) | Cached pseudo-labelled training examples |
| `perch_probes/` | [`02_train_mlp_probes`](../notebooks/03_perch/02_train_mlp_probes.ipynb) | Per-species MLP probes on top of Perch features |

The CNN in the best leaderboard submissions is `bird_v17_best.pt`, trained by [`17_training_perch_distill`](../notebooks/02_stage1_supervised/17_training_perch_distill.ipynb). Version numbers follow the [experiment log](../docs/experiment-log.md), not the notebook numbers: for example, [`13_training_waveform_mixup`](../notebooks/02_stage1_supervised/13_training_waveform_mixup.ipynb) trains `bird_v15`. A few checkpoint names collide; see [Checkpoint names](../docs/experiment-log.md#checkpoint-names).

Kaggle code competitions run submission notebooks offline, so on Kaggle the submission notebooks load their checkpoints from Kaggle datasets (for example `timneel/bird-v17-best`).
