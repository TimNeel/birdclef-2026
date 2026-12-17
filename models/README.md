# Models

Git doesn't track the checkpoints (about 6.5 GB). The notebooks save them here:

| File | Written by | Contents |
|---|---|---|
| `bird_v{N}_best.pt` | The stage 1 and stage 2 training notebooks | Weights from the epoch with the best validation AUROC, plus `epoch`, `auroc`, `num_classes` and the `species_to_idx` mapping |
| `bird_v{N}_epoch{E}.pt` | Same | Snapshots taken during training |
| `bird_v{N}_val_summary.json` | `stage1/11` and later | Validation summary: overall and per-class AUROC |
| `bird_ns1_*.pt` | `stage2/05_noisy_student_iter1` | Noisy-student model trained on pseudo-labels |
| `stage2_pseudo_labels.pkl`, `iter2_pseudo_labels.pkl` | `stage2/01`, `stage2/02` | Cached pseudo-labelled training examples |
| `perch_probes/` | `perch/02_train_mlp_probes` | Per-species MLP probes on top of Perch features |

The CNN in the best leaderboard submissions is `bird_v17_best.pt`, trained by `stage1/17_training_perch_distill`. Version numbers follow the experiment log, not the notebook numbers: for example, `stage1/13` trains `bird_v15`.

Kaggle code competitions run submission notebooks offline, so on Kaggle the submission notebooks load their checkpoints from Kaggle datasets (for example `timneel/bird-v17-best`).
