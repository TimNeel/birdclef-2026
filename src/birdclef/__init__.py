"""Reusable code from the BirdCLEF+ 2026 solution.

- `birdclef.audio`: log-mel features for 5 s windows of 32 kHz audio
- `birdclef.data`: label parsing and the training and validation datasets
- `birdclef.models`: HGNetV2-B0 with an LSE head and a Perch distillation branch
- `birdclef.metrics`: macro ROC-AUC, the competition metric
- `birdclef.perch`: the Perch v2 embedder and species prototypes
"""
