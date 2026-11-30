# Released checkpoints

Six weights-only checkpoints of the single-channel model (521,044 parameters), trained on the
SHHS-5463 training split with a randomly drawn central lead (C3-A2 or C4-A1, p = 0.5 per window)
and selected on official-validation C3-A2 macro-F1. `constant` = training-set constant scaling
(the proposed convention), `perrecording` = per-recording z-scoring; everything else is identical.

Scores are C4-A1 under the official scoring rules (leading/trailing wake trimmed, unscorable
epochs removed), read from the archived evaluations (`scores.json`), not recomputed here.

| checkpoint | seed | best epoch | val macro-F1 | val κ | test macro-F1 | test κ | test acc. | test N3-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `constant_seed42` | 42 | 29 | 82.52 | 0.8425 | 82.37 | 0.8394 | 88.41 | 85.64 |
| `constant_seed3407` | 3407 | 43 | 82.63 | 0.8419 | 82.16 | 0.8371 | 88.23 | 85.55 |
| `constant_seed2026` | 2026 | 28 | 82.69 | 0.8432 | 82.04 | 0.8358 | 88.14 | 85.55 |
| `perrecording_seed42` | 42 | 35 | 81.70 | 0.8291 | 81.26 | 0.8235 | 87.21 | 82.33 |
| `perrecording_seed3407` | 3407 | 43 | 81.86 | 0.8306 | 81.26 | 0.8228 | 87.14 | 82.30 |
| `perrecording_seed2026` | 2026 | 19 | 81.21 | 0.8218 | 80.86 | 0.8183 | 86.80 | 81.79 |
| **constant, mean** | | | 82.62 | 0.8425 | 82.19 | 0.8374 | 88.26 | 85.58 |
| **perrecording, mean** | | | 81.59 | 0.8271 | 81.13 | 0.8215 | 87.05 | 82.14 |

Each directory holds what the evaluators read:

- `best.pt`: `{"model": state_dict, "best_epoch", "source_checkpoint_sha256"}`; loads with
  `torch.load(..., weights_only=True)`. The optimiser state of the training checkpoint is not included.
- `eeg_train.yaml`, `eeg_model.yaml`: the frozen training and model configuration of the run.
- `metadata.json`: seed, environment, the SHA-256 of the original and the released checkpoint, and
  `split_identity_sha256`, which `src_sol/eeg_eval.py` checks against your rebuilt `split.csv`.
- `history.csv`: per-epoch training loss and validation metrics.

SHA-256 of the released `best.pt` files:

- `constant_seed42`: `f4fd3d508a57748e4d782593832bf30396837aee8b52249865819dbf52663ca9`
- `constant_seed3407`: `9365695b93267c9cbf1d015ec4edc11187bf91a18b7786f026c3219c86273097`
- `constant_seed2026`: `0660ca146b38a21640f8f5e3488f81d960e88a28245011a8ea98b8637cc8dca5`
- `perrecording_seed42`: `ed7a2bcc2c7b84103b2ce85b0c25a5f45852c9a80fc6167fffb77b77e5b2852a`
- `perrecording_seed3407`: `6acc87a8f83703854667ce7a130d653e297a47b31501e60f411624a591fae7ea`
- `perrecording_seed2026`: `fa4ce7861f6f24dfb359b263d3d731f582dae19784fb97be371e9838e5c4530f`
