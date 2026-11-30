# WSFNet: amplitude-preserving single-channel EEG sleep staging

Code, configurations and trained weights for *WSFNet: Amplitude-Preserving Single-Channel EEG
Sleep Staging with a Compact Waveform–Spectral Network*.

WSFNet scales its input with constants estimated once on the training set, so amplitude
differences between recordings reach the network. A compact encoder adds per-second waveform
tokens to per-second log-spectra before intra-epoch attention, a two-layer BiGRU reads a
200-epoch context window, and the model has 521,044 parameters (471,151 at inference). On the
official SHHS-5463 split it reaches macro-F1 82.19, κ 0.8374 and accuracy 88.26 (C4-A1, mean of
three seeds); the same network with per-recording z-scoring reaches 81.13.

![architecture](docs/fig_architecture.png)

## Contents

| Path | What it is |
|---|---|
| `src_sol/` | model, preprocessing, split construction, training, evaluation, scoring, paired comparisons and the analyses reported in the paper |
| `configs/` | the frozen configuration of every reported training run (see `docs/EXPERIMENTS.md`) |
| `checkpoints/` | six trained models: constant / per-recording scaling × seeds 42, 3407, 2026 |
| `data/` | `preprocess.py` (raw EDF → NPZ) and the expected data layout; no data is included |
| `third_party/` | the SHHS-5463 record lists (SleepTransformer, MIT) and the U-Sleep source (braindecode, BSD-3) |
| `docs/EXPERIMENTS.md` | which script and configuration produce each table and figure |

File names keep the dates of the original experiments because configurations refer to each
other by path. Comments in the configurations that mention `docs/experiments/*.md` refer to
internal lab notes, which are not part of this release.

## Installation

```bash
conda create -n wsfnet python=3.10
conda activate wsfnet
pip install -r requirements.txt
```

Training used one NVIDIA RTX 3080 (CUDA 11.8); evaluation and the analyses also run on CPU.

## Data

SHHS requires a data use agreement with the [NSRR](https://sleepdata.org/datasets/shhs);
Sleep-EDF Expanded is on [PhysioNet](https://physionet.org/content/sleep-edfx/1.0.0/). Neither is
redistributed. Place them as described in `data/README.md`, then:

```bash
# SHHS1: C3-A2 and C4-A1, band-pass 0.3–45 Hz (zero-phase Butterworth, order 4), 100 Hz
python data/preprocess.py --dataset shhs_full
python data/preprocess.py --dataset shhs_full_c4
python src_sol/eeg_preprocess_shhs_alias_20261104.py --workers 8   # C3-A2 stored as "EEG 2", "EEG2", ...

# the published SHHS-5463 split (3,724 / 100 / 1,639 recordings)
python src_sol/eeg_official5463_split.py
```

The split builder re-implements the SleepTransformer record and epoch selection and writes
nothing unless every upstream per-record epoch count is reproduced exactly. Sleep-EDF
preparation is in `docs/EXPERIMENTS.md`.

## Using a released checkpoint

```python
import sys, torch
sys.path.insert(0, "src_sol")
from eeg_model import load_model_config
from eeg_modules_20260922 import EEG_AmicusWaveToken

run = "checkpoints/constant_seed42"
model = EEG_AmicusWaveToken(**load_model_config(f"{run}/eeg_model.yaml"))
model.load_state_dict(torch.load(f"{run}/best.pt", map_location="cpu", weights_only=True)["model"])
model.eval()

# x: (batch, 200 epochs, 3000 samples), the filtered signal in volts, scaled with the
# training-set constants in f"{run}/eeg_train.yaml" -> global_norm, e.g. for C4-A1:
#   x = (x_volts - 8.988909876855855e-12) / 1.983838501473656e-05
logits = model(x)            # (batch, 200, 5): W, N1, N2, N3, REM
```

The `perrecording_*` checkpoints expect each recording z-scored with its own mean and standard
deviation instead. Constant scaling assumes the recording is in the same physical units as SHHS
(calibrated amplifier gain).

To reproduce the reported validation and test scores, evaluate with the same entry points the
paper used (`eeg_norm_wrapper_20260929.py` for constant scaling, `eeg_modules_wrapper_20260923.py`
for per-recording scaling) and rescore under the official rules; the commands are in
`docs/EXPERIMENTS.md`. On CPU, the validation macro-F1 of `constant_seed42` and
`perrecording_seed42` agrees with the archived GPU evaluation to within 0.00004, with 1 and 5 of
100,380 epochs changing class.

## Results of the released checkpoints

See `checkpoints/README.md` for per-seed validation and test scores and SHA-256 hashes.

## Licence

MIT (`LICENSE`). Third-party files keep their own licences (`third_party/README.md`).
