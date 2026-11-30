# Data layout

No recordings or derived arrays are distributed. SHHS is available from the
[National Sleep Research Resource](https://sleepdata.org/datasets/shhs) under its data use
agreement; Sleep-EDF Expanded is public on [PhysioNet](https://physionet.org/content/sleep-edfx/1.0.0/).

The scripts expect the raw data next to the repository and write everything else under `data/`:

```
<parent>/
├── data/polysomnography/             # SHHS: edfs/shhs1/*.edf, annotations-events-profusion/shhs1/*.xml
├── data/SleepEDF_raw_expanded_1.0.0/ # Sleep-EDF Expanded: sleep-cassette/*.edf
└── <this repository>/
    └── data/
        ├── EEG_shhs/                     # C3-A2 NPZ per SHHS1 recording   (preprocess.py --dataset shhs_full)
        ├── EEG_shhs_alias173/            # C3-A2 stored under another channel name (eeg_preprocess_shhs_alias_20261104.py)
        ├── EEG_shhs_c4/                  # C4-A1 NPZ per SHHS1 recording   (preprocess.py --dataset shhs_full_c4)
        ├── meta_data_shhs_official5463/  # split.csv, official_mapping.csv, official_epochs.npz (eeg_official5463_split.py)
        ├── EEG_sleepedf/                 # Fpz-Cz NPZ per Sleep-EDF night  (preprocess.py --dataset sleepedf)
        ├── EEG_sleepedf_xsleepnet_20261019/       # SC-78 epochs on the XSleepNet grid
        └── meta_data_sleepedf_xsleepnet_20261019/ # 10 folds (eeg_sleepedf_author_protocol_20261019.py)
```

`split.csv` stores absolute NPZ paths, so its byte hash depends on where the repository lives.
Evaluators compare a path-independent identity instead (`split_identity_sha256` in
`src_sol/eeg_eval.py`); the released checkpoints were trained on the split whose identity is
`88747470469fd054fe08496a5d2bc90721a9bdf764a40637d238be9400cb3432`.
