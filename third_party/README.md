# Third-party material

| Directory | Upstream | Licence | Used by |
|---|---|---|---|
| `sleeptransformer_shhs_split/` | [pquochuy/SleepTransformer](https://github.com/pquochuy/SleepTransformer), commit `26167f2` | MIT (`LICENSE`) | `src_sol/eeg_official5463_split.py` rebuilds the published SHHS-5463 train/validation/test split from these record lists and MATLAB selection rules |
| `braindecode_usleep/` | [braindecode/braindecode](https://github.com/braindecode/braindecode), commit `85b8b5c` (1.8.1), `models/usleep.py` | BSD-3-Clause (`LICENSE.txt`) | `src_sol/eeg_usleep_backbone.py` (U-Sleep comparison backbone); see `ORIGIN.md` for the two import changes |
| `xsleepnet_sc78_protocol_20261019/` | [pquochuy/xsleepnet](https://github.com/pquochuy/xsleepnet), commit `7a2248e` | CC-BY-NC-4.0 | Sleep-EDF SC-78 subject-disjoint folds and epoch lists. **Not included**: `src_sol/eeg_sleepedf_author_protocol_20261019.py --phase fetch-metadata` downloads the pinned commit and checks every file against its Git blob hash |
