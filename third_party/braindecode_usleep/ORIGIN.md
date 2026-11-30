# U-Sleep source provenance

- Source: https://github.com/braindecode/braindecode
- Commit: 85b8b5c9703c575569c5abcb45e6730192fb1496 (1.8.1)
- Model: braindecode/models/usleep.py
- Guard: braindecode/models/util.py, _disable_batch_norm_training_if_batch_size_one
- License: BSD-3-Clause, reproduced in LICENSE.txt.
- Paper: Perslev et al., U-Sleep: resilient high-frequency sleep staging (2021), DOI 10.1038/s41746-021-00440-5.

upstream_usleep.py.txt is the unchanged model source. src_sol/eeg_usleep_backbone.py
changes only two dependency imports to the narrow local metadata adapter. All
convolutions, initialization, pooling, crop behavior, and singleton BatchNorm guard
are retained. No pretrained weights. SOL wrapper changes input/output axis layout.
This is a single-EEG / 100-Hz controlled adaptation, not the original training recipe.
