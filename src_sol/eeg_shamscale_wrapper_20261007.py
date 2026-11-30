#!/usr/bin/env python3
"""Process-local wrapper: permuted-scale sham control for the N3 global-scale finding.

Motivation (docs/experiments/shamscale_control_preregistration_20261007.md).  The treatment
(`global_per_lead`, 2026-09-29) replaces each recording's own mean/std by a fixed train-set
constant, so the multiplier it applies to a window is m_r = sigma_r / c -- a deterministic,
*decreasing* function of that night's own amplitude.  That single change does two things at once:

  (a) it keeps the across-night absolute amplitude information (the hypothesis), and
  (b) it hands the network a non-unit input scale whose spread is the spread of sigma_r / c.

This wrapper implements the control that separates them.  With ``normalization: permuted_scale``
each recording is z-scored by its own statistics exactly as in the baseline, and then multiplied by
m_r = sigma_{pi(r)} / c, where pi is a seeded permutation of the recordings *within the same split*
and c is the same constant the treatment used.  The multiset of applied multipliers is therefore
identical to the treatment's, but the multiplier is statistically independent of the recording's own
amplitude.  Treatment vs this control isolates (a); this control vs the baseline isolates (b).

Nothing frozen is modified: the patch targets the shared class objects of ``eeg_train`` (so
``eeg_train_kd`` and ``eeg_eval`` see it too) and the model dispatch is delegated to
``eeg_modules_wrapper_20260923``.  The 2026-09-29 global-scale wrapper is left byte-identical
because two completed queues hash it as a frozen input.

Usage
  train:  eeg_shamscale_wrapper_20261007.py train --trainer {train,kd} --config <train yaml> [--resume ...]
  eval:   eeg_shamscale_wrapper_20261007.py eval  --run-dir <run> [any eeg_eval.py args]
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import numpy as np
import yaml

SRC = Path(__file__).resolve().parent
PROJECT_ROOT = SRC.parent
sys.path.insert(0, str(SRC))

import eeg_modules_wrapper_20260923 as modules_wrapper  # noqa: E402
import eeg_train  # noqa: E402

MODE = "permuted_scale"


def read_config(config: dict) -> dict:
    if config.get("normalization") != MODE:
        raise ValueError(f"eeg_shamscale_wrapper requires normalization: {MODE}; got {config.get('normalization')!r}")
    constants = {k: float(config["global_norm"][k]) for k in ("c3_std", "c4_std")}
    for key, value in constants.items():
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"global_norm.{key} must be finite and positive, got {value}")
    return {"seed": int(config["permutation_seed"]), **constants}


def permuted(values: list[float], seed: int) -> list[float]:
    """A seeded permutation of the value list; the multiset is preserved exactly."""
    shuffled = list(values)
    random.Random(seed).shuffle(shuffled)
    return shuffled


def install(config: dict) -> dict:
    settings = read_config(config)
    c3_constant, c4_constant, seed = settings["c3_std"], settings["c4_std"], settings["seed"]

    original_init = eeg_train.EEGSplitDataset.__init__
    original_alternate_init = eeg_train.AlternateLeadSplitDataset.__init__
    original_alternate = eeg_train.AlternateLeadSplitDataset._load_alternate

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        # rows are (path, start, end, mean, std); permute the stds across the records of this split
        # and divide by the same constant the treatment used, so the multiplier multiset matches.
        own: dict[str, float] = {}
        for path, _, _, _, std in self.rows:
            own[path] = std
        order = list(dict.fromkeys(path for path, _, _, _, _ in self.rows))
        shuffled = permuted([own[path] for path in order], seed)
        partner = dict(zip(order, shuffled))
        self.rows = [
            (path, start, end, mean, own[path] * c3_constant / partner[path])
            for path, start, end, mean, _ in self.rows
        ]
        self.sham_partner = partner

    def alternate_init(self, *args, **kwargs):
        original_alternate_init(self, *args, **kwargs)
        # the C4 lead lives in a second directory; read each record's own stored std once (measured at
        # ~1 ms per file) and permute that multiset within this split.
        own = {}
        for canonical in self.record_paths:
            with np.load(self.alternate_data_dir / Path(canonical).name) as data:
                own[canonical] = float(data["record_std"])
        shuffled = permuted([own[canonical] for canonical in self.record_paths], seed)
        self.sham_partner_c4 = dict(zip(self.record_paths, shuffled))

    def load_alternate(self, canonical_path):
        x, y, mean, std = original_alternate(self, canonical_path)
        return x, y, mean, std * c4_constant / self.sham_partner_c4[canonical_path]

    eeg_train.EEGSplitDataset.__init__ = init
    eeg_train.AlternateLeadSplitDataset.__init__ = alternate_init
    eeg_train.AlternateLeadSplitDataset._load_alternate = load_alternate
    print(f"[shamscale-wrapper] normalization={MODE} permutation_seed={seed} "
          f"c3_std={c3_constant:.6e} c4_std={c4_constant:.6e} "
          f"(per-record z-score kept; scale multiplier permuted within each split)", flush=True)
    return settings


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "eval"):
        raise SystemExit(__doc__)
    action, argv = sys.argv[1], sys.argv[2:]
    if action == "train":
        config_path = argv[argv.index("--config") + 1]
        install(yaml.safe_load(modules_wrapper._resolve(config_path).read_text()))
        modules_wrapper.run_train(argv)
    else:
        run_dir = modules_wrapper._resolve(argv[argv.index("--run-dir") + 1])
        install(yaml.safe_load((run_dir / "eeg_train.yaml").read_text()))
        modules_wrapper.run_eval(argv)


if __name__ == "__main__":
    main()
