#!/usr/bin/env python3
"""Process-local wrapper: frozen trainers/evaluator with train-set (global) amplitude scaling per lead.

Hypothesis I-2 (docs/ideas.md; docs/experiments/n3_global_norm_preregistration_20260929.md):
per-recording z-scoring removes the absolute slow-wave amplitude that defines N3.  When the training
YAML carries ``normalization: global_per_lead``, every C3 window is scaled with ``global_norm.c3_mean``
/ ``global_norm.c3_std`` and every C4 window with ``global_norm.c4_*`` (medians of the official
train records' stored statistics) instead of that recording's own mean/std.  That is the only change.

No frozen file is edited.  The wrapper wraps two methods on the shared class objects of ``eeg_train``
(also used by ``eeg_train_kd`` and ``eeg_eval``): ``EEGSplitDataset.__init__`` rewrites the per-row
C3 statistics after the original constructor ran, and ``AlternateLeadSplitDataset._load_alternate``
returns the global C4 statistics.  Model dispatch is delegated to ``eeg_modules_wrapper_20260923``.
Evaluation re-reads the keys from the run directory's frozen ``eeg_train.yaml``; a config without
``normalization: global_per_lead`` is refused, so this entry point can never run the baseline silently.

Usage
  train:  eeg_norm_wrapper_20260929.py train --trainer {train,kd} --config <train yaml> [--resume ...]
  eval:   eeg_norm_wrapper_20260929.py eval  --run-dir <run> [any eeg_eval.py args]
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import yaml

SRC = Path(__file__).resolve().parent
PROJECT_ROOT = SRC.parent
sys.path.insert(0, str(SRC))

import eeg_modules_wrapper_20260923 as modules_wrapper  # noqa: E402
import eeg_train  # noqa: E402

MODE = "global_per_lead"


def global_statistics(config: dict) -> dict[str, float]:
    if config.get("normalization") != MODE:
        raise ValueError(f"eeg_norm_wrapper requires normalization: {MODE}; got {config.get('normalization')!r}")
    stats = {k: float(config["global_norm"][k]) for k in ("c3_mean", "c3_std", "c4_mean", "c4_std")}
    for key in ("c3_std", "c4_std"):
        if not (math.isfinite(stats[key]) and stats[key] > 0):
            raise ValueError(f"global_norm.{key} must be finite and positive, got {stats[key]}")
    return stats


def install(config: dict) -> dict[str, float]:
    stats = global_statistics(config)
    original_init = eeg_train.EEGSplitDataset.__init__
    original_alternate = eeg_train.AlternateLeadSplitDataset._load_alternate

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.rows = [(path, start, end, stats["c3_mean"], stats["c3_std"]) for path, start, end, _, _ in self.rows]

    def load_alternate(self, canonical_path):
        x, y, _, _ = original_alternate(self, canonical_path)
        return x, y, stats["c4_mean"], stats["c4_std"]

    eeg_train.EEGSplitDataset.__init__ = init
    eeg_train.AlternateLeadSplitDataset._load_alternate = load_alternate
    print(f"[norm-wrapper] normalization={MODE} {stats} (per-record statistics replaced for C3 rows and C4 files)",
          flush=True)
    return stats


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
