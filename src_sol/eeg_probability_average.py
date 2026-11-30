#!/usr/bin/env python3
"""Build a val-only *probability-average* member from existing evaluation members.

Writes ``epoch_outputs.npz`` / ``metrics.json`` / ``evaluation_metadata.json`` in
the same layout as ``eeg_eval.py`` so the result can be consumed unchanged by
``eeg_paired_compare.py``.  The aggregation is fixed to the arithmetic mean of
softmax probabilities (identical to ``eeg_ensemble.py``); the stored "logits"
are the log of that mean so argmax and cross-entropy remain well defined.
No training, no GPU, no test split.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eeg_ensemble import softmax  # noqa: E402
from eeg_paired_compare import N_CLASSES, load_evaluation, validate_alignment  # noqa: E402
from eeg_subject_paired_compare import load_any  # noqa: E402
from eeg_train import code_snapshot_manifest, score_epoch_outputs, sha256  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--members", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label", required=True,
                        help="short human label stored in metadata, e.g. random_lead_c3_plus_c4")
    parser.add_argument("--allow-external", action="store_true",
                        help="accept split=external members written by eeg_external_eval.py")
    parser.add_argument("--allow-development-test", action="store_true",
                        help="accept split=test members (the C3+C4 average on the SHHS test split)")
    return parser.parse_args()


def build(members: list[Path], output_dir: Path, label: str, allow_external: bool = False,
          allow_development_test: bool = False) -> dict[str, Any]:
    if len(members) < 2:
        raise ValueError("Probability average requires at least two members")
    if len({m.resolve() for m in members}) != len(members):
        raise ValueError("Members must be distinct directories")
    payloads = [load_any(m.resolve(), allow_development_test=allow_development_test, allow_external=allow_external)
                for m in members]
    for other in payloads[1:]:
        validate_alignment(payloads[0], other)
    probabilities = np.mean(np.stack([softmax(p["arrays"]["logits"]) for p in payloads]), axis=0)
    logits = np.log(probabilities.clip(min=1e-12)).astype(np.float32)
    arrays = payloads[0]["arrays"]
    metrics = score_epoch_outputs(logits=logits, labels=arrays["labels"], n_classes=N_CLASSES)
    first = payloads[0]["metadata"]
    metrics.update(split=first["split"], split_sha256=first["split_sha256"],
                   aggregation="arithmetic_mean_of_softmax_probabilities")

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    output_path = output_dir / "epoch_outputs.npz"
    np.savez_compressed(output_path, logits=logits, labels=arrays["labels"],
                        record_ids=arrays["record_ids"], epoch_indices=arrays["epoch_indices"])
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    metadata = {
        "created_at": datetime.now().astimezone().isoformat(),
        "command": [sys.executable, *sys.argv],
        "label": label,
        "architecture": "probability_average",
        "input_mode": [p["metadata"].get("input_mode") for p in payloads],
        "aggregation": "arithmetic_mean_of_softmax_probabilities",
        "inference_multiplier": len(payloads),
        "split": first["split"],
        "split_csv": first.get("split_csv"),
        "split_sha256": first["split_sha256"],
        "record_paths": first.get("record_paths"),
        "precision_policy": "fp32",
        "amp_enabled": False,
        "seed": first.get("seed"),
        "test_evaluated": first["split"] == "test",
        "test_status": first.get("test_status", "not_test"),
        "target_dataset": first.get("target_dataset"),
        "members": [
            {
                "directory": p["directory"],
                "epoch_outputs_sha256": p["output_sha256"],
                "evaluation_metadata_sha256": p["metadata_sha256"],
                "architecture": p["metadata"].get("architecture"),
                "input_mode": p["metadata"].get("input_mode"),
                "checkpoint_sha256": p["metadata"].get("checkpoint_sha256"),
                "run_dir": p["metadata"].get("run_dir"),
                "macro_f1": p["metrics"]["macro_f1"],
            }
            for p in payloads
        ],
        "epoch_outputs_sha256": sha256(output_path),
        "code_snapshot": code_snapshot_manifest(),
    }
    (output_dir / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2))
    # Round-trip through the strict loader so a malformed member fails here, not later.
    load_any(output_dir, allow_development_test=allow_development_test, allow_external=allow_external)
    return metrics


def main() -> None:
    args = parse_args()
    metrics = build(args.members, args.output_dir, args.label, args.allow_external, args.allow_development_test)
    print(json.dumps({"label": args.label, "output_dir": str(args.output_dir.resolve()),
                      "macro_f1": metrics["macro_f1"], "kappa": metrics["kappa"]}), flush=True)


if __name__ == "__main__":
    main()
