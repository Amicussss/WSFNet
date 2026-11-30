#!/usr/bin/env python3
"""Paired comparison of two frozen EEG evaluation outputs.

The default remains val-only.  A historical development test is accepted only
with an explicit acknowledgement flag and metadata written by ``eeg_eval`` as
``development_only``. Epochs are matched exactly, while uncertainty is
estimated by resampling whole subjects so within-night temporal dependence is
not treated as independent evidence. The reported direction is always
candidate minus reference.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from eeg_ensemble import paired_bootstrap
from eeg_train import CLASS_NAMES, code_snapshot_manifest, score_epoch_outputs, sha256


PROJECT_ROOT = Path(__file__).resolve().parent.parent
N_CLASSES = len(CLASS_NAMES)
METRIC_KEYS = ("macro_f1", "kappa", "accuracy", "balanced_accuracy", "mcc")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow-development-test",
        action="store_true",
        help=(
            "explicitly acknowledge paired comparison of a historical "
            "development-only test; does not restore confirmatory status"
        ),
    )
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return dict(json.load(file))


def load_evaluation(
    directory: Path, *, allow_development_test: bool = False
) -> dict[str, Any]:
    output_path = directory / "epoch_outputs.npz"
    metadata_path = directory / "evaluation_metadata.json"
    metrics_path = directory / "metrics.json"
    for path in (output_path, metadata_path, metrics_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing evaluation artifact: {path}")

    metadata = load_json(metadata_path)
    split = metadata.get("split")
    if split == "test":
        # The current SHHS1 test was repeatedly exposed during early model
        # development.  Requiring both an explicit CLI acknowledgement and
        # evaluator metadata prevents an ordinary comparison command from
        # silently treating it as confirmatory evidence.
        if not allow_development_test:
            raise ValueError(
                "Refusing paired split=test without --allow-development-test: "
                f"{directory}"
            )
        if metadata.get("test_status") != "development_only":
            raise ValueError(
                "Paired test comparison requires test_status=development_only: "
                f"{directory}"
            )
    elif split != "val":
        raise ValueError(f"Paired comparison requires split=val or acknowledged test: {directory}")
    with np.load(output_path) as data:
        required = ("logits", "labels", "record_ids", "epoch_indices")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"Missing arrays {missing} in {output_path}")
        arrays = {key: data[key].copy() for key in required}

    if arrays["logits"].ndim != 2 or arrays["logits"].shape[1] != N_CLASSES:
        raise ValueError(
            f"Expected logits shape (epochs, {N_CLASSES}), got {arrays['logits'].shape}"
        )
    n_epochs = arrays["logits"].shape[0]
    for key in ("labels", "record_ids", "epoch_indices"):
        if arrays[key].ndim != 1 or len(arrays[key]) != n_epochs:
            raise ValueError(
                f"Expected aligned one-dimensional {key}, got {arrays[key].shape}"
            )
    if not np.isfinite(arrays["logits"]).all():
        raise ValueError(f"Non-finite logits in {output_path}")

    recomputed = score_epoch_outputs(
        logits=arrays["logits"], labels=arrays["labels"], n_classes=N_CLASSES
    )
    stored = load_json(metrics_path)
    for key in METRIC_KEYS:
        if abs(float(recomputed[key]) - float(stored[key])) > 1e-7:
            raise ValueError(f"Stored metric drift for {directory} key={key}")

    return {
        "directory": str(directory),
        "output_path": output_path,
        "output_sha256": sha256(output_path),
        "metadata_path": metadata_path,
        "metadata_sha256": sha256(metadata_path),
        "metadata": metadata,
        "arrays": arrays,
        "metrics": recomputed,
    }


def validate_alignment(reference: dict[str, Any], candidate: dict[str, Any]) -> None:
    reference_metadata = reference["metadata"]
    candidate_metadata = candidate["metadata"]
    if reference_metadata.get("split") != candidate_metadata.get("split"):
        raise ValueError("Reference and candidate evaluation splits differ")
    if reference_metadata.get("split_sha256") != candidate_metadata.get("split_sha256"):
        raise ValueError("Reference and candidate split hashes differ")
    if reference_metadata.get("record_paths") != candidate_metadata.get("record_paths"):
        raise ValueError("Reference and candidate record path order differs")
    for key in ("labels", "record_ids", "epoch_indices"):
        if not np.array_equal(reference["arrays"][key], candidate["arrays"][key]):
            raise ValueError(f"Reference and candidate are not aligned on {key}")


def correctness_diagnostics(
    labels: np.ndarray,
    reference_predictions: np.ndarray,
    candidate_predictions: np.ndarray,
) -> dict[str, Any]:
    reference_correct = reference_predictions == labels
    candidate_correct = candidate_predictions == labels
    reference_only = reference_correct & ~candidate_correct
    candidate_only = candidate_correct & ~reference_correct
    discordant = int(reference_only.sum() + candidate_only.sum())
    return {
        "n_epochs": int(len(labels)),
        "both_correct": int((reference_correct & candidate_correct).sum()),
        "reference_only_correct": int(reference_only.sum()),
        "candidate_only_correct": int(candidate_only.sum()),
        "both_wrong": int((~reference_correct & ~candidate_correct).sum()),
        "prediction_disagreement": float(
            (reference_predictions != candidate_predictions).mean()
        ),
        "discordant_accuracy_pairs": discordant,
        "candidate_share_of_accuracy_discordance": (
            float(candidate_only.sum() / discordant) if discordant else None
        ),
    }


def mechanism_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Return the predeclared N1 and balanced N2<->N3 mechanism measures."""
    matrix = np.asarray(metrics["confusion_matrix"], dtype=np.float64)
    n2_index = CLASS_NAMES.index("N2")
    n3_index = CLASS_NAMES.index("N3")
    n2_support = matrix[n2_index].sum()
    n3_support = matrix[n3_index].sum()
    if n2_support <= 0 or n3_support <= 0:
        raise ValueError("N2 and N3 must both have positive support")
    n2_to_n3 = float(matrix[n2_index, n3_index] / n2_support)
    n3_to_n2 = float(matrix[n3_index, n2_index] / n3_support)
    return {
        "n1_f1": float(metrics["per_class"]["N1"]["f1"]),
        "n2_to_n3_rate": n2_to_n3,
        "n3_to_n2_rate": n3_to_n2,
        # Equal weighting prevents the much larger N2 class from hiding a
        # degradation in the reverse direction.
        "n2_n3_bidirectional_mean_rate": 0.5 * (n2_to_n3 + n3_to_n2),
    }


def main() -> None:
    args = parse_args()
    if args.bootstrap <= 0:
        raise ValueError("--bootstrap must be positive")
    reference_dir = resolve(args.reference)
    candidate_dir = resolve(args.candidate)
    if reference_dir == candidate_dir:
        raise ValueError("Reference and candidate directories must differ")

    reference = load_evaluation(
        reference_dir, allow_development_test=args.allow_development_test
    )
    candidate = load_evaluation(
        candidate_dir, allow_development_test=args.allow_development_test
    )
    validate_alignment(reference, candidate)

    labels = reference["arrays"]["labels"]
    record_ids = reference["arrays"]["record_ids"]
    reference_predictions = reference["arrays"]["logits"].argmax(axis=1)
    candidate_predictions = candidate["arrays"]["logits"].argmax(axis=1)
    bootstrap = paired_bootstrap(
        labels=labels,
        record_ids=record_ids,
        predictions_a=reference_predictions,
        predictions_b=candidate_predictions,
        n_bootstrap=args.bootstrap,
        seed=args.seed,
    )
    reference_mechanism = mechanism_metrics(reference["metrics"])
    candidate_mechanism = mechanism_metrics(candidate["metrics"])
    reference_bidirectional = reference_mechanism["n2_n3_bidirectional_mean_rate"]
    candidate_bidirectional = candidate_mechanism["n2_n3_bidirectional_mean_rate"]
    if reference_bidirectional <= 0:
        raise ValueError(
            "Reference N2<->N3 bidirectional mean error rate must be positive "
            "to define a relative reduction"
        )

    result = {
        "created_at": datetime.now().astimezone().isoformat(),
        "command": [sys.executable, *sys.argv],
        "split": reference["metadata"].get("split"),
        "test_status": (
            "development_only"
            if reference["metadata"].get("split") == "test"
            else "not_test"
        ),
        "direction": "candidate_minus_reference",
        "reference": {
            "directory": reference["directory"],
            "epoch_outputs_sha256": reference["output_sha256"],
            "evaluation_metadata_sha256": reference["metadata_sha256"],
            "checkpoint_sha256": reference["metadata"].get("checkpoint_sha256"),
            "architecture": reference["metadata"].get("architecture"),
            "input_mode": reference["metadata"].get("input_mode"),
            "metrics": reference["metrics"],
            "mechanism_metrics": reference_mechanism,
        },
        "candidate": {
            "directory": candidate["directory"],
            "epoch_outputs_sha256": candidate["output_sha256"],
            "evaluation_metadata_sha256": candidate["metadata_sha256"],
            "checkpoint_sha256": candidate["metadata"].get("checkpoint_sha256"),
            "architecture": candidate["metadata"].get("architecture"),
            "input_mode": candidate["metadata"].get("input_mode"),
            "metrics": candidate["metrics"],
            "mechanism_metrics": candidate_mechanism,
        },
        "point_delta": {
            key: float(candidate["metrics"][key]) - float(reference["metrics"][key])
            for key in METRIC_KEYS
        },
        "paired_subject_bootstrap": bootstrap,
        "mechanism_delta": {
            key: float(candidate_mechanism[key]) - float(reference_mechanism[key])
            for key in reference_mechanism
        },
        "n2_n3_relative_reduction": float(
            (reference_bidirectional - candidate_bidirectional) / reference_bidirectional
        ),
        "epoch_pairing": correctness_diagnostics(
            labels, reference_predictions, candidate_predictions
        ),
        "split_sha256": reference["metadata"].get("split_sha256"),
        "code_snapshot": code_snapshot_manifest(),
    }

    output_dir = resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    output_path = output_dir / "paired_comparison.json"
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    print(
        f"reference_mf1={reference['metrics']['macro_f1']:.6f} "
        f"candidate_mf1={candidate['metrics']['macro_f1']:.6f} "
        f"delta={result['point_delta']['macro_f1']:+.6f}"
    )
    print(
        "macro_f1_ci95="
        f"{bootstrap['macro_f1']['ci95']} "
        f"p_two_sided={bootstrap['macro_f1']['p_two_sided']:.6f}"
    )
    print(f"artifacts={output_dir}")


if __name__ == "__main__":
    main()
