#!/usr/bin/env python3
"""Val-only probability-mean ensemble with subject-cluster bootstrap.

Each member directory must be produced by ``eeg_eval.py --split val``.  The
aggregation rule is deliberately fixed to the arithmetic mean of softmax
probabilities; this script does not search logit mean, voting or weights.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from eeg_train import CLASS_NAMES, code_snapshot_manifest, score_epoch_outputs, sha256


PROJECT_ROOT = Path(__file__).resolve().parent.parent
N_CLASSES = len(CLASS_NAMES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--members", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return dict(json.load(file))


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits.astype(np.float64) - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def confusion_by_record(
    labels: np.ndarray, predictions: np.ndarray, record_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    records = np.unique(record_ids)
    matrices = np.zeros((len(records), N_CLASSES, N_CLASSES), dtype=np.int64)
    for index, record_id in enumerate(records):
        selected = record_ids == record_id
        flattened = labels[selected] * N_CLASSES + predictions[selected]
        matrices[index] = np.bincount(
            flattened, minlength=N_CLASSES * N_CLASSES
        ).reshape(N_CLASSES, N_CLASSES)
    return records, matrices


def metrics_from_confusion(matrix: np.ndarray) -> tuple[float, float, float]:
    matrix = matrix.astype(np.float64, copy=False)
    total = matrix.sum()
    row = matrix.sum(axis=1)
    column = matrix.sum(axis=0)
    diagonal = np.diag(matrix)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.divide(diagonal, column, out=np.zeros_like(diagonal), where=column > 0)
        recall = np.divide(diagonal, row, out=np.zeros_like(diagonal), where=row > 0)
        f1 = np.divide(
            2.0 * precision * recall,
            precision + recall,
            out=np.zeros_like(diagonal),
            where=(precision + recall) > 0,
        )
    accuracy = float(diagonal.sum() / total)
    expected = float((row * column).sum() / (total * total))
    kappa = float((accuracy - expected) / (1.0 - expected)) if expected < 1.0 else 0.0
    return float(f1.mean()), kappa, accuracy


def summarize_bootstrap(values: np.ndarray, point: float) -> dict[str, Any]:
    lower, upper = np.percentile(values, [2.5, 97.5])
    non_positive_draws = int((values <= 0).sum())
    positive_draws = int((values > 0).sum())
    zero_draws = int((values == 0).sum())
    # Plus-one correction reports the finite Monte Carlo resolution instead
    # of claiming an impossible exact p=0 when no sampled delta crosses zero.
    p_two_sided = min(
        1.0,
        2.0 * (min(non_positive_draws, positive_draws) + 1) / (len(values) + 1),
    )
    return {
        "point": point,
        "mean": float(values.mean()),
        "ci95": [float(lower), float(upper)],
        "probability_positive": float(positive_draws / len(values)),
        "p_two_sided": p_two_sided,
        "p_two_sided_method": "plus_one_corrected_bootstrap_sign_tail",
        "positive_draws": positive_draws,
        "non_positive_draws": non_positive_draws,
        "zero_draws": zero_draws,
        "ci_lower_positive": bool(lower > 0),
    }


def paired_bootstrap(
    labels: np.ndarray,
    record_ids: np.ndarray,
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    records_a, matrices_a = confusion_by_record(labels, predictions_a, record_ids)
    records_b, matrices_b = confusion_by_record(labels, predictions_b, record_ids)
    if not np.array_equal(records_a, records_b):
        raise ValueError("Member and ensemble record identities are not aligned")

    point_a = metrics_from_confusion(matrices_a.sum(axis=0))
    point_b = metrics_from_confusion(matrices_b.sum(axis=0))
    point_delta = np.asarray(point_b) - np.asarray(point_a)
    rng = np.random.default_rng(seed)
    deltas = np.empty((n_bootstrap, 3), dtype=np.float64)
    for index in range(n_bootstrap):
        sampled = rng.integers(0, len(records_a), size=len(records_a))
        metrics_a = metrics_from_confusion(matrices_a[sampled].sum(axis=0))
        metrics_b = metrics_from_confusion(matrices_b[sampled].sum(axis=0))
        deltas[index] = np.asarray(metrics_b) - np.asarray(metrics_a)

    return {
        "n_records": int(len(records_a)),
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "macro_f1": summarize_bootstrap(deltas[:, 0], float(point_delta[0])),
        "kappa": summarize_bootstrap(deltas[:, 1], float(point_delta[1])),
        "accuracy": summarize_bootstrap(deltas[:, 2], float(point_delta[2])),
    }


def main() -> None:
    args = parse_args()
    if len(args.members) < 2:
        raise ValueError("Ensemble requires at least two independently trained members")
    if args.bootstrap <= 0:
        raise ValueError("--bootstrap must be positive")

    member_dirs = [resolve(path) for path in args.members]
    member_payloads: list[dict[str, Any]] = []
    reference_arrays: dict[str, np.ndarray] | None = None
    reference_metadata: dict[str, Any] | None = None
    for member_dir in member_dirs:
        output_path = member_dir / "epoch_outputs.npz"
        metadata_path = member_dir / "evaluation_metadata.json"
        metrics_path = member_dir / "metrics.json"
        for path in (output_path, metadata_path, metrics_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing member artifact: {path}")
        metadata = load_json(metadata_path)
        # This hard boundary is a protocol requirement: exploratory ensemble
        # selection is allowed on val only and must never consume the old test.
        if metadata.get("split") != "val":
            raise ValueError(f"Ensemble member is not val-only: {member_dir}")
        with np.load(output_path) as data:
            arrays = {key: data[key].copy() for key in ("logits", "labels", "record_ids", "epoch_indices")}
        if reference_arrays is None:
            reference_arrays = {key: value.copy() for key, value in arrays.items() if key != "logits"}
            reference_metadata = metadata
        else:
            for key in ("labels", "record_ids", "epoch_indices"):
                if not np.array_equal(reference_arrays[key], arrays[key]):
                    raise ValueError(f"Member alignment mismatch for {key}: {member_dir}")
            if metadata.get("split_sha256") != reference_metadata.get("split_sha256"):
                raise ValueError(f"Member split hash mismatch: {member_dir}")

        recomputed = score_epoch_outputs(
            logits=arrays["logits"], labels=arrays["labels"], n_classes=N_CLASSES
        )
        stored = load_json(metrics_path)
        for key in ("macro_f1", "kappa", "accuracy"):
            if abs(float(recomputed[key]) - float(stored[key])) > 1e-7:
                raise ValueError(f"Stored metric drift for {member_dir} key={key}")
        member_payloads.append(
            {
                "directory": str(member_dir),
                "output_sha256": sha256(output_path),
                "logits": arrays["logits"],
                "metrics": recomputed,
            }
        )

    assert reference_arrays is not None
    probabilities = [softmax(payload["logits"]) for payload in member_payloads]
    mean_probability = np.mean(np.stack(probabilities, axis=0), axis=0)
    ensemble_log_probability = np.log(mean_probability.clip(min=1e-12)).astype(np.float32)
    ensemble_metrics = score_epoch_outputs(
        logits=ensemble_log_probability,
        labels=reference_arrays["labels"],
        n_classes=N_CLASSES,
    )

    best_index = max(
        range(len(member_payloads)), key=lambda index: member_payloads[index]["metrics"]["macro_f1"]
    )
    best_member = member_payloads[best_index]
    ensemble_predictions = ensemble_log_probability.argmax(axis=1)
    best_predictions = best_member["logits"].argmax(axis=1)
    bootstrap = paired_bootstrap(
        labels=reference_arrays["labels"],
        record_ids=reference_arrays["record_ids"],
        predictions_a=best_predictions,
        predictions_b=ensemble_predictions,
        n_bootstrap=args.bootstrap,
        seed=args.seed,
    )

    pairwise: list[dict[str, Any]] = []
    labels = reference_arrays["labels"]
    for left in range(len(member_payloads)):
        for right in range(left + 1, len(member_payloads)):
            pred_left = member_payloads[left]["logits"].argmax(axis=1)
            pred_right = member_payloads[right]["logits"].argmax(axis=1)
            error_left = (pred_left != labels).astype(np.float64)
            error_right = (pred_right != labels).astype(np.float64)
            correlation = float(np.corrcoef(error_left, error_right)[0, 1])
            pairwise.append(
                {
                    "left": left,
                    "right": right,
                    "prediction_disagreement": float((pred_left != pred_right).mean()),
                    "error_correlation": correlation,
                }
            )

    output_dir = resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output_dir / "ensemble_epoch_outputs.npz",
        log_probabilities=ensemble_log_probability,
        labels=reference_arrays["labels"],
        record_ids=reference_arrays["record_ids"],
        epoch_indices=reference_arrays["epoch_indices"],
    )
    result = {
        "created_at": datetime.now().astimezone().isoformat(),
        "command": [sys.executable, *sys.argv],
        "split": "val",
        "aggregation": "arithmetic_mean_of_softmax_probabilities",
        "inference_multiplier": len(member_payloads),
        "members": [
            {
                "directory": payload["directory"],
                "output_sha256": payload["output_sha256"],
                "metrics": payload["metrics"],
            }
            for payload in member_payloads
        ],
        "best_constituent_index_by_macro_f1": best_index,
        "ensemble_metrics": ensemble_metrics,
        "delta_vs_best_constituent": {
            key: float(ensemble_metrics[key]) - float(best_member["metrics"][key])
            for key in ("macro_f1", "kappa", "accuracy")
        },
        "paired_subject_bootstrap_vs_best": bootstrap,
        "pairwise_member_diagnostics": pairwise,
        "code_snapshot": code_snapshot_manifest(),
    }
    with open(output_dir / "ensemble_metrics.json", "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    print(
        f"best_member={best_index} best_mf1={best_member['metrics']['macro_f1']:.6f} "
        f"ensemble_mf1={ensemble_metrics['macro_f1']:.6f} "
        f"delta={result['delta_vs_best_constituent']['macro_f1']:+.6f}"
    )
    print(
        f"best_kappa={best_member['metrics']['kappa']:.6f} "
        f"ensemble_kappa={ensemble_metrics['kappa']:.6f} "
        f"delta={result['delta_vs_best_constituent']['kappa']:+.6f}"
    )
    print(f"artifacts={output_dir}")


if __name__ == "__main__":
    main()
