#!/usr/bin/env python3
"""Subject-clustered paired comparison for datasets with several nights per subject.

``eeg_paired_compare.py`` resamples *records*; on SHHS (one night per subject)
that is already subject-level.  Sleep-EDF SC has two nights per subject, so the
bootstrap must resample subjects and carry both nights together.  This entry
reuses the frozen loader/alignment/metric code unchanged and only replaces the
resampling unit: ``record_id -> record_paths[record_id] -> subject key``
(``stem[:5]`` for Sleep-EDF, full stem otherwise).  Output layout mirrors
``paired_comparison.json`` with ``cluster`` fields added.  Val or acknowledged
test only.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eeg_ensemble import confusion_by_record, metrics_from_confusion, summarize_bootstrap  # noqa: E402
from eeg_paired_compare import METRIC_KEYS, N_CLASSES, load_evaluation, load_json, mechanism_metrics, validate_alignment  # noqa: E402
from eeg_split import subject_key  # noqa: E402
from eeg_train import code_snapshot_manifest, score_epoch_outputs, sha256  # noqa: E402


def load_external_evaluation(directory: Path) -> dict:
    """Same checks as eeg_paired_compare.load_evaluation, for split='external' artifacts
    written by eeg_external_eval.py (source-only cross-dataset inference)."""
    metadata = load_json(directory / "evaluation_metadata.json")
    if metadata.get("split") != "external" or metadata.get("test_status") != "external_source_only":
        raise ValueError(f"Not an external source-only evaluation: {directory}")
    with np.load(directory / "epoch_outputs.npz") as data:
        arrays = {key: data[key].copy() for key in ("logits", "labels", "record_ids", "epoch_indices")}
    if arrays["logits"].ndim != 2 or arrays["logits"].shape[1] != N_CLASSES or not np.isfinite(arrays["logits"]).all():
        raise ValueError(f"Malformed logits in {directory}")
    recomputed = score_epoch_outputs(logits=arrays["logits"], labels=arrays["labels"], n_classes=N_CLASSES)
    stored = load_json(directory / "metrics.json")
    for key in METRIC_KEYS:
        if abs(float(recomputed[key]) - float(stored[key])) > 1e-7:
            raise ValueError(f"Stored metric drift for {directory} key={key}")
    return {"directory": str(directory), "output_path": directory / "epoch_outputs.npz",
            "output_sha256": sha256(directory / "epoch_outputs.npz"), "metadata_path": directory / "evaluation_metadata.json",
            "metadata_sha256": sha256(directory / "evaluation_metadata.json"), "metadata": metadata, "arrays": arrays, "metrics": recomputed}


def load_any(directory: Path, allow_development_test: bool, allow_external: bool) -> dict:
    split = load_json(directory / "evaluation_metadata.json").get("split")
    if split == "external":
        if not allow_external:
            raise ValueError(f"Refusing split=external without --allow-external: {directory}")
        return load_external_evaluation(directory)
    return load_evaluation(directory, allow_development_test=allow_development_test)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", choices=("sleepedf", "shhs"), default="sleepedf",
                        help="controls the record->subject key rule (eeg_split.subject_key)")
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-development-test", action="store_true")
    parser.add_argument("--allow-external", action="store_true",
                        help="accept split=external artifacts from eeg_external_eval.py (source-only cross-dataset)")
    return parser.parse_args()


def subject_clusters(record_ids: np.ndarray, record_paths: list[str], dataset: str) -> tuple[np.ndarray, list[str]]:
    subjects = sorted({subject_key(Path(p).stem, dataset) for p in record_paths})
    index = {s: i for i, s in enumerate(subjects)}
    per_record = np.array([index[subject_key(Path(p).stem, dataset)] for p in record_paths], dtype=np.int64)
    return per_record[record_ids], subjects


def clustered_bootstrap(labels, record_ids, cluster_of_epoch, pred_a, pred_b, n_bootstrap, seed):
    records, matrices_a = confusion_by_record(labels, pred_a, record_ids)
    records_b, matrices_b = confusion_by_record(labels, pred_b, record_ids)
    if not np.array_equal(records, records_b):
        raise ValueError("Reference and candidate record identities are not aligned")
    # cluster id of each record (constant within a record by construction)
    record_cluster = np.array([cluster_of_epoch[record_ids == r][0] for r in records])
    clusters = np.unique(record_cluster)
    cluster_matrices_a = np.stack([matrices_a[record_cluster == c].sum(axis=0) for c in clusters])
    cluster_matrices_b = np.stack([matrices_b[record_cluster == c].sum(axis=0) for c in clusters])
    point = np.asarray(metrics_from_confusion(cluster_matrices_b.sum(axis=0))) - np.asarray(metrics_from_confusion(cluster_matrices_a.sum(axis=0)))
    rng = np.random.default_rng(seed)
    deltas = np.empty((n_bootstrap, 3), dtype=np.float64)
    for i in range(n_bootstrap):
        sampled = rng.integers(0, len(clusters), size=len(clusters))
        deltas[i] = np.asarray(metrics_from_confusion(cluster_matrices_b[sampled].sum(axis=0))) - \
            np.asarray(metrics_from_confusion(cluster_matrices_a[sampled].sum(axis=0)))
    return {
        "cluster": "subject", "n_clusters": int(len(clusters)), "n_records": int(len(records)),
        "records_per_cluster": {"min": int(np.bincount(record_cluster).min()), "max": int(np.bincount(record_cluster).max())},
        "n_bootstrap": n_bootstrap, "seed": seed,
        "macro_f1": summarize_bootstrap(deltas[:, 0], float(point[0])),
        "kappa": summarize_bootstrap(deltas[:, 1], float(point[1])),
        "accuracy": summarize_bootstrap(deltas[:, 2], float(point[2])),
    }


def main() -> None:
    args = parse_args()
    if args.bootstrap <= 0:
        raise ValueError("--bootstrap must be positive")
    reference = load_any(args.reference.resolve(), args.allow_development_test, args.allow_external)
    candidate = load_any(args.candidate.resolve(), args.allow_development_test, args.allow_external)
    validate_alignment(reference, candidate)
    record_paths = reference["metadata"].get("record_paths")
    if not record_paths:
        raise ValueError("Reference metadata lacks record_paths; cannot map records to subjects")
    labels, record_ids = reference["arrays"]["labels"], reference["arrays"]["record_ids"]
    cluster_of_epoch, subjects = subject_clusters(record_ids, record_paths, args.dataset)
    bootstrap = clustered_bootstrap(labels, record_ids, cluster_of_epoch,
                                    reference["arrays"]["logits"].argmax(axis=1), candidate["arrays"]["logits"].argmax(axis=1),
                                    args.bootstrap, args.seed)
    result = {
        "created_at": datetime.now().astimezone().isoformat(),
        "command": [sys.executable, *sys.argv],
        "split": reference["metadata"].get("split"),
        "test_status": reference["metadata"].get("test_status", "development_only" if reference["metadata"].get("split") == "test" else "not_test"),
        "direction": "candidate_minus_reference",
        "cluster_rule": f"eeg_split.subject_key(dataset={args.dataset!r})",
        "subjects": subjects,
        "reference": {k: reference[k] for k in ("directory", "output_sha256", "metadata_sha256")} | {"metrics": reference["metrics"], "mechanism_metrics": mechanism_metrics(reference["metrics"])},
        "candidate": {k: candidate[k] for k in ("directory", "output_sha256", "metadata_sha256")} | {"metrics": candidate["metrics"], "mechanism_metrics": mechanism_metrics(candidate["metrics"])},
        "point_delta": {key: float(candidate["metrics"][key]) - float(reference["metrics"][key]) for key in METRIC_KEYS},
        "paired_subject_bootstrap": bootstrap,
        "split_sha256": reference["metadata"].get("split_sha256"),
        "code_snapshot": code_snapshot_manifest(),
    }
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "paired_comparison.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({"n_subjects": bootstrap["n_clusters"], "n_records": bootstrap["n_records"],
                      "macro_f1_delta": bootstrap["macro_f1"]["point"], "ci95": bootstrap["macro_f1"]["ci95"]}), flush=True)


if __name__ == "__main__":
    main()
