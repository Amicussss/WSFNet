#!/usr/bin/env python3
"""Pool the paper-model SC-78 OOF members, retaining real coverage metadata.

All ten author folds must be supplied in order, each subject exactly once; every member must be
the test-split FP32 export of the given training seed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data/meta_data_sleepedf_xsleepnet_20261019"
MODEL_SHA = "9851fefa2764426ea4f953ca6e258a75a1c08e95f8f3269f0cbbd6f3dc0770d1"
sys.path.insert(0, str(ROOT / "src_sol"))
from eeg_paired_compare import N_CLASSES, load_evaluation  # noqa: E402
from eeg_train import score_epoch_outputs, sha256  # noqa: E402


def validate_fold_identity(index: int, payload: dict, directory: Path) -> dict:
    """Reconcile predictions with every held-out label/index and window in the split."""
    metadata, arrays = payload["metadata"], payload["arrays"]
    split_path = Path(metadata["split_csv"])
    if split_path.resolve() != (META / f"fold{index}/split.csv").resolve():
        raise ValueError(f"Member is not author fold{index}: {directory}")
    if sha256(split_path) != metadata["split_sha256"]:
        raise ValueError(f"Member split changed: {directory}")
    if metadata["model_config_sha256"] != MODEL_SHA or metadata["architecture"] != "single":
        raise ValueError(f"Member is not the frozen paper WaveToken model: {directory}")
    windows = {}
    for row in csv.DictReader(split_path.open()):
        if row["split"] == "test":
            windows.setdefault(row["split_path"], []).append((int(row["start_epoch"]), int(row["end_epoch"])))
    if list(windows) != metadata["record_paths"]:
        raise ValueError(f"Held-out record identities/order disagree with split: {directory}")
    if set(np.unique(arrays["record_ids"]).tolist()) != set(range(len(windows))):
        raise ValueError(f"Held-out record IDs are missing or out of range: {directory}")
    missing, maximum, expected_epochs = 0, 0, 0
    for record_id, (path, spans) in enumerate(windows.items()):
        with np.load(path, allow_pickle=False) as data:
            labels = data["y"]
        coverage = np.zeros(len(labels), dtype=np.int16)
        for start, end in spans:
            if not 0 <= start < end <= len(labels) or end - start != 200:
                raise ValueError(f"Malformed frozen window: {path}: {start}:{end}")
            coverage[start:end] += 1
        selected = arrays["record_ids"] == record_id
        if not np.array_equal(arrays["epoch_indices"][selected], np.arange(len(labels))):
            raise ValueError(f"Incomplete/repeated/out-of-order held-out epoch identities: {path}")
        if not np.array_equal(arrays["labels"][selected], labels):
            raise ValueError(f"Predicted member labels disagree with source labels: {path}")
        missing += int((coverage == 0).sum())
        maximum = max(maximum, int(coverage.max()))
        expected_epochs += len(labels)
    stored = json.loads((directory / "metrics.json").read_text())
    if (int(stored["uncovered_epochs"]), int(stored["maximum_window_coverage"]), int(stored["unique_epochs"])) != (missing, maximum, expected_epochs):
        raise ValueError(f"Stored fold coverage disagrees with source windows: {directory}")
    if missing:
        raise ValueError(f"Author fold{index} has {missing} uncovered valid epochs")
    return stored


def pool(fold_dirs: list[Path], output_dir: Path, seed: int) -> dict:
    if len(fold_dirs) != 10:
        raise ValueError("The frozen author SC-78 protocol requires exactly ten folds")
    payloads = [load_evaluation(path, allow_development_test=True) for path in fold_dirs]
    paths, subjects, arrays = [], set(), {key: [] for key in ("logits", "labels", "record_ids", "epoch_indices")}
    uncovered, maximum_coverage, fold_records = 0, 0, []
    for index, (directory, payload) in enumerate(zip(fold_dirs, payloads)):
        metadata = payload["metadata"]
        if (metadata["split"], metadata["precision_policy"], metadata["input_mode"], metadata["seed"]) != ("test", "fp32", "c3", seed):
            raise ValueError(f"Unexpected held-out member identity: {directory}")
        if Path(metadata["split_csv"]).parent.name != f"fold{index}":
            raise ValueError(f"Members must be supplied in fold0..fold9 order: {directory}")
        current_paths = metadata["record_paths"]
        current_subjects = {Path(path).stem[:5] for path in current_paths}
        if any(not Path(path).stem.startswith("SC4") for path in current_paths):
            raise ValueError(f"Non-SC recording in held-out fold: {directory}")
        if subjects & current_subjects or set(paths) & set(current_paths):
            raise ValueError(f"Subject/record repeats across held-out folds: {directory}")
        subjects.update(current_subjects)
        offset = len(paths)
        paths.extend(current_paths)
        record_ids = payload["arrays"]["record_ids"]
        epoch_indices = payload["arrays"]["epoch_indices"]
        if len(np.unique(np.stack([record_ids, epoch_indices], axis=1), axis=0)) != len(record_ids):
            raise ValueError(f"Repeated record/epoch prediction in member: {directory}")
        for key in arrays:
            values = payload["arrays"][key]
            arrays[key].append(values + offset if key == "record_ids" else values)
        stored = validate_fold_identity(index, payload, directory)
        uncovered += int(stored["uncovered_epochs"])
        maximum_coverage = max(maximum_coverage, int(stored["maximum_window_coverage"]))
        fold_records.append({"fold": index, "directory": str(directory.resolve()),
                             "records": len(current_paths), "subjects": len(current_subjects),
                             "unique_epochs": int(stored["unique_epochs"]),
                             "uncovered_epochs": int(stored["uncovered_epochs"]),
                             "maximum_window_coverage": int(stored["maximum_window_coverage"]),
                             "epoch_outputs_sha256": payload["output_sha256"],
                             "metadata_sha256": payload["metadata_sha256"],
                             "metrics_sha256": sha256(directory / "metrics.json")})
    merged = {key: np.concatenate(values) for key, values in arrays.items()}
    if len(subjects) != 78 or len(paths) != 153 or len(merged["labels"]) != 192233:
        raise ValueError(f"Author cohort/coverage mismatch: {len(subjects)} subjects, {len(paths)} nights, {len(merged['labels'])} epochs")
    if uncovered != 0:
        raise ValueError(f"The new full-coverage author track is missing {uncovered} valid epochs")
    metrics = score_epoch_outputs(logits=merged["logits"], labels=merged["labels"], n_classes=N_CLASSES,
                                  uncovered_epochs=uncovered, maximum_window_coverage=maximum_coverage)
    metrics.update(split="test", aggregation="pooled_out_of_fold", folds=10)
    combined_hash = hashlib.sha256("\n".join(
        f"{i}\t{payload['metadata']['split_sha256']}" for i, payload in enumerate(payloads)).encode()).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output_dir / "epoch_outputs.npz", **merged)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    metadata = {"created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                "command": [sys.executable, *sys.argv], "split": "test", "test_status": "development_only",
                "test_evaluated": True, "reads_SHHS_official_test": False,
                "architecture": "single", "input_mode": "c3", "precision_policy": "fp32", "seed": seed,
                "split_csv": str(META),
                "split_sha256": combined_hash, "folds": 10, "subjects": sorted(subjects),
                "records": len(paths), "record_paths": paths, "fold_members": fold_records,
                "aggregation": "pooled held-out epochs; ten author folds in order; each subject once",
                "coverage_policy": "sum uncovered epochs and maximum overlap from original fold metrics",
                "epoch_outputs_sha256": sha256(output_dir / "epoch_outputs.npz"),
                "source_sha256": {str(Path(__file__).relative_to(ROOT)): sha256(Path(__file__)),
                                  "src_sol/eeg_paired_compare.py": sha256(ROOT / "src_sol/eeg_paired_compare.py"),
                                  "src_sol/eeg_train.py": sha256(ROOT / "src_sol/eeg_train.py")}}
    (output_dir / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    load_evaluation(output_dir, allow_development_test=True)
    return {"output": str(output_dir), "subjects": len(subjects), "records": len(paths),
            "epochs": len(merged["labels"]), "uncovered_epochs": uncovered,
            "maximum_window_coverage": maximum_coverage,
            "macro_f1": metrics["macro_f1"], "kappa": metrics["kappa"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, help="training seed of the ten members")
    args = parser.parse_args()
    print(json.dumps(pool(args.fold_dirs, args.output_dir.resolve(), args.seed), indent=2), flush=True)


if __name__ == "__main__":
    main()
