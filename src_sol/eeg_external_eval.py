#!/usr/bin/env python3
"""Source-only external evaluation of a frozen run on another dataset (TODO P-7 / G3).

``eeg_eval.py`` binds a run to its own training ``split.csv`` hash, which is the
right guard for in-distribution val/test but makes cross-dataset inference
impossible.  This entry keeps every other guarantee (frozen checkpoint hash,
strict state_dict load, shared ``collect_epoch_outputs``/``score_epoch_outputs``,
identical artifact layout) and replaces the split binding with an explicit
target manifest built here from NPZ directories plus an explicit lead mapping:

    --slot-a DIR   NPZ directory feeding the model's first (or only) input slot
    --slot-b DIR   NPZ directory feeding the second slot (paired teachers); the
                   same file name must exist in both directories

Records are z-scored with their own mean/std exactly as in training manifests
(``eeg_split.py``), windows follow the frozen L/stride rule, and no target-domain
statistics are used anywhere else.  Outputs carry ``split="external"`` and
``test_status="external_source_only"`` so the frozen val/test comparison tools
refuse them unless a caller explicitly opts in (``eeg_subject_paired_compare.py``).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eeg_model import EEG_Amicus, EEGMultiLeadTeacher, load_model_config  # noqa: E402
from eeg_split import record_segments, subject_key, window_starts  # noqa: E402
from eeg_train import (  # noqa: E402
    CLASS_NAMES, AlternateLeadSplitDataset, EEGSplitDataset, code_snapshot_manifest,
    collect_epoch_outputs, load_yaml, make_loader, resolve_dataset_paths, runtime_environment,
    score_epoch_outputs, set_seed, sha256,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLIT_NAME = "external"


class DuplicateAlternateDataset(AlternateLeadSplitDataset):
    """[b, b]: the alternate (slot-b) lead in both teacher slots; manifest stays on slot-a."""

    def __getitem__(self, index: int):
        path, start, end, _, _ = self.rows[index]
        c3_x, c3_y = self._load(path)
        c4_x, c4_y, c4_mean, c4_std = self._load_alternate(path)
        if c3_x.shape != c4_x.shape or not np.array_equal(c3_y, c4_y):
            raise ValueError(f"Lead mismatch for {Path(path).name}")
        c4 = ((c4_x[start:end] - c4_mean) / c4_std).astype(np.float32, copy=False)
        return torch.from_numpy(np.stack((c4, c4), axis=1)), torch.from_numpy(c3_y[start:end]), self.record_to_id[path], start


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="frozen SOL run (eeg_train.yaml, eeg_model.yaml, best.pt, metadata.json)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="defaults to <run-dir>/best.pt (hash-verified)")
    parser.add_argument("--slot-a", type=Path, required=True)
    parser.add_argument("--slot-b", type=Path, default=None)
    parser.add_argument("--target-dataset", required=True, help="label, e.g. sleepedf_sc78; also selects the subject-key rule")
    parser.add_argument("--subjects", type=Path, default=None,
                        help="optional JSON list of subject keys to include (e.g. a CV fold); default all records in --slot-a")
    parser.add_argument("--records-glob", default="*.npz")
    parser.add_argument("--input-mode", choices=("auto", "single_a", "single_b", "paired", "duplicate_a", "duplicate_b"), default="auto",
                        help="auto: single-lead models -> single_a; teachers -> paired [a,b] (or duplicate_a [a,a] when --slot-b omitted). "
                             "The window manifest and record_paths are always anchored on slot-a so every member of one target aligns.")
    parser.add_argument("--seq-len", type=int, default=200)
    parser.add_argument("--stride", type=int, default=200)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("auto", "fp32"), default="fp32")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--file-cache-policy", default="drop_after_load")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-same-dataset", action="store_true",
                        help="required if the target directory is the run's own training dataset (leakage guard)")
    return parser.parse_args()


def build_manifest(slot_a: Path, records: list[Path], seq_len: int, stride: int, path: Path) -> dict[str, Any]:
    """Window each record exactly like eeg_split.write_manifest, single split 'external'."""
    counts = np.zeros(len(CLASS_NAMES), dtype=np.int64)
    n_windows = n_epochs = 0
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["split", "split_path", "start_epoch", "end_epoch", "record_mean", "record_std"])
        writer.writeheader()
        for record in records:
            with np.load(record) as data:
                x, y = data["x"], data["y"].astype(np.int64)
                mean, std = float(x.mean()), float(x.std())
                segments = record_segments(data, len(y))
            if std == 0.0:
                raise ValueError(f"Zero-variance recording: {record}")
            if y.min() < 0 or y.max() >= len(CLASS_NAMES):
                raise ValueError(f"Labels outside the {len(CLASS_NAMES)}-class range in {record}")
            for seg_start, seg_end in segments:
                for offset in window_starts(int(seg_end - seg_start), seq_len, stride, True):
                    start = int(seg_start) + offset
                    writer.writerow({"split": SPLIT_NAME, "split_path": str(record.resolve()), "start_epoch": start,
                                     "end_epoch": start + seq_len, "record_mean": f"{mean:.12g}", "record_std": f"{std:.12g}"})
                    n_windows += 1
            n_epochs += len(y)
            counts += np.bincount(y, minlength=len(CLASS_NAMES))
    return {"records": len(records), "windows": n_windows, "epochs": n_epochs,
            "label_counts": dict(zip(CLASS_NAMES, counts.tolist())), "manifest_sha256": sha256(path)}


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    train_config = resolve_dataset_paths(load_yaml(run_dir / "eeg_train.yaml"))
    metadata = json.loads((run_dir / "metadata.json").read_text())
    model_config_path = run_dir / "eeg_model.yaml"
    checkpoint_path = (args.checkpoint or run_dir / "best.pt").resolve()
    checkpoint_hash = sha256(checkpoint_path)
    summary_path = run_dir / "training_summary.json"
    verified = False
    if checkpoint_path == run_dir / "best.pt":
        summary = json.loads(summary_path.read_text())
        if summary.get("status") != "completed" or summary.get("best_checkpoint_sha256") != checkpoint_hash:
            raise ValueError("best.pt is not the completed run's verified best checkpoint")
        verified = True

    slot_a = args.slot_a.resolve()
    slot_b = args.slot_b.resolve() if args.slot_b else None
    training_split = (PROJECT_ROOT / train_config["split_csv"]).resolve()
    training_records = set()
    if training_split.is_file():
        with training_split.open() as file:
            training_records = {Path(row["split_path"]).resolve().parent for row in csv.DictReader(file)}
    if (slot_a in training_records or (slot_b in training_records)) and not args.allow_same_dataset:
        raise ValueError(f"Target directory is the run's own training data ({slot_a}); pass --allow-same-dataset only with a documented reason")

    records = sorted(slot_a.glob(args.records_glob))
    key_rule = "sleepedf" if args.target_dataset.startswith("sleepedf") else args.target_dataset
    if args.subjects:
        wanted = set(json.loads(args.subjects.read_text()))
        records = [r for r in records if subject_key(r.stem, key_rule) in wanted]
        found = {subject_key(r.stem, key_rule) for r in records}
        if found != wanted:
            raise ValueError(f"Subjects without records: {sorted(wanted - found)}")
    if not records:
        raise FileNotFoundError(f"No records selected from {slot_a}")
    if slot_b is not None:
        missing = [r.name for r in records if not (slot_b / r.name).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} records missing in slot-b, first={missing[0]}")

    architecture = str(train_config.get("architecture", "single")).lower()
    if args.input_mode == "auto":
        input_mode = "single_a" if architecture in {"single", "usleep"} else ("paired" if slot_b else "duplicate_a")
    else:
        input_mode = args.input_mode
    if input_mode in {"paired", "single_b", "duplicate_b"} and slot_b is None:
        raise ValueError(f"{input_mode} needs --slot-b")
    if architecture in {"single", "usleep"} and input_mode not in {"single_a", "single_b"}:
        raise ValueError("single-lead models take exactly one lead (single_a or single_b)")
    if architecture == "multi_lead_teacher" and input_mode in {"single_a", "single_b"}:
        raise ValueError("teacher models need paired or duplicate input")

    device = torch.device(args.device)
    seed = int(train_config["seed"])
    set_seed(seed, seed_cuda=device.type == "cuda")
    model_config = load_model_config(model_config_path)
    n_classes = int(model_config["n_classes"])

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = output_dir / "external_manifest.csv"
    manifest = build_manifest(slot_a, records, args.seq_len, args.stride, manifest_path)
    cache_size = int(train_config["cache_size"])
    if input_mode == "single_a":
        dataset = EEGSplitDataset(manifest_path, SPLIT_NAME, cache_size, file_cache_policy=args.file_cache_policy)
    elif input_mode == "single_b":
        dataset = AlternateLeadSplitDataset(manifest_path, SPLIT_NAME, cache_size, slot_b, "c4", file_cache_policy=args.file_cache_policy)
    elif input_mode == "paired":
        dataset = AlternateLeadSplitDataset(manifest_path, SPLIT_NAME, cache_size, slot_b, "paired", file_cache_policy=args.file_cache_policy)
    elif input_mode == "duplicate_a":
        dataset = AlternateLeadSplitDataset(manifest_path, SPLIT_NAME, cache_size, slot_a, "duplicate", file_cache_policy=args.file_cache_policy)
    else:  # duplicate_b
        dataset = DuplicateAlternateDataset(manifest_path, SPLIT_NAME, cache_size, slot_b, "paired", file_cache_policy=args.file_cache_policy)
    batch_size = args.batch_size or int(train_config["batch_size"])
    loader, sampler = make_loader(dataset, batch_size, args.num_workers, seed, shuffle=False, pin_memory=device.type == "cuda")

    if architecture == "single":
        model: torch.nn.Module = EEG_Amicus(**model_config)
    elif architecture == "usleep":
        from eeg_usleep_model import EEGUSleep
        model = EEGUSleep(**model_config)
    elif architecture == "multi_lead_teacher":
        model = EEGMultiLeadTeacher(**model_config)
    else:
        raise ValueError(f"Unknown architecture: {architecture!r}")
    model = model.to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint, strict=True)
    best_epoch = int(checkpoint.get("best_epoch", 0)) if isinstance(checkpoint, dict) else 0
    sampler.set_epoch(0)
    amp_enabled = args.precision == "auto" and bool(train_config.get("amp", False)) and device.type == "cuda"
    outputs = collect_epoch_outputs(model=model, loader=loader, dataset=dataset, device=device, n_classes=n_classes, amp_enabled=amp_enabled)
    metrics = score_epoch_outputs(logits=outputs["logits"], labels=outputs["labels"], n_classes=n_classes,
                                  uncovered_epochs=outputs["uncovered_epochs"], maximum_window_coverage=outputs["maximum_window_coverage"])
    metrics.update(split=SPLIT_NAME, best_epoch=best_epoch, checkpoint_sha256=checkpoint_hash, split_sha256=manifest["manifest_sha256"])
    np.savez_compressed(output_dir / "epoch_outputs.npz", logits=outputs["logits"].astype(np.float32, copy=False),
                        labels=outputs["labels"].astype(np.int64, copy=False), record_ids=outputs["record_ids"].astype(np.int32, copy=False),
                        epoch_indices=outputs["epoch_indices"].astype(np.int32, copy=False))
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    evaluation_metadata = {
        "created_at": datetime.now().astimezone().isoformat(), "command": [sys.executable, *sys.argv],
        "evaluator": "eeg_external_eval.py (source-only; no target-domain adaptation; per-record z-score as in training)",
        "run_dir": str(run_dir), "checkpoint": str(checkpoint_path), "checkpoint_sha256": checkpoint_hash,
        "checkpoint_hash_verified_from_training_summary": verified,
        "model_config": str(model_config_path), "model_config_sha256": sha256(model_config_path),
        "training_dataset": train_config["dataset"], "training_split_csv": str(training_split),
        "training_split_sha256": metadata.get("split_sha256"),
        "target_dataset": args.target_dataset, "split": SPLIT_NAME, "split_csv": str(manifest_path),
        "split_sha256": manifest["manifest_sha256"], "target_manifest": manifest,
        "lead_mapping": {"slot_a": str(slot_a), "slot_b": str(slot_b) if slot_b else None, "input_mode": input_mode},
        "subjects_filter": str(args.subjects.resolve()) if args.subjects else None, "subject_key_rule": key_rule,
        "seq_len": args.seq_len, "stride": args.stride,
        "device": str(device), "precision_policy": args.precision, "amp_enabled": amp_enabled,
        "runtime_environment": runtime_environment(), "architecture": architecture, "input_mode": input_mode,
        "training_input_mode": str(train_config.get("input_mode", "c3")).lower(),
        "file_cache_policy": args.file_cache_policy, "seed": seed, "batch_size": batch_size, "num_workers": args.num_workers,
        "record_paths": outputs["record_paths"], "code_snapshot": code_snapshot_manifest(),
        "test_status": "external_source_only",
    }
    (output_dir / "evaluation_metadata.json").write_text(json.dumps(evaluation_metadata, ensure_ascii=False, indent=2))
    print(f"target={args.target_dataset} records={len(records)} epochs={metrics['unique_epochs']} "
          f"macro_f1={metrics['macro_f1']:.6f} kappa={metrics['kappa']:.6f} input_mode={input_mode}", flush=True)


if __name__ == "__main__":
    main()
