#!/usr/bin/env python3
"""Independent, hash-audited evaluation for a frozen EEG_Amicus checkpoint.

Training never imports or invokes this entry point.  Validation is the default;
evaluating a development/test split requires an explicit acknowledgement so an
ordinary model-development command cannot silently consume it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from eeg_model import EEG_Amicus, EEGMultiLeadTeacher, load_model_config
from eeg_train import (
    CLASS_NAMES,
    AlternateLeadSplitDataset,
    EEGSplitDataset,
    code_snapshot_manifest,
    collect_epoch_outputs,
    load_yaml,
    make_loader,
    resolve_dataset_paths,
    resolve_path,
    runtime_environment,
    score_epoch_outputs,
    set_seed,
    sha256,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--precision",
        choices=("auto", "fp32"),
        default="auto",
        help=(
            "auto follows the frozen training AMP flag on CUDA; fp32 disables "
            "autocast explicitly (including for CUDA evaluation)"
        ),
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--inference-lead",
        choices=("frozen", "c3", "c4"),
        default="frozen",
        help=(
            "single-model inference lead; frozen preserves the run input, "
            "while c3/c4 explicitly enables a cross-lead evaluation"
        ),
    )
    parser.add_argument(
        "--alternate-data-dir",
        type=Path,
        default=None,
        help="C4 NPZ directory when a C3-only run has no frozen alternate_data_dir",
    )
    parser.add_argument(
        "--file-cache-policy",
        choices=("inherit", "default", "drop_after_load"),
        default="inherit",
        help=(
            "evaluation-only clean-page policy; inherit preserves the frozen "
            "run value, while drop_after_load prevents measured NPZ page-cache pressure"
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--allow-development-test",
        action="store_true",
        help=(
            "explicitly acknowledge that split=test may be development-only; "
            "this flag does not restore confirmatory status"
        ),
    )
    return parser.parse_args()


def resolve_run_path(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return dict(json.load(file))


def split_identity_sha256(split_csv: Path) -> str:
    """Path-independent identity of a window manifest: split, NPZ file name, epoch range, in order.

    split.csv stores absolute NPZ paths, so its byte hash differs between machines even when the
    split is the same.  The released checkpoints record this identity instead of the byte hash."""
    lines = []
    with open(split_csv, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            lines.append(",".join((row["split"], Path(row["split_path"]).name,
                                   row["start_epoch"], row["end_epoch"])))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def verify_split(metadata: dict[str, Any], metadata_path: Path, split_csv: Path, actual_hash: str) -> None:
    """Refuse to evaluate a run on a split other than the one it was trained on."""
    if metadata.get("split_identity_sha256"):          # released checkpoints
        actual = split_identity_sha256(split_csv)
        if actual != metadata["split_identity_sha256"]:
            raise ValueError(
                f"Split identity mismatch for frozen run: expected={metadata['split_identity_sha256']} "
                f"actual={actual} path={split_csv}"
            )
        return
    expected = metadata.get("split_sha256")             # runs trained with this code
    if not expected:
        raise ValueError(f"Run metadata has no split_sha256: {metadata_path}")
    if actual_hash != expected:
        raise ValueError(
            f"Split hash mismatch for frozen run: expected={expected} "
            f"actual={actual_hash} path={split_csv}"
        )


def metric_differences(reference: dict[str, Any], actual: dict[str, Any]) -> dict[str, float]:
    keys = ("loss", "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "kappa", "mcc")
    return {key: float(actual[key]) - float(reference[key]) for key in keys}


def main() -> None:
    args = parse_args()
    # Protocol guard: this is required because the current SHHS test was read
    # repeatedly during development.  It affects only an explicit test request;
    # train/val evaluation follows the normal path unchanged.
    if args.split == "test" and not args.allow_development_test:
        raise ValueError(
            "Refusing split=test without --allow-development-test. Independent "
            "execution prevents future leakage but does not make the historical "
            "562-subject split confirmatory again."
        )

    run_dir = resolve_run_path(args.run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
    train_config_path = run_dir / "eeg_train.yaml"
    model_config_path = run_dir / "eeg_model.yaml"
    metadata_path = run_dir / "metadata.json"
    for path in (train_config_path, model_config_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required frozen run artifact is missing: {path}")

    train_config = resolve_dataset_paths(load_yaml(train_config_path))
    metadata = load_json(metadata_path)
    split_csv = resolve_path(train_config["split_csv"])
    actual_split_hash = sha256(split_csv)
    verify_split(metadata, metadata_path, split_csv, actual_split_hash)

    checkpoint_path = (
        resolve_run_path(args.checkpoint) if args.checkpoint is not None else run_dir / "best.pt"
    )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    checkpoint_hash = sha256(checkpoint_path)
    summary_path = run_dir / "training_summary.json"
    checkpoint_hash_verified = False
    if summary_path.is_file() and checkpoint_path == run_dir / "best.pt":
        expected_checkpoint_hash = load_json(summary_path).get("best_checkpoint_sha256")
        if not expected_checkpoint_hash:
            raise ValueError(f"Training summary has no best checkpoint hash: {summary_path}")
        if checkpoint_hash != expected_checkpoint_hash:
            raise ValueError(
                f"Checkpoint hash mismatch: expected={expected_checkpoint_hash} "
                f"actual={checkpoint_hash}"
            )
        checkpoint_hash_verified = True

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")
    seed = int(train_config["seed"])
    set_seed(seed, seed_cuda=device.type == "cuda")
    model_config = load_model_config(model_config_path)
    n_classes = int(model_config["n_classes"])
    if n_classes != len(CLASS_NAMES):
        raise ValueError(f"Expected {len(CLASS_NAMES)} classes, got {n_classes}")

    training_input_mode = str(train_config.get("input_mode", "c3")).lower()
    architecture = str(train_config.get("architecture", "single")).lower()
    if args.inference_lead != "frozen":
        if architecture not in {"single", "usleep"}:
            raise ValueError("Explicit cross-lead inference is only valid for single models")
        if args.split != "val":
            raise ValueError("Cross-lead inference is restricted to val during development")
        input_mode = args.inference_lead
    else:
        input_mode = training_input_mode
    # Preserve the frozen run's I/O-only cache policy during evaluation.  The
    # D3 runs use drop_after_load because retained NPZ file pages repeatedly
    # triggered systemd-oomd; this does not alter arrays or model predictions.
    inherited_file_cache_policy = str(train_config.get("file_cache_policy", "default"))
    file_cache_policy = (
        inherited_file_cache_policy
        if args.file_cache_policy == "inherit"
        else args.file_cache_policy
    )
    if input_mode == "c3":
        dataset = EEGSplitDataset(
            split_csv=split_csv,
            split_name=args.split,
            cache_size=int(train_config["cache_size"]),
            file_cache_policy=file_cache_policy,
        )
    else:
        alternate_data_dir = (
            resolve_run_path(args.alternate_data_dir)
            if args.alternate_data_dir is not None
            else (
                resolve_path(train_config["alternate_data_dir"])
                if train_config.get("alternate_data_dir")
                else None
            )
        )
        if alternate_data_dir is None:
            raise ValueError(f"input_mode={input_mode!r} requires alternate_data_dir")
        dataset = AlternateLeadSplitDataset(
            split_csv=split_csv,
            split_name=args.split,
            cache_size=int(train_config["cache_size"]),
            alternate_data_dir=alternate_data_dir,
            input_mode=input_mode,
            file_cache_policy=file_cache_policy,
        )
    batch_size = args.batch_size or int(train_config["batch_size"])
    loader, sampler = make_loader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=args.num_workers,
        seed=seed,
        shuffle=False,
        pin_memory=device.type == "cuda",
    )

    if architecture == "single":
        if input_mode not in {"c3", "c4"}:
            raise ValueError(
                f"architecture='single' is incompatible with input_mode={input_mode!r}"
            )
        model = EEG_Amicus(**model_config).to(device)
    elif architecture == "usleep":
        # Isolated, pinned public backbone; existing Amicus paths are unchanged.
        from eeg_usleep_model import EEGUSleep
        if input_mode not in {"c3", "c4"}:
            raise ValueError("U-Sleep pilot requires single-lead inference")
        model = EEGUSleep(**model_config).to(device)
    elif architecture == "multi_lead_teacher":
        if input_mode not in {"duplicate", "paired"}:
            raise ValueError(
                "architecture='multi_lead_teacher' requires duplicate or paired input"
            )
        model = EEGMultiLeadTeacher(**model_config).to(device)
    else:
        raise ValueError(f"Unknown architecture: {architecture!r}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state, strict=True)
    best_epoch = int(checkpoint.get("best_epoch", 0)) if isinstance(checkpoint, dict) else 0
    sampler.set_epoch(max(0, best_epoch - 1))

    amp_enabled = (
        args.precision == "auto"
        and bool(train_config.get("amp", False))
        and device.type == "cuda"
    )
    outputs = collect_epoch_outputs(
        model=model,
        loader=loader,
        dataset=dataset,
        device=device,
        n_classes=n_classes,
        amp_enabled=amp_enabled,
    )
    metrics = score_epoch_outputs(
        logits=outputs["logits"],
        labels=outputs["labels"],
        n_classes=n_classes,
        uncovered_epochs=outputs["uncovered_epochs"],
        maximum_window_coverage=outputs["maximum_window_coverage"],
    )
    metrics.update(
        {
            "split": args.split,
            "best_epoch": best_epoch,
            "checkpoint_sha256": checkpoint_hash,
            "split_sha256": actual_split_hash,
        }
    )

    if args.output_dir is None:
        output_dir = run_dir / "evaluations" / f"{args.split}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    else:
        output_dir = resolve_run_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    np.savez_compressed(
        output_dir / "epoch_outputs.npz",
        logits=outputs["logits"].astype(np.float32, copy=False),
        labels=outputs["labels"].astype(np.int64, copy=False),
        record_ids=outputs["record_ids"].astype(np.int32, copy=False),
        epoch_indices=outputs["epoch_indices"].astype(np.int32, copy=False),
    )
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)

    reference_differences = None
    reference_path = run_dir / "best_val_metrics.json"
    if (
        args.split == "val"
        and input_mode == training_input_mode
        and reference_path.is_file()
    ):
        reference_differences = metric_differences(load_json(reference_path), metrics)
    evaluation_metadata = {
        "created_at": datetime.now().astimezone().isoformat(),
        "command": [sys.executable, *sys.argv],
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_hash_verified_from_training_summary": checkpoint_hash_verified,
        "model_config": str(model_config_path),
        "model_config_sha256": sha256(model_config_path),
        "split": args.split,
        "split_csv": str(split_csv),
        "split_sha256": actual_split_hash,
        "device": str(device),
        "precision_policy": args.precision,
        "runtime_environment": runtime_environment(),
        "architecture": architecture,
        "input_mode": input_mode,
        "training_input_mode": training_input_mode,
        "inference_lead_request": args.inference_lead,
        "alternate_data_dir_override": (
            str(resolve_run_path(args.alternate_data_dir))
            if args.alternate_data_dir is not None
            else None
        ),
        "file_cache_policy": file_cache_policy,
        "inherited_file_cache_policy": inherited_file_cache_policy,
        "file_cache_policy_override": (
            None if args.file_cache_policy == "inherit" else args.file_cache_policy
        ),
        "seed": seed,
        "batch_size": batch_size,
        "num_workers": args.num_workers,
        "amp_enabled": amp_enabled,
        "record_paths": outputs["record_paths"],
        "code_snapshot": code_snapshot_manifest(),
        "reference_best_val_metric_differences": reference_differences,
        "test_status": "development_only" if args.split == "test" else "not_test",
    }
    with open(output_dir / "evaluation_metadata.json", "w", encoding="utf-8") as file:
        json.dump(evaluation_metadata, file, ensure_ascii=False, indent=2)

    print(
        f"split={args.split} records={len(dataset.record_paths)} epochs={metrics['unique_epochs']} "
        f"macro_f1={metrics['macro_f1']:.6f} kappa={metrics['kappa']:.6f}"
    )
    if reference_differences is not None:
        maximum_difference = max(abs(value) for value in reference_differences.values())
        print(f"reference_best_val_max_abs_difference={maximum_difference:.3e}")
    print(f"artifacts={output_dir}")


if __name__ == "__main__":
    main()
