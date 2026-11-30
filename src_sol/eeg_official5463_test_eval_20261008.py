#!/usr/bin/env python3
"""Official-SHHS1-5463 test entry point: the frozen evaluator with the cross-lead split gate
parameterised.  New file; ``eeg_eval.py`` is not edited (it is hash-frozen by three completed or
running queues and is read-only here).

Why this file exists
--------------------
``eeg_eval.py`` line 177 refuses any cross-lead inference outside ``--split val``:

    if args.split != "val":
        raise ValueError("Cross-lead inference is restricted to val during development")

That gate was written when the single-EEG C4 path was still a development-discovered choice, and it
is correct for routine work.  The pre-registered one-time official-test read
(``docs/experiments/official5463_test_read_protocol_v2_20261008.md``, decision B2) needs six forwards
of exactly that kind: single-EEG runs trained on C3, evaluated on C4-A1, which is the same input row
the literature reports and the row the sham-scale mechanism verdict lives on.  Editing ``eeg_eval.py``
is not an option, so this entry point restates its flow verbatim and relaxes only that one condition,
behind its own explicit acknowledgement flag (``--allow-cross-lead-test``).

Equivalence requirement (enforced by procedure, verified before any test read)
------------------------------------------------------------------------------
Every other line of this file is a transcription of ``eeg_eval.main``.  Before this entry point may
touch the test split it must reproduce archived val members bit-exactly: same ``epoch_outputs.npz``
sha256 as the frozen evaluator produced.  The verification covers all four row types used by B2
(single-C3 + C4 inference, single with global scaling, paired, paired with global scaling).

Model dispatch and normalisation are imported from the existing frozen wrappers rather than
re-implemented: ``eeg_modules_wrapper_20260923._factories`` decides the candidate class from the run's
frozen ``eeg_model.yaml``, and ``eeg_norm_wrapper_20260929.install`` patches the two dataset methods
for ``normalization: global_per_lead``.  A config declaring that mode can never run the baseline
silently, and a config without it can never run the treatment silently.

Usage
  eeg_official5463_test_eval_20261008.py --run-dir <run> --split test \\
      --allow-development-test [--allow-cross-lead-test] [--inference-lead c4] [--alternate-data-dir ...]
  Any ``eeg_eval.py`` argument is accepted.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

import eeg_train
from eeg_eval import load_json, metric_differences, resolve_run_path, verify_split
from eeg_model import EEGMultiLeadTeacher, EEG_Amicus, load_model_config
from eeg_train import (
    CLASS_NAMES,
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

SRC = Path(__file__).resolve().parent
PROJECT_ROOT = SRC.parent
sys.path.insert(0, str(SRC))

ENTRY_POINT = "src_sol/eeg_official5463_test_eval_20261008.py"
MODEL_CLASSES = {"EEG_Amicus": EEG_Amicus, "EEGMultiLeadTeacher": EEGMultiLeadTeacher}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("auto", "fp32"), default="auto")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--inference-lead", choices=("frozen", "c3", "c4"), default="frozen")
    parser.add_argument("--alternate-data-dir", type=Path, default=None)
    parser.add_argument("--file-cache-policy", choices=("inherit", "default", "drop_after_load"), default="inherit")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--allow-development-test", action="store_true",
                        help="acknowledge that split=test may be development-only; identical to eeg_eval.py")
    parser.add_argument("--allow-cross-lead-test", action="store_true",
                        help=("explicitly permit cross-lead inference when split != val; required for the "
                              "pre-registered B2 official-test read of the single-EEG C4 rows"))
    return parser.parse_args()


def build_model(architecture: str, model_config: dict[str, Any], seed: int, device: torch.device):
    """Reproduce eeg_modules_wrapper_20260923's dispatch without editing anything frozen."""
    import eeg_modules_wrapper_20260923 as modules_wrapper

    name = "EEGMultiLeadTeacher" if architecture == "multi_lead_teacher" else "EEG_Amicus"
    if architecture == "usleep":
        from eeg_usleep_model import EEGUSleep
        return EEGUSleep(**model_config).to(device)
    factory = modules_wrapper._factories(model_config, seed).get(name)
    model = factory(**model_config) if factory else MODEL_CLASSES[name](**model_config)
    return model.to(device)


def install_normalization_if_declared(train_config: dict[str, Any]) -> str | None:
    """Install global per-lead scaling iff the frozen run config declares it; return the mode used.

    A ``global_per_lead`` config is refused by the wrapper if the keys are missing, and a config
    without the key leaves the frozen per-record path untouched -- both arms stay non-silent.
    """
    mode = train_config.get("normalization")
    if mode is None:
        return None
    import eeg_norm_wrapper_20260929 as norm_wrapper
    norm_wrapper.install(train_config)
    return str(mode)


def main() -> None:
    args = parse_args()
    if args.split == "test" and not args.allow_development_test:
        raise ValueError(
            "Refusing split=test without --allow-development-test. Independent execution prevents "
            "future leakage but does not make the historical 562-subject split confirmatory again."
        )
    # The single relaxation relative to eeg_eval.py: cross-lead inference outside val is permitted
    # only under its own explicit flag.  Every other condition below is unchanged.
    if args.inference_lead != "frozen" and args.split != "val" and not args.allow_cross_lead_test:
        raise ValueError(
            "Cross-lead inference outside val requires --allow-cross-lead-test. This entry point exists "
            "for the pre-registered one-time official-test read; ordinary development must use eeg_eval.py."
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

    checkpoint_path = resolve_run_path(args.checkpoint) if args.checkpoint is not None else run_dir / "best.pt"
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
                f"Checkpoint hash mismatch: expected={expected_checkpoint_hash} actual={checkpoint_hash}"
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
        input_mode = args.inference_lead
    else:
        input_mode = training_input_mode

    inherited_file_cache_policy = str(train_config.get("file_cache_policy", "default"))
    file_cache_policy = (
        inherited_file_cache_policy if args.file_cache_policy == "inherit" else args.file_cache_policy
    )

    normalization_mode = install_normalization_if_declared(train_config)

    if input_mode == "c3":
        dataset = eeg_train.EEGSplitDataset(
            split_csv=split_csv,
            split_name=args.split,
            cache_size=int(train_config["cache_size"]),
            file_cache_policy=file_cache_policy,
        )
    else:
        alternate_data_dir = (
            resolve_run_path(args.alternate_data_dir)
            if args.alternate_data_dir is not None
            else (resolve_path(train_config["alternate_data_dir"]) if train_config.get("alternate_data_dir") else None)
        )
        if alternate_data_dir is None:
            raise ValueError(f"input_mode={input_mode!r} requires alternate_data_dir")
        dataset = eeg_train.AlternateLeadSplitDataset(
            split_csv=split_csv,
            split_name=args.split,
            cache_size=int(train_config["cache_size"]),
            alternate_data_dir=alternate_data_dir,
            input_mode=input_mode,
            file_cache_policy=file_cache_policy,
        )

    batch_size = args.batch_size or int(train_config["batch_size"])
    loader, sampler = make_loader(
        dataset=dataset, batch_size=batch_size, num_workers=args.num_workers,
        seed=seed, shuffle=False, pin_memory=device.type == "cuda",
    )

    if architecture == "single":
        if input_mode not in {"c3", "c4"}:
            raise ValueError(f"architecture='single' is incompatible with input_mode={input_mode!r}")
    elif architecture == "usleep":
        if input_mode not in {"c3", "c4"}:
            raise ValueError("U-Sleep pilot requires single-lead inference")
    elif architecture == "multi_lead_teacher":
        if input_mode not in {"duplicate", "paired"}:
            raise ValueError("architecture='multi_lead_teacher' requires duplicate or paired input")
    else:
        raise ValueError(f"Unknown architecture: {architecture!r}")
    model = build_model(architecture, model_config, seed, device)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state, strict=True)
    best_epoch = int(checkpoint.get("best_epoch", 0)) if isinstance(checkpoint, dict) else 0
    sampler.set_epoch(max(0, best_epoch - 1))

    amp_enabled = args.precision == "auto" and bool(train_config.get("amp", False)) and device.type == "cuda"
    outputs = collect_epoch_outputs(
        model=model, loader=loader, dataset=dataset, device=device, n_classes=n_classes, amp_enabled=amp_enabled,
    )
    metrics = score_epoch_outputs(
        logits=outputs["logits"], labels=outputs["labels"], n_classes=n_classes,
        uncovered_epochs=outputs["uncovered_epochs"], maximum_window_coverage=outputs["maximum_window_coverage"],
    )
    metrics.update({"split": args.split, "best_epoch": best_epoch,
                    "checkpoint_sha256": checkpoint_hash, "split_sha256": actual_split_hash})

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
    if args.split == "val" and input_mode == training_input_mode and reference_path.is_file():
        reference_differences = metric_differences(load_json(reference_path), metrics)
    evaluation_metadata = {
        "created_at": datetime.now().astimezone().isoformat(),
        "command": [sys.executable, *sys.argv],
        "entry_point": ENTRY_POINT,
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
        "normalization_mode": normalization_mode,
        "alternate_data_dir_override": (
            str(resolve_run_path(args.alternate_data_dir)) if args.alternate_data_dir is not None else None
        ),
        "file_cache_policy": file_cache_policy,
        "inherited_file_cache_policy": inherited_file_cache_policy,
        "file_cache_policy_override": (None if args.file_cache_policy == "inherit" else args.file_cache_policy),
        "seed": seed,
        "batch_size": batch_size,
        "num_workers": args.num_workers,
        "amp_enabled": amp_enabled,
        "record_paths": outputs["record_paths"],
        "code_snapshot": code_snapshot_manifest(),
        "reference_best_val_metric_differences": reference_differences,
        "test_status": "development_only" if args.split == "test" else "not_test",
        "cross_lead_on_non_val_acknowledged": bool(args.inference_lead != "frozen" and args.split != "val"),
    }
    with open(output_dir / "evaluation_metadata.json", "w", encoding="utf-8") as file:
        json.dump(evaluation_metadata, file, ensure_ascii=False, indent=2)

    print(f"split={args.split} records={len(dataset.record_paths)} epochs={metrics['unique_epochs']} "
          f"macro_f1={metrics['macro_f1']:.6f} kappa={metrics['kappa']:.6f}", flush=True)
    print(f"entry_point={ENTRY_POINT} normalization={normalization_mode} inference_lead={args.inference_lead}",
          flush=True)
    if reference_differences is not None:
        maximum_difference = max(abs(value) for value in reference_differences.values())
        print(f"reference_best_val_max_abs_difference={maximum_difference:.3e}")
    print(f"artifacts={output_dir}")


if __name__ == "__main__":
    main()
