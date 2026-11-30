#!/usr/bin/env python3
"""Train the preregistered C3-only student with optional frozen-teacher KD.

This entry point is intentionally separate from ``eeg_train.py`` so the
completed T1b and D3 teacher recipes remain unchanged.  It consumes aligned
C3/C4 windows during training, but every saved student and every validation
forward remains a byte-identical single-lead ``EEG_Amicus`` using C3 only.
Test evaluation is deliberately absent.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eeg_model import EEG_Amicus, EEGMultiLeadTeacher, load_model_config
from eeg_train import (
    CLASS_NAMES,
    PROJECT_ROOT,
    AlternateLeadSplitDataset,
    compute_class_weights,
    cosine_schedule,
    evaluate,
    load_yaml,
    make_loader,
    resolve_dataset_paths,
    resolve_path,
    set_seed,
    sha256,
    supervised_contrastive_loss,
    validate_file_cache_policy,
    write_history,
    write_run_metadata,
)


KD_MODES = {"no_kd", "random_lead", "sham_kd", "real_kd"}
TEACHER_MODES = {"sham_kd", "real_kd"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train preregistered C3-only KD student")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


def tensor_state_sha256(module: nn.Module) -> str:
    """Hash tensor names, shapes, dtypes and bytes in deterministic order."""
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(b"\0")
        digest.update(value.numpy().tobytes())
        digest.update(b"\n")
    return digest.hexdigest()


def assert_finite_module(module: nn.Module, name: str) -> None:
    for key, value in module.state_dict().items():
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise FloatingPointError(f"Non-finite tensor in {name}: {key}")


def validate_config(config: dict[str, Any]) -> str:
    mode = str(config.get("kd_mode", "")).lower()
    if mode not in KD_MODES:
        raise ValueError(f"kd_mode must be one of {sorted(KD_MODES)}, got {mode!r}")
    if str(config.get("architecture", "")).lower() != "single":
        raise ValueError("KD student architecture must remain 'single'")
    if str(config.get("input_mode", "")).lower() != "c3":
        raise ValueError("Saved/evaluated KD student input_mode must remain 'c3'")
    if not config.get("alternate_data_dir"):
        raise ValueError("KD training requires aligned alternate_data_dir for the controls")

    alpha = float(config["kd_alpha"])
    temperature = float(config["kd_temperature"])
    if temperature <= 0:
        raise ValueError(f"kd_temperature must be positive, got {temperature}")
    if mode in TEACHER_MODES:
        if alpha != 0.5 or temperature != 2.0:
            raise ValueError(
                "Preregistered teacher arms require kd_alpha=0.5 and kd_temperature=2.0"
            )
        for key in (
            "teacher_checkpoint",
            "teacher_checkpoint_sha256",
            "teacher_model_config",
            "teacher_model_config_sha256",
        ):
            if not config.get(key):
                raise ValueError(f"{mode} requires {key}")
    else:
        if alpha != 0.0:
            raise ValueError(f"{mode} requires kd_alpha=0.0")
        if config.get("teacher_checkpoint") is not None:
            raise ValueError(f"{mode} must not load a teacher checkpoint")

    probability = float(config["random_lead_probability"])
    if probability != 0.5:
        raise ValueError("Preregistered random_lead_probability must equal 0.5")
    if config.get("resume") is not None:
        raise ValueError("Frozen Phase-1 configs are from-scratch; use --resume explicitly")
    return mode


class C3StudentView(nn.Module):
    """Adapt the paired loader to the canonical C3-only evaluator."""

    def __init__(self, student: EEG_Amicus) -> None:
        super().__init__()
        self.student = student

    def forward(self, paired_x: torch.Tensor) -> torch.Tensor:
        if paired_x.ndim != 4 or paired_x.shape[2] != 2:
            raise ValueError(f"Expected paired input (B,L,2,S), got {tuple(paired_x.shape)}")
        return self.student(paired_x[:, :, 0, :].contiguous())


def capture_rng_state(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any], device: torch.device) -> None:
    # The checkpoint is loaded with map_location=<training device> (see main()), which moves every
    # tensor in it -- including these RNG states -- onto that device.  torch's RNG setters require a
    # CPU ByteTensor by contract, so a CUDA resume raised
    #   TypeError: RNG state must be a torch.ByteTensor
    # every single time, i.e. the resume path had never once succeeded; it surfaced when the 2026-10-12
    # queue restart resumed a5_nolocalresidual_seed42 from epoch 6.  Fixed at the point of use: the
    # RNG state is device-independent bytes, and .cpu() is a no-op when it already is on the CPU.
    # Verified bit-exact (per-generator draw sequences) by
    # runs/launchers/module_ablation_phase2_20261010/resume_rng_acceptance.py.
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if device.type == "cuda":
        if "torch_cuda" not in state:
            raise KeyError("Resume checkpoint has no CUDA RNG state")
        torch.cuda.set_rng_state_all([s.cpu() for s in state["torch_cuda"]])


def method_signature(config: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "dataset",
        "model_config",
        "architecture",
        "input_mode",
        "alternate_data_dir",
        "device",
        "seed",
        "batch_size",
        "epochs",
        "lr",
        "min_lr",
        "warmup_epochs",
        "weight_decay",
        "amp",
        "grad_clip_norm",
        "class_weight_power",
        "class_weight_max",
        "label_smoothing",
        "auxiliary_loss_weight",
        "contrastive_loss_weight",
        "contrastive_temperature",
        "monitor",
        "monitor_mode",
        "patience",
        "min_delta",
        "num_workers",
        "cache_size",
        "file_cache_policy",
        "kd_mode",
        "kd_temperature",
        "kd_alpha",
        "random_lead_probability",
        "teacher_checkpoint",
        "teacher_checkpoint_sha256",
        "teacher_model_config",
        "teacher_model_config_sha256",
    )
    return {key: config.get(key) for key in keys}


def checkpoint_state(
    student: EEG_Amicus,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_score: float,
    best_epoch: int,
    wait: int,
    history: list[dict[str, Any]],
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    return {
        "model": student.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "best_score": best_score,
        "best_epoch": best_epoch,
        "wait": wait,
        "history": history,
        "method_signature": method_signature(config),
        "rng_state": capture_rng_state(device),
    }


def train_one_epoch_kd(
    student: EEG_Amicus,
    teacher: EEGMultiLeadTeacher | None,
    kd_mode: str,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    class_weights: torch.Tensor,
    label_smoothing: float,
    auxiliary_weight: float,
    contrastive_weight: float,
    contrastive_temperature: float,
    kd_temperature: float,
    kd_alpha: float,
    random_lead_probability: float,
    random_lead_generator: torch.Generator,
    grad_clip_norm: float,
    amp_enabled: bool,
) -> dict[str, float | None]:
    student.train()
    if teacher is not None:
        teacher.eval()
    totals = defaultdict(float)
    total_items = 0
    random_windows = 0
    random_c4_windows = 0

    for paired_x, y, _, _ in loader:
        paired_x = paired_x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        c3_x = paired_x[:, :, 0, :].contiguous()

        if kd_mode == "random_lead":
            choose_c4_cpu = torch.rand(
                (paired_x.shape[0],), generator=random_lead_generator
            ) < random_lead_probability
            choose_c4 = choose_c4_cpu.to(device=device).view(-1, 1, 1)
            student_x = torch.where(choose_c4, paired_x[:, :, 1, :], c3_x).contiguous()
            random_windows += int(choose_c4_cpu.numel())
            random_c4_windows += int(choose_c4_cpu.sum())
        else:
            student_x = c3_x

        teacher_logits: torch.Tensor | None = None
        if teacher is not None:
            teacher_x = (
                torch.stack((c3_x, c3_x), dim=2)
                if kd_mode == "sham_kd"
                else paired_x
            )
            with torch.no_grad():
                with torch.autocast(
                    device_type=device.type, dtype=torch.float16, enabled=amp_enabled
                ):
                    teacher_logits = teacher(teacher_x)
            if not torch.isfinite(teacher_logits).all():
                raise FloatingPointError("Non-finite frozen-teacher logits")

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=amp_enabled
        ):
            output = student(student_x, return_features=True)
            logits = output["logits"]
            main_loss = F.cross_entropy(
                logits.flatten(0, 1),
                y.flatten(),
                weight=class_weights,
                label_smoothing=label_smoothing,
            )
            local_loss = F.cross_entropy(
                output["local_logits"].flatten(0, 1),
                y.flatten(),
                weight=class_weights,
                label_smoothing=label_smoothing,
            )
            contrastive_loss = supervised_contrastive_loss(
                output["contrastive_features"], y, contrastive_temperature
            )
            supervised_loss = (
                main_loss
                + auxiliary_weight * local_loss
                + contrastive_weight * contrastive_loss
            )

        kd_loss = torch.zeros((), dtype=torch.float32, device=device)
        if teacher_logits is not None:
            student_log_prob = F.log_softmax(
                logits.float().reshape(-1, logits.shape[-1]) / kd_temperature,
                dim=-1,
            )
            teacher_prob = F.softmax(
                teacher_logits.float().reshape(-1, teacher_logits.shape[-1])
                / kd_temperature,
                dim=-1,
            )
            kd_loss = (
                F.kl_div(student_log_prob, teacher_prob, reduction="batchmean")
                * kd_temperature**2
            )
            loss = (1.0 - kd_alpha) * supervised_loss.float() + kd_alpha * kd_loss
        else:
            # Keep no-KD/random-lead numerically identical to the T1b loss path.
            loss = supervised_loss

        for loss_name, loss_value in (
            ("main", main_loss),
            ("local", local_loss),
            ("contrastive", contrastive_loss),
            ("supervised", supervised_loss),
            ("kd", kd_loss),
            ("total", loss),
        ):
            if not torch.isfinite(loss_value):
                raise FloatingPointError(
                    f"Non-finite {loss_name} loss in kd_mode={kd_mode}: "
                    f"{float(loss_value.detach())}"
                )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = nn.utils.clip_grad_norm_(student.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        n_items = y.numel()
        total_items += n_items
        totals["loss"] += float(loss.detach()) * n_items
        totals["supervised_loss"] += float(supervised_loss.detach()) * n_items
        totals["main_loss"] += float(main_loss.detach()) * n_items
        totals["local_loss"] += float(local_loss.detach()) * n_items
        totals["contrastive_loss"] += float(contrastive_loss.detach()) * n_items
        totals["kd_loss"] += float(kd_loss.detach()) * n_items
        totals["correct"] += int((logits.argmax(dim=-1) == y).sum())
        totals["grad_norm"] += float(grad_norm)
        totals["batches"] += 1
        if teacher_logits is not None:
            totals["teacher_agreement"] += int(
                (logits.argmax(dim=-1) == teacher_logits.argmax(dim=-1)).sum()
            )

    return {
        "loss": totals["loss"] / total_items,
        "supervised_loss": totals["supervised_loss"] / total_items,
        "main_loss": totals["main_loss"] / total_items,
        "local_loss": totals["local_loss"] / total_items,
        "contrastive_loss": totals["contrastive_loss"] / total_items,
        "kd_loss": totals["kd_loss"] / total_items,
        "accuracy": totals["correct"] / total_items,
        "grad_norm": totals["grad_norm"] / totals["batches"],
        "teacher_agreement": (
            totals["teacher_agreement"] / total_items if teacher is not None else None
        ),
        "random_c4_fraction": (
            random_c4_windows / random_windows if random_windows else None
        ),
    }


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = resolve_dataset_paths(load_yaml(config_path))
    kd_mode = validate_config(config)
    seed = int(config["seed"])
    device = torch.device(str(config["device"]))
    if device.type != "cuda":
        raise ValueError("The frozen Phase D3-C training protocol requires CUDA")
    set_seed(seed, seed_cuda=True)

    split_csv = resolve_path(config["split_csv"])
    student_model_config_path = resolve_path(config["model_config"])
    alternate_data_dir = resolve_path(config["alternate_data_dir"])
    run_root = resolve_path(config["run_root"])
    student_model_config = load_model_config(student_model_config_path)
    n_classes = int(student_model_config["n_classes"])
    if n_classes != len(CLASS_NAMES):
        raise ValueError(f"Expected {len(CLASS_NAMES)} classes, got {n_classes}")

    # Student is instantiated first in every arm, making its initial state
    # independent of whether a teacher object is subsequently constructed.
    student = EEG_Amicus(**student_model_config)
    initial_student_state_sha256 = tensor_state_sha256(student)

    teacher: EEGMultiLeadTeacher | None = None
    teacher_checkpoint_path: Path | None = None
    teacher_model_config_path: Path | None = None
    if kd_mode in TEACHER_MODES:
        teacher_checkpoint_path = resolve_path(config["teacher_checkpoint"])
        expected_checkpoint_hash = str(config["teacher_checkpoint_sha256"])
        actual_checkpoint_hash = sha256(teacher_checkpoint_path)
        if actual_checkpoint_hash != expected_checkpoint_hash:
            raise ValueError(
                "Teacher checkpoint hash mismatch: "
                f"expected={expected_checkpoint_hash} actual={actual_checkpoint_hash}"
            )
        teacher_model_config_path = resolve_path(config["teacher_model_config"])
        expected_model_hash = str(config["teacher_model_config_sha256"])
        actual_model_hash = sha256(teacher_model_config_path)
        if actual_model_hash != expected_model_hash:
            raise ValueError(
                "Teacher model config hash mismatch: "
                f"expected={expected_model_hash} actual={actual_model_hash}"
            )
        teacher = EEGMultiLeadTeacher(**load_model_config(teacher_model_config_path))
        teacher_checkpoint = torch.load(
            teacher_checkpoint_path, map_location="cpu", weights_only=False
        )
        teacher.load_state_dict(teacher_checkpoint["model"])
        del teacher_checkpoint
        assert_finite_module(teacher, "teacher")
        teacher.requires_grad_(False)
        teacher.eval()

    student = student.to(device)
    if teacher is not None:
        teacher = teacher.to(device)

    # Teacher construction consumes RNG while no-KD does not.  Reset here so
    # all arms share the same data/dropout RNG stream after the already-matched
    # student initialization.
    set_seed(seed, seed_cuda=True)

    run_dir = run_root / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config_path, run_dir / "eeg_train.yaml")
    shutil.copy2(student_model_config_path, run_dir / "eeg_model.yaml")
    if teacher_model_config_path is not None:
        shutil.copy2(teacher_model_config_path, run_dir / "eeg_teacher_model.yaml")
    for config_name in ("eeg_preprocess.yaml", "eeg_split.yaml"):
        shutil.copy2(PROJECT_ROOT / "configs" / config_name, run_dir / config_name)

    cache_size = int(config["cache_size"])
    file_cache_policy = validate_file_cache_policy(str(config["file_cache_policy"]))
    train_dataset = AlternateLeadSplitDataset(
        split_csv,
        "train",
        cache_size,
        alternate_data_dir,
        "paired",
        file_cache_policy=file_cache_policy,
    )
    val_dataset = AlternateLeadSplitDataset(
        split_csv,
        "val",
        cache_size,
        alternate_data_dir,
        "paired",
        file_cache_policy=file_cache_policy,
    )

    class_counts = train_dataset.class_counts(n_classes)
    class_weights = compute_class_weights(
        class_counts,
        float(config["class_weight_power"]),
        device,
        max_weight=float(config["class_weight_max"]),
    )
    batch_size = int(config["batch_size"])
    num_workers = int(config["num_workers"])
    train_loader, train_sampler = make_loader(
        train_dataset, batch_size, num_workers, seed, True, True
    )
    val_loader, val_sampler = make_loader(
        val_dataset, batch_size, num_workers, seed, False, True
    )

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
    )
    epochs = int(config["epochs"])
    scheduler = cosine_schedule(
        optimizer,
        epochs=epochs,
        warmup_epochs=int(config["warmup_epochs"]),
        min_lr_ratio=float(config["min_lr"]) / float(config["lr"]),
    )
    amp_enabled = bool(config["amp"])
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)

    monitor = str(config["monitor"])
    monitor_mode = str(config["monitor_mode"])
    best_score = -math.inf if monitor_mode == "max" else math.inf
    best_epoch = 0
    wait = 0
    start_epoch = 1
    history: list[dict[str, Any]] = []
    best_path = run_dir / "best.pt"
    last_path = run_dir / "last.pt"

    resume_path = args.resume.resolve() if args.resume is not None else None
    resume_rng_state: dict[str, Any] | None = None
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        if checkpoint.get("method_signature") != method_signature(config):
            raise ValueError("Resume checkpoint method signature differs from frozen config")
        student.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_score = float(checkpoint["best_score"])
        best_epoch = int(checkpoint["best_epoch"])
        wait = int(checkpoint["wait"])
        history = list(checkpoint["history"])
        resume_rng_state = checkpoint["rng_state"]
        previous_best = resume_path.parent / "best.pt"
        previous_best_metrics = resume_path.parent / "best_val_metrics.json"
        if not previous_best.is_file() or not previous_best_metrics.is_file():
            raise FileNotFoundError("Resume source must contain best.pt and best_val_metrics.json")
        shutil.copy2(previous_best, best_path)
        shutil.copy2(previous_best_metrics, run_dir / "best_val_metrics.json")
        del checkpoint

    write_run_metadata(
        run_dir,
        config_path,
        config,
        student_model_config_path,
        split_csv,
        seed,
        device,
        alternate_data_dir=alternate_data_dir,
    )
    metadata_path = run_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    # Optional provenance pointer to a protocol document; the released configs carry none.
    # A config that names one still requires the file, so a broken pointer is never ignored.
    preregistration_path = (
        resolve_path(config["preregistration"]) if config.get("preregistration") else None
    )
    if preregistration_path is not None and not preregistration_path.is_file():
        raise FileNotFoundError(f"Missing preregistration: {preregistration_path}")
    metadata["kd"] = {
        "preregistration": str(preregistration_path) if preregistration_path else None,
        "preregistration_sha256": (
            sha256(preregistration_path) if preregistration_path else None
        ),
        "mode": kd_mode,
        "student_inference_input": "c3",
        "training_dataset_input": "paired_c3_c4",
        "initial_student_state_sha256": initial_student_state_sha256,
        "temperature": float(config["kd_temperature"]),
        "alpha": float(config["kd_alpha"]),
        "teacher_checkpoint": str(teacher_checkpoint_path) if teacher_checkpoint_path else None,
        "teacher_checkpoint_sha256": (
            sha256(teacher_checkpoint_path) if teacher_checkpoint_path else None
        ),
        "teacher_model_config": (
            str(teacher_model_config_path) if teacher_model_config_path else None
        ),
        "teacher_frozen": teacher is not None,
        "test_status": "locked_not_read",
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (run_dir / "class_distribution.json").write_text(
        json.dumps(
            {
                "counts": dict(zip(CLASS_NAMES, class_counts.tolist())),
                "weights": dict(zip(CLASS_NAMES, class_weights.cpu().tolist())),
                "power": float(config["class_weight_power"]),
                "max_weight": float(config["class_weight_max"]),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if resume_rng_state is not None:
        restore_rng_state(resume_rng_state, device)

    print(
        f"run={run_dir} device={device} kd_mode={kd_mode} "
        f"student_parameters={sum(p.numel() for p in student.parameters()):,} "
        f"teacher_parameters={sum(p.numel() for p in teacher.parameters()):,} "
        if teacher is not None
        else f"run={run_dir} device={device} kd_mode={kd_mode} "
        f"student_parameters={sum(p.numel() for p in student.parameters()):,} "
        "teacher_parameters=0 "
    )
    print(
        f"windows train={len(train_dataset)} val={len(val_dataset)} "
        f"batches train={len(train_loader)} val={len(val_loader)} "
        f"initial_student_state_sha256={initial_student_state_sha256}"
    )
    print(f"class_counts={class_counts.tolist()} class_weights={class_weights.cpu().tolist()}")

    patience = int(config["patience"])
    min_delta = float(config["min_delta"])
    student_val_view = C3StudentView(student)

    for epoch in range(start_epoch, epochs + 1):
        train_sampler.set_epoch(epoch - 1)
        val_sampler.set_epoch(epoch - 1)
        random_lead_generator = torch.Generator().manual_seed(seed + epoch - 1)
        learning_rate = optimizer.param_groups[0]["lr"]
        train_metrics = train_one_epoch_kd(
            student=student,
            teacher=teacher,
            kd_mode=kd_mode,
            loader=train_loader,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            class_weights=class_weights,
            label_smoothing=float(config["label_smoothing"]),
            auxiliary_weight=float(config["auxiliary_loss_weight"]),
            contrastive_weight=float(config["contrastive_loss_weight"]),
            contrastive_temperature=float(config["contrastive_temperature"]),
            kd_temperature=float(config["kd_temperature"]),
            kd_alpha=float(config["kd_alpha"]),
            random_lead_probability=float(config["random_lead_probability"]),
            random_lead_generator=random_lead_generator,
            grad_clip_norm=float(config["grad_clip_norm"]),
            amp_enabled=amp_enabled,
        )
        val_metrics = evaluate(
            student_val_view,
            val_loader,
            val_dataset,
            device,
            n_classes,
            amp_enabled,
        )
        score = float(val_metrics[monitor])
        improved = (
            score > best_score + min_delta
            if monitor_mode == "max"
            else score < best_score - min_delta
        )
        if improved:
            best_score = score
            best_epoch = epoch
            wait = 0
            (run_dir / "best_val_metrics.json").write_text(
                json.dumps(val_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        else:
            wait += 1

        row = {
            "epoch": epoch,
            "lr": learning_rate,
            "train_loss": train_metrics["loss"],
            "train_supervised_loss": train_metrics["supervised_loss"],
            "train_main_loss": train_metrics["main_loss"],
            "train_local_loss": train_metrics["local_loss"],
            "train_contrastive_loss": train_metrics["contrastive_loss"],
            "train_kd_loss": train_metrics["kd_loss"],
            "train_accuracy": train_metrics["accuracy"],
            "teacher_agreement": train_metrics["teacher_agreement"],
            "random_c4_fraction": train_metrics["random_c4_fraction"],
            "grad_norm": train_metrics["grad_norm"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_kappa": val_metrics["kappa"],
            "best_epoch": best_epoch,
            "best_score": best_score,
            "wait": wait,
        }
        history.append(row)
        write_history(run_dir / "history.csv", history)

        scheduler.step()
        state = checkpoint_state(
            student,
            optimizer,
            scheduler,
            scaler,
            epoch,
            best_score,
            best_epoch,
            wait,
            history,
            config,
            device,
        )
        torch.save(state, last_path)
        if improved:
            torch.save(state, best_path)

        print(
            f"epoch={epoch:03d}/{epochs} mode={kd_mode} "
            f"train_loss={float(train_metrics['loss']):.4f} "
            f"sup={float(train_metrics['supervised_loss']):.4f} "
            f"kd={float(train_metrics['kd_loss']):.4f} "
            f"train_acc={float(train_metrics['accuracy']):.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_mf1={val_metrics['macro_f1']:.4f} val_kappa={val_metrics['kappa']:.4f} "
            f"lr={learning_rate:.6g} wait={wait}/{patience}"
            f"{' *' if improved else ''}"
        )
        if wait >= patience:
            print(
                f"early_stop: {monitor} did not improve by {min_delta} "
                f"for {patience} epochs"
            )
            break

    assert_finite_module(student, "final student")
    summary = {
        "status": "completed",
        "kd_mode": kd_mode,
        "best_epoch": best_epoch,
        "validation_monitor": monitor,
        "best_validation_score": best_score,
        "best_checkpoint": str(best_path),
        "best_checkpoint_sha256": sha256(best_path),
        "best_val_metrics_sha256": sha256(run_dir / "best_val_metrics.json"),
        "initial_student_state_sha256": initial_student_state_sha256,
        "teacher_checkpoint_sha256": (
            sha256(teacher_checkpoint_path) if teacher_checkpoint_path else None
        ),
        "test_evaluated": False,
        "test_policy": "locked; independent evaluator remains val-only during development",
    }
    (run_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"best_epoch={best_epoch} best_{monitor}={best_score:.4f} test_evaluated=False")
    print(f"artifacts={run_dir}")


if __name__ == "__main__":
    main()
