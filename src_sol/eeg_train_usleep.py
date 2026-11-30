#!/usr/bin/env python3
"""Val-only, from-scratch U-Sleep pilot with paired random-lead controls.

Logical batches follow the existing RecordingBatchSampler exactly. Physical
microbatches are needed for raw-sample U-Sleep activations on the shared 10GB
GPU; weighted CE is normalized over the full logical batch, including tails.
BatchNorm still sees physical batches, not a fictitious batch of 16.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from eeg_eval import split_identity_sha256
from eeg_usleep_model import EEGUSleep
from eeg_train import (
    PROJECT_ROOT, AlternateLeadSplitDataset, EEGSplitDataset,
    compute_class_weights, cosine_schedule, evaluate, load_yaml, make_loader,
    resolve_path, set_seed, sha256, write_history, write_run_metadata,
)


def save_atomic(state, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def choose_inputs(paired_x, mode, generator, probability):
    if mode == "c3":
        return paired_x[:, :, 0, :].contiguous(), 0
    if mode != "random_lead":
        raise ValueError(f"Unknown training mode: {mode}")
    chosen = torch.rand((paired_x.shape[0],), generator=generator) < probability
    x = torch.where(chosen[:, None, None], paired_x[:, :, 1, :], paired_x[:, :, 0, :])
    return x.contiguous(), int(chosen.sum())


def optimize_batch(model, x, y, optimizer, scaler, weights, config, device):
    """One update; CE sum/denominator matches PyTorch weighted mean CE."""
    optimizer.zero_grad(set_to_none=True)
    denominator = weights.detach().cpu()[y].sum().to(device)
    total_loss, correct = 0.0, 0
    microbatch = int(config["micro_batch_size"])
    for start in range(0, len(x), microbatch):
        xx = x[start:start + microbatch].to(device)
        yy = y[start:start + microbatch].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=bool(config["amp"]) and device.type == "cuda"):
            logits = model(xx)
            loss = F.cross_entropy(logits.flatten(0, 1), yy.flatten(),
                weight=weights, label_smoothing=float(config["label_smoothing"]),
                reduction="sum") / denominator
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite microbatch CE: {loss.item()}")
        scaler.scale(loss).backward()
        total_loss += loss.item()
        correct += int((logits.detach().argmax(-1) == yy).sum())
    scaler.unscale_(optimizer)
    # Unlike historical runs, explicitly record skipped AMP updates. No hidden
    # precision or batch-size fallback is allowed.
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["grad_clip_norm"]))
    if not scaler.is_enabled() and not torch.isfinite(norm):
        raise FloatingPointError(f"Non-finite FP32 gradient norm: {norm.item()}")
    old_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    skipped = int(scaler.get_scale() < old_scale)
    return {"loss": total_loss, "correct": correct, "grad_norm": norm.item(),
            "skipped_updates": skipped}


def capture_rng(lead_generator):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
            "lead": lead_generator.get_state()}


def restore_rng(state, lead_generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    lead_generator.set_state(state["lead"].cpu())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    config_path = args.config.resolve()
    cfg = load_yaml(config_path)
    device = torch.device(cfg["device"])
    if device.type != "cuda":
        raise ValueError("This registered experiment requires GPU training")
    if cfg["train_mode"] not in {"c3", "random_lead"}:
        raise ValueError("Unregistered training mode")
    if cfg["architecture"] != "usleep" or cfg["input_mode"] != "c3":
        raise ValueError("Expected U-Sleep with C3 validation")
    if cfg["num_workers"] != 0:
        raise ValueError("Exact epoch-boundary RNG replay is registered with num_workers=0")
    set_seed(int(cfg["seed"]), seed_cuda=True)
    split_csv = resolve_path(cfg["split_csv"])
    if "split_identity_sha256" in cfg:   # released configs: split.csv holds machine-specific paths
        if split_identity_sha256(split_csv) != cfg["split_identity_sha256"]:
            raise ValueError("Frozen split identity mismatch")
    elif sha256(split_csv) != cfg["split_sha256"]:
        raise ValueError("Frozen split hash mismatch")
    model_path = resolve_path(cfg["model_config"])
    model_cfg = load_yaml(model_path)
    model = EEGUSleep(**model_cfg).to(device)
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config_path, run / "eeg_train.yaml")
    shutil.copy2(model_path, run / "eeg_model.yaml")
    for name in ("eeg_split.yaml", "eeg_preprocess.yaml"):
        shutil.copy2(PROJECT_ROOT / "configs" / name, run / name)
    # Preserve actual source bytes, not only post-hoc hashes.
    snapshot = run / "source_snapshot"
    snapshot.mkdir()
    for source in (PROJECT_ROOT / "src_sol").glob("*.py"):
        shutil.copy2(source, snapshot / source.name)
    shutil.copytree(PROJECT_ROOT / "third_party" / "braindecode_usleep", snapshot / "upstream")
    # Optional provenance pointer to a protocol document; the released configs carry none.
    protocol = resolve_path(cfg["protocol"]) if cfg.get("protocol") else None
    if protocol is not None:
        shutil.copy2(protocol, run / "protocol.md")
    alt = resolve_path(cfg["alternate_data_dir"])
    train = AlternateLeadSplitDataset(split_csv, "train", int(cfg["cache_size"]),
        alt, "paired", file_cache_policy=cfg["file_cache_policy"])
    val = EEGSplitDataset(split_csv, "val", int(cfg["cache_size"]),
        file_cache_policy=cfg["file_cache_policy"])
    train_loader, train_sampler = make_loader(train, int(cfg["batch_size"]), 0,
        int(cfg["seed"]), True, False)
    val_loader, val_sampler = make_loader(val, int(cfg["eval_batch_size"]), 0,
        int(cfg["seed"]), False, False)
    counts = train.class_counts(int(model_cfg["n_classes"]))
    weights = compute_class_weights(counts, float(cfg["class_weight_power"]), device,
                                    max_weight=float(cfg["class_weight_max"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]),
                                  weight_decay=float(cfg["weight_decay"]))
    scheduler = cosine_schedule(optimizer, int(cfg["epochs"]), int(cfg["warmup_epochs"]),
                                float(cfg["min_lr"]) / float(cfg["lr"]))
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg["amp"]))
    lead_generator = torch.Generator().manual_seed(int(cfg["seed"]) + 100000)
    history, start_epoch, best_score, best_epoch, wait = [], 1, -math.inf, 0, 0
    if args.resume:
        for name in ("eeg_train_usleep.py", "eeg_usleep_model.py", "eeg_usleep_backbone.py",
                     "eeg_usleep_compat.py", "eeg_train.py"):
            if sha256(args.resume.parent / "source_snapshot" / name) != sha256(PROJECT_ROOT / "src_sol" / name):
                raise ValueError(f"Resume computational source mismatch: {name}")
        previous = torch.load(args.resume, map_location="cpu", weights_only=False)
        if previous["config"] != cfg or previous["model_config"] != model_cfg:
            raise ValueError("Resume method/config mismatch")
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        scaler.load_state_dict(previous["scaler"])
        history = previous["history"]
        start_epoch = previous["epoch"] + 1
        best_score, best_epoch, wait = previous["best_score"], previous["best_epoch"], previous["wait"]
        for name in ("best.pt", "best_val_metrics.json"):
            shutil.copy2(args.resume.parent / name, run / name)
        restore_rng(previous["rng"], lead_generator)
    write_run_metadata(run, config_path, cfg, model_path, split_csv,
                       int(cfg["seed"]), device, alternate_data_dir=alt)
    metadata_path = run / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata.update({"protocol_sha256": sha256(protocol) if protocol is not None else None,
                     "resume_checkpoint": str(args.resume) if args.resume else None,
                     "upstream_commit": cfg["upstream_commit"],
                     "parameters": sum(p.numel() for p in model.parameters())})
    metadata_path.write_text(json.dumps(metadata, indent=2))
    (run / "class_distribution.json").write_text(json.dumps({
        "counts": counts.tolist(), "weights": weights.tolist()}, indent=2))
    print(f"run={run} mode={cfg['train_mode']} parameters={metadata['parameters']} "
          f"logical_batch={cfg['batch_size']} micro_batch={cfg['micro_batch_size']} "
          f"train_windows={len(train)} val_windows={len(val)} test=locked", flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start_epoch, int(cfg["epochs"]) + 1):
        if wait >= int(cfg["patience"]):
            break
        started = time.monotonic()
        train_sampler.set_epoch(epoch - 1)
        val_sampler.set_epoch(epoch - 1)
        model.train()
        loss_sum = correct = items = c4_count = window_count = skipped = 0
        for step, (paired, y, _, _) in enumerate(train_loader, 1):
            x, n_c4 = choose_inputs(paired, cfg["train_mode"], lead_generator,
                                    float(cfg["random_lead_probability"]))
            result = optimize_batch(model, x, y, optimizer, scaler, weights, cfg, device)
            loss_sum += result["loss"] * y.numel()
            correct += result["correct"]
            items += y.numel()
            c4_count += n_c4
            window_count += len(x)
            skipped += result["skipped_updates"]
            if step == 1 or step % int(cfg["log_every_steps"]) == 0:
                print(f"epoch={epoch} step={step}/{len(train_loader)} "
                      f"loss={loss_sum/items:.6f} skipped_amp_updates={skipped} "
                      f"peak_reserved={torch.cuda.max_memory_reserved(device)}", flush=True)
        metrics = evaluate(model, val_loader, val, device, int(model_cfg["n_classes"]), False)
        score = float(metrics["macro_f1"])
        if not np.isfinite(score):
            raise FloatingPointError("Non-finite validation macro-F1")
        improved = score > best_score + float(cfg["min_delta"])
        if improved:
            best_score, best_epoch, wait = score, epoch, 0
            (run / "best_val_metrics.json").write_text(json.dumps(metrics, indent=2))
        else:
            wait += 1
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
               "train_loss": loss_sum/items, "train_accuracy": correct/items,
               "random_c4_fraction": c4_count/window_count, "skipped_amp_updates": skipped,
               "val_macro_f1": score, "val_kappa": metrics["kappa"],
               "val_loss": metrics["loss"], "best_epoch": best_epoch, "wait": wait,
               "seconds": time.monotonic()-started,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
               "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
        history.append(row)
        scheduler.step()
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                 "config": cfg, "model_config": model_cfg, "epoch": epoch,
                 "best_epoch": best_epoch, "best_score": best_score, "wait": wait,
                 "history": history, "rng": capture_rng(lead_generator)}
        save_atomic(state, run / "last.pt")
        if improved:
            save_atomic(state, run / "best.pt")
        write_history(run / "history.csv", history)
        print(json.dumps(row), flush=True)
    summary = {"status": "completed", "best_epoch": best_epoch,
               "best_validation_score": best_score,
               "best_checkpoint_sha256": sha256(run / "best.pt"),
               "best_val_metrics_sha256": sha256(run / "best_val_metrics.json"),
               "test_evaluated": False}
    (run / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
