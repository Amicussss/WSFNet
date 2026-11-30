#!/usr/bin/env python3
"""Train and validate EEG_Amicus from the recording-level split manifest.

Test evaluation intentionally lives in ``eeg_eval.py``.  Keeping it out of the
training process prevents a new test result from being emitted for every model
development run.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    matthews_corrcoef,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler

from eeg_model import EEG_Amicus, EEGMultiLeadTeacher, load_model_config


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "eeg_train.yaml"
CLASS_NAMES = ["Wake", "N1", "N2", "N3", "REM"]
RUNTIME_ENVIRONMENT_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
FILE_CACHE_POLICIES = {"default", "drop_after_load"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EEG_Amicus")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return dict(yaml.safe_load(file))


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def resolve_dataset_paths(config: dict[str, Any]) -> dict[str, Any]:
    """Derive split_csv/run_root from ``dataset`` when they are left null.

    split_csv -> data/meta_data_<dataset>/split.csv
    run_root  -> runs/eeg_train_<dataset>
    An explicit non-null value in the config always wins.
    """
    dataset = str(config["dataset"]).lower()
    resolved = dict(config)
    resolved["dataset"] = dataset
    if not resolved.get("split_csv"):
        resolved["split_csv"] = f"data/meta_data_{dataset}/split.csv"
    if not resolved.get("run_root"):
        resolved["run_root"] = f"runs/eeg_train_{dataset}"
    return resolved


def set_seed(seed: int, *, seed_cuda: bool) -> None:
    """Seed only the backends selected by the caller's explicit device.

    A CPU-only entry point must not probe CUDA as a side effect: driver
    initialization can block even when no CUDA tensor will ever be created.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if seed_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def runtime_environment() -> dict[str, str | None]:
    """Capture process-affecting device visibility and thread settings."""
    return {key: os.environ.get(key) for key in RUNTIME_ENVIRONMENT_KEYS}


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def validate_file_cache_policy(value: str) -> str:
    policy = value.lower()
    if policy not in FILE_CACHE_POLICIES:
        raise ValueError(
            f"Unknown file_cache_policy={value!r}; expected one of "
            f"{sorted(FILE_CACHE_POLICIES)}"
        )
    if policy == "drop_after_load" and (
        not hasattr(os, "posix_fadvise")
        or not hasattr(os, "POSIX_FADV_DONTNEED")
    ):
        raise RuntimeError(
            "file_cache_policy='drop_after_load' requires "
            "os.posix_fadvise and POSIX_FADV_DONTNEED"
        )
    return policy


@contextmanager
def open_npz(path: str | Path, file_cache_policy: str) -> Iterator[Any]:
    """Open one NPZ and optionally discard its clean page-cache residency.

    ``drop_after_load`` exists because two observed D3 runs were killed by
    systemd-oomd after repeated C3/C4 NPZ scans charged roughly 100 GiB of
    clean file cache to the user cgroup.  The advice is issued only after the
    requested arrays have been materialized by ``np.load``; it does not alter
    file bytes, returned arrays, sample order, or any optimization variable.
    Offset/length 0 asks Linux to cover the whole file.  Failure is raised
    explicitly rather than silently reverting to the pressure-producing path.
    """
    policy = validate_file_cache_policy(file_cache_policy)
    if policy == "default":
        with np.load(path) as data:
            yield data
        return

    with open(path, "rb") as file:
        with np.load(file) as data:
            yield data
        try:
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError as error:
            raise OSError(
                error.errno,
                f"POSIX_FADV_DONTNEED failed for NPZ: {path}",
                str(path),
            ) from error


class EEGSplitDataset(Dataset):
    """Load fixed-length windows while caching normalized full recordings."""

    def __init__(
        self,
        split_csv: Path,
        split_name: str,
        cache_size: int,
        normalize: bool = True,
        file_cache_policy: str = "default",
    ) -> None:
        rows: list[tuple[str, int, int, float, float]] = []
        with open(split_csv, "r", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if row["split"] == split_name:
                    rows.append(
                        (
                            row["split_path"],
                            int(row["start_epoch"]),
                            int(row["end_epoch"]),
                            float(row["record_mean"]),
                            float(row["record_std"]),
                        )
                    )
        if not rows:
            raise ValueError(f"No windows for split={split_name!r} in {split_csv}")

        self.rows = rows
        self.split_name = split_name
        self.cache_size = cache_size
        self.normalize = normalize
        self.file_cache_policy = validate_file_cache_policy(file_cache_policy)
        self.cache: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()

        self.record_paths = list(dict.fromkeys(path for path, _, _, _, _ in rows))
        self.record_to_id = {path: index for index, path in enumerate(self.record_paths)}
        grouped: dict[int, list[int]] = defaultdict(list)
        for index, (path, _, _, _, _) in enumerate(rows):
            grouped[self.record_to_id[path]].append(index)
        self.indices_by_record = dict(grouped)

    def _load(self, path: str) -> tuple[np.ndarray, np.ndarray]:
        cached = self.cache.get(path)
        if cached is not None:
            self.cache.move_to_end(path)
            return cached

        with open_npz(path, self.file_cache_policy) as data:
            x = data["x"].astype(np.float32, copy=False)
            y = data["y"].astype(np.int64, copy=False)
        arrays = x, y
        self.cache[path] = arrays
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return arrays

    def load_targets(self, record_id: int) -> np.ndarray:
        path = self.record_paths[record_id]
        with open_npz(path, self.file_cache_policy) as data:
            return data["y"].astype(np.int64, copy=True)

    def class_counts(self, n_classes: int) -> np.ndarray:
        counts = np.zeros(n_classes, dtype=np.int64)
        for record_id in range(len(self.record_paths)):
            counts += np.bincount(self.load_targets(record_id), minlength=n_classes)
        return counts

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        path, start, end, mean, std = self.rows[index]
        x_full, y_full = self._load(path)
        x = x_full[start:end]
        if self.normalize:
            x = (x - mean) / std
        return (
            torch.from_numpy(x),
            torch.from_numpy(y_full[start:end]),
            self.record_to_id[path],
            start,
        )


class AlternateLeadSplitDataset(EEGSplitDataset):
    """Use C4 alone or construct parameter-matched two-lead teacher inputs.

    The canonical split continues to reference C3 NPZ files.  A C4 NPZ with
    the same filename is resolved from ``alternate_data_dir`` and must have
    byte-aligned labels and signal shape.  No record is silently dropped.
    """

    VALID_MODES = {"c4", "duplicate", "paired"}

    def __init__(
        self,
        split_csv: Path,
        split_name: str,
        cache_size: int,
        alternate_data_dir: Path,
        input_mode: str,
        file_cache_policy: str = "default",
    ) -> None:
        super().__init__(
            split_csv,
            split_name,
            cache_size,
            normalize=False,
            file_cache_policy=file_cache_policy,
        )
        if input_mode not in self.VALID_MODES:
            raise ValueError(f"Unknown alternate-lead input_mode: {input_mode!r}")
        self.input_mode = input_mode
        self.alternate_data_dir = alternate_data_dir.resolve()
        self.alternate_cache: OrderedDict[
            str, tuple[np.ndarray, np.ndarray, float, float]
        ] = OrderedDict()
        missing = [
            self.alternate_data_dir / Path(path).name
            for path in self.record_paths
            if not (self.alternate_data_dir / Path(path).name).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing)} alternate-lead NPZ files; first={missing[0]}"
            )

    def _load_alternate(
        self, canonical_path: str
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        alternate_path = str(self.alternate_data_dir / Path(canonical_path).name)
        cached = self.alternate_cache.get(alternate_path)
        if cached is not None:
            self.alternate_cache.move_to_end(alternate_path)
            return cached
        with open_npz(alternate_path, self.file_cache_policy) as data:
            x = data["x"].astype(np.float32, copy=False)
            y = data["y"].astype(np.int64, copy=False)
            mean = float(data["record_mean"])
            std = float(data["record_std"])
        if not np.isfinite(std) or std <= 0:
            raise ValueError(f"Invalid alternate-lead record_std={std}: {alternate_path}")
        arrays = x, y, mean, std
        self.alternate_cache[alternate_path] = arrays
        if len(self.alternate_cache) > self.cache_size:
            self.alternate_cache.popitem(last=False)
        return arrays

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        path, start, end, c3_mean, c3_std = self.rows[index]
        c3_x, c3_y = self._load(path)
        c4_x, c4_y, c4_mean, c4_std = self._load_alternate(path)
        if c3_x.shape != c4_x.shape:
            raise ValueError(
                f"Lead shape mismatch for {Path(path).name}: C3={c3_x.shape} C4={c4_x.shape}"
            )
        if not np.array_equal(c3_y, c4_y):
            raise ValueError(f"Lead label mismatch for {Path(path).name}")

        c3 = ((c3_x[start:end] - c3_mean) / c3_std).astype(np.float32, copy=False)
        c4 = ((c4_x[start:end] - c4_mean) / c4_std).astype(np.float32, copy=False)
        if self.input_mode == "c4":
            x = c4
        elif self.input_mode == "duplicate":
            x = np.stack((c3, c3), axis=1)
        else:
            x = np.stack((c3, c4), axis=1)
        return (
            torch.from_numpy(x),
            torch.from_numpy(c3_y[start:end]),
            self.record_to_id[path],
            start,
        )


class RecordingBatchSampler(Sampler[list[int]]):
    """Shuffle recordings while keeping each recording's windows cache-local."""

    def __init__(
        self,
        dataset: EEGSplitDataset,
        batch_size: int,
        seed: int,
        shuffle: bool,
    ) -> None:
        self.groups = [list(indices) for indices in dataset.indices_by_record.values()]
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _batches(self) -> list[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        groups = [list(group) for group in self.groups]
        if self.shuffle:
            rng.shuffle(groups)
            for group in groups:
                rng.shuffle(group)

        batches: list[list[int]] = []
        pending: list[int] = []
        for group in groups:
            while len(group) > self.batch_size:
                if pending:
                    batches.append(pending)
                    pending = []
                batches.append(group[: self.batch_size])
                group = group[self.batch_size :]
            if pending and len(pending) + len(group) > self.batch_size:
                batches.append(pending)
                pending = []
            pending.extend(group)
        if pending:
            batches.append(pending)
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        yield from self._batches()

    def __len__(self) -> int:
        return len(self._batches())


def make_loader(
    dataset: EEGSplitDataset,
    batch_size: int,
    num_workers: int,
    seed: int,
    shuffle: bool,
    pin_memory: bool,
) -> tuple[DataLoader, RecordingBatchSampler]:
    sampler = RecordingBatchSampler(dataset, batch_size, seed, shuffle)
    generator = torch.Generator().manual_seed(seed)
    loader_options: dict[str, Any] = {
        "batch_sampler": sampler,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "worker_init_fn": seed_worker,
        "generator": generator,
    }
    if num_workers > 0:
        loader_options.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(dataset, **loader_options), sampler


def compute_class_weights(
    counts: np.ndarray,
    power: float,
    device: torch.device,
    max_weight: float | None = None,
) -> torch.Tensor:
    if np.any(counts == 0):
        missing = [CLASS_NAMES[index] for index in np.flatnonzero(counts == 0)]
        raise ValueError(f"Training split has no samples for classes: {missing}")
    frequencies = counts / counts.sum()
    weights = np.power(frequencies, -power)
    weights /= weights.mean()
    if max_weight is not None:
        # Cap post-normalization so no single class (e.g. N3) dominates the loss.
        weights = np.minimum(weights, max_weight)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def supervised_contrastive_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    features = F.normalize(features.reshape(-1, features.shape[-1]).float(), dim=-1)
    labels = labels.reshape(-1)
    similarity = features @ features.T / temperature
    diagonal = torch.eye(similarity.shape[0], dtype=torch.bool, device=similarity.device)
    positive_mask = labels[:, None].eq(labels[None, :]) & ~diagonal

    similarity = similarity - similarity.max(dim=1, keepdim=True).values.detach()
    exp_similarity = torch.exp(similarity).masked_fill(diagonal, 0.0)
    log_probability = similarity - torch.log(exp_similarity.sum(dim=1, keepdim=True))
    positive_count = positive_mask.sum(dim=1)
    valid = positive_count > 0
    mean_log_probability = (
        (log_probability * positive_mask).sum(dim=1)[valid] / positive_count[valid]
    )
    return -mean_log_probability.mean()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    class_weights: torch.Tensor,
    label_smoothing: float,
    auxiliary_weight: float,
    contrastive_weight: float,
    contrastive_temperature: float,
    grad_clip_norm: float,
    amp_enabled: bool,
) -> dict[str, float]:
    model.train()
    totals = defaultdict(float)
    total_items = 0

    for x, y, _, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            output = model(x, return_features=True)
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
            loss = main_loss + auxiliary_weight * local_loss + contrastive_weight * contrastive_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Non-finite training loss: "
                f"main={float(main_loss.detach())}, local={float(local_loss.detach())}, "
                f"contrastive={float(contrastive_loss.detach())}"
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        n_items = y.numel()
        total_items += n_items
        totals["loss"] += float(loss.detach()) * n_items
        totals["main_loss"] += float(main_loss.detach()) * n_items
        totals["local_loss"] += float(local_loss.detach()) * n_items
        totals["contrastive_loss"] += float(contrastive_loss.detach()) * n_items
        totals["correct"] += int((logits.argmax(dim=-1) == y).sum())
        totals["grad_norm"] += float(grad_norm)
        totals["batches"] += 1

    return {
        "loss": totals["loss"] / total_items,
        "main_loss": totals["main_loss"] / total_items,
        "local_loss": totals["local_loss"] / total_items,
        "contrastive_loss": totals["contrastive_loss"] / total_items,
        "accuracy": totals["correct"] / total_items,
        "grad_norm": totals["grad_norm"] / totals["batches"],
    }


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    dataset: EEGSplitDataset,
    device: torch.device,
    n_classes: int,
    amp_enabled: bool,
) -> dict[str, Any]:
    """Average overlapping-window logits, then score every covered epoch once."""
    outputs = collect_epoch_outputs(
        model=model,
        loader=loader,
        dataset=dataset,
        device=device,
        n_classes=n_classes,
        amp_enabled=amp_enabled,
    )
    return score_epoch_outputs(
        logits=outputs["logits"],
        labels=outputs["labels"],
        n_classes=n_classes,
        uncovered_epochs=outputs["uncovered_epochs"],
        maximum_window_coverage=outputs["maximum_window_coverage"],
    )


def collect_epoch_outputs(
    model: nn.Module,
    loader: DataLoader,
    dataset: EEGSplitDataset,
    device: torch.device,
    n_classes: int,
    amp_enabled: bool,
) -> dict[str, Any]:
    """Return aligned covered-epoch logits, labels and record/epoch identities.

    This is the single inference implementation shared by training-time val,
    the independent evaluator and ensemble analysis.  Overlapping windows are
    averaged before an epoch is emitted, matching the historical metric path.
    """
    model.eval()
    targets_by_record = [
        dataset.load_targets(record_id) for record_id in range(len(dataset.record_paths))
    ]
    lengths = np.asarray([len(targets) for targets in targets_by_record], dtype=np.int64)
    offsets = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(lengths)])
    logit_sums = np.zeros((int(offsets[-1]), n_classes), dtype=np.float32)
    coverage = np.zeros(int(offsets[-1]), dtype=np.int16)
    record_ids_by_epoch = np.empty(int(offsets[-1]), dtype=np.int32)
    epoch_indices = np.empty(int(offsets[-1]), dtype=np.int32)
    for record_id, length in enumerate(lengths):
        start = int(offsets[record_id])
        end = int(offsets[record_id + 1])
        record_ids_by_epoch[start:end] = record_id
        epoch_indices[start:end] = np.arange(int(length), dtype=np.int32)

    with torch.inference_mode():
        for x, _, record_ids, starts in loader:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                logits = model(x)
            logits_np = logits.float().cpu().numpy()
            record_ids_np = record_ids.numpy()
            starts_np = starts.numpy()
            epoch_positions = np.arange(logits_np.shape[1], dtype=np.int64)
            global_indices = (
                offsets[record_ids_np, None] + starts_np[:, None] + epoch_positions[None, :]
            )
            np.add.at(logit_sums, global_indices.reshape(-1), logits_np.reshape(-1, n_classes))
            np.add.at(coverage, global_indices.reshape(-1), 1)

    targets = np.concatenate(targets_by_record)
    covered = coverage > 0
    averaged_logits = logit_sums[covered] / coverage[covered, None]
    labels = targets[covered]
    return {
        "logits": averaged_logits,
        "labels": labels,
        "record_ids": record_ids_by_epoch[covered],
        "epoch_indices": epoch_indices[covered],
        "record_paths": list(dataset.record_paths),
        "uncovered_epochs": int((~covered).sum()),
        "maximum_window_coverage": int(coverage.max()),
    }


def score_epoch_outputs(
    logits: np.ndarray,
    labels: np.ndarray,
    n_classes: int,
    uncovered_epochs: int = 0,
    maximum_window_coverage: int = 1,
) -> dict[str, Any]:
    """Score already aligned epoch logits with the canonical project metrics."""
    predictions = logits.argmax(axis=1)
    loss = F.cross_entropy(
        torch.from_numpy(logits), torch.from_numpy(labels)
    ).item()

    report = classification_report(
        labels,
        predictions,
        labels=np.arange(n_classes),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        name: {
            "precision": report[name]["precision"],
            "recall": report[name]["recall"],
            "f1": report[name]["f1-score"],
            "support": int(report[name]["support"]),
        }
        for name in CLASS_NAMES
    }
    return {
        "loss": loss,
        "accuracy": float((predictions == labels).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "kappa": float(cohen_kappa_score(labels, predictions)),
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=np.arange(n_classes)
        ).tolist(),
        "unique_epochs": int(len(labels)),
        "uncovered_epochs": int(uncovered_epochs),
        "maximum_window_coverage": int(maximum_window_coverage),
    }


def cosine_schedule(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    def multiplier(epoch_index: int) -> float:
        if epoch_index < warmup_epochs:
            return (epoch_index + 1) / warmup_epochs
        progress = (epoch_index - warmup_epochs) / max(1, epochs - warmup_epochs - 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_snapshot_manifest() -> dict[str, Any]:
    """Hash the executable project sources used by a run.

    SOL currently sits outside a discoverable Git worktree, so a content hash
    is the reproducible code identity rather than silently leaving provenance
    as ``git_commit=null``.
    """
    candidates: set[Path] = set()
    candidates.update((PROJECT_ROOT / "src_sol").glob("*.py"))
    candidates.update((PROJECT_ROOT / "data").glob("*.py"))
    candidates.update((PROJECT_ROOT / "configs").rglob("*.yaml"))
    for name in ("DATASETS.md", "CONTENT.md"):
        path = PROJECT_ROOT / name
        if path.is_file():
            candidates.add(path)

    digest = hashlib.sha256()
    files: dict[str, str] = {}
    for path in sorted(candidates):
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        file_hash = sha256(path)
        files[relative] = file_hash
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_hash.encode("ascii"))
        digest.update(b"\n")
    return {"sha256": digest.hexdigest(), "files": files}


def split_subject_manifest(split_csv: Path) -> dict[str, Any]:
    """Hash the recording-to-split assignment independently of window rows."""
    assignments: set[tuple[str, str]] = set()
    with open(split_csv, "r", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            assignments.add((row["split"], Path(row["split_path"]).name))
    ordered = sorted(assignments)
    digest = hashlib.sha256()
    counts: dict[str, int] = defaultdict(int)
    for split, record_name in ordered:
        digest.update(f"{split}\t{record_name}\n".encode("utf-8"))
        counts[split] += 1
    return {
        "sha256": digest.hexdigest(),
        "record_counts": dict(sorted(counts.items())),
        "records": len(ordered),
    }


def npz_manifest(split_csv: Path) -> dict[str, Any]:
    """Hash the ordered NPZ filename/size manifest referenced by the split.

    This deliberately hashes a manifest rather than every multi-megabyte NPZ
    payload at each training launch.  The preprocessing ``index.csv`` content
    hash is recorded alongside it when present.
    """
    paths: set[Path] = set()
    with open(split_csv, "r", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            paths.add(Path(row["split_path"]).resolve())
    if not paths:
        raise ValueError(f"Split has no NPZ paths: {split_csv}")

    digest = hashlib.sha256()
    total_bytes = 0
    for path in sorted(paths):
        if not path.is_file():
            raise FileNotFoundError(f"Split references missing NPZ: {path}")
        size = path.stat().st_size
        total_bytes += size
        digest.update(f"{path.name}\t{size}\n".encode("utf-8"))

    dataset_root = next(iter(paths)).parent
    index_path = dataset_root / "index.csv"
    return {
        "sha256": digest.hexdigest(),
        "records": len(paths),
        "total_bytes": total_bytes,
        "dataset_root": str(dataset_root),
        "index_csv": str(index_path) if index_path.is_file() else None,
        "index_sha256": sha256(index_path) if index_path.is_file() else None,
    }


def alternate_npz_manifest(split_csv: Path, data_dir: Path) -> dict[str, Any]:
    """Hash alternate-lead files mapped one-to-one from the canonical split."""
    names: set[str] = set()
    with open(split_csv, "r", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            names.add(Path(row["split_path"]).name)
    digest = hashlib.sha256()
    total_bytes = 0
    for name in sorted(names):
        path = data_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing alternate-lead NPZ: {path}")
        size = path.stat().st_size
        total_bytes += size
        digest.update(f"{name}\t{size}\n".encode("utf-8"))
    index_path = data_dir / "index.csv"
    return {
        "sha256": digest.hexdigest(),
        "records": len(names),
        "total_bytes": total_bytes,
        "dataset_root": str(data_dir),
        "index_csv": str(index_path) if index_path.is_file() else None,
        "index_sha256": sha256(index_path) if index_path.is_file() else None,
    }


def git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def write_run_metadata(
    run_dir: Path,
    config_path: Path,
    config: dict[str, Any],
    model_config_path: Path,
    split_csv: Path,
    seed: int,
    device: torch.device,
    alternate_data_dir: Path | None = None,
) -> None:
    commit = git_commit()
    metadata = {
        "provenance_schema": 2,
        "created_at": datetime.now().astimezone().isoformat(),
        "command": [sys.executable, *sys.argv],
        "git_commit": commit,
        "code_identity": "git_commit" if commit is not None else "code_snapshot_sha256",
        "code_snapshot": code_snapshot_manifest(),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "runtime_environment": runtime_environment(),
        "seed": seed,
        "config_path": str(config_path),
        "model_config_path": str(model_config_path),
        "split_csv": str(split_csv),
        "split_sha256": sha256(split_csv),
        "split_subject_manifest": split_subject_manifest(split_csv),
        "npz_manifest": npz_manifest(split_csv),
        "alternate_npz_manifest": (
            alternate_npz_manifest(split_csv, alternate_data_dir)
            if alternate_data_dir is not None
            else None
        ),
        "config_sha256": {
            "train": sha256(config_path),
            "model": sha256(model_config_path),
            "preprocess": sha256(PROJECT_ROOT / "configs" / "eeg_preprocess.yaml"),
            "split": sha256(PROJECT_ROOT / "configs" / "eeg_split.yaml"),
        },
        "config": config,
    }
    with open(run_dir / "metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)


def write_history(path: Path, history: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def checkpoint_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_score: float,
    best_epoch: int,
    wait: int,
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "best_score": best_score,
        "best_epoch": best_epoch,
        "wait": wait,
        "history": history,
    }


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = resolve_dataset_paths(load_yaml(config_path))
    seed = int(config["seed"])
    device = torch.device(str(config["device"]))
    set_seed(seed, seed_cuda=device.type == "cuda")

    split_csv = resolve_path(config["split_csv"])
    model_config_path = resolve_path(config["model_config"])
    run_root = resolve_path(config["run_root"])
    model_config = load_model_config(model_config_path)
    n_classes = int(model_config["n_classes"])
    if n_classes != len(CLASS_NAMES):
        raise ValueError(f"Expected {len(CLASS_NAMES)} classes, model config has {n_classes}")

    run_dir = run_root / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config_path, run_dir / "eeg_train.yaml")
    shutil.copy2(model_config_path, run_dir / "eeg_model.yaml")
    for config_name in ("eeg_preprocess.yaml", "eeg_split.yaml"):
        source = PROJECT_ROOT / "configs" / config_name
        shutil.copy2(source, run_dir / config_name)

    cache_size = int(config["cache_size"])
    file_cache_policy = validate_file_cache_policy(
        str(config.get("file_cache_policy", "default"))
    )
    input_mode = str(config.get("input_mode", "c3")).lower()
    architecture = str(config.get("architecture", "single")).lower()
    alternate_data_dir: Path | None = None
    if input_mode == "c3":
        train_dataset = EEGSplitDataset(
            split_csv,
            "train",
            cache_size,
            file_cache_policy=file_cache_policy,
        )
        val_dataset = EEGSplitDataset(
            split_csv,
            "val",
            cache_size,
            file_cache_policy=file_cache_policy,
        )
    else:
        if not config.get("alternate_data_dir"):
            raise ValueError(f"input_mode={input_mode!r} requires alternate_data_dir")
        alternate_data_dir = resolve_path(config["alternate_data_dir"])
        train_dataset = AlternateLeadSplitDataset(
            split_csv,
            "train",
            cache_size,
            alternate_data_dir,
            input_mode,
            file_cache_policy=file_cache_policy,
        )
        val_dataset = AlternateLeadSplitDataset(
            split_csv,
            "val",
            cache_size,
            alternate_data_dir,
            input_mode,
            file_cache_policy=file_cache_policy,
        )

    if architecture == "single":
        if input_mode not in {"c3", "c4"}:
            raise ValueError(
                f"architecture='single' is incompatible with input_mode={input_mode!r}"
            )
        model: nn.Module = EEG_Amicus(**model_config).to(device)
    elif architecture == "multi_lead_teacher":
        if input_mode not in {"duplicate", "paired"}:
            raise ValueError(
                "architecture='multi_lead_teacher' requires input_mode='duplicate' or 'paired'"
            )
        model = EEGMultiLeadTeacher(**model_config).to(device)
    else:
        raise ValueError(f"Unknown architecture: {architecture!r}")

    class_counts = train_dataset.class_counts(n_classes)
    class_weight_max = config.get("class_weight_max")
    class_weights = compute_class_weights(
        class_counts,
        float(config["class_weight_power"]),
        device,
        max_weight=float(class_weight_max) if class_weight_max is not None else None,
    )

    batch_size = int(config["batch_size"])
    num_workers = int(config["num_workers"])
    pin_memory = device.type == "cuda"
    train_loader, train_sampler = make_loader(
        train_dataset, batch_size, num_workers, seed, True, pin_memory
    )
    val_loader, val_sampler = make_loader(
        val_dataset, batch_size, num_workers, seed, False, pin_memory
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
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
    amp_enabled = bool(config["amp"]) and device.type == "cuda"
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
    resume_path = args.resume or (
        resolve_path(config["resume"]) if config.get("resume") else None
    )
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_score = float(checkpoint["best_score"])
        best_epoch = int(checkpoint["best_epoch"])
        wait = int(checkpoint["wait"])
        history = list(checkpoint["history"])
        previous_best = resume_path.parent / "best.pt"
        if not previous_best.exists():
            raise FileNotFoundError(f"Resume run has no best checkpoint: {previous_best}")
        previous_best_metrics = resume_path.parent / "best_val_metrics.json"
        if not previous_best_metrics.exists():
            raise FileNotFoundError(
                "Resume run has no metrics for its best checkpoint: "
                f"{previous_best_metrics}"
            )
        shutil.copy2(previous_best, best_path)
        shutil.copy2(previous_best_metrics, run_dir / "best_val_metrics.json")

    write_run_metadata(
        run_dir,
        config_path,
        config,
        model_config_path,
        split_csv,
        seed,
        device,
        alternate_data_dir=alternate_data_dir,
    )
    with open(run_dir / "class_distribution.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                "counts": dict(zip(CLASS_NAMES, class_counts.tolist())),
                "weights": dict(zip(CLASS_NAMES, class_weights.cpu().tolist())),
                "power": float(config["class_weight_power"]),
                "max_weight": config.get("class_weight_max"),
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"run={run_dir} device={device} architecture={architecture} "
        f"input_mode={input_mode} file_cache_policy={file_cache_policy} parameters="
        f"{sum(parameter.numel() for parameter in model.parameters()):,}"
    )
    print(
        f"windows train={len(train_dataset)} val={len(val_dataset)} "
        f"batches train={len(train_loader)} val={len(val_loader)}"
    )
    print(f"class_counts={class_counts.tolist()} class_weights={class_weights.cpu().tolist()}")

    patience = int(config["patience"])
    min_delta = float(config["min_delta"])

    for epoch in range(start_epoch, epochs + 1):
        train_sampler.set_epoch(epoch - 1)
        val_sampler.set_epoch(epoch - 1)
        learning_rate = optimizer.param_groups[0]["lr"]
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            class_weights=class_weights,
            label_smoothing=float(config["label_smoothing"]),
            auxiliary_weight=float(config["auxiliary_loss_weight"]),
            contrastive_weight=float(config["contrastive_loss_weight"]),
            contrastive_temperature=float(config["contrastive_temperature"]),
            grad_clip_norm=float(config["grad_clip_norm"]),
            amp_enabled=amp_enabled,
        )
        val_metrics = evaluate(
            model, val_loader, val_dataset, device, n_classes, amp_enabled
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
            with open(run_dir / "best_val_metrics.json", "w", encoding="utf-8") as file:
                json.dump(val_metrics, file, ensure_ascii=False, indent=2)
        else:
            wait += 1

        row = {
            "epoch": epoch,
            "lr": learning_rate,
            "train_loss": train_metrics["loss"],
            "train_main_loss": train_metrics["main_loss"],
            "train_local_loss": train_metrics["local_loss"],
            "train_contrastive_loss": train_metrics["contrastive_loss"],
            "train_accuracy": train_metrics["accuracy"],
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
            model, optimizer, scheduler, scaler, epoch, best_score, best_epoch, wait, history
        )
        torch.save(state, last_path)
        if improved:
            torch.save(state, best_path)

        print(
            f"epoch={epoch:03d}/{epochs} train_loss={train_metrics['loss']:.4f} "
            f"train_acc={train_metrics['accuracy']:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} val_mf1={val_metrics['macro_f1']:.4f} "
            f"val_kappa={val_metrics['kappa']:.4f} lr={learning_rate:.6g} "
            f"wait={wait}/{patience}{' *' if improved else ''}"
        )
        if wait >= patience:
            print(f"early_stop: {monitor} did not improve by {min_delta} for {patience} epochs")
            break

    summary = {
        "status": "completed",
        "best_epoch": best_epoch,
        "validation_monitor": monitor,
        "best_validation_score": best_score,
        "best_checkpoint": str(best_path),
        "best_checkpoint_sha256": sha256(best_path),
        "best_val_metrics_sha256": sha256(run_dir / "best_val_metrics.json"),
        "test_evaluated": False,
        "test_policy": "independent evaluator only after method freeze",
    }
    with open(run_dir / "training_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print(f"best_epoch={best_epoch} best_{monitor}={best_score:.4f} test_evaluated=False")
    print(f"artifacts={run_dir}")


if __name__ == "__main__":
    main()
