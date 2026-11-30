#!/usr/bin/env python3
"""Create a reproducible recording-level split and fixed-length window manifest."""
from __future__ import annotations

import csv
import hashlib
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "eeg_split.yaml"
CLASS_NAMES = ["Wake", "N1", "N2", "N3", "REM"]


def load_config(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return dict(yaml.safe_load(file))


def resolve_dataset_config(config: dict[str, Any]) -> dict[str, Any]:
    """Fold the selected dataset's paths into the top-level config.

    ``data_dir`` comes from the ``<dataset>`` section; ``out_dir`` derives to
    ``data/meta_data_<dataset>`` when left null. Everything else is shared.
    """
    dataset = str(config["dataset"]).lower()
    if dataset not in config:
        raise KeyError(f"No '{dataset}' section in split config")
    resolved = dict(config)
    resolved["dataset"] = dataset
    resolved["data_dir"] = config[dataset]["data_dir"]
    if not resolved.get("out_dir"):
        resolved["out_dir"] = f"data/meta_data_{dataset}"
    return resolved


def discover_records(data_dir: Path) -> list[Path]:
    records = sorted(data_dir.glob("*.npz"))
    if not records:
        raise FileNotFoundError(f"No npz files found in {data_dir}")
    return records


def subject_key(stem: str, dataset: str) -> str:
    """Map a record stem to its subject id, per dataset.

    Sleep-EDF encodes subject+night in the first 5 chars (``SC4ss``/``ST7ss``);
    the same subject's two nights differ only past char 5 (``SC4001E0`` vs
    ``SC4002E0`` -> both ``SC400``), so ``stem[:5]`` groups a subject's nights.
    SHHS is one night per subject with a unique record id (``shhs1-204083``),
    so the full stem *is* the subject key. A hard-coded ``stem[:5]`` would wrongly
    collapse every SHHS record into a single "subject" (``shhs``), so the key is
    dataset-aware.
    """
    if dataset == "sleepedf":
        return stem[:5]
    return stem


def split_records(
    records: list[Path],
    train_ratio: float,
    val_ratio: float,
    seed: int,
    dataset: str,
) -> dict[str, list[Path]]:
    """Subject-level split: shuffle unique subjects, then assign every record of
    a subject (both Sleep-EDF nights included) to the same split. This prevents
    the same subject appearing in more than one split, which otherwise leaks
    subject identity from train into val/test.
    """
    subjects_to_records: dict[str, list[Path]] = {}
    for record in records:
        subjects_to_records.setdefault(subject_key(record.stem, dataset), []).append(record)

    subjects = sorted(subjects_to_records)
    random.Random(seed).shuffle(subjects)
    n_train = int(len(subjects) * train_ratio)
    n_val = int(len(subjects) * val_ratio)
    subject_splits = {
        "train": subjects[:n_train],
        "val": subjects[n_train : n_train + n_val],
        "test": subjects[n_train + n_val :],
    }
    return {
        split_name: [
            record
            for subject in subject_ids
            for record in subjects_to_records[subject]
        ]
        for split_name, subject_ids in subject_splits.items()
    }


def window_starts(
    n_epochs: int,
    seq_len: int,
    stride: int,
    include_last: bool,
) -> list[int]:
    if n_epochs < seq_len:
        return []
    starts = list(range(0, n_epochs - seq_len + 1, stride))
    final_start = n_epochs - seq_len
    if include_last and starts[-1] != final_start:
        starts.append(final_start)
    return starts


def record_segments(data: Any, n_epochs: int) -> np.ndarray:
    """Contiguous-valid segment ranges for a record, in collapsed index space.

    Prefers the ``segments`` array written by the gap-aware preprocessor. Legacy
    NPZ without it (e.g. the reused SHHS products) fall back to a single segment
    spanning the whole record, preserving the previous whole-record behaviour.
    """
    if "segments" in data:
        segments = np.asarray(data["segments"], dtype=np.int64).reshape(-1, 2)
        if segments.size:
            return segments
    return np.asarray([[0, n_epochs]], dtype=np.int64)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(
    output_dir: Path,
    splits: dict[str, list[Path]],
    seq_len: int,
    stride: int,
    include_last: bool,
    config: dict[str, Any],
    subjects_by_split: dict[str, list[str]],
    subject_overlaps: dict[str, list[str]],
) -> tuple[Path, dict[str, Any]]:
    manifest_path = output_dir / "split.csv"
    fields = [
        "split",
        "split_path",
        "start_epoch",
        "end_epoch",
        "record_mean",
        "record_std",
    ]
    summary: dict[str, Any] = {}

    with open(manifest_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for split_name in ("train", "val", "test"):
            n_windows = 0
            n_epochs = 0
            n_covered = 0
            window_epoch_predictions = 0
            dropped_short_segments = 0
            dropped_short_epochs = 0
            label_counts = np.zeros(len(CLASS_NAMES), dtype=np.int64)
            record_ids = []

            for path in splits[split_name]:
                with np.load(path) as data:
                    x = data["x"]
                    y = data["y"].astype(np.int64, copy=False)
                    mean = float(x.mean())
                    std = float(x.std())
                    segments = record_segments(data, len(y))
                if std == 0.0:
                    raise ValueError(f"Recording has zero EEG variance: {path}")

                covered = np.zeros(len(y), dtype=bool)
                record_windows = 0
                # Window each contiguous-valid segment independently so no window
                # bridges a dropped-epoch gap into a fake adjacency. Segments
                # shorter than seq_len yield zero windows and are dropped.
                for seg_start, seg_end in segments:
                    seg_len = int(seg_end - seg_start)
                    starts = window_starts(seg_len, seq_len, stride, include_last)
                    if not starts:
                        dropped_short_segments += 1
                        dropped_short_epochs += seg_len
                        continue
                    for offset in starts:
                        start = int(seg_start) + offset
                        end = start + seq_len
                        covered[start:end] = True
                        writer.writerow(
                            {
                                "split": split_name,
                                "split_path": str(path.resolve()),
                                "start_epoch": start,
                                "end_epoch": end,
                                "record_mean": f"{mean:.12g}",
                                "record_std": f"{std:.12g}",
                            }
                        )
                    record_windows += len(starts)

                n_windows += record_windows
                n_epochs += len(y)
                n_covered += int(covered.sum())
                window_epoch_predictions += record_windows * seq_len
                label_counts += np.bincount(y, minlength=len(CLASS_NAMES))
                record_ids.append(path.stem)

            summary[split_name] = {
                "records": len(splits[split_name]),
                "unique_subjects": len(subjects_by_split[split_name]),
                "subjects": subjects_by_split[split_name],
                "windows": n_windows,
                "epochs": n_epochs,
                "covered_unique_epochs": n_covered,
                "dropped_short_segments": dropped_short_segments,
                "dropped_short_epochs": dropped_short_epochs,
                "window_epoch_predictions": window_epoch_predictions,
                "redundancy_ratio": window_epoch_predictions / n_covered,
                "label_counts": dict(zip(CLASS_NAMES, label_counts.tolist())),
                "record_ids": record_ids,
            }

    all_subjects = sorted(
        subject for subjects in subjects_by_split.values() for subject in subjects
    )
    subjects_sha256 = hashlib.sha256(
        "\n".join(all_subjects).encode("utf-8")
    ).hexdigest()
    metadata = {
        "created_at": datetime.now().astimezone().isoformat(),
        "config": config,
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256(manifest_path),
        "unique_subjects": len(all_subjects),
        "subjects_sha256": subjects_sha256,
        "cross_split_subject_overlap": subject_overlaps,
        "splits": summary,
    }
    with open(output_dir / "split_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
    return manifest_path, metadata


def main() -> None:
    config = resolve_dataset_config(load_config(DEFAULT_CONFIG))
    data_dir = (PROJECT_ROOT / config["data_dir"]).resolve()
    output_dir = (PROJECT_ROOT / config["out_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    records = discover_records(data_dir)
    dataset = str(config["dataset"])
    splits = split_records(
        records,
        train_ratio=float(config["train_ratio"]),
        val_ratio=float(config["val_ratio"]),
        seed=int(config["seed"]),
        dataset=dataset,
    )

    subjects_by_split = {
        name: sorted({subject_key(path.stem, dataset) for path in paths})
        for name, paths in splits.items()
    }
    overlaps = {
        f"{a}_{b}": sorted(set(subjects_by_split[a]) & set(subjects_by_split[b]))
        for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    }
    # Blocking gate: a subject that appears in more than one split leaks identity.
    leaking = {pair: shared for pair, shared in overlaps.items() if shared}
    assert not leaking, f"cross-split subject overlap detected: {leaking}"

    manifest, metadata = write_manifest(
        output_dir=output_dir,
        splits=splits,
        seq_len=int(config["seq_len"]),
        stride=int(config["stride"]),
        include_last=bool(config["include_last"]),
        config=config,
        subjects_by_split=subjects_by_split,
        subject_overlaps=overlaps,
    )

    print(f"records={len(records)} manifest={manifest}")
    for split_name, values in metadata["splits"].items():
        print(
            f"{split_name}: records={values['records']} windows={values['windows']} "
            f"covered={values['covered_unique_epochs']}/{values['epochs']} "
            f"redundancy={values['redundancy_ratio']:.3f}"
        )


if __name__ == "__main__":
    main()
