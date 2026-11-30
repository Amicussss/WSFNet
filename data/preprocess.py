#!/usr/bin/env python3
"""Preprocess SHHS (partial/full) or Sleep-EDF into one NPZ per recording.

This is a thin, dataset-selecting front-end over the canonical SOL pipeline in
``src_sol/eeg_preprocess.py``: it imports and reuses that module's *exact*
signal pipeline (resample_poly -> zero-phase Butterworth bandpass), label maps
(5-class, N4->N3), epoching, gap-aware ``segments`` and NPZ layout. Nothing is
re-implemented here, so preprocessing logic cannot diverge from src_sol.

Five selectable profiles (``--dataset``):
  - ``shhs_partial`` : the incomplete SHHS raw set (../data/SHHS_raw_Origin,
                       edf/shhs1 ~1721 recordings) -> data/EEG_shhs_partial
  - ``shhs_full``    : the complete SHHS raw set (../data/polysomnography,
                       edfs/shhs1 5793 recordings) -> data/EEG_shhs
  - ``shhs_full_c4`` : the same complete SHHS1 records, selecting ``EEG``
                       (C4-A1) -> data/EEG_shhs_c4 for privileged-teacher work
  - ``sleepedf``     : Sleep-EDF Expanded (../data/SleepEDF_raw_expanded_1.0.0)
                       -> data/EEG_sleepedf
  - ``sleepedf_pzoz``: the same recordings selecting ``EEG Pz-Oz``
                       -> data/EEG_sleepedf_pzoz

Shared signal params (target_fs / bandpass / filter_order) are read from
configs/eeg_preprocess.yaml so there is a single source of truth. SHHS discovery
tolerates both ``edfs/shhs1`` (complete set) and ``edf/shhs1`` (partial set)
subdirectory names.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import yaml
from tqdm import tqdm

# SOL project root = parent of this data/ dir; make src_sol importable.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src_sol"))

import eeg_preprocess as ep  # noqa: E402  (canonical SOL pipeline)
import mne  # noqa: E402

SHARED_CONFIG = PROJECT_ROOT / "configs" / "eeg_preprocess.yaml"

# Each profile fixes only the dataset-specific knobs; signal params come from
# SHARED_CONFIG and are merged in at runtime. ``kind`` selects which src_sol
# processor/discoverer to use.
DATASETS: dict[str, dict[str, Any]] = {
    "shhs_partial": {
        "kind": "shhs",
        "input_path": "../data/SHHS_raw_Origin",
        "output_path": "data/EEG_shhs_partial",
        "channel": "EEG(sec)",
    },
    "shhs_full": {
        "kind": "shhs",
        "input_path": "../data/polysomnography",
        "output_path": "data/EEG_shhs",
        "channel": "EEG(sec)",
    },
    "shhs_full_c4": {
        "kind": "shhs",
        "input_path": "../data/polysomnography",
        "output_path": "data/EEG_shhs_c4",
        "channel": "EEG",
    },
    "sleepedf": {
        "kind": "sleepedf",
        "input_path": "../data/SleepEDF_raw_expanded_1.0.0",
        "output_path": "data/EEG_sleepedf",
        "channel": "EEG Fpz-Cz",
        "wake_pad_epochs": 60,  # keep +/-30 min Wake around the sleep period
    },
    "sleepedf_pzoz": {
        "kind": "sleepedf",
        "input_path": "../data/SleepEDF_raw_expanded_1.0.0",
        "output_path": "data/EEG_sleepedf_pzoz",
        "channel": "EEG Pz-Oz",
        "wake_pad_epochs": 60,
    },
}
SHARED_KEYS = ("target_fs", "bandpass_low", "bandpass_high", "filter_order")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(DATASETS),
        help="which raw dataset profile to preprocess",
    )
    return parser.parse_args()


def load_shared_signal_params() -> dict[str, Any]:
    with open(SHARED_CONFIG, "r", encoding="utf-8") as file:
        raw = dict(yaml.safe_load(file))
    return {key: raw[key] for key in SHARED_KEYS}


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_size_manifest(
    recordings: list[tuple[str, Path, Path]],
) -> dict[str, Any]:
    """Hash immutable names/sizes without rereading hundreds of GB of raw data."""
    digest = hashlib.sha256()
    edf_bytes = 0
    label_bytes = 0
    for record_id, edf_path, label_path in recordings:
        edf_size = edf_path.stat().st_size
        label_size = label_path.stat().st_size
        edf_bytes += edf_size
        label_bytes += label_size
        digest.update(
            f"{record_id}\t{edf_path.name}\t{edf_size}\t"
            f"{label_path.name}\t{label_size}\n".encode("utf-8")
        )
    return {
        "sha256": digest.hexdigest(),
        "records": len(recordings),
        "edf_bytes": edf_bytes,
        "label_bytes": label_bytes,
    }


def output_size_manifest(rows: list[dict[str, Any]]) -> dict[str, Any]:
    digest = hashlib.sha256()
    total_bytes = 0
    for row in sorted(rows, key=lambda item: str(item["record_id"])):
        path = Path(row["output_path"])
        size = path.stat().st_size
        total_bytes += size
        digest.update(f"{path.name}\t{size}\n".encode("utf-8"))
    return {
        "sha256": digest.hexdigest(),
        "records": len(rows),
        "total_bytes": total_bytes,
    }


def discover_shhs(input_path: Path) -> list[tuple[str, Path, Path]]:
    """SHHS1 EDF + Profusion XML pairing, tolerant of edfs/ or edf/ layout.

    The complete set (polysomnography) stores EDFs under ``edfs/shhs1``; the
    partial set (SHHS_raw_Origin) uses ``edf/shhs1``. Profusion annotations live
    under ``annotations-events-profusion/shhs1`` in both. Matching mirrors
    src_sol.discover_recordings_shhs exactly (stem-prefix glob).
    """
    edf_dir = None
    for name in ("edfs", "edf"):
        candidate = input_path / name / "shhs1"
        if candidate.is_dir():
            edf_dir = candidate
            break
    if edf_dir is None:
        raise FileNotFoundError(
            f"No edfs/shhs1 or edf/shhs1 directory under {input_path}"
        )
    label_dir = input_path / "annotations-events-profusion" / "shhs1"
    recordings = []
    for edf_path in sorted(edf_dir.glob("*.edf")):
        matches = sorted(label_dir.glob(f"{edf_path.stem}*"))
        if not matches:
            raise FileNotFoundError(f"No Profusion annotation for {edf_path.stem}")
        recordings.append((edf_path.stem, edf_path, matches[0]))
    if not recordings:
        raise FileNotFoundError(f"No EDF files found in {edf_dir}")
    return recordings


DISCOVER = {
    "shhs": discover_shhs,  # layout-tolerant wrapper (see above)
    "sleepedf": ep.discover_recordings_sleepedf,
}
PROCESS = {
    "shhs": ep.process_recording_shhs,
    "sleepedf": ep.process_recording_sleepedf,
}


def main() -> None:
    args = parse_args()
    profile = DATASETS[args.dataset]
    kind = profile["kind"]

    config: dict[str, Any] = {**load_shared_signal_params(), **profile}
    input_path = resolve_path(profile["input_path"])
    output_path = resolve_path(profile["output_path"])
    output_path.mkdir(parents=True, exist_ok=True)

    recordings = DISCOVER[kind](input_path)
    process = PROCESS[kind]

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for record_id, edf_path, label_path in tqdm(
        recordings, desc=f"preprocess[{args.dataset}]"
    ):
        row, reason = process(record_id, edf_path, label_path, output_path, config)
        if reason is not None:
            skipped.append({"record_id": record_id, "reason": reason})
            print(f"[{record_id}] skipped: {reason}")
        else:
            rows.append(row)

    if not rows:
        raise RuntimeError("Preprocessing produced no valid recordings")

    index_path = output_path / "index.csv"
    with open(index_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "created_at": datetime.now().astimezone().isoformat(),
        "command": [sys.executable, *sys.argv],
        "dataset": args.dataset,
        "kind": kind,
        "config": config,
        "input_path": str(input_path),
        "output_path": str(output_path),
        "discovered": len(recordings),
        "completed": len(rows),
        "skipped": skipped,
        "input_size_manifest": input_size_manifest(recordings),
        "output_size_manifest": output_size_manifest(rows),
        "index_sha256": sha256(index_path),
        "source_sha256": {
            "entrypoint": sha256(Path(__file__).resolve()),
            "canonical_pipeline": sha256(PROJECT_ROOT / "src_sol/eeg_preprocess.py"),
            "shared_config": sha256(SHARED_CONFIG),
        },
        "randomness": "none; preprocessing contains no stochastic operations",
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "mne": mne.__version__,
    }
    with open(output_path / "preprocess_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
    print(
        f"dataset={args.dataset} completed={len(rows)} "
        f"skipped={len(skipped)} index={index_path}"
    )


if __name__ == "__main__":
    main()
