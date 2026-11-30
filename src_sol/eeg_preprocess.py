#!/usr/bin/env python3
"""Preprocess single-channel EEG into one NPZ per recording.

Supports two datasets, selected by ``dataset`` in configs/eeg_preprocess.yaml:
  - ``shhs``     : SHHS1 EDF + Profusion XML (channel EEG(sec)/C3-A2).
  - ``sleepedf`` : Sleep-EDF Expanded PSG EDF + Hypnogram EDF annotations
                   (channel e.g. EEG Fpz-Cz).

Both datasets share the signal pipeline (resample -> zero-phase Butterworth
bandpass), the 30 s epoching, the 5-class mapping (Wake/N1/N2/N3/REM with N4
merged into N3) and the per-record NPZ layout, so everything downstream
(eeg_split/eeg_train/...) is dataset-agnostic.
"""
from __future__ import annotations

import csv
import json
import xml.etree.ElementTree as ET
from datetime import datetime
from math import gcd
from pathlib import Path
from typing import Any

import mne
import numpy as np
import scipy
import yaml
from scipy.signal import butter, resample_poly, sosfiltfilt
from tqdm import tqdm


EPOCH_SECONDS = 30
# SHHS Profusion 数值码 -> 5 类（N4=4 并入 N3=3）
STAGE_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 4}
# Sleep-EDF Hypnogram 注释文字 -> 5 类；"?"/"Movement time" 等归为 -1 丢弃
SLEEPEDF_STAGE_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}
CLASS_NAMES = ["Wake", "N1", "N2", "N3", "REM"]
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "eeg_preprocess.yaml"


def load_config(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return dict(yaml.safe_load(file))


def resolve_dataset_config(config: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Merge shared signal params with the selected dataset's section.

    Returns (dataset_name, merged_config) where merged_config carries
    input_path/output_path/channel plus the shared target_fs/bandpass/order.
    """
    dataset = str(config["dataset"]).lower()
    if dataset not in config:
        raise KeyError(f"No '{dataset}' section in preprocess config")
    shared_keys = ("target_fs", "bandpass_low", "bandpass_high", "filter_order")
    merged: dict[str, Any] = {key: config[key] for key in shared_keys}
    merged.update(config[dataset])
    merged.setdefault("output_path", f"data/EEG_{dataset}")
    return dataset, merged


# ---------------------------------------------------------------------------
# SHHS: EDF + Profusion XML
# ---------------------------------------------------------------------------
def discover_recordings_shhs(input_path: Path) -> list[tuple[str, Path, Path]]:
    edf_candidates = (input_path / "edfs" / "shhs1", input_path / "edf" / "shhs1")
    edf_dir = next((path for path in edf_candidates if path.is_dir()), None)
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


def parse_labels_shhs(label_path: Path) -> np.ndarray:
    root = ET.parse(label_path).getroot()
    stages = root.find(".//SleepStages")
    if stages is None:
        raise ValueError(f"No SleepStages element in {label_path}")
    codes = [
        int(float(stage.text))
        for stage in stages.findall("SleepStage")
        if (stage.text or "").strip()
    ]
    return np.asarray(codes, dtype=np.int64)


def map_labels_shhs(codes: np.ndarray) -> np.ndarray:
    labels = np.full(codes.shape, -1, dtype=np.int64)
    for source, target in STAGE_MAP.items():
        labels[codes == source] = target
    return labels


# ---------------------------------------------------------------------------
# Sleep-EDF Expanded: PSG EDF + Hypnogram EDF
# ---------------------------------------------------------------------------
def discover_recordings_sleepedf(input_path: Path) -> list[tuple[str, Path, Path]]:
    """Pair PSG and Hypnogram EDFs by the 6-char subject+night prefix.

    sleep-cassette keeps PSG in ``sleep-cassette/`` and Hypnograms in a
    separate ``Hypnogram/`` dir; sleep-telemetry keeps both in
    ``sleep-telemetry/``. File names differ past the prefix (e.g.
    ``SC4001E0-PSG.edf`` <-> ``SC4001EC-Hypnogram.edf``), so we match on the
    first 6 characters (``SC4001`` / ``ST7011``).
    """
    hypnograms: dict[str, Path] = {}
    for hyp_path in input_path.rglob("*-Hypnogram.edf"):
        hypnograms[hyp_path.name[:6]] = hyp_path

    recordings = []
    for psg_path in sorted(input_path.rglob("*-PSG.edf")):
        prefix = psg_path.name[:6]
        hyp_path = hypnograms.get(prefix)
        if hyp_path is None:
            raise FileNotFoundError(f"No Hypnogram for {psg_path.name} (prefix {prefix})")
        recordings.append((psg_path.stem, psg_path, hyp_path))
    if not recordings:
        raise FileNotFoundError(f"No *-PSG.edf files found under {input_path}")
    return recordings


def parse_labels_sleepedf(label_path: Path) -> np.ndarray:
    """Expand Hypnogram annotations into one label per 30 s epoch.

    Each annotation carries (onset_s, duration_s, description); we tile the
    mapped stage across ``duration/30`` epochs. Gaps and unmapped
    descriptions ("Sleep stage ?", "Movement time") stay -1.
    """
    annotations = mne.read_annotations(label_path)
    onsets = np.asarray(annotations.onset, dtype=np.float64)
    durations = np.asarray(annotations.duration, dtype=np.float64)
    descriptions = list(annotations.description)

    total_epochs = int(round((onsets[-1] + durations[-1]) / EPOCH_SECONDS))
    labels = np.full(total_epochs, -1, dtype=np.int64)
    for onset, duration, description in zip(onsets, durations, descriptions):
        stage = SLEEPEDF_STAGE_MAP.get(str(description))
        if stage is None:
            continue
        start = int(round(onset / EPOCH_SECONDS))
        end = start + int(round(duration / EPOCH_SECONDS))
        labels[start:end] = stage
    return labels


def valid_segments(valid: np.ndarray) -> np.ndarray:
    """Contiguous-valid segment boundaries in collapsed (post-drop) index space.

    ``valid`` is the boolean keep-mask over the *original* epoch grid. After we
    drop invalid epochs (``epochs[valid]``), the kept epochs are re-indexed
    0..n-1 with the gaps closed. A dropped epoch between two kept ones means the
    two kept epochs were NOT truly adjacent, so we cut a segment boundary there.
    Downstream windowing runs per-segment and never bridges a gap, avoiding the
    "fake adjacency" transitions the collapsed array would otherwise imply.

    Returns an ``(n_segments, 2)`` int64 array of ``[start, end)`` ranges into
    the kept epochs (``sum(end-start) == valid.sum()``).
    """
    kept = np.flatnonzero(valid)
    if kept.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    breaks = np.flatnonzero(np.diff(kept) > 1) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [kept.size]])
    return np.stack([starts, ends], axis=1).astype(np.int64)


def crop_wake_padding(
    epochs: np.ndarray, labels: np.ndarray, wake_pad_epochs: int
) -> tuple[np.ndarray, np.ndarray]:
    """Trim long leading/trailing Wake to +/- wake_pad_epochs around sleep.

    Sleep-EDF cassette records include many hours of Wake at both ends. We
    keep the sleep period (labels N1..REM) plus a padding margin so context
    around sleep onset/offset survives, then drop the rest.
    """
    sleep = np.flatnonzero((labels >= 1) & (labels <= 4))
    if sleep.size == 0:
        return epochs, labels
    start = max(0, int(sleep[0]) - wake_pad_epochs)
    end = min(len(labels), int(sleep[-1]) + 1 + wake_pad_epochs)
    return epochs[start:end], labels[start:end]


# ---------------------------------------------------------------------------
# Shared signal pipeline
# ---------------------------------------------------------------------------
def process_signal(
    signal: np.ndarray,
    original_fs: float,
    target_fs: int,
    bandpass_low: float,
    bandpass_high: float,
    filter_order: int,
) -> np.ndarray:
    if original_fs != target_fs:
        original_fs_integer = int(round(original_fs))
        divisor = gcd(original_fs_integer, target_fs)
        signal = resample_poly(
            signal, target_fs // divisor, original_fs_integer // divisor
        )
    nyquist = target_fs / 2.0
    sos = butter(
        filter_order,
        [bandpass_low / nyquist, bandpass_high / nyquist],
        btype="bandpass",
        output="sos",
    )
    return sosfiltfilt(sos, signal)


def load_signal(
    edf_path: Path, channel: str, config: dict[str, Any]
) -> tuple[np.ndarray, float]:
    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
    if channel not in raw.ch_names:
        raise LookupError(f"missing channel {channel}; available={raw.ch_names}")
    original_fs = float(raw.info["sfreq"])
    raw.pick([channel])
    signal = raw.get_data()[0].astype(np.float64, copy=False)
    signal = process_signal(
        signal,
        original_fs=original_fs,
        target_fs=int(config["target_fs"]),
        bandpass_low=float(config["bandpass_low"]),
        bandpass_high=float(config["bandpass_high"]),
        filter_order=int(config["filter_order"]),
    )
    return signal, original_fs


def save_recording(
    record_id: str,
    edf_path: Path,
    label_path: Path,
    output_path: Path,
    epochs: np.ndarray,
    labels: np.ndarray,
    channel: str,
    original_fs: float,
    target_fs: int,
    segments: np.ndarray,
) -> dict[str, Any]:
    record_mean = float(epochs.mean())
    record_std = float(epochs.std())
    np.savez(
        output_path / f"{record_id}.npz",
        x=epochs,
        y=labels,
        segments=segments,
        record_id=record_id,
        channel=channel,
        original_fs=original_fs,
        target_fs=target_fs,
        record_mean=record_mean,
        record_std=record_std,
    )
    label_counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    return {
        "record_id": record_id,
        "edf_path": str(edf_path.resolve()),
        "label_path": str(label_path.resolve()),
        "output_path": str((output_path / f"{record_id}.npz").resolve()),
        "epochs": len(labels),
        "original_fs": original_fs,
        "target_fs": target_fs,
        "record_mean": record_mean,
        "record_std": record_std,
        **{f"count_{name}": int(count) for name, count in zip(CLASS_NAMES, label_counts)},
    }


def process_recording_shhs(
    record_id: str,
    edf_path: Path,
    label_path: Path,
    output_path: Path,
    config: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    channel = str(config["channel"])
    try:
        signal, original_fs = load_signal(edf_path, channel, config)
    except LookupError as error:
        return None, str(error)

    codes = parse_labels_shhs(label_path)
    labels = map_labels_shhs(codes)
    target_fs = int(config["target_fs"])
    samples_per_epoch = target_fs * EPOCH_SECONDS

    required_samples = len(labels) * samples_per_epoch
    if len(signal) < required_samples:
        return None, f"truncated signal samples={len(signal)} required={required_samples}"

    epochs = signal[:required_samples].reshape(len(labels), samples_per_epoch)
    valid = labels >= 0
    segments = valid_segments(valid)
    epochs = epochs[valid].astype(np.float32)
    labels = labels[valid]
    row = save_recording(
        record_id, edf_path, label_path, output_path,
        epochs, labels, channel, original_fs, target_fs, segments,
    )
    return row, None


def process_recording_sleepedf(
    record_id: str,
    edf_path: Path,
    label_path: Path,
    output_path: Path,
    config: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    channel = str(config["channel"])
    try:
        signal, original_fs = load_signal(edf_path, channel, config)
    except LookupError as error:
        return None, str(error)

    labels = parse_labels_sleepedf(label_path)
    target_fs = int(config["target_fs"])
    samples_per_epoch = target_fs * EPOCH_SECONDS

    # Hypnograms often cover more epochs than the recorded signal; align to the
    # shorter of the two before epoching.
    signal_epochs = len(signal) // samples_per_epoch
    n_epochs = min(signal_epochs, len(labels))
    if n_epochs == 0:
        return None, f"no overlapping epochs signal={signal_epochs} labels={len(labels)}"

    epochs = signal[: n_epochs * samples_per_epoch].reshape(n_epochs, samples_per_epoch)
    labels = labels[:n_epochs]

    epochs, labels = crop_wake_padding(
        epochs, labels, int(config["wake_pad_epochs"])
    )
    valid = labels >= 0
    segments = valid_segments(valid)
    epochs = epochs[valid].astype(np.float32)
    labels = labels[valid]
    if len(labels) == 0:
        return None, "no valid epochs after cropping"

    row = save_recording(
        record_id, edf_path, label_path, output_path,
        epochs, labels, channel, original_fs, target_fs, segments,
    )
    return row, None


DISCOVER = {
    "shhs": discover_recordings_shhs,
    "sleepedf": discover_recordings_sleepedf,
}
PROCESS = {
    "shhs": process_recording_shhs,
    "sleepedf": process_recording_sleepedf,
}


def main() -> None:
    raw_config = load_config(DEFAULT_CONFIG)
    dataset, config = resolve_dataset_config(raw_config)
    if dataset not in DISCOVER:
        raise ValueError(f"Unknown dataset {dataset!r}; expected one of {list(DISCOVER)}")

    input_path = (PROJECT_ROOT / config["input_path"]).resolve()
    output_path = (PROJECT_ROOT / config["output_path"]).resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    recordings = DISCOVER[dataset](input_path)
    process = PROCESS[dataset]

    rows = []
    skipped = []
    for record_id, edf_path, label_path in tqdm(recordings, desc=f"preprocess[{dataset}]"):
        row, reason = process(record_id, edf_path, label_path, output_path, config)
        if reason is not None:
            skipped.append({"record_id": record_id, "reason": reason})
            print(f"[{record_id}] skipped: {reason}")
        else:
            rows.append(row)

    index_path = output_path / "index.csv"
    with open(index_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "created_at": datetime.now().astimezone().isoformat(),
        "dataset": dataset,
        "config": raw_config,
        "resolved_config": config,
        "input_path": str(input_path),
        "output_path": str(output_path),
        "discovered": len(recordings),
        "completed": len(rows),
        "skipped": skipped,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "mne": mne.__version__,
    }
    with open(output_path / "preprocess_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
    print(f"dataset={dataset} completed={len(rows)} skipped={len(skipped)} index={index_path}")


if __name__ == "__main__":
    main()
