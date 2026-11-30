#!/usr/bin/env python3
"""Rebuild the SleepTransformer official SHHS1-5463 split on the local SOL NPZs.

The upstream lists (third_party/sleeptransformer_shhs_split, pinned commit
26167f2) name recordings n0001..n5463.  Those numbers are not SHHS ids: the
upstream preprocessing drops recordings that lack any of the five AASM stages
and numbers the survivors in EDF-name order.  This script re-runs the upstream
record/epoch selection rules on the local NSRR XMLs and EDF headers:

  read_shhs_annotation.m     Stages events -> one code per 30 s epoch
  process_and_save_1file.m   drop codes >5; trim pre/post-sleep Wake when Wake
                             is the largest class (the MATLAB index arithmetic,
                             including its off-by-one, is reproduced verbatim);
                             map R&K->AASM; drop the record if <5 stages remain;
                             drop epochs whose EEG/EOG/EMG log-spectrogram is -inf

The only -inf source on SHHS1 is the EOG channel, which upstream reads as
EOG(R)-EOG(L): both leads share one 8-bit scale, so equal digital samples give
exact zeros; EEG/EMG physical values can never be exactly 0 (digital range
-128..127, symmetric physical range).  Exact-zero propagation through MATLAB
resample(50->100 Hz, 41-tap filter) and filtfilt(101-tap FIR) is tracked with
support windows, so no floating-point filtering is emulated.

Nothing is written unless every upstream per-record epoch count is reproduced
exactly and our NPZ labels equal the upstream sequence before trimming.  The
window manifest tiles the official epoch range of each record (unknown-epoch
gaps bridged, as in the upstream concatenated sequence); epochs removed only by
the -inf rule stay inside windows as model input but are listed in
official_epochs.npz so that scoring can exclude them (eeg_official5463_rescore.py).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLASS_NAMES = ["Wake", "N1", "N2", "N3", "REM"]
UPSTREAM_COMMIT = "26167f26ddd8bb59ce787e56655c6e99ba446d2d"
SPLIT_NAMES = {"train": "train", "eval": "val", "test": "test"}  # upstream -> SOL split name

START_EXPR = re.compile(r"<EventConcept>Recording Start Time</EventConcept>\r\n<Start>0</Start>")
STAGE_EXPR = re.compile(
    r"<EventType>Stages.Stages</EventType>\r\n<EventConcept>[0-9a-zA-Z\s|]+</EventConcept>\r\n"
    r"<Start>[0-9\.]+</Start>\r\n<Duration>[0-9\.]+</Duration>"
)
RK_TO_SOL = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 4}  # R&K code -> SOL 0..4 (N4 merged into N3)
# MATLAB resample(x,2,1) with default n=10: 2*n*max(p,q)+1 = 41 taps, centred delay 20.
RESAMPLE_HALF = 20
# MATLAB fir1(100,...) used by upstream filtfilt: 101 taps -> exact zero needs +-100 samples.
FILTFILT_HALF = 100
WINDOW, HOP, N_WINDOWS = 200, 100, 29  # spectrogram(hamming(200), overlap 100) on 3000 samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-root", type=Path, default=PROJECT_ROOT.parent / "data/polysomnography")
    parser.add_argument("--upstream", type=Path,
                        default=PROJECT_ROOT / "third_party/sleeptransformer_shhs_split/shhs/file_list/eeg")
    parser.add_argument("--c3-dirs", type=Path, nargs="+",
                        default=[PROJECT_ROOT / "data/EEG_shhs", PROJECT_ROOT / "data/EEG_shhs_alias173"])
    parser.add_argument("--c4-dir", type=Path, default=PROJECT_ROOT / "data/EEG_shhs_c4")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data/meta_data_shhs_official5463")
    parser.add_argument("--seq-len", type=int, default=200)
    parser.add_argument("--stride", type=int, default=200)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_upstream(folder: Path) -> dict[int, tuple[str, int]]:
    lists: dict[int, tuple[str, int]] = {}
    for split in ("train", "eval", "test"):
        for line in (folder / f"{split}_list.txt").read_text().splitlines():
            if not line.strip():
                continue
            name, count = line.split()
            index = int(re.search(r"n(\d+)_eeg\.mat", name).group(1))
            if index in lists:
                raise ValueError(f"upstream index {index} listed twice")
            lists[index] = (split, int(count))
    return lists


def nsrr_stages(path: Path) -> np.ndarray:
    """read_shhs_annotation.m: codes in document order, Start ignored, final length asserted."""
    with open(path, encoding="utf-8", newline="") as file:  # keep \r\n, the upstream regex needs it
        text = file.read()
    if len(START_EXPR.findall(text)) != 1:
        raise ValueError(f"Recording Start Time pattern not unique: {path}")
    stages: list[int] = []
    start = duration = None
    for match in STAGE_EXPR.findall(text):
        lines = match.splitlines()
        stage = int(lines[1][-16])          # MATLAB stageline(end-15)
        start = float(lines[2][7:-8])       # startline(8:end-8)
        duration = float(lines[3][10:-11])  # durationline(11:end-11)
        if duration % 30 != 0:
            raise ValueError(f"stage duration not a multiple of 30 s: {path}")
        stages.extend([stage] * int(duration // 30))
    if start is None or (start + duration) / 30 != len(stages):
        raise ValueError(f"stage events do not tile the recording: {path}")
    return np.asarray(stages, dtype=np.int64)


def edf_header(path: Path) -> dict:
    with open(path, "rb") as file:
        head = file.read(256)
        n_signals = int(head[252:256])
        n_records = int(head[236:244])
        record_seconds = float(head[244:252])
        signal_header = file.read(256 * n_signals)

    def field(offset: int, width: int) -> list[str]:
        return [signal_header[offset + i * width: offset + (i + 1) * width].decode("latin-1").strip()
                for i in range(n_signals)]

    labels = field(0, 16)
    offset = n_signals * (16 + 80 + 8)
    physical_min, physical_max = field(offset, 8), field(offset + 8 * n_signals, 8)
    digital_min, digital_max = field(offset + 16 * n_signals, 8), field(offset + 24 * n_signals, 8)
    samples = [int(v) for v in field(n_signals * (16 + 80 + 8 * 5 + 80), 8)]
    return {
        "labels": labels, "samples": samples, "n_records": n_records, "record_seconds": record_seconds,
        "scale": {label: (physical_min[i], physical_max[i], digital_min[i], digital_max[i])
                  for i, label in enumerate(labels)},
        "header_bytes": 256 + 256 * n_signals,
    }


def upstream_selection(codes: np.ndarray) -> dict:
    """process_and_save_1file.m up to the 5-stage check (MATLAB indices -> 0-based)."""
    keep = np.flatnonzero((codes <= 5) & (codes >= 0))
    stages = codes[keep]
    labels, counts = np.unique(stages, return_counts=True)
    trim_start, trim_end = 0, len(stages)
    if len(counts) > 1 and counts[0] > counts[1:].max():
        second_largest = int(counts[1:].max())
        changes = np.flatnonzero(np.diff((stages == 0).astype(np.int64)) != 0)
        if changes.size:
            last_evening = int(changes[0]) + 2        # find(diff~=0,1,'first')+1, 1-based
            num_evening = last_evening if stages[0] == 0 else 0
            first_morning = int(changes[-1]) + 2      # find(diff~=0,1,'last')+1, 1-based
            num_morning = len(stages) - first_morning + 1
            total = num_evening + num_morning
            if total > second_largest:
                remove = total - second_largest
                if num_evening > remove:
                    trim_start = remove
                else:
                    trim_start = num_evening
                    trim_end = len(stages) - (remove - num_evening)
    trimmed = stages[trim_start:trim_end]
    aasm = {RK_TO_SOL[int(c)] for c in np.unique(trimmed)}
    return {"keep": keep, "trim_start": trim_start, "trim_end": trim_end,
            "retained": len(aasm) == 5, "unknown_removed": int(len(codes) - len(keep))}


def read_digital(path: Path, header: dict, labels: list[str]) -> dict[str, np.ndarray]:
    samples = header["samples"]
    per_record = sum(samples)
    with open(path, "rb") as file:
        file.seek(header["header_bytes"])
        raw = np.fromfile(file, dtype="<i2", count=header["n_records"] * per_record)
        os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    raw = raw.reshape(header["n_records"], per_record)
    starts = np.cumsum([0] + samples[:-1])
    out = {}
    for label in labels:
        i = header["labels"].index(label)
        out[label] = raw[:, starts[i]: starts[i] + samples[i]].reshape(-1)
    return out


def eog_inf_epochs(path: Path, header: dict, n_epochs: int) -> np.ndarray:
    """Original-grid epochs whose upstream EOG(R)-EOG(L) spectrogram contains -inf."""
    if header["scale"]["EOG(L)"] != header["scale"]["EOG(R)"]:
        raise ValueError(f"EOG(L)/EOG(R) scales differ, exact-zero rule invalid: {path}")
    if header["samples"][header["labels"].index("EOG(L)")] * 2 != 100 * header["record_seconds"]:
        raise ValueError(f"EOG is not 50 Hz, resample support assumption invalid: {path}")
    digital = read_digital(path, header, ["EOG(L)", "EOG(R)"])
    nonzero = (digital["EOG(R)"].astype(np.int32) - digital["EOG(L)"].astype(np.int32)) != 0
    length = 2 * len(nonzero)
    n = np.arange(length)
    cum = np.concatenate([[0], np.cumsum(nonzero)])
    lo = np.clip(np.ceil((n - RESAMPLE_HALF) / 2).astype(np.int64), 0, len(nonzero))
    hi = np.clip(np.floor((n + RESAMPLE_HALF) / 2).astype(np.int64) + 1, 0, len(nonzero))
    resampled_nonzero = (cum[hi] - cum[lo]) > 0
    cum = np.concatenate([[0], np.cumsum(resampled_nonzero)])
    filtered_nonzero = (cum[np.clip(n + FILTFILT_HALF + 1, 0, length)] - cum[np.clip(n - FILTFILT_HALF, 0, length)]) > 0
    cum = np.concatenate([[0], np.cumsum(filtered_nonzero)])
    starts = 3000 * np.arange(n_epochs)[:, None] + HOP * np.arange(N_WINDOWS)[None, :]
    zero_window = (cum[starts + WINDOW] - cum[starts]) == 0
    return zero_window.any(axis=1)


def npz_labels(path: Path) -> tuple[np.ndarray, int, float, float]:
    """Labels, x row count (from the .npy header, payload untouched), stored record mean/std."""
    with np.load(path) as data:
        y = data["y"].astype(np.int64)
        mean, std = float(data["record_mean"]), float(data["record_std"])
    with zipfile.ZipFile(path) as archive, archive.open("x.npy") as member:
        major, _ = np.lib.format.read_magic(member)
        read_header = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
        shape, _, _ = read_header(member)
    return y, int(shape[0]), mean, std


def window_starts(start: int, end: int, seq_len: int, stride: int) -> list[int]:
    starts = list(range(start, end - seq_len + 1, stride))
    if starts[-1] != end - seq_len:
        starts.append(end - seq_len)  # include_last, same convention as eeg_split.py
    return starts


def main() -> None:
    args = parse_args()
    started = datetime.now().astimezone().isoformat()
    upstream = read_upstream(args.upstream)
    if sorted(upstream) != list(range(1, len(upstream) + 1)):
        raise ValueError("upstream indices are not a contiguous 1..N range")

    edf_dir = args.raw_root / "edfs/shhs1"
    xml_dir = args.raw_root / "annotations-events-nsrr/shhs1"
    edfs = sorted(edf_dir.glob("*.edf"))
    c3_paths = {}
    for folder in args.c3_dirs:
        for path in sorted(folder.glob("shhs1-*.npz")):
            if path.stem in c3_paths:
                raise ValueError(f"record {path.stem} present in two C3 folders")
            c3_paths[path.stem] = path.absolute()  # keep the data/ symlink, as eeg_split.py does

    records, excluded = [], []
    for edf in edfs:
        record_id = edf.stem
        codes = nsrr_stages(xml_dir / f"{record_id}-nsrr.xml")
        header = edf_header(edf)
        if header["n_records"] * header["record_seconds"] != 30 * len(codes):
            raise ValueError(f"EDF duration != 30 s x stages (upstream assert would fail): {record_id}")
        selection = upstream_selection(codes)
        selection.update(record_id=record_id, codes=codes, header=header, edf=edf)
        (records if selection["retained"] else excluded).append(selection)
    if len(records) != len(upstream):
        raise ValueError(f"retained {len(records)} records, upstream lists {len(upstream)}")

    rows, official_epochs, mismatches = [], {}, []
    for index, record in enumerate(records, start=1):
        split, upstream_count = upstream[index]
        record_id = record["record_id"]
        keep = record["keep"]
        a, b = record["trim_start"], record["trim_end"]
        extra = (b - a) - upstream_count
        inf_positions = np.zeros(0, dtype=np.int64)
        if extra < 0:
            mismatches.append((index, record_id, "fewer epochs than upstream", extra))
            continue
        if extra > 0:
            inf_grid = eog_inf_epochs(record["edf"], record["header"], len(record["codes"]))
            inf_collapsed = np.flatnonzero(inf_grid[keep])
            inf_positions = inf_collapsed[(inf_collapsed >= a) & (inf_collapsed < b)]
            if len(inf_positions) != extra:
                mismatches.append((index, record_id, "-inf rule does not explain the count", extra, len(inf_positions)))
                continue
        c3 = c3_paths.get(record_id)
        c4 = (args.c4_dir / f"{record_id}.npz").absolute()
        if c3 is None or not c4.is_file():
            raise FileNotFoundError(f"missing NPZ for {record_id}: c3={c3} c4={c4.is_file()}")
        expected = np.vectorize(RK_TO_SOL.get)(record["codes"][keep])
        y3, x3_rows, mean3, std3 = npz_labels(c3)
        y4, x4_rows, _, _ = npz_labels(c4)
        if not (np.array_equal(y3, expected) and np.array_equal(y4, expected)
                and x3_rows == len(expected) == x4_rows):
            mismatches.append((index, record_id, "NPZ labels differ from upstream pre-trim sequence"))
            continue
        epochs = np.setdiff1d(np.arange(a, b), inf_positions)
        official_epochs[record_id] = epochs.astype(np.int32)
        rows.append({
            "official_index": index, "record_id": record_id, "upstream_split": split,
            "split": SPLIT_NAMES[split], "upstream_epochs": upstream_count,
            "npz_epochs": len(expected), "trim_start": a, "trim_end": b,
            "trimmed_wake": int(a + len(expected) - b), "inf_epochs": len(inf_positions),
            "unknown_removed": record["unknown_removed"],
            "c3_npz": str(c3), "c4_npz": str(c4), "record_mean": mean3, "record_std": std3,
            "label_counts": np.bincount(expected[epochs], minlength=5).tolist(),
        })
    if mismatches:
        raise SystemExit(f"{len(mismatches)} records not reproduced; first: {mismatches[:10]}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mapping_path = args.out_dir / "official_mapping.csv"
    fields = [k for k in rows[0] if k != "label_counts"] + [f"count_{c}" for c in CLASS_NAMES]
    with open(mapping_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = {k: v for k, v in row.items() if k != "label_counts"}
            out.update({f"count_{c}": n for c, n in zip(CLASS_NAMES, row["label_counts"])})
            writer.writerow(out)
    np.savez_compressed(args.out_dir / "official_epochs.npz", **official_epochs)

    manifest_path = args.out_dir / "split.csv"
    split_summary = {}
    with open(manifest_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["split", "split_path", "start_epoch", "end_epoch",
                                                  "record_mean", "record_std"])
        writer.writeheader()
        for split in ("train", "val", "test"):
            chosen = [r for r in rows if r["split"] == split]
            windows = 0
            for row in chosen:
                for start in window_starts(row["trim_start"], row["trim_end"], args.seq_len, args.stride):
                    writer.writerow({"split": split, "split_path": row["c3_npz"], "start_epoch": start,
                                     "end_epoch": start + args.seq_len,
                                     "record_mean": f"{row['record_mean']:.12g}",
                                     "record_std": f"{row['record_std']:.12g}"})
                    windows += 1
            split_summary[split] = {
                "records": len(chosen), "windows": windows,
                "official_epochs": int(sum(len(official_epochs[r["record_id"]]) for r in chosen)),
                "window_range_epochs": int(sum(r["trim_end"] - r["trim_start"] for r in chosen)),
                "inf_epochs_inside_windows": int(sum(r["inf_epochs"] for r in chosen)),
                "trimmed_wake_epochs": int(sum(r["trimmed_wake"] for r in chosen)),
                "records_with_bridged_unknown_gaps": int(sum(r["unknown_removed"] > 0 for r in chosen)),
                "label_counts": dict(zip(CLASS_NAMES, np.sum([r["label_counts"] for r in chosen], axis=0).tolist())),
                "record_ids": [r["record_id"] for r in chosen],
            }
    for split, upstream_split in (("train", "train"), ("val", "eval"), ("test", "test")):
        expected = sum(n for s, n in upstream.values() if s == upstream_split)
        if split_summary[split]["official_epochs"] != expected:
            raise AssertionError(f"{split}: {split_summary[split]['official_epochs']} != upstream {expected}")

    alias = {r for r, p in c3_paths.items() if p.parent.name == "EEG_shhs_alias173"}
    in_official = {r["record_id"]: r["split"] for r in rows}
    audit = {
        "created_at": datetime.now().astimezone().isoformat(),
        "started_at": started,
        "command": [sys.executable, *sys.argv],
        "upstream": {"repository": "https://github.com/pquochuy/SleepTransformer", "commit": UPSTREAM_COMMIT,
                     "lists": {n: sha256(args.upstream / f"{n}_list.txt") for n in ("train", "eval", "test")}},
        "raw_root": str(args.raw_root), "edfs": len(edfs), "retained": len(records),
        "excluded_less_than_5_stages": [r["record_id"] for r in excluded],
        "records_with_exact_upstream_count_before_inf_rule": int(sum(r["inf_epochs"] == 0 for r in rows)),
        "records_explained_by_eog_inf_rule": int(sum(r["inf_epochs"] > 0 for r in rows)),
        "records_with_wake_trim": int(sum(r["trimmed_wake"] > 0 for r in rows)),
        "splits": {k: {kk: vv for kk, vv in v.items() if kk != "record_ids"} for k, v in split_summary.items()},
        "alias173_in_official": dict(Counter(in_official[r] for r in alias if r in in_official)),
        "outputs": {"split_csv": str(manifest_path), "split_sha256": sha256(manifest_path),
                    "mapping_csv": str(mapping_path), "mapping_sha256": sha256(mapping_path),
                    "official_epochs_npz": str(args.out_dir / "official_epochs.npz"),
                    "official_epochs_sha256": sha256(args.out_dir / "official_epochs.npz")},
        "window_policy": {"seq_len": args.seq_len, "stride": args.stride, "include_last": True,
                          "range": "official [trim_start, trim_end) in NPZ collapsed index space; unknown-epoch gaps bridged",
                          "inf_epochs": "kept as model input inside windows, excluded by official_epochs.npz at scoring"},
        "normalization": "record_mean/record_std stored in each C3 NPZ (whole valid recording, identical to eeg_split.py); "
                         "C4 statistics read from the C4 NPZ by the frozen AlternateLeadSplitDataset",
    }
    with open(args.out_dir / "split_audit.json", "w", encoding="utf-8") as file:
        json.dump(audit, file, ensure_ascii=False, indent=2)
    metadata = {"created_at": audit["created_at"], "manifest": str(manifest_path),
                "manifest_sha256": audit["outputs"]["split_sha256"], "unique_subjects": len(rows),
                "subjects_sha256": hashlib.sha256("\n".join(sorted(in_official)).encode()).hexdigest(),
                "cross_split_subject_overlap": {}, "splits": split_summary, "audit": "split_audit.json"}
    with open(args.out_dir / "split_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
    print(json.dumps({k: audit[k] for k in ("retained", "records_explained_by_eog_inf_rule", "records_with_wake_trim",
                                           "alias173_in_official")}, indent=1))
    for split, summary in split_summary.items():
        print(split, {k: v for k, v in summary.items() if k not in ("record_ids", "label_counts")})


if __name__ == "__main__":
    main()
