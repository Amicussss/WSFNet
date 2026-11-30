#!/usr/bin/env python3
"""Build SC78 author epoch/split protocol with the paper's signal processing.

The XSleepNet commit, lights-time crop, subject split, and unknown-epoch
concatenation are fixed. Signals retain this project's full-record 100 Hz,
fourth-order Butterworth 0.3--45 Hz processing, NOT XSleepNet's FIR filter.
No model, GPU, or existing scientific artifact is modified by this builder.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import re
import shutil
import sys
import tarfile
import urllib.request
import zipfile

import mne
import numpy as np
import scipy
from scipy.io import loadmat

import eeg_preprocess as ep
from eeg_split import window_starts

ROOT = Path(__file__).resolve().parent.parent
COMMIT = "7a2248e78cf8f12ae6d2ae5041bb30ac3133bf29"
SOURCE = ROOT / "third_party/xsleepnet_sc78_protocol_20261019"
DATA = ROOT / "data/EEG_sleepedf_xsleepnet_20261019"
META = ROOT / "data/meta_data_sleepedf_xsleepnet_20261019"
STAGES = ["Wake", "N1", "N2", "N3", "REM"]
SIGNAL = {"target_fs": 100, "bandpass_low": 0.3, "bandpass_high": 45.0, "filter_order": 4, "channel": "EEG Fpz-Cz"}
SEQ_LEN, STRIDE = 200, 200


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha(array: np.ndarray) -> str:
    return hashlib.sha256(array.tobytes()).hexdigest()


def dump(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".pending")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def versions() -> dict:
    return {"python_executable": sys.executable, "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "mne": mne.__version__}


def verify_sources() -> dict:
    origin = json.loads((SOURCE / "ORIGIN.json").read_text())
    if origin["commit"] != COMMIT:
        raise ValueError("Upstream commit differs from the registered author protocol")
    for item in origin["files"]:
        if sha(SOURCE / item["path"]) != item["sha256"]:
            raise ValueError(f"Upstream source changed: {item['path']}")
    return origin


def fetch_sources() -> None:
    if (SOURCE / "ORIGIN.json").exists():
        origin = verify_sources()
        print(f"[sources] verified existing pinned source: {len(origin['files'])} files", flush=True)
        return
    tree_url = f"https://api.github.com/repos/pquochuy/xsleepnet/git/trees/{COMMIT}?recursive=1"
    request = urllib.request.Request(tree_url, headers={"User-Agent": "SC78-protocol-builder"})
    tree = json.load(urllib.request.urlopen(request))
    if tree["truncated"]:
        raise ValueError("GitHub source tree is truncated")
    blobs = {item["path"]: item for item in tree["tree"] if item["type"] == "blob"}
    url = f"https://codeload.github.com/pquochuy/xsleepnet/tar.gz/{COMMIT}"
    content = urllib.request.urlopen(url).read()
    selected = []
    with tarfile.open(fileobj=io.BytesIO(content), mode="r:gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            rel = "/".join(member.name.split("/")[1:])
            wanted = (rel == "readme.md" or rel == "sleepedf-78/data_split_eval.mat"
                      or rel.startswith("sleepedf-78/__sleepedf78_meta_info/sleep-cassette/") and rel.endswith(".txt")
                      or rel.startswith("sleepedf-78/data_processing/") and rel.endswith(".m")
                      or rel.startswith("sleepedf-78/file_list_30min/eeg/") and rel.endswith(".txt"))
            if not wanted:
                continue
            body = archive.extractfile(member).read()
            blob_sha = hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest()
            if blob_sha != blobs[rel]["sha"]:
                raise ValueError(f"Pinned Git blob mismatch: {rel}")
            path = SOURCE / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
            selected.append({"path": rel, "git_blob_sha": blob_sha, "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)})
    dump(SOURCE / "ORIGIN.json", {"repo": "https://github.com/pquochuy/xsleepnet", "commit": COMMIT,
         "archive_url": url, "archive_sha256": hashlib.sha256(content).hexdigest(),
         "license": "CC-BY-NC-4.0 (upstream readme.md)",
         "purpose": "SC78 author split, lights metadata and textual hypnogram audit; upstream MATLAB code not executed", "files": selected})
    verify_sources()
    print(f"[sources] fetched and verified {len(selected)} files", flush=True)


def clock(path: Path) -> datetime:
    value = path.read_text().strip()
    result = datetime.strptime(value, "%H:%M:%S.%f" if "." in value else "%H:%M:%S")
    return result.replace(year=2000, month=1, day=1)


def author_times(info: Path) -> dict:
    """Literal day corrections from edfx_process_time_2chan_moreW.m:35--98.

    The +/-30min bounds are methodological author constraints, not task timeouts.
    Metadata clocks are represented on a common artificial date; source helper
    explicitly assigns day=2 for recordings crossing midnight.
    """
    rec = clock(info / "rec_start_time.txt")
    hyp = clock(info / "hyp_start_time.txt")
    off = clock(info / "lights_off_time.txt") - timedelta(minutes=30)
    on = clock(info / "lights_on_time.txt") + timedelta(minutes=30)
    stop = clock(info / "rec_stop_time.txt")
    if hyp != rec and (hyp - rec).total_seconds() < 0:
        hyp = hyp.replace(day=2)
    if (on - rec).total_seconds() < 0:
        on = on.replace(day=2)
    stop = stop.replace(day=on.day)
    if (off - rec).total_seconds() < 0 and off.hour - rec.hour < 0:
        off = off.replace(day=2)
    begin, end = max(off, hyp), min(stop, on)
    duration = (end - begin).total_seconds()
    if duration <= 0:
        raise ValueError(f"Nonpositive author interval: {info}")
    signal_offset = (begin - rec).total_seconds() / 30
    hyp_offset = (begin - hyp).total_seconds() / 30
    if signal_offset != int(signal_offset) or hyp_offset != int(hyp_offset):
        raise ValueError(f"Author crop does not lie on the PSG/Hypnogram epoch grid: {info}")
    return {"signal_start_epoch": int(signal_offset), "hyp_start_epoch": int(hyp_offset),
            "epochs_from_duration": int(duration // 30), "duration_seconds": duration,
            "begin_clock_corrected": begin.isoformat(), "end_clock_corrected": end.isoformat(),
            "record_start_clock": rec.time().isoformat(), "hyp_start_clock_corrected": hyp.isoformat()}


def author_hypnogram(path: Path) -> np.ndarray:
    # Published text sources contain literal backslash-t separators. Preserve
    # source bytes and interpret that known serialization explicitly.
    rows = csv.DictReader(path.read_text().replace("\\t", "\t").splitlines(), delimiter="\t")
    labels = []
    for row in rows:
        seconds = float(row["Duration"])
        if seconds <= 0 or seconds % 30:
            raise ValueError(f"Off-grid textual annotation duration in {path}: {row}")
        labels.extend([ep.SLEEPEDF_STAGE_MAP.get(row["Annotation"], -1)] * int(seconds / 30))
    return np.asarray(labels, dtype=np.int64)


def author_members() -> tuple[list[str], dict, dict]:
    meta_dir = SOURCE / "sleepedf-78/__sleepedf78_meta_info/sleep-cassette"
    names = sorted(p.name for p in meta_dir.iterdir() if p.is_dir())
    subjects = sorted({name[:5] for name in names})
    if len(names) != 153 or len(subjects) != 78:
        raise ValueError("Expected the complete SC78 author cohort, 153 nights / 78 subjects")
    mapping = {i + 1: subject for i, subject in enumerate(subjects)}
    record_map = {(i, int(name[5])): name + "-PSG" for i, subject in mapping.items() for name in names if name[:5] == subject}
    mat = loadmat(SOURCE / "sleepedf-78/data_split_eval.mat")
    folds, expected, held = {}, {}, []
    for k in range(10):
        parts = {part: [mapping[int(i)] for i in mat[key][k, 0].ravel()]
                 for part, key in [("train", "train_sub"), ("val", "eval_sub"), ("test", "test_sub")]}
        if set(sum(parts.values(), [])) != set(subjects):
            raise ValueError(f"Incomplete author fold {k}")
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
            if set(parts[a]) & set(parts[b]):
                raise ValueError(f"Subject overlap in author fold {k}")
        for part, file_part in [("train", "train"), ("val", "eval"), ("test", "test")]:
            found = []
            path = SOURCE / f"sleepedf-78/file_list_30min/eeg/{file_part}_list_n{k + 1}.txt"
            for line in path.read_text().splitlines():
                match = re.fullmatch(r"../../mat_30min/n(\d+)_(\d)_eeg.mat(?:\\t|\s+)(\d+)", line)
                if match is None:
                    raise ValueError(f"Cannot parse published list row: {path}: {line}")
                rank, night, count = map(int, match.groups())
                rid = record_map[(rank, night)]
                if rid in expected and expected[rid] != count:
                    raise ValueError(f"Inconsistent published epoch counts: {rid}")
                expected[rid] = count
                found.append(rid)
            if sorted(found) != sorted(name + "-PSG" for name in names if name[:5] in parts[part]):
                raise ValueError(f"List/.mat member mismatch: {path}")
        folds[f"fold{k}"] = {"author_fold": k + 1, "subjects": parts}
        held.extend(parts["test"])
    if sorted(held) != subjects:
        raise ValueError("Author folds do not hold out every subject exactly once")
    return names, folds, expected


def build_labels() -> dict:
    verify_sources()
    names, folds, expected = author_members()
    index_path = ROOT / "data/EEG_sleepedf/index.csv"
    index = {r["record_id"]: r for r in csv.DictReader(index_path.open()) if r["record_id"].startswith("SC4")}
    if set(index) != {name + "-PSG" for name in names}:
        raise ValueError("Local raw-record inventory differs from the author cohort")
    records, arrays = [], {}
    for name in names:
        rid, row = name + "-PSG", index[name + "-PSG"]
        info = SOURCE / f"sleepedf-78/__sleepedf78_meta_info/sleep-cassette/{name}/info"
        timing = author_times(info)
        text_y = author_hypnogram(info / f"{name}.txt")
        raw_y = ep.parse_labels_sleepedf(Path(row["label_path"]))
        if not np.array_equal(text_y, raw_y):
            raise ValueError(f"Author textual and local EDF hypnogram labels differ: {rid}")
        n = min(len(text_y), timing["epochs_from_duration"])
        start = timing["hyp_start_epoch"]
        cropped = text_y[start:start + n]
        if len(cropped) != n:
            raise ValueError(f"Author helper interval exceeds its hypnogram: {rid}")
        ids = np.arange(timing["signal_start_epoch"], timing["signal_start_epoch"] + n, dtype=np.int64)
        valid = cropped >= 0
        y, ids = cropped[valid], ids[valid]
        if len(y) != expected[rid]:
            raise ValueError(f"Author epoch count mismatch: {rid}: reconstructed={len(y)}, published={expected[rid]}")
        if not np.array_equal(raw_y[ids], y):
            raise ValueError(f"Original PSG epoch/label identity mismatch: {rid}")
        raw = mne.io.read_raw_edf(row["edf_path"], preload=False, verbose="ERROR")
        try:
            fs = float(raw.info["sfreq"])
            if fs != 100 or SIGNAL["channel"] not in raw.ch_names or ids[-1] >= raw.n_times // 3000:
                raise ValueError(f"PSG signal grid/channel disagrees with selected epochs: {rid}")
            psg_start_clock = raw.info["meas_date"].time().isoformat()
            if psg_start_clock != timing["record_start_clock"]:
                raise ValueError(f"Author record-start clock differs from original EDF: {rid}")
            signal_epochs = int(raw.n_times // 3000)
        finally:
            raw.close()
        # Audit reuse only: old signals cannot supply epochs outside their crop.
        aligned = raw_y[:signal_epochs]
        sleep = np.flatnonzero((aligned >= 1) & (aligned <= 4))
        local_start, local_end = max(0, int(sleep[0]) - 60), min(len(aligned), int(sleep[-1]) + 61)
        local_ids = np.flatnonzero(aligned[local_start:local_end] >= 0) + local_start
        arrays["idx__" + rid], arrays["y__" + rid] = ids, y
        records.append({"record_id": rid, "subject": rid[:5], "edf_path": str(Path(row["edf_path"]).resolve()),
                        "label_path": str(Path(row["label_path"]).resolve()), "author_info_dir": str(info.resolve()),
                        "author_epochs": expected[rid], "epochs": len(y), "original_epoch_indices_key": "idx__" + rid,
                        "labels_key": "y__" + rid, "original_epoch_indices_sha256": array_sha(ids), "labels_sha256": array_sha(y),
                        "signal_epochs": signal_epochs, "raw_crop_start_epoch": int(timing["signal_start_epoch"]),
                        "raw_crop_end_epoch": int(timing["signal_start_epoch"] + n), "unknown_epochs_removed": int((~valid).sum()),
                        "original_gap_boundaries": int(np.count_nonzero(np.diff(ids) > 1)), "timing": timing,
                        "count_by_stage": dict(zip(STAGES, np.bincount(y, minlength=5).tolist())),
                        "edf_size_bytes": Path(row["edf_path"]).stat().st_size,
                        "hypnogram_sha256": sha(Path(row["label_path"])),
                        "old_npz_reusable_epochs": int(np.intersect1d(ids, local_ids).size),
                        "author_epochs_missing_from_old_npz": int(np.setdiff1d(ids, local_ids).size),
                        "old_epochs_outside_author_protocol": int(np.setdiff1d(local_ids, ids).size)})
    total = sum(r["epochs"] for r in records)
    if total != sum(expected.values()):
        raise ValueError("Reconstructed cohort total differs from published record counts")
    META.mkdir(parents=True, exist_ok=True)
    np.savez(META / "author_epochs.npz", **arrays)
    result = {"state": "labels_validated", "author_commit": COMMIT, "subjects": 78, "records_count": 153, "epochs": total,
              "source_manifest": str(SOURCE / "ORIGIN.json"), "source_manifest_sha256": sha(SOURCE / "ORIGIN.json"),
              "author_epochs_npz": str(META / "author_epochs.npz"), "author_epochs_sha256": sha(META / "author_epochs.npz"),
              "local_raw_index": str(index_path), "local_raw_index_sha256": sha(index_path),
              "signal_config": SIGNAL, "shared_preprocess_sha256": sha(Path(ep.__file__)),
              "producer_sha256": sha(Path(__file__)), "versions": versions(),
              "epoch_policy": "author lights-time crop; remove unknown/movement; concatenate surviving epochs; single whole-record segment",
              "signal_policy": "whole original Fpz-Cz EEG filtered by shared paper process_signal before author epoch selection; float32 stored V",
              "folds": folds, "records": records,
              "reuse_summary": {key: sum(r[key] for r in records) for key in ["old_npz_reusable_epochs", "author_epochs_missing_from_old_npz", "old_epochs_outside_author_protocol"]}}
    dump(META / "author_epoch_plan.json", result)
    print(f"[labels] {len(records)}/153 records match author counts and original EDF annotation identities; epochs={total}; reuse={result['reuse_summary']}", flush=True)
    return result


def load_plan() -> dict:
    verify_sources()
    plan = json.loads((META / "author_epoch_plan.json").read_text())
    if plan["author_commit"] != COMMIT or plan["signal_config"] != SIGNAL:
        raise ValueError("Registered epoch plan has a different author or signal recipe")
    if sha(SOURCE / "ORIGIN.json") != plan["source_manifest_sha256"] or sha(Path(ep.__file__)) != plan["shared_preprocess_sha256"]:
        raise ValueError("A source dependency changed since CPU label validation")
    if sha(META / "author_epochs.npz") != plan["author_epochs_sha256"]:
        raise ValueError("Validated author epoch arrays changed")
    return plan


def build_signals() -> dict:
    plan = load_plan()
    DATA.mkdir(parents=True, exist_ok=True)
    required_payload = plan["epochs"] * 3000 * np.dtype(np.float32).itemsize
    usage = shutil.disk_usage(DATA)
    # Disk lower bound follows the actual float32 payload, not an arbitrary quota.
    if usage.free < required_payload and not (DATA / "preprocess_metadata.json").exists():
        raise OSError(f"Insufficient free disk for {required_payload} bytes of selected signal payload; free={usage.free}")
    progress_path = DATA / "signals_progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {"state": "building", "records": {}}
    rows = []
    with np.load(META / "author_epochs.npz", allow_pickle=False) as epochs:
        for number, record in enumerate(plan["records"], 1):
            rid = record["record_id"]
            target = DATA / f"{rid}.npz"
            ids, y = epochs[record["original_epoch_indices_key"]], epochs[record["labels_key"]]
            if rid in progress["records"]:
                row = progress["records"][rid]
                if not target.exists() or sha(target) != row["npz_sha256"]:
                    raise ValueError(f"Completed new signal artifact is missing or changed: {rid}")
                with np.load(target, allow_pickle=False) as saved:
                    if not np.array_equal(saved["y"], y) or not np.array_equal(saved["original_epoch_indices"], ids):
                        raise ValueError(f"Resumed signal epoch identity differs: {rid}")
                rows.append(row)
                print(f"[signals {number}/153] resume verified {rid}", flush=True)
                continue
            if target.exists():
                raise FileExistsError(f"Unregistered output exists; inspect before reuse: {target}")
            edf, annotation = Path(record["edf_path"]), Path(record["label_path"])
            if edf.stat().st_size != record["edf_size_bytes"] or sha(annotation) != record["hypnogram_sha256"]:
                raise ValueError(f"Original record changed since label validation: {rid}")
            edf_sha = sha(edf)
            signal, original_fs = ep.load_signal(edf, SIGNAL["channel"], SIGNAL)
            if original_fs != 100 or not np.isfinite(signal).all():
                raise ValueError(f"Invalid source frequency or nonfinite filtered signal: {rid}")
            x = signal[:(len(signal) // 3000) * 3000].reshape(-1, 3000)[ids].astype(np.float32)
            del signal
            mean, std = float(x.mean()), float(x.std())
            if x.shape != (record["epochs"], 3000) or not np.isfinite(x).all() or not np.isfinite(std) or std <= 0:
                raise ValueError(f"Invalid selected signal shape/variance: {rid}")
            temporary = target.with_name(target.name + ".pending")
            with temporary.open("wb") as handle:
                np.savez(handle, x=x, y=y, segments=np.asarray([[0, len(y)]], dtype=np.int64),
                         record_id=rid, channel=SIGNAL["channel"], original_fs=original_fs, target_fs=100,
                         record_mean=mean, record_std=std, original_epoch_indices=ids,
                         source_edf_sha256=edf_sha, source_hypnogram_sha256=record["hypnogram_sha256"],
                         author_commit=COMMIT, epoch_plan_sha256=sha(META / "author_epoch_plan.json"))
            del x
            temporary.replace(target)
            row = {"record_id": rid, "edf_path": str(edf), "label_path": str(annotation), "output_path": str(target),
                   "epochs": len(y), "original_fs": original_fs, "target_fs": 100,
                   "record_mean": mean, "record_std": std, "source_edf_size": edf.stat().st_size,
                   "source_edf_sha256": edf_sha, "source_hypnogram_sha256": record["hypnogram_sha256"],
                   "npz_sha256": sha(target), **{f"count_{name}": count for name, count in record["count_by_stage"].items()}}
            rows.append(row)
            progress["records"][rid] = row
            dump(progress_path, progress)
            print(f"[signals {number}/153] completed {rid}: epochs={len(y)} std={std:.12g}", flush=True)
    with (DATA / "index.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {"state": "completed", "dataset": "sleepedf_xsleepnet_20261019", "author_commit": COMMIT,
                "completed": len(rows), "discovered": 153, "skipped": [], "epochs": sum(row["epochs"] for row in rows),
                "signal_config": SIGNAL, "epoch_plan_sha256": sha(META / "author_epoch_plan.json"),
                "shared_preprocess_sha256": sha(Path(ep.__file__)), "builder_sha256": sha(Path(__file__)),
                "index_sha256": sha(DATA / "index.csv"), "versions": versions(), "records": rows}
    dump(DATA / "preprocess_metadata.json", metadata)
    progress["state"] = "completed"
    dump(progress_path, progress)
    return metadata


def build_splits() -> None:
    plan = load_plan()
    data_meta = json.loads((DATA / "preprocess_metadata.json").read_text())
    if data_meta["state"] != "completed" or data_meta["completed"] != 153 or data_meta["epochs"] != plan["epochs"]:
        raise ValueError("Signal preprocessing is not complete")
    if data_meta["epoch_plan_sha256"] != sha(META / "author_epoch_plan.json"):
        raise ValueError("Signal artifacts belong to a different epoch plan")
    if data_meta["index_sha256"] != sha(DATA / "index.csv"):
        raise ValueError("New signal index changed after preprocessing completed")
    rows = {row["record_id"]: row for row in data_meta["records"]}
    if len(rows) != 153 or set(rows) != {record["record_id"] for record in plan["records"]}:
        raise ValueError("Completed signal inventory differs from the validated author cohort")
    # A completed preprocessing ledger is not sufficient evidence for a new
    # training manifest. Verify actual artifacts and their original sources;
    # hashing the NPZ also checks the signal bytes without decoding/loading x.
    identities = []
    with np.load(META / "author_epochs.npz", allow_pickle=False) as author_epochs:
        for number, record in enumerate(plan["records"], 1):
            rid = record["record_id"]
            row = rows[rid]
            path = Path(row["output_path"])
            if path != DATA / f"{rid}.npz" or sha(path) != row["npz_sha256"]:
                raise ValueError(f"Actual completed signal artifact differs: {rid}")
            edf, hypnogram = Path(record["edf_path"]), Path(record["label_path"])
            if (edf.stat().st_size != row["source_edf_size"]
                    or sha(edf) != row["source_edf_sha256"]
                    or sha(hypnogram) != row["source_hypnogram_sha256"]
                    or row["source_hypnogram_sha256"] != record["hypnogram_sha256"]):
                raise ValueError(f"Original source changed after signal processing: {rid}")
            with np.load(path, allow_pickle=False) as arrays:
                y, ids = arrays["y"], arrays["original_epoch_indices"]
                if (not np.array_equal(y, author_epochs[record["labels_key"]])
                        or not np.array_equal(ids, author_epochs[record["original_epoch_indices_key"]])
                        or not np.array_equal(arrays["segments"], [[0, len(y)]])
                        or len(y) != record["author_epochs"] or len(y) != row["epochs"]
                        or len(np.unique(ids)) != len(ids) or not np.all(np.diff(ids) > 0)):
                    raise ValueError(f"Actual NPZ epoch identity differs from author labels/indices: {rid}")
                for key, expected in [("record_mean", row["record_mean"]), ("record_std", row["record_std"]),
                                      ("channel", SIGNAL["channel"]), ("original_fs", 100), ("target_fs", 100),
                                      ("author_commit", COMMIT), ("epoch_plan_sha256", data_meta["epoch_plan_sha256"]),
                                      ("source_edf_sha256", row["source_edf_sha256"]),
                                      ("source_hypnogram_sha256", row["source_hypnogram_sha256"])]:
                    if arrays[key].item() != expected:
                        raise ValueError(f"Actual NPZ scalar {key} differs from completed ledger: {rid}")
                if not np.array_equal(np.bincount(y, minlength=5), [row[f"count_{stage}"] for stage in STAGES]):
                    raise ValueError(f"Actual NPZ class counts differ from completed ledger: {rid}")
            with zipfile.ZipFile(path) as archive, archive.open("x.npy") as member:
                version = np.lib.format.read_magic(member)
                reader = (np.lib.format.read_array_header_1_0 if version[0] == 1
                          else np.lib.format.read_array_header_2_0)
                shape, _, dtype = reader(member)
            if shape != (len(y), 3000) or dtype != np.dtype(np.float32):
                raise ValueError(f"Actual NPZ signal header differs from the paper recipe: {rid}")
            identities.append({"record_id": rid, "epochs": len(y), "npz_sha256": row["npz_sha256"],
                               "source_edf_sha256": row["source_edf_sha256"],
                               "source_hypnogram_sha256": row["source_hypnogram_sha256"],
                               "labels_sha256": array_sha(y), "original_epoch_indices_sha256": array_sha(ids),
                               "signal_shape": list(shape), "signal_dtype": str(dtype)})
            print(f"[split-inputs {number}/153] actual artifacts/source hashes verified {rid}", flush=True)
    identity_audit = {"state": "verified", "records": len(identities),
                      "epochs": sum(record["epochs"] for record in identities),
                      "actual_npz_matches_author_epoch_plan": True, "raw_source_hashes_unchanged": True,
                      "signal_payload_loaded": False, "preprocess_metadata_sha256": sha(DATA / "preprocess_metadata.json"),
                      "epoch_plan_sha256": sha(META / "author_epoch_plan.json"), "records_detail": identities}
    dump(META / "signal_identity_audit.json", identity_audit)
    cv = {"author_commit": COMMIT, "n_folds": 10, "subjects": sorted({rid[:5] for rid in rows}),
          "primary_aggregate": "pooled out-of-fold epochs", "secondary_aggregate": "per-fold mean +/- SD", "folds": {}}
    for fold_name, fold in plan["folds"].items():
        out = META / fold_name
        out.mkdir(parents=True, exist_ok=True)
        summary = {}
        manifest = out / "split.csv"
        with manifest.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["split", "split_path", "start_epoch", "end_epoch", "record_mean", "record_std"])
            writer.writeheader()
            for part in ["train", "val", "test"]:
                members = sorted(rid for rid in rows if rid[:5] in fold["subjects"][part])
                total_epochs = total_windows = prediction_epochs = 0
                counts = np.zeros(5, dtype=np.int64)
                for rid in members:
                    row = rows[rid]
                    starts = window_starts(row["epochs"], SEQ_LEN, STRIDE, True)
                    coverage = np.zeros(row["epochs"], dtype=np.int64)
                    for start in starts:
                        coverage[start:start + SEQ_LEN] += 1
                        writer.writerow({"split": part, "split_path": row["output_path"], "start_epoch": start,
                                         "end_epoch": start + SEQ_LEN, "record_mean": f"{row['record_mean']:.12g}", "record_std": f"{row['record_std']:.12g}"})
                    if not np.all(coverage > 0):
                        raise ValueError(f"Author-protocol windows fail full coverage: {fold_name}/{part}/{rid}")
                    total_epochs += row["epochs"]
                    total_windows += len(starts)
                    prediction_epochs += len(starts) * SEQ_LEN
                    counts += np.asarray([row[f"count_{s}"] for s in STAGES])
                summary[part] = {"records": len(members), "unique_subjects": len(fold["subjects"][part]),
                                 "subjects": fold["subjects"][part], "record_ids": members, "windows": total_windows,
                                 "epochs": total_epochs, "covered_unique_epochs": total_epochs,
                                 "dropped_short_segments": 0, "dropped_short_epochs": 0,
                                 "window_epoch_predictions": prediction_epochs, "redundancy_ratio": prediction_epochs / total_epochs,
                                 "label_counts": dict(zip(STAGES, counts.tolist()))}
        train_records = summary["train"]["record_ids"]
        constant = float(np.median([rows[rid]["record_std"] for rid in train_records]))
        train_mean = float(np.median([rows[rid]["record_mean"] for rid in train_records]))
        norm = {"normalization": "global_per_lead", "train_records": train_records,
                "global_norm": {"c3_mean": train_mean, "c3_std": constant, "c4_mean": train_mean, "c4_std": constant,
                                "basis": f"{fold_name} TRAIN median record_mean and median record_std from newly selected Fpz-Cz signal; c4 fields inert single-lead compatibility aliases"},
                "record_mean_median": train_mean, "record_std_median": constant, "train_only": True, "source_index_sha256": sha(DATA / "index.csv")}
        dump(out / "normalization.json", norm)
        split_meta = {"dataset": "sleepedf_xsleepnet_20261019", "author_commit": COMMIT, "author_fold": fold["author_fold"],
                      "config": {"seq_len": SEQ_LEN, "stride": STRIDE, "include_last": True,
                                 "unknown_epoch_policy": "author concatenation; segments=[[0,n]]", "signal_config": SIGNAL},
                      "manifest": str(manifest), "manifest_sha256": sha(manifest), "unique_subjects": 78,
                      "cross_split_subject_overlap": {"train_val": [], "train_test": [], "val_test": []}, "splits": summary}
        dump(out / "split_metadata.json", split_meta)
        cv["folds"][fold_name] = {"author_fold": fold["author_fold"], "test_subjects": fold["subjects"]["test"],
                                 "val_subjects": fold["subjects"]["val"], "n_train_subjects": len(fold["subjects"]["train"]),
                                 "manifest_sha256": sha(manifest), "normalization_sha256": sha(out / "normalization.json")}
    dump(META / "cv_index.json", cv)
    complete = {"state": "completed", "records": 153, "subjects": 78, "epochs": plan["epochs"],
                "author_commit": COMMIT, "data_dir": str(DATA), "meta_dir": str(META), "signal_config": SIGNAL,
                "data_manifest": str(DATA / "index.csv"), "data_manifest_sha256": sha(DATA / "index.csv"),
                "preprocess_metadata_sha256": sha(DATA / "preprocess_metadata.json"),
                "epoch_plan_sha256": sha(META / "author_epoch_plan.json"), "source_manifest_sha256": sha(SOURCE / "ORIGIN.json"),
                "cv_index_sha256": sha(META / "cv_index.json"), "builder_sha256": sha(Path(__file__)),
                "signal_identity_audit_sha256": sha(META / "signal_identity_audit.json"),
                "command": " ".join(sys.argv), "versions": versions(), "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "folds": cv["folds"], "full_epoch_coverage": True, "old_outputs_modified": False}
    dump(META / "build_complete.json", complete)
    print(f"[splits] complete: 10 author folds, all {plan['epochs']} OOF epochs covered; marker={META / 'build_complete.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=["fetch-metadata", "labels", "signals", "splits", "all"])
    args = parser.parse_args()
    if args.phase in ["fetch-metadata", "all"]:
        fetch_sources()
    if args.phase == "labels" or args.phase == "all" and not (META / "author_epoch_plan.json").exists():
        build_labels()
    if args.phase in ["signals", "all"]:
        build_signals()
    if args.phase in ["splits", "all"]:
        build_splits()


if __name__ == "__main__":
    main()
