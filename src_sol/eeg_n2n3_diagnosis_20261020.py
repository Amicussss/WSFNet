#!/usr/bin/env python3
"""CPU-only SHHS val diagnosis from archived predictions and calibrated EDF EEG.

No model import, forward pass, training, threshold fitting, or test predictions.
The 20-epoch display budget is the user's request; full cohort tables are retained.
Slow cycles are disjoint same-direction zero-crossing intervals on continuous
0.5--2 Hz EEG. Duration 0.5--2 s and the descriptive 75 uV comparator follow the
existing project's slow-wave band/clinical motivation, not a fitted decision rule.
They are signal proxies, not a reproduction of central R&K clinical scoring.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
import platform
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd
import scipy
from scipy.signal import butter, resample_poly, sosfiltfilt
import yaml
from math import gcd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Wake", "N1", "N2", "N3", "REM"]
RK_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 4}
GROUPS = {
    "corrected_N2_to_N3": "A · N2→N3 被修正（N3→N2）",
    "introduced_N2_to_N3": "B · 新增 N2→N3（N2→N3）",
    "persistent_N2_to_N3": "C · 持续 N2→N3（N3→N3）",
    "corrected_N3_to_N2": "D · N3→N2 被修正（N2→N3）",
    "introduced_N3_to_N2": "E · 新增 N3→N2（N3→N2）",
    "persistent_N3_to_N2": "F · 持续 N3→N2（N2→N2）",
}
FEATURES = ["rms_raw_uv", "rms_model_uv", "record_std_uv", "scale_ratio",
            "slow_ptp_median_uv", "slow_ptp_p90_uv", "slow_ptp_max_uv",
            "slow_duration_median_s", "slow_ge75_seconds", "slow_ge75_fraction",
            "slow_cycle_coverage_fraction", "raw_saturation_fraction"]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_edf(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Read the EEG channel at its native rate, applying the EDF affine calibration."""
    with path.open("rb") as f:
        head = f.read(256)
        n = int(head[252:256])
        fields = {}
        for key, width in [("label", 16), ("transducer", 80), ("unit", 8),
                           ("physical_min", 8), ("physical_max", 8),
                           ("digital_min", 8), ("digital_max", 8), ("prefilter", 80),
                           ("samples_per_record", 8), ("reserved", 32)]:
            part = f.read(n * width)
            fields[key] = [part[i * width:(i + 1) * width].decode("latin1").strip()
                           for i in range(n)]
        header_bytes = int(head[184:192])
        f.seek(0)
        header_sha256 = hashlib.sha256(f.read(header_bytes)).hexdigest()
    idx = fields["label"].index("EEG")
    if fields["unit"][idx] not in ("uV", "µV", "μV"):
        raise ValueError(f"Unverified physical unit: {path}: {fields['unit'][idx]}")
    counts = [int(v) for v in fields["samples_per_record"]]
    records = int(head[236:244])
    seconds = float(head[244:252])
    mm = np.memmap(path, dtype="<i2", mode="r", offset=header_bytes,
                   shape=(records, sum(counts)))
    start = sum(counts[:idx])
    digital = np.array(mm[:, start:start + counts[idx]]).reshape(-1)
    del mm
    pmin, pmax = [float(fields[k][idx]) for k in ("physical_min", "physical_max")]
    dmin, dmax = [int(fields[k][idx]) for k in ("digital_min", "digital_max")]
    signal = (digital.astype(np.float64) - dmin) * (pmax - pmin) / (dmax - dmin) + pmin
    meta = {k: v[idx] for k, v in fields.items()}
    meta.update(path=str(path.resolve()), header_sha256=header_sha256,
                eeg_digital_sha256=hashlib.sha256(digital.tobytes()).hexdigest(),
                file_bytes=path.stat().st_size, native_fs=counts[idx] / seconds,
                records=records, record_seconds=seconds,
                calibration="(digital-digital_min)*(physical_max-physical_min)/(digital_max-digital_min)+physical_min")
    return signal, (digital <= dmin) | (digital >= dmax), meta


def labels_from_xml(path: Path) -> tuple[np.ndarray, np.ndarray]:
    stages = ET.parse(path).getroot().find(".//SleepStages")
    if stages is None:
        raise ValueError(f"Missing SleepStages: {path}")
    codes = np.array([int(float(x.text)) for x in stages.findall("SleepStage")], dtype=np.int64)
    labels = np.array([RK_MAP.get(int(c), -1) for c in codes], dtype=np.int64)
    return labels, codes


def softmax(logits):
    ex = np.exp(logits.astype(np.float64) - logits.max(axis=1, keepdims=True))
    return ex / ex.sum(axis=1, keepdims=True)


def classify(y: np.ndarray, ref: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    result = np.full(len(y), "other", dtype=object)
    for true, wrong in [(2, 3), (3, 2)]:
        tag = f"N{true}_to_N{wrong}"
        z = y == true
        result[z & (ref == wrong) & (fixed == true)] = "corrected_" + tag
        result[z & (ref == true) & (fixed == wrong)] = "introduced_" + tag
        result[z & (ref == wrong) & (fixed == wrong)] = "persistent_" + tag
        result[z & (ref == wrong) & ~np.isin(fixed, [true, wrong])] = "changed_to_other_error_" + tag
        result[z & ~np.isin(ref, [true, wrong]) & (fixed == wrong)] = "changed_from_other_error_" + tag
    result[(ref == y) & (fixed == y)] = "both_correct"
    return result


def load_predictions(seed: int, provenance: dict) -> pd.DataFrame:
    queue = "official5463_card0_20260928" if seed == 42 else "n3_multiseed_card0_20260929"
    arrays, metadata = [], []
    for arm in ("perrecord", "fixed"):
        suffix = "_globalnorm" if arm == "fixed" else ""
        directory = ROOT / f"runs/analysis/{queue}/members/mw_random_lead{suffix}_seed{seed}/c4"
        meta_path = directory / "evaluation_metadata.json"
        m = json.loads(meta_path.read_text())
        if not (m["split"] == "val" and m["seed"] == seed and m["input_mode"] == "c4"
                and m["precision_policy"] == "fp32"):
            raise ValueError(f"Unexpected prediction source: {directory}")
        with np.load(directory / "epoch_outputs.npz") as z:
            a = {k: z[k].copy() for k in ("logits", "labels", "record_ids", "epoch_indices")}
        a["stems"] = np.array([Path(p).stem for p in m["record_paths"]])[a["record_ids"]]
        if not np.isfinite(a["logits"]).all():
            raise ValueError(f"Nonfinite logits: {directory}")
        training_meta_path = Path(m["run_dir"]) / "metadata.json"
        training_meta = json.loads(training_meta_path.read_text())
        provenance["members"].append({
            "seed": seed, "arm": arm, "directory": str(directory),
            "epoch_outputs_sha256": digest(directory / "epoch_outputs.npz"),
            "evaluation_metadata_sha256": digest(meta_path),
            "evaluation_command": m["command"], "checkpoint": m["checkpoint"],
            "checkpoint_sha256": m["checkpoint_sha256"],
            "model_config_sha256": m["model_config_sha256"],
            "split_sha256": m["split_sha256"], "train_command": training_meta["command"],
            "git_commit": training_meta.get("git_commit"),
            "code_snapshot_sha256": training_meta.get("code_snapshot", {}).get("sha256"),
            "training_metadata_sha256": digest(training_meta_path),
        })
        arrays.append(a)
        metadata.append(m)
    for k in ("stems", "labels", "epoch_indices"):
        if not np.array_equal(arrays[0][k], arrays[1][k]):
            raise ValueError(f"Unpaired predictions: seed {seed}, {k}")
    for k in ("model_config_sha256", "split_sha256"):
        if metadata[0][k] != metadata[1][k]:
            raise ValueError(f"Unmatched {k}")
    configs = [yaml.safe_load((Path(m["run_dir"]) / "eeg_train.yaml").read_text()) for m in metadata]
    diff = {k for k in configs[0].keys() | configs[1].keys() if configs[0].get(k) != configs[1].get(k)}
    if not diff <= {"normalization", "global_norm", "run_root", "preregistration"}:
        raise ValueError(f"Unmatched scientific recipe: {diff}")
    a, b = arrays
    df = pd.DataFrame({"record": a["stems"], "npz_epoch_index": a["epoch_indices"], "true": a["labels"],
                       "perrecord_pred": a["logits"].argmax(1), "fixed_pred": b["logits"].argmax(1)})
    if df.duplicated(["record", "npz_epoch_index"]).any():
        raise ValueError("Duplicate epoch identities")
    for arm, z in zip(("perrecord", "fixed"), arrays):
        prob = softmax(z["logits"])
        for i, name in enumerate(CLASSES):
            df[f"{arm}_p_{name}"] = prob[:, i]
        df[f"{arm}_pred_probability"] = prob.max(1)
    split = pd.read_csv(ROOT / "data/meta_data_shhs_official5463/split.csv")
    val_stems = {Path(p).stem for p in split.loc[split.split == "val", "split_path"]}
    if set(df.record) != val_stems or len(val_stems) != 100:
        raise ValueError("Prediction records differ from official validation records")
    official_mask = np.zeros(len(df), dtype=bool)
    with np.load(ROOT / "data/meta_data_shhs_official5463/official_epochs.npz") as official:
        for record, ix in df.groupby("record", sort=False).groups.items():
            idx = np.array(ix)
            official_mask[idx] = np.isin(df.loc[idx, "npz_epoch_index"], official[record])
            if official_mask[idx].sum() != len(official[record]):
                raise ValueError(f"Missing official epochs: {record}")
    df = df.loc[official_mask].reset_index(drop=True)
    df["group"] = classify(df.true.to_numpy(), df.perrecord_pred.to_numpy(), df.fixed_pred.to_numpy())
    return df


def confusion_summary(df):
    out = {"records": int(df.record.nunique()), "official_epochs": len(df),
           "n2_epochs": int((df.true == 2).sum()), "n3_epochs": int((df.true == 3).sum()),
           "group_counts": {str(k): int(v) for k, v in df.groupby("group").size().items()}}
    for arm in ("perrecord", "fixed"):
        cm = np.zeros((5, 5), dtype=int)
        np.add.at(cm, (df.true.to_numpy(), df[f"{arm}_pred"].to_numpy()), 1)
        out[arm] = {"confusion": cm.tolist(), "N2_to_N3": int(cm[2, 3]), "N3_to_N2": int(cm[3, 2]),
                    "N2_to_N3_rate": float(cm[2, 3] / cm[2].sum()),
                    "N3_to_N2_rate": float(cm[3, 2] / cm[3].sum())}
    return out


def weighted_quantile(values, weights, q):
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cumulative, q * cumulative[-1])]])


def continuous_slow_cycles(signal, fs):
    filtered = sosfiltfilt(butter(4, [0.5, 2.0], btype="bandpass", fs=fs, output="sos"), signal)
    crossings = np.flatnonzero((filtered[:-1] < 0) & (filtered[1:] >= 0)) + 1
    starts, ends = crossings[:-1], crossings[1:]
    duration = (ends - starts) / fs
    ptp = np.array([np.ptp(filtered[a:b]) for a, b in zip(starts, ends)])
    return filtered, starts, ends, ptp, duration


def epoch_slow_metrics(starts, ends, ptp, durations, a, b, fs):
    lo = np.searchsorted(ends, a, side="right")
    hi = np.searchsorted(starts, b, side="left")
    amplitude, duration = ptp[lo:hi], durations[lo:hi]
    overlap = (np.minimum(ends[lo:hi], b) - np.maximum(starts[lo:hi], a)) / fs
    valid = (duration >= 0.5) & (duration <= 2.0)
    amp, dur, weight = amplitude[valid], duration[valid], overlap[valid]
    covered = float(weight.sum())
    high = amp >= 75.0
    spans = [(max(int(s), a), min(int(e), b)) for s, e, keep in
             zip(starts[lo:hi], ends[lo:hi], valid & (amplitude >= 75.0)) if keep]
    metrics = {"slow_ge75_seconds": float(weight[high].sum()),
               "slow_ge75_fraction": float(weight[high].sum() / 30),
               "slow_cycle_coverage_fraction": covered / 30,
               "slow_outband_cycle_seconds": float(overlap[~valid].sum()),
               "slow_boundary_censored_seconds": 30 - float(overlap.sum()),
               "slow_cycles_intersecting": int(valid.sum()),
               "slow_ptp_median_uv": weighted_quantile(amp, weight, 0.5) if len(amp) else None,
               "slow_ptp_p90_uv": weighted_quantile(amp, weight, 0.9) if len(amp) else None,
               "slow_ptp_max_uv": float(amp.max()) if len(amp) else None,
               "slow_duration_median_s": weighted_quantile(dur, weight, 0.5) if len(dur) else None}
    if not 0 <= metrics["slow_ge75_fraction"] <= metrics["slow_cycle_coverage_fraction"] <= 1 + 1e-12:
        raise ValueError("Overlapping cycle coverage or invalid duration")
    return metrics, spans


def measure(df, provenance, c4_std_uv):
    index = pd.read_csv(ROOT / "data/EEG_shhs_c4/index.csv").set_index("record_id")
    rows = []
    for count, (record, subset) in enumerate(df.loc[df.true.isin([2, 3])].groupby("record", sort=True), 1):
        info = index.loc[record]
        npz = ROOT / f"data/EEG_shhs_c4/{record}.npz"
        with np.load(npz) as z:
            x, y, sigma = z["x"].copy(), z["y"].copy(), float(z["record_std"]) * 1e6
            model_fs = int(z["target_fs"])
        xml = Path(info.label_path)
        raw_labels, raw_codes = labels_from_xml(xml)
        keep = np.flatnonzero(raw_labels >= 0)
        if not np.array_equal(y, raw_labels[keep]):
            raise ValueError(f"XML/NPZ labels differ: {record}")
        raw, saturated, header = read_edf(Path(info.edf_path))
        fs = header["native_fs"]
        samples_float = fs * 30
        if not samples_float.is_integer() or len(raw) != len(raw_labels) * int(samples_float):
            raise ValueError(f"EDF/XML duration mismatch: {record}")
        samples = int(samples_float)
        slow, starts, ends, amp, duration = continuous_slow_cycles(raw, fs)
        # Verify source identity against the stored physical-unit model input.
        # These are the existing preprocessing parameters, not new preprocessing.
        native_int = int(fs)
        if native_int != fs:
            raise ValueError("Existing preprocessing expects integer SHHS native sampling rate")
        common = gcd(native_int, model_fs)
        resampled = resample_poly(raw * 1e-6, model_fs // common, native_int // common)
        reconstructed = sosfiltfilt(butter(4, [0.3, 45.0], btype="bandpass", fs=model_fs, output="sos"), resampled)
        stored = reconstructed.reshape(len(raw_labels), model_fs * 30)[keep].astype(np.float32)
        maxdiff_uv = float(np.max(np.abs(stored - x)) * 1e6)
        # Allow only float32 roundoff of the stored array's amplitude, not a
        # data-dependent signal change or silent substitution of a different source.
        allowance_uv = float(8 * np.finfo(np.float32).eps * np.max(np.abs(x)) * 1e6)
        if maxdiff_uv > allowance_uv:
            raise ValueError(f"Physical EDF does not reproduce NPZ: {record}, {maxdiff_uv} > {allowance_uv} uV")
        if not np.isfinite(x).all() or not np.isfinite(raw).all():
            raise ValueError(f"Nonfinite EEG: {record}")
        provenance["signals"].append({"record": record, "edf": header,
            "xml": str(xml), "xml_sha256": digest(xml), "npz": str(npz), "npz_sha256": digest(npz),
            "npz_reconstruction_maxdiff_uv": maxdiff_uv,
            "npz_reconstruction_float32_allowance_uv": allowance_uv})
        for r in subset.itertuples():
            e = int(r.npz_epoch_index)
            re = int(keep[e])
            a, b = re * samples, (re + 1) * samples
            if y[e] != r.true:
                raise ValueError(f"Prediction label mismatch: {record}/{e}")
            metrics, _ = epoch_slow_metrics(starts, ends, amp, duration, a, b, fs)
            neighbours = raw_labels[max(0, re - 2):re + 3]
            adjacent = [raw_labels[i] for i in (re - 1, re + 1) if 0 <= i < len(raw_labels)]
            rows.append({"record": record, "npz_epoch_index": e, "raw_epoch_index": re,
                         "raw_epoch_number_1based": re + 1, "start_seconds": re * 30,
                         "raw_rk_label": int(raw_codes[re]), "native_fs": fs,
                         "rms_raw_uv": float(np.sqrt(np.mean(raw[a:b] ** 2))),
                         "rms_model_uv": float(np.sqrt(np.mean((x[e].astype(np.float64) * 1e6) ** 2))),
                         "rms_slow_uv": float(np.sqrt(np.mean(slow[a:b] ** 2))),
                         "raw_mean_uv": float(raw[a:b].mean()), "raw_ptp_uv": float(np.ptp(raw[a:b])),
                         "raw_saturation_fraction": float(saturated[a:b].mean()),
                         "record_std_uv": sigma, "scale_ratio": sigma / c4_std_uv,
                         "adjacent_stage_change": any(v != r.true for v in adjacent),
                         "adjacent_N2N3_change": any({int(v), int(r.true)} == {2, 3} for v in adjacent),
                         "label_context_5epochs": "/".join(CLASSES[v] if v >= 0 else "unknown" for v in neighbours),
                         **metrics})
        if count % 10 == 0:
            print(f"physical EEG + slow cycles: {count}/100 records; reconstructed NPZ maxdiff={maxdiff_uv:.6g} uV", flush=True)
    return pd.DataFrame(rows)


def group_statistics(df):
    result = {}
    for key in [*GROUPS, "both_correct_N2", "both_correct_N3"]:
        if key.startswith("both_correct_"):
            group = df[(df.group == "both_correct") & (df.true == int(key[-1]))]
        else:
            group = df[df.group == key]
        stats = {"epochs": len(group), "records": int(group.record.nunique()), "features": {},
                 "adjacent_N2N3_change_fraction": float(group.adjacent_N2N3_change.mean()),
                 "adjacent_stage_change_fraction": float(group.adjacent_stage_change.mean()),
                 "proxy_ge20pct_fraction": float((group.slow_ge75_fraction >= 0.2).mean()),
                 "saturation_any_fraction": float((group.raw_saturation_fraction > 0).mean())}
        for feature in FEATURES:
            values = group[feature].dropna()
            stats["features"][feature] = {"available": len(values),
                "q25": float(values.quantile(0.25)), "median": float(values.median()), "q75": float(values.quantile(0.75)),
                "record_balanced_median": float(group.groupby("record")[feature].median().median())}
        result[key] = stats
    return result


def select_examples(df):
    selected, used_records = [], set()
    for group in GROUPS:
        pool = df[df.group == group].copy()
        wrong = 3 if pool.true.iloc[0] == 2 else 2
        pool["wrong_confidence"] = np.where(pool.perrecord_pred == wrong,
                                             pool[f"perrecord_p_N{wrong}"], pool[f"fixed_p_N{wrong}"])
        features = ["rms_model_uv", "record_std_uv", "slow_ge75_fraction", "wrong_confidence"]
        ranks = pool[features].rank(pct=True)
        targets = [("组内典型", [0.5] * 4), ("较低幅值（目标RMS P10，兼顾其他指标）", [0.1, 0.5, 0.5, 0.5]),
                   ("较高幅值（目标RMS P90，兼顾其他指标）", [0.9, 0.5, 0.5, 0.5])]
        if group.startswith("corrected"):
            targets.append(("紧邻 N2/N3 转换", [0.5] * 4))
        for reason, target in targets:
            distance = ((ranks - np.array(target)) ** 2).sum(axis=1)
            eligible = pool.index.difference([r["row_index"] for r in selected])
            if reason == "紧邻 N2/N3 转换":
                eligible = eligible[pool.loc[eligible, "adjacent_N2N3_change"].to_numpy()]
            if len(eligible) == 0:
                raise ValueError(f"No examples for declared selection stratum: {group}, {reason}")
            distinct = eligible[~pool.loc[eligible, "record"].isin(used_records).to_numpy()]
            candidates = distinct if len(distinct) else eligible
            chosen = distance.loc[candidates].sort_values(kind="stable").index[0]
            row = df.loc[chosen].to_dict()
            for column in ("true", "perrecord_pred", "fixed_pred"):
                row[column + "_label"] = CLASSES[int(row[column])]
            row.update(row_index=int(chosen), sample_id=f"S{len(selected) + 1:02d}", selection_reason=reason,
                       selection_rank_distance=float(distance.loc[chosen]),
                       selection_actual_rms_percentile=float(ranks.loc[chosen, "rms_model_uv"] * 100),
                       reused_record=bool(row["record"] in used_records))
            selected.append(row)
            used_records.add(row["record"])
    return pd.DataFrame(selected)


def extract_examples(selected, out):
    index = pd.read_csv(ROOT / "data/EEG_shhs_c4/index.csv").set_index("record_id")
    signals, arrays = {}, {}
    for record, subset in selected.groupby("record"):
        raw, _, meta = read_edf(Path(index.loc[record].edf_path))
        fs = meta["native_fs"]
        slow, starts, ends, amp, dur = continuous_slow_cycles(raw, fs)
        with np.load(ROOT / f"data/EEG_shhs_c4/{record}.npz") as z:
            model = z["x"].copy() * 1e6
        for r in subset.itertuples():
            a, b = int(r.start_seconds * fs), int((r.start_seconds + 30) * fs)
            _, spans = epoch_slow_metrics(starts, ends, amp, dur, a, b, fs)
            values = {"raw_uv": raw[a:b].copy(), "slow_uv": slow[a:b].copy(),
                      "model_uv": model[r.npz_epoch_index], "native_fs": np.array(fs),
                      "ge75_intervals_seconds": np.array([((s-a)/fs, (e-a)/fs) for s,e in spans]).reshape(-1, 2)}
            signals[r.sample_id] = values
            arrays.update({f"{r.sample_id}_{k}": v for k, v in values.items()})
    np.savez_compressed(out / "selected_waveforms.npz", **arrays)
    return signals


def fmt(value, digits=2):
    return "不可用" if value is None or pd.isna(value) else f"{value:.{digits}f}"


def sample_note(r):
    notes = []
    if r.adjacent_N2N3_change:
        notes.append("紧邻标注的 N2/N3 转换")
    notes.append(f"整夜 σ/c={r.scale_ratio:.2f}，{'固定尺度输入较大' if r.scale_ratio > 1 else '逐记录输入较大'}")
    notes.append(f"≥75 µV 周期覆盖代理为 {100*r.slow_ge75_fraction:.1f}%")
    if r.raw_saturation_fraction > 0:
        notes.append(f"{100*r.raw_saturation_fraction:.2f}%原始采样触及 EDF 数字量程")
    return "；".join(notes) + "。"


def interpretation(stats):
    return {
        "corrected_N2_to_N3": "这组具有较小的Epoch物理幅值：输入RMS中位数16.05µV，慢波P90中位数49.20µV，≥75µV覆盖代理中位数0%。"
        "但其幅值仍高于双方正确N2（RMS13.27µV、P90 34.07µV）。S01/S04可见低幅背景夹杂孤立较大波，"
        "并紧邻N3标注；S03在连续N2背景也被修正。不能把整组解释为低σ夜被过度放大：只有49.6%的Epoch σ/c<1，"
        "组中位数σ/c≈1.00，记录均衡中位数也≈1.02。需区分Epoch幅值、整夜尺度与上下文共同变化。",
        "introduced_N2_to_N3": "与A组相比，输入RMS（18.90µV）和慢波P90（56.43µV）较大；76.1%的Epoch来自σ/c>1的记录，"
        "因此固定尺度通常给出较大的数值输入。S05/S07有较明显的波幅起伏，S06在连续N2背景仍出现新错误。"
        "覆盖代理中位数仅3.49%，97.7%的Epoch未达到20%参照，说明偶发大波与持续占据不能混为一谈。"
        "整组13.6%的Epoch触及数字量程，伪迹/饱和需要人工复核；20个展示样本没有量程饱和，不能代表这部分尾部。",
        "persistent_N2_to_N3": "这组较双方正确N2幅值更大（RMS18.83 vs 13.27µV；慢波P90 60.82 vs 34.07µV），"
        "56.1%紧邻N2/N3转换（正确N2为7.2%）。S08/S09处于N3邻接环境，S10连续N2也持续过判，"
        "因此转换邻接不是全部解释。两模型P(pred)中位数0.762/0.704，错误并非总是低置信度；"
        "77.8%在三seed均属于同组，稳定性高于被修正组。96.2%不满足≥20%覆盖代理，仅靠大波幅值难解释标签边界。",
        "corrected_N3_to_N2": "86.2%的Epoch来自σ/c>1的记录，整夜σ中位数23.91µV（σ/c=1.21）；"
        "符合高σ逐记录缩放压小输入的诊断线索。输入RMS19.19µV仍低于双方正确N3的22.28µV。"
        "S11/S12在连续N3中出现修正，S13/S14提供转换邻接反例。这组只有19.6%在三seed保持相同组别；"
        "不是稳定的逐Epoch确定修正机制。慢波覆盖中位数3.45%，也不能据此声称恢复了75µV临床判据。",
        "introduced_N3_to_N2": "相比D组，输入RMS更小（16.74 vs 19.19µV）、慢波P90较小（51.93 vs 57.68µV），"
        "覆盖代理中位数0%；51.2%紧邻转换。S16是连续N3中较低幅值的新漏判；S15/S17展示转换附近的漏判。"
        "只有51.2%的Epoch σ/c<1，不能归因于纯粹低σ夜。与D组共同表明固定尺度修正部分漏判的同时，"
        "会损失另外一批低幅值/边界N3；概率高也不足以排除该代价。",
        "persistent_N3_to_N2": "输入RMS17.01µV和慢波P90 49.12µV低于双方正确N3的22.28/74.36µV（仅描述差异，未作显著性检验）。"
        "55.1%紧邻转换，正确N3仅19.2%；S18–S20都处于N2主导的局部标签背景。"
        "63.1%三seed保持同组，固定尺度P(pred)中位数0.745，S18达到0.888，提示稳定且可高置信的残余错误。"
        "剩余44.9%没有紧邻转换，不能只靠边界解释。峰峰值P90与RMS两类分布重叠，不适合凭阈值重新标注。",
    }


def write_markdown(selected, summary, stats, out, group_df):
    parts = ["# SHHS 验证集 N2/N3 误分类诊断（2026-10-20）",
        "只做诊断：现有WaveToken单EEG模型、Random-lead训练、C4-A1推理。主要案例采用预先指定seed42；"
        "核对现有seed3407/2026，不按性能选种子。未运行模型前向或训练，未读取测试预测。",
        "[打开自包含HTML波形报告](report.html) · [PDF](report.pdf) · [20个样本指标](selected_epochs.csv) · "
        "[20例原始波形总览](figures/contact_sheet.png) · [全部双向错误清单](all_errors_seed42.csv) · [全部N2/N3指标](epoch_metrics.csv)",
        "## 1. 完整验证集错误配对",
        "官方100条记录、100,330 Epoch，N2=39,601、N3=15,403；剔除导出中按官方规则不评分的50个Epoch，"
        "所有官方Epoch均有两模型预测。按(record, NPZ epoch index)对齐，并通过XML恢复原始EDF时间轴。",
        "| seed | N2→N3：逐记录→固定 | N3→N2：逐记录→固定 |\n|---|---:|---:|"]
    for seed,v in summary["seeds"].items():
        parts.append(f"| {seed} | {v['perrecord']['N2_to_N3']:,}→{v['fixed']['N2_to_N3']:,} | {v['perrecord']['N3_to_N2']:,}→{v['fixed']['N3_to_N2']:,} |")
    a=summary["seeds"]["42"]
    parts.extend([f"seed42的N2→N3率 {100*a['perrecord']['N2_to_N3_rate']:.3f}%→{100*a['fixed']['N2_to_N3_rate']:.3f}%；"
                  f"N3→N2率 {100*a['perrecord']['N3_to_N2_rate']:.3f}%→{100*a['fixed']['N3_to_N2_rate']:.3f}%。"
                  "过判减少在3/3 seed成立；漏判总数变化为+103/−17/−152，方向不一致。",
        "| 真值及原错误方向 | 被修正 | 新增（原先正确） | 持续 | 原错误变成其他错误 | 其他错误变成该错误 |\n|---|---:|---:|---:|---:|---:|",
        "| N2→N3 | 1,632 | 309 | 1,317 | 6 | 5 |",
        "| N3→N2 | 536 | 674 | 1,377 | 38 | 3 |",
        "六个主组共5,845 Epoch，加52个其他类别迁移共5,897个双向错误联合样本；"
        "其中44个原N2/N3互错虽离开互错方向，仍未变正确，不能算修正。所有这些样本保留在全量错误CSV。",
        "## 2. 选样与测量定义",
        "20个Epoch来自20条不同记录：修正组各4个，新增/持续组各3个。每组选择多指标秩空间中的典型、"
        "低/高RMS目标，再为修正组补一个紧邻N2/N3转换样本；优先不重复记录。P10/P90是选样目标，"
        "受其余指标和记录多样性影响，实际RMS分位另列。没有随机挑选、没有选后更换更好看的样本。"
        "这是一组分层诊断案例，不能估计错误类型频率或临床患病率。11/20案例三seed均属于同一错误组。",
        "- 第一行：原始EDF校准的30秒EEG，原生采样率，无z-score、无额外带通。",
        "- 第二行：已有NPZ的0.3–45Hz、100Hz EEG，单位V×1e6；这是归一化前的模型物理输入。",
        "- 第三行：整条连续原始EEG经四阶Butterworth零相位0.5–2Hz滤波；不跨已删未知期拼接。",
        "- 完整周期由相邻负→正零交叉界定，互不重叠；只把周期时长0.5–2s的事件计入慢波代理。"
        "跨Epoch事件用完整周期幅值、按与本Epoch交集计时；没有事件数上限。",
        "- 峰峰值=max−min；P50/P90按交集时长加权，max另列。≥75µV覆盖=满足幅值参照事件的交集时长之和/30s。"
        "量程边界采样、周期带外时长和记录端点未完整周期时长均保留，未静默丢样本。",
        "- RMS原始值=√mean(raw²)，包含原始DC；RMS输入基于带通后物理信号，避免混淆两种统计。",
        "- 两模型概率=归档FP32 logits的五类softmax；没有概率校准。标签与概率完整列在每张图和CSV。",
        "原始EDF按数字/物理上下限仿射标定；100条原始信号经过既有预处理重建NPZ，最大差异"
        "7.28×10⁻⁶µV，处于float32舍入范围。每张图均有原始Epoch编号、0基索引、记录起点秒数和前后±2标签。",
        "### 指标可靠性边界",
        "原始校准幅值和明确频带下的RMS可以计算；**临床慢波峰峰幅值、人工判读的慢波持续时间/占比无法可靠复现**。"
        "本报告给出的周期幅值/占比都是自动信号代理，滤波改变幅值，零交叉不等于技师事件，伪迹可进入频带。"
        "SHHS真值是R&K且3/4合并为N3，中央C4-A1与AASM额部慢波标准不是同一条件。"
        "双方正确N3也只有21.0%达到该≥75µV且20%的自动参照，进一步说明不能用它重标注或判技师错。"
        "旧20261009重叠半波覆盖统计不能与本次真实不重叠时长直接数值比较，本次未覆盖旧结果。",
        "## 3. 全组共同特征",
        "表中值为全组Epoch加权中位数；完整IQR、有效数量、各记录中位数再取中位数见group_statistics.json。"
        "下述都是描述性关联，未做因果或显著性推断。",
        "| "+" | ".join(group_df.columns)+" |\n|"+"|".join(["---"]*len(group_df.columns))+"|\n"+
        "\n".join("| "+" | ".join(str(v) if i<3 else f"{v:.2f}" for i,v in enumerate(row))+" |" for row in group_df.itertuples(index=False,name=None)),
        "双方正确N2：32,760 Epoch，输入RMS中位数13.27µV、慢波P90 34.07µV、转换邻接7.2%；"
        "双方正确N3：12,681 Epoch，22.28µV、74.36µV、19.2%。这些参照用于说明相对特征，不是匹配对照。"])
    for key, desc in interpretation(stats).items():
        ids=", ".join(selected.loc[selected.group==key,"sample_id"])
        parts.extend([f"### {GROUPS[key]}（{ids}）",desc])
    parts.extend(["## 4. 20个案例速查（预测箭头：逐记录→固定）",
        "RMS为原始EDF值；SW-P90为上述慢波代理。五类概率与更多测量值见图和CSV。",
        "| ID | 记录 / 原始Epoch# | 真值 | 预测 | P(pred)逐/固定 | RMS µV | SW-P90 µV | ≥75时长s / 占比% | 实际RMS分位 | 三seed同组数 |\n|---|---|---|---|---|---:|---:|---|---:|---:|"])
    for r in selected.itertuples():
        parts.append(f"| [{r.sample_id}](figures/{r.sample_id}.png) | {r.record} / {r.raw_epoch_number_1based} | {CLASSES[r.true]} | "
                     f"{CLASSES[r.perrecord_pred]}→{CLASSES[r.fixed_pred]} | {r.perrecord_pred_probability:.3f}/{r.fixed_pred_probability:.3f} | "
                     f"{r.rms_raw_uv:.2f} | {r.slow_ptp_p90_uv:.2f} | {r.slow_ge75_seconds:.2f}/{100*r.slow_ge75_fraction:.2f} | "
                     f"P{r.selection_actual_rms_percentile:.1f} | {r.group_agreement_seeds}/3 |")
    parts.extend(["## 5. 后续诊断优先级（本次不实施模型改动）",
        "1. 先人工复核持续两组及高置信错误，标记孤立大波、持续慢活动、纺锤/K复合波和伪迹；"
        "现有自动指标不具备可靠的纺锤/K复合波事件标注，报告不臆测它们已经检出。",
        "2. 对转换邻接样本补看更长连续片段与两模型已有上下文预测。模型使用200-Epoch上下文，"
        "单个30秒波形不能分离局部证据与上下文作用；非转换错误仍需单独解释。",
        "3. 对低幅N3新漏判与高σN3修正做同记录、同标签背景的人工对照，减少记录/年龄/中心等混杂；"
        "当前数据只支持幅值与转换相关线索，不足以确定新模块或重建75µV判据机制。",
        "4. 检查全量清单的饱和/大幅尾部。20个展示样本没有量程饱和；其他类别迁移样本存在高RMS尾部，"
        "避免将其当正常睡眠波形，也不能自动排除。",
        "官方验证集已兼早停并被多次开发分析；三个seed是同一100条记录，不是300条独立记录。"
        "没有按测试结果选新模型，没有修改论文数值或启动任何新实验。",
        "## 6. 重现与证据",
        "```bash\ncd <repository root>\nOMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\\npython -u src_sol/eeg_n2n3_diagnosis_20261020.py\n```",
        "来源、既有训练/评估命令、checkpoint与预测SHA、XML及EDF头/EEG数字样本SHA、"
        "NPZ重建核验与依赖版本均记录于provenance.json。SOL没有独立git仓库，commit字段明确为空，"
        "沿用已有训练code_snapshot SHA。显示数目20来自用户要求；0.5–2s周期范围及75µV/20%参照"
        "来自现有项目的慢波频带/评分动机，只影响可观测代理指标，不删除Epoch或改变模型成功路径。",
        "文档启动核查：根有AGENTS.md但无AGENT.md和CONTENT.md，本次通过SOL及lunwen的CONTENT.md定位；SOL无README.md，已有CONTENT.md、DATASETS.md、"
        "日记与配置足以定位约定。建议后续补简短SOL README，不在本次增加无关文档。"])
    combined=[]
    for part in parts:
        if part.startswith("|") and combined and combined[-1].splitlines()[-1].startswith("|"):
            combined[-1]+="\n"+part
        else:
            combined.append(part)
    (out/"report.md").write_text("\n\n".join(combined)+"\n")


def plot_sample(r, signal, common_ylim):
    fig, axes = plt.subplots(3, 1, figsize=(14, 8.4), sharex=True)
    fig.subplots_adjust(top=0.64, bottom=0.08, left=0.075, right=0.975, hspace=0.27)
    title = f"{r.sample_id} | {r.record} | 原始 Epoch #{r.raw_epoch_number_1based}（索引 {r.raw_epoch_index}） | 真值 {CLASSES[r.true]}"
    fig.suptitle(title, fontsize=13, x=0.075, ha="left", y=0.965)
    perrecord_probs = ", ".join(f"{getattr(r, 'perrecord_p_' + c):.4f}" for c in CLASSES)
    fixed_probs = ", ".join(f"{getattr(r, 'fixed_p_' + c):.4f}" for c in CLASSES)
    text = (f"{GROUPS[r.group]}  ·  选样：{r.selection_reason}\n"
            f"逐记录：{CLASSES[r.perrecord_pred]} / P(pred)={r.perrecord_pred_probability:.4f}    "
            f"固定尺度：{CLASSES[r.fixed_pred]} / P(pred)={r.fixed_pred_probability:.4f}\n"
            f"类别顺序 Wake, N1, N2, N3, REM；softmax 未作概率校准；同组seed={r.group_agreement_seeds}/3；选样实际RMS分位=P{r.selection_actual_rms_percentile:.1f}\n"
            f"逐记录 P：{perrecord_probs}\n"
            f"固定尺度 P：{fixed_probs}\n"
            f"RMS 原始/模型输入/慢波={r.rms_raw_uv:.2f}/{r.rms_model_uv:.2f}/{r.rms_slow_uv:.2f} µV；"
            f"整夜 σ={r.record_std_uv:.2f} µV，σ/c={r.scale_ratio:.2f}\n"
            f"慢波峰峰值（时长加权）P50/P90/max={fmt(r.slow_ptp_median_uv)}/{fmt(r.slow_ptp_p90_uv)}/{fmt(r.slow_ptp_max_uv)} µV；"
            f"周期时长P50={fmt(r.slow_duration_median_s)} s\n"
            f"≥75 µV 周期在本 Epoch 内覆盖={r.slow_ge75_seconds:.2f}s / {100*r.slow_ge75_fraction:.1f}%；"
            f"全部合格周期覆盖={100*r.slow_cycle_coverage_fraction:.1f}%\n"
            f"起点={r.start_seconds}s；原始 R&K 标签={r.raw_rk_label}（3/4合并N3）；"
            f"前后±2 Epoch 真值：{r.label_context_5epochs}\n"
            f"{sample_note(r)}")
    fig.text(0.075, 0.91, text, fontsize=9.4, va="top", linespacing=1.5)
    for ax, key, fs, label, color in zip(axes,
        ["raw_uv", "model_uv", "slow_uv"], [float(signal["native_fs"]), 100, float(signal["native_fs"])],
        ["原始 EDF · 校准幅度", "模型物理输入 · 0.3–45 Hz", "慢波代理 · 0.5–2 Hz"],
        ["#1f2937", "#35638d", "#bd6c14"]):
        values = signal[key]
        ax.plot(np.arange(len(values))/fs, values, color=color, lw=0.6)
        ax.set_ylabel(label + "\nµV", fontsize=9)
        ax.set_ylim(-common_ylim, common_ylim)
        ax.set_xlim(0, 30)
        ax.set_xticks(np.arange(0, 31, 5))
        ax.grid(alpha=0.2)
        ax.axhline(0, color="gray", lw=0.4)
    for start, end in signal["ge75_intervals_seconds"]:
        axes[2].axvspan(start, end, color="#f7c97a", alpha=0.4, lw=0)
    axes[-1].set_xlabel("Epoch 内时间（秒）；三行与所有样本共用物理纵轴，无幅值截断")
    return fig


def build_report(selected, signals, summary, stats, out):
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False, "pdf.fonttype": 42})
    common_ylim = max(float(np.abs(v[k]).max()) for v in signals.values()
                      for k in ("raw_uv", "model_uv", "slow_uv")) * 1.04
    dump(out / "plot_config.json", {"shared_ylim_uv": [-common_ylim, common_ylim],
         "seconds": 30, "native_raw": True, "amplitude_clipping": False, "png_dpi": 140})
    out.joinpath("figures").mkdir(exist_ok=True)
    fig, axes = plt.subplots(10, 2, figsize=(16, 22), sharex=True, sharey=True)
    for ax, r in zip(axes.flat, selected.itertuples()):
        signal = signals[r.sample_id]
        values = signal["raw_uv"]
        ax.plot(np.arange(len(values)) / float(signal["native_fs"]), values, color="#1f2937", lw=0.5)
        ax.set(title=f"{r.sample_id} · 真值 {CLASSES[r.true]} · 逐记录 {CLASSES[r.perrecord_pred]} → 固定 {CLASSES[r.fixed_pred]}",
               xlim=(0, 30), ylim=(-common_ylim, common_ylim), ylabel="µV")
        ax.grid(alpha=0.2)
    for ax in axes[-1]:
        ax.set_xlabel("Epoch 内时间（秒）")
    fig.suptitle("20例原始 EDF 波形 · 同一物理幅度尺度 · 详细指标见单例图", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out / "figures/contact_sheet.png", dpi=120)
    plt.close(fig)
    table = []
    for key, label in GROUPS.items():
        s = stats[key]
        f = s["features"]
        table.append([label, s["epochs"], s["records"], f["rms_model_uv"]["median"],
                      f["record_std_uv"]["median"], f["slow_ptp_p90_uv"]["median"],
                      100*f["slow_ge75_fraction"]["median"], 100*s["adjacent_N2N3_change_fraction"]])
    group_df = pd.DataFrame(table, columns=["错误组", "Epoch", "记录", "输入RMS µV", "整夜σ µV", "慢波P90 µV", "≥75覆盖%", "邻接转换%"])
    group_df.to_csv(out / "group_summary.csv", index=False)
    write_markdown(selected, summary, stats, out, group_df)
    method = ("只读官方SHHS验证100条；seed42展示，seed3407/2026核对。模型：同一WaveToken，Random-lead训练，C4-A1推理。\n"
              "展示20个样本：修正组各4个，新增/持续组各3个；典型+RMS低/高+修正组转换邻接；优先不同记录。\n"
              "原始EDF按头部线性标定为µV，保留原生采样率；第二行是模型实际使用的100Hz物理输入。\n"
              "慢波：连续原始EEG四阶零相位0.5–2Hz；相邻负→正零交叉构成不重叠周期，时长0.5–2s。\n"
              "幅值=max-min；P50/P90按周期与Epoch交集时长加权；≥75µV占比按不重叠交集累计/30s。\n"
              "自动代理不等于人工慢波时长或AASM N3评分：中央导联、R&K标签（N4合并）、滤波/伪迹均影响。\n"
              "RMS原始值含DC；模型输入RMS是带通后未归一化值。概率为归档FP32 logits的softmax，未校准。\n"
              "预测使用200-Epoch上下文，30秒图不能隔离上下文影响。验证集兼早停集，以下均为开发期描述。\n"
              "未读取测试预测，未改变结构/训练参数，未运行模型前向或训练。")
    pdf_path = out / "report.pdf"
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(14, 9.5))
        fig.text(0.05, 0.95, "SHHS N2/N3 误分类诊断 · 2026-10-20", fontsize=19, va="top")
        fig.text(0.05, 0.88, method, fontsize=10, va="top", linespacing=1.7)
        a = summary["seeds"]["42"]
        counts = (f"官方Epoch {a['official_epochs']:,}；N2 {a['n2_epochs']:,}；N3 {a['n3_epochs']:,}\n"
                  f"N2→N3：{a['perrecord']['N2_to_N3']:,} → {a['fixed']['N2_to_N3']:,}；"
                  f"N3→N2：{a['perrecord']['N3_to_N2']:,} → {a['fixed']['N3_to_N2']:,}\n"
                  "固定尺度降低过判，同时引入更多N3→N2；全量组统计见下表，不能由20个样本推断总体频率。")
        fig.text(0.05, 0.53, counts, fontsize=12, va="top", linespacing=1.7)
        ax = fig.add_axes([0.03, 0.12, 0.94, 0.28]); ax.axis("off")
        cells = [[str(v) if i < 3 else f"{v:.2f}" for i,v in enumerate(row)] for row in table]
        t = ax.table(cellText=cells, colLabels=group_df.columns, loc="center", colWidths=[.31,.08,.07,.1,.1,.1,.12,.12])
        t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 2)
        pdf.savefig(fig); plt.close(fig)
        fig=plt.figure(figsize=(14,10.5))
        fig.text(.05,.96,"六组共同特征与解释边界",fontsize=18,va="top")
        y=.91
        import textwrap
        for key,paragraph in interpretation(stats).items():
            fig.text(.05,y,GROUPS[key],fontsize=11,va="top",weight="bold")
            wrapped="\n".join(textwrap.wrap(paragraph,width=70))
            fig.text(.05,y-.028,wrapped,fontsize=9,va="top",linespacing=1.5)
            y-=.137
        pdf.savefig(fig); plt.close(fig)
        for r in selected.itertuples():
            fig = plot_sample(r, signals[r.sample_id], common_ylim)
            fig.savefig(out / f"figures/{r.sample_id}.png", dpi=140)
            pdf.savefig(fig)
            plt.close(fig)
    sections = ["<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>SHHS N2/N3 诊断</title>",
                "<style>body{font:16px/1.65 system-ui,sans-serif;max-width:1320px;margin:28px auto;padding:0 22px;background:#fafafa;color:#182331}"
                "h1,h2{line-height:1.3}nav a{display:inline-block;margin:4px 12px 4px 0}table{border-collapse:collapse;font-size:13px}"
                "td,th{border:1px solid #d3dae0;padding:6px;text-align:right}td:first-child{text-align:left}"
                "article{background:white;padding:18px;margin:24px 0;border:1px solid #dae1e6;border-radius:10px}"
                "img{width:100%;height:auto}pre{white-space:pre-wrap;font-family:inherit}.note{background:#fff4db;padding:12px}"
                "@media print{article{break-before:page}nav{display:none}body{background:white}}</style>",
                "<h1>SHHS N2/N3 误分类诊断</h1><p>2026-10-20 · C4-A1 · 现有验证预测 · 无训练</p>",
                "<pre>" + html.escape(method) + "</pre>",
                "<p class='note'>临床慢波峰峰幅值和人工慢波占比无法仅凭自动检测可靠复现；下列指标是明确定义的物理信号代理。"
                "75µV、20%仅作观察参照，不能据此重标注SHHS真值。</p>",
                "<h2>完整验证集配对统计</h2>", group_df.to_html(index=False, float_format=lambda x:f"{x:.2f}"),
                "<p>seed42 N2→N3：2955→1631；N3→N2：1951→2054。3/3 seed过判减少，漏判总变化+103/−17/−152，方向不同。"
                "六组之外52个其他类别错误迁移也保留在清单；离开互错方向但未变正确不算修正。</p>",
                "<p>双方正确N2参照：输入RMS13.27µV，慢波P90 34.07µV，邻接转换7.2%；"
                "双方正确N3：22.28µV、74.36µV、19.2%。只有21.0%的双方正确N3达到75µV/20%的自动代理参照，不能用它重标真值。</p>",
                "<h2>按组查看20个Epoch</h2><nav>" + "".join(f"<a href='#{k}'>{html.escape(v)}</a>" for k,v in GROUPS.items()) + "</nav>"]
    for key, label in GROUPS.items():
        s=stats[key]; f=s["features"]
        sections.append(f"<h2 id='{key}'>{html.escape(label)}</h2><p>全组 {s['epochs']} Epoch / {s['records']} 记录；"
                        f"输入RMS中位数 {f['rms_model_uv']['median']:.2f}µV；整夜σ中位数 {f['record_std_uv']['median']:.2f}µV；"
                        f"慢波P90中位数 {f['slow_ptp_p90_uv']['median']:.2f}µV；≥75µV覆盖代理中位数 {100*f['slow_ge75_fraction']['median']:.2f}%；"
                        f"邻接N2/N3转换 {100*s['adjacent_N2N3_change_fraction']:.2f}%。详细解释见配套报告。</p>")
        sections.append("<p class='note'>"+html.escape(interpretation(stats)[key])+"</p>")
        for r in selected[selected.group==key].itertuples():
            png=base64.b64encode((out/f"figures/{r.sample_id}.png").read_bytes()).decode()
            sections.append(f"<article id='{r.sample_id}'><h3>{r.sample_id} · {r.record} · Epoch #{r.raw_epoch_number_1based}</h3>"
                            f"<p>{html.escape(sample_note(r))}</p><a href='data:image/png;base64,{png}' target='_blank'>"
                            f"<img alt='{r.sample_id}原始物理波形与诊断指标' src='data:image/png;base64,{png}'></a></article>")
    sections.append("<h2>后续只做诊断的优先级</h2><p>优先人工复核持续/高置信错误，标记孤立大波、持续慢活动、纺锤/K复合波和伪迹；"
                    "再补看转换附近更长连续片段及已有上下文预测，做同记录同背景幅值对照。当前不据此确定新模块。"
                    "20个展示样本没有量程饱和；全量错误清单包含饱和/高RMS尾部，仍需人工核查。</p>"
                    "<p>选样为多指标秩距离，低/高RMS的P10/P90是目标而非精确实际分位，实际值见CSV。"
                    "11/20例三seed同组；100条记录重复用于三个seed与早停，当前仅为开发期描述关联。</p>"
                    "<p>全量清单：all_errors_seed42.csv；完整N2/N3指标：epoch_metrics.csv；选样：selected_epochs.csv；来源：provenance.json。</p></html>")
    (out/"report.html").write_text("\n".join(sections))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"runs/analysis/n2n3_diagnosis_val_20261020")
    parser.add_argument("--render-existing", action="store_true", help="rebuild display files from this diagnosis's retained measurements, without recomputing EEG metrics")
    args=parser.parse_args()
    out=args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    if args.render_existing:
        measured=pd.read_csv(out/"epoch_metrics.csv")
        selected=select_examples(measured)
        selected.to_csv(out/"selected_epochs.csv",index=False)
        summary=json.loads((out/"summary.json").read_text())
        stats=json.loads((out/"group_statistics.json").read_text())
        provenance=json.loads((out/"provenance.json").read_text())
        provenance["initial_measurement_script_sha256"]=provenance.get("initial_measurement_script_sha256",provenance["analysis_script_sha256"])
        provenance.update(analysis_script_sha256=digest(Path(__file__)),display_command=sys.argv,
                          python_executable=sys.executable,
                          display_updated_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat())
        (out/"analysis_source.py").write_bytes(Path(__file__).read_bytes())
        config=json.loads((out/"config.json").read_text())
        config["classes"]=CLASSES
        dump(out/"config.json",config)
        summary["config"]=config
        dump(out/"summary.json",summary)
        dump(out/"provenance.json",provenance)
        signals=extract_examples(selected,out)
        build_report(selected,signals,summary,stats,out)
        dump(out/"artifact_manifest.json",{str(p.relative_to(out)):digest(p) for p in out.rglob("*") if p.is_file() and p.name not in ["artifact_manifest.json","analysis.log","verification.json","verification.log"]})
        print("Display rebuilt from unchanged retained measurements",flush=True)
        return
    config={"date": "2026-10-20", "timezone": "Asia/Shanghai", "split":"val", "lead":"C4-A1", "classes":CLASSES,
            "primary_seed":42, "existing_seeds":[42,3407,2026], "display_epochs":20,
            "slow_band_hz":[0.5,2.0], "slow_filter_order":4, "slow_duration_seconds":[0.5,2.0],
            "descriptive_ptp_uv":75.0, "descriptive_occupancy":0.2,
            "measurement":"continuous calibrated native EDF, disjoint negative-to-positive cycles, epoch-clipped intersections",
            "selection":"deterministic within-group rank distance on input RMS, recording sigma, occupancy, wrong-confidence; prefer distinct records",
            "training_started":False,"model_forward_started":False,"test_predictions_read":False}
    dump(out/"config.json",config)
    provenance={"created_at":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), "command":sys.argv,
                "python_executable":sys.executable,
                "python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
                "scipy":scipy.__version__,"matplotlib":matplotlib.__version__,"pyyaml":yaml.__version__,
                "analysis_script":str(Path(__file__).resolve()),"analysis_script_sha256":digest(Path(__file__)),
                "git_commit":None,"git_note":"SOL has no .git; archived training code_snapshot hashes retained",
                "members":[],"signals":[], "inputs":{}}
    for rel in ["data/meta_data_shhs_official5463/split.csv", "data/meta_data_shhs_official5463/official_epochs.npz",
                "data/meta_data_shhs_official5463/split_audit.json", "data/EEG_shhs_c4/preprocess_metadata.json",
                "configs/official5463/mw_random_lead_globalnorm_seed42.yaml"]:
        provenance["inputs"][rel]=digest(ROOT/rel)
    primary=None; summary={"config":config,"seeds":{}}
    for seed in [42,3407,2026]:
        df=load_predictions(seed,provenance)
        summary["seeds"][str(seed)]=confusion_summary(df)
        if primary is None:
            primary=df
        else:
            if not primary[["record","npz_epoch_index","true"]].equals(df[["record","npz_epoch_index","true"]]):
                raise ValueError("Seed identities differ")
            for column in ["perrecord_pred","fixed_pred","group"]:
                primary[f"seed{seed}_{column}"]=df[column].to_numpy()
    cfg=yaml.safe_load((ROOT/"configs/official5463/mw_random_lead_globalnorm_seed42.yaml").read_text())
    metrics=measure(primary,provenance,float(cfg["global_norm"]["c4_std"])*1e6)
    merged=primary[primary.true.isin([2,3])].merge(metrics,on=["record","npz_epoch_index"],how="left",validate="one_to_one")
    if merged.rms_raw_uv.isna().any() or len(merged)!=55004:
        raise ValueError("Incomplete N2/N3 measurement")
    merged["group_agreement_seeds"]=(1+(merged.group==merged.seed3407_group).astype(int)+(merged.group==merged.seed2026_group).astype(int))
    for column in ["true","perrecord_pred","fixed_pred"]:
        merged[column+"_label"]=merged[column].map(dict(enumerate(CLASSES)))
    merged.to_csv(out/"epoch_metrics.csv",index=False)
    wrong=((merged.true==2)&((merged.perrecord_pred==3)|(merged.fixed_pred==3)))|((merged.true==3)&((merged.perrecord_pred==2)|(merged.fixed_pred==2)))
    merged[wrong].to_csv(out/"all_errors_seed42.csv",index=False)
    stats=group_statistics(merged); dump(out/"group_statistics.json",stats)
    selected=select_examples(merged); selected.to_csv(out/"selected_epochs.csv",index=False)
    summary["selected"]={"epochs":len(selected),"records":int(selected.record.nunique()),
                          "groups":selected.groupby("group").size().to_dict(),
                          "same_group_all3_seeds":int((selected.group_agreement_seeds==3).sum())}
    dump(out/"summary.json",summary)
    dump(out/"provenance.json",provenance)
    (out/"analysis_source.py").write_bytes(Path(__file__).read_bytes())
    signals=extract_examples(selected,out)
    build_report(selected,signals,summary,stats,out)
    dump(out/"artifact_manifest.json",{str(p.relative_to(out)):digest(p) for p in out.rglob("*") if p.is_file() and p.name not in ["artifact_manifest.json","analysis.log","verification.json","verification.log"]})
    print(json.dumps(summary["selected"],ensure_ascii=False),flush=True)
    print(f"Finished: {out}/report.html and report.pdf",flush=True)


if __name__=="__main__":
    main()
