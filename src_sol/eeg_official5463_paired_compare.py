#!/usr/bin/env python3
"""Paired candidate-vs-reference comparison under the official SHHS1-5463 rules (CPU, val only).

Built for the N3 global-normalization test (docs/experiments/n3_global_norm_preregistration_20260929.md)
but generic: both members must be exports of the same split (epoch-aligned).  Scored only on the
official epochs (official_epochs.npz).  Reports, for candidate and reference:
  accuracy / macro-F1 / kappa / per-class F1, N3->N2 and N2->N3 rates,
  record-level paired bootstrap 95% CIs of the differences (same resampled records for both),
  and the pre-registered mechanism view: N3 recall, N3->N2 and N2->N3 by tertile of the recording
  z-score scale (stored record_std of the lead named by --scale-lead; 'mean' averages C3 and C4).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
PROJECT_ROOT = SRC.parent
sys.path.insert(0, str(SRC))

from eeg_official5463_rescore import OFFICIAL, confusion_metrics, load_member, official_mask  # noqa: E402
from eeg_train import sha256  # noqa: E402

N_CLASSES = 5
CLASSES = ["Wake", "N1", "N2", "N3", "REM"]


def rates(cm: np.ndarray) -> dict[str, np.ndarray]:
    """Per-class F1 plus the two N2/N3 confusion rates from (..., 5, 5) confusions (rows = true)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    rows, cols = cm.sum(axis=-1), cm.sum(axis=-2)
    f1 = np.divide(2 * tp, rows + cols, out=np.zeros_like(tp, dtype=float), where=(rows + cols) > 0)
    return {"f1": f1, "n3_to_n2": cm[..., 3, 2] / rows[..., 3], "n2_to_n3": cm[..., 2, 3] / rows[..., 2],
            "n3_recall": tp[..., 3] / rows[..., 3]}


def per_record_confusions(member: dict, mask: np.ndarray, order: list[str]) -> np.ndarray:
    stems, labels = member["stems"][mask], member["labels"][mask]
    predictions = member["logits"][mask].argmax(axis=1)
    index = {s: i for i, s in enumerate(order)}
    cm = np.zeros((len(order), N_CLASSES, N_CLASSES), dtype=np.int64)
    np.add.at(cm, (np.asarray([index[s] for s in stems]), labels, predictions), 1)
    return cm


def summary(cm: np.ndarray) -> dict:
    accuracy, macro_f1, kappa = confusion_metrics(cm)
    r = rates(cm)
    return {"accuracy": float(accuracy), "macro_f1": float(macro_f1), "kappa": float(kappa),
            "per_class_f1": {c: float(v) for c, v in zip(CLASSES, r["f1"])},
            "n3_recall": float(r["n3_recall"]), "n3_to_n2": float(r["n3_to_n2"]), "n2_to_n3": float(r["n2_to_n3"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--scale-lead", choices=("c3", "c4", "mean"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with np.load(OFFICIAL / "official_epochs.npz") as data:
        official = {k: data[k].astype(np.int64) for k in data.files}
    mapping = {r["record_id"]: r for r in csv.DictReader(open(OFFICIAL / "official_mapping.csv", encoding="utf-8"))}
    candidate, reference = load_member(args.candidate, False), load_member(args.reference, False)
    if not (np.array_equal(candidate["stems"], reference["stems"])
            and np.array_equal(candidate["epoch_indices"], reference["epoch_indices"])
            and np.array_equal(candidate["labels"], reference["labels"])):
        raise ValueError("candidate and reference are not epoch-aligned exports of the same split")
    mask, coverage = official_mask(candidate, official, set(official))
    if coverage["official_epochs_without_prediction"]:
        raise ValueError(f"official epochs without prediction: {coverage}")
    order = sorted(set(candidate["stems"][mask]))
    cm_c = per_record_confusions(candidate, mask, order)
    cm_r = per_record_confusions(reference, mask, order)

    rng = np.random.default_rng(args.seed)
    weights = np.stack([np.bincount(rng.integers(0, len(order), len(order)), minlength=len(order))
                        for _ in range(args.resamples)])
    boot_c, boot_r = np.tensordot(weights, cm_c, axes=1), np.tensordot(weights, cm_r, axes=1)
    (acc_c, mf1_c, k_c), (acc_r, mf1_r, k_r) = confusion_metrics(boot_c), confusion_metrics(boot_r)
    rc, rr = rates(boot_c), rates(boot_r)
    deltas = {"accuracy": acc_c - acc_r, "macro_f1": mf1_c - mf1_r, "kappa": k_c - k_r,
              "n3_f1": rc["f1"][:, 3] - rr["f1"][:, 3], "n2_f1": rc["f1"][:, 2] - rr["f1"][:, 2],
              "n3_to_n2": rc["n3_to_n2"] - rr["n3_to_n2"], "n2_to_n3": rc["n2_to_n3"] - rr["n2_to_n3"]}
    point_c, point_r = summary(cm_c.sum(0)), summary(cm_r.sum(0))
    point = {"accuracy": point_c["accuracy"] - point_r["accuracy"], "macro_f1": point_c["macro_f1"] - point_r["macro_f1"],
             "kappa": point_c["kappa"] - point_r["kappa"],
             "n3_f1": point_c["per_class_f1"]["N3"] - point_r["per_class_f1"]["N3"],
             "n2_f1": point_c["per_class_f1"]["N2"] - point_r["per_class_f1"]["N2"],
             "n3_to_n2": point_c["n3_to_n2"] - point_r["n3_to_n2"], "n2_to_n3": point_c["n2_to_n3"] - point_r["n2_to_n3"]}
    differences = {k: {"point": float(point[k]), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
                   for k, v in deltas.items()}

    def scale(stem: str) -> float:
        values = []
        for lead in (("c3", "c4") if args.scale_lead == "mean" else (args.scale_lead,)):
            with np.load(mapping[stem][f"{lead}_npz"]) as data:
                values.append(float(data["record_std"]))
        return float(np.mean(values)) * 1e6

    scales = np.asarray([scale(s) for s in order])
    edges = np.quantile(scales, [1 / 3, 2 / 3])
    groups = [scales < edges[0], (scales >= edges[0]) & (scales < edges[1]), scales >= edges[1]]
    tertiles = []
    for name, selected in zip(("low", "mid", "high"), groups):
        tertiles.append({"tertile": name, "records": int(selected.sum()),
                         "record_std_uv_range": [float(scales[selected].min()), float(scales[selected].max())],
                         "candidate": summary(cm_c[selected].sum(0)), "reference": summary(cm_r[selected].sum(0))})
    payload = {"created_at": datetime.now().astimezone().isoformat(), "command": [sys.executable, *sys.argv],
               "candidate": str(args.candidate), "candidate_epoch_outputs_sha256": candidate["epoch_outputs_sha256"],
               "reference": str(args.reference), "reference_epoch_outputs_sha256": reference["epoch_outputs_sha256"],
               "official_epochs_sha256": sha256(OFFICIAL / "official_epochs.npz"), "records": len(order),
               "coverage": coverage, "bootstrap": {"unit": "record", "resamples": args.resamples, "seed": args.seed},
               "candidate_metrics": point_c, "reference_metrics": point_r, "differences": differences,
               "scale_lead": args.scale_lead, "tertiles_by_record_std": tertiles}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: differences[k] for k in ("macro_f1", "kappa", "accuracy", "n3_f1", "n3_to_n2")}), flush=True)


if __name__ == "__main__":
    main()
