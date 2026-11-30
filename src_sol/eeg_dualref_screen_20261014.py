#!/usr/bin/env python
"""Go / no-go screen for the dual-reference input arm, using archived predictions only.

The question this answers before any GPU is spent
-------------------------------------------------
The constant-scaling model sees every recording on one physical scale, so the AASM 75 uV
criterion lands at the same place in network units for every night. The sigma-stratified read of
the 1,639-recording split shows that this is better than the per-recording convention at both
ends, but *not* that it is sufficient: the constant-scaling arm still loses N3 recall in the
lowest-sigma tertile relative to the per-recording arm (-3.2 to -5.9 pp over three seeds), which
is what a single absolute threshold does to genuinely low-amplitude nights.

The proposed arm gives the per-epoch encoder a second input channel carrying the same derivation
under its own statistics, so a subject-relative reference is available inside a receptive field
that spans one epoch and therefore cannot compute sigma_r itself. Before training that for ~1.6
GPU-days, this script asks the cheap version of the same question:

    Is the trained model's decision rule already calibrated with respect to log(sigma_r / c)?

It fits a 5-parameter, class-wise logit adjustment that depends on **nothing but** the recording's
own log amplitude ratio,

    logit'[e, k] = logit[e, k] + beta[k] * log(sigma_r(e) / c),

on the 100-recording validation members, and applies it unchanged to the 1,639-recording test
members. Fitting is on validation only; the test split is read but never fitted.

Reading the outcome, fixed before running
-----------------------------------------
* A material test-split gain from five parameters that see only sigma_r means the model's decision
  rule is *systematically* mis-calibrated in sigma_r -- information it provably had access to in
  its input but did not fully exploit. That is headroom the dual-reference arm is designed to
  reach, and the screen says GO.
* A null means the model already handles sigma_r about as well as a monotone correction can, and
  the dual-reference arm would be chasing an effect that is not there. The screen says NO-GO, and
  the null is itself reportable: it bounds how much of the residual N3 error is attributable to
  record-level scale mis-calibration.

This is a descriptive probe on archived logits. It trains nothing, changes no verdict, and
proposes no change to the model that produced the logits.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["Wake", "N1", "N2", "N3", "REM"]
N3 = 3


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unavailable"


def record_sigma(lead: str) -> dict[str, float]:
    """sigma_r in volts per record id, from the official mapping (C3 column) or the NPZ (C4)."""
    mapping = ROOT / "data/meta_data_shhs_official5463/official_mapping.csv"
    out: dict[str, float] = {}
    with open(mapping, newline="") as fh:
        for row in csv.DictReader(fh):
            rid = row["record_id"]
            if lead == "c3":
                out[rid] = float(row["record_std"])
            else:
                npz = ROOT / row[f"{lead}_npz"] if not row[f"{lead}_npz"].startswith("/") \
                    else Path(row[f"{lead}_npz"])
                with np.load(npz, allow_pickle=False) as d:
                    out[rid] = float(d["record_std"])
    return out


def load_member(member: Path):
    """logits, labels, and one record id per epoch.

    ``epoch_outputs.npz`` stores ``record_ids`` as an int32 index into the ``record_paths`` list
    of ``evaluation_metadata.json`` (the frozen evaluator's layout), so the ids are resolved here
    rather than read off the array.
    """
    with np.load(member / "epoch_outputs.npz", allow_pickle=False) as d:
        logits = d["logits"].astype(np.float64)
        labels = d["labels"].astype(np.int64)
        idx = d["record_ids"].astype(np.int64)
    paths = json.loads((member / "evaluation_metadata.json").read_text())["record_paths"]
    stems = np.array([Path(p).stem for p in paths])
    if idx.max() >= len(stems):
        raise SystemExit(f"{member}: record_ids index {idx.max()} outside record_paths "
                         f"({len(stems)} entries)")
    return logits, labels, stems[idx]


def macro_f1(pred: np.ndarray, true: np.ndarray) -> float:
    f1s = []
    for k in range(5):
        tp = np.sum((pred == k) & (true == k))
        fp = np.sum((pred == k) & (true != k))
        fn = np.sum((pred != k) & (true == k))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def class_f1(pred: np.ndarray, true: np.ndarray, k: int) -> float:
    tp = np.sum((pred == k) & (true == k))
    fp = np.sum((pred == k) & (true != k))
    fn = np.sum((pred != k) & (true == k))
    return 0.0 if tp == 0 else float(2 * tp / (2 * tp + fp + fn))


def fit_beta(logits, labels, z, l2: float, iters: int = 300) -> np.ndarray:
    """Class-wise slope on z = log(sigma_r/c), fitted by L-BFGS on penalised cross-entropy."""
    from scipy.optimize import minimize

    def nll(beta):
        s = logits + np.outer(z, beta)
        s = s - s.max(axis=1, keepdims=True)
        lse = np.log(np.exp(s).sum(axis=1))
        loss = float(np.mean(lse - s[np.arange(len(labels)), labels]))
        p = np.exp(s - lse[:, None])
        onehot = np.zeros_like(p)
        onehot[np.arange(len(labels)), labels] = 1.0
        grad = (z[:, None] * (p - onehot)).mean(axis=0)
        return loss + l2 * float(beta @ beta), grad + 2 * l2 * beta

    res = minimize(nll, np.zeros(5), jac=True, method="L-BFGS-B",
                   options={"maxiter": iters})
    return np.asarray(res.x)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="mw_random_lead_globalnorm",
                    help="archived arm whose decision rule is probed")
    ap.add_argument("--lead", default="c4", choices=("c3", "c4", "pair"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 3407, 2026])
    ap.add_argument("--c-uv", type=float, default=19.83838501473656,
                    help="the training-split constant for this derivation, in uV")
    ap.add_argument("--l2", nargs="+", type=float, default=[0.0, 0.01, 0.1],
                    help="ridge values; the one with the best VALIDATION macro-F1 is used")
    ap.add_argument("--output-dir", type=Path,
                    default=ROOT / "runs/analysis/dualref_screen_20261014")
    args = ap.parse_args()

    sigma = record_sigma(args.lead if args.lead != "pair" else "c3")
    c_v = args.c_uv * 1e-6

    val_root = {42: ROOT / "runs/analysis/official5463_card0_20260928/members",
                3407: ROOT / "runs/analysis/n3_multiseed_card0_20260929/members",
                2026: ROOT / "runs/analysis/n3_multiseed_card0_20260929/members"}
    test_root = ROOT / "runs/analysis/official5463_test_once_20261008/members"

    report = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": [sys.executable] + sys.argv,
        "git_commit": git_commit(),
        "script_sha256": sha256_of(Path(__file__)),
        "status": "descriptive screen on archived logits; trains nothing, changes no verdict",
        "fitted_on": "official validation split (100 recordings)",
        "evaluated_on": "official test split (1,639 recordings; a development test since 2026-10-08)",
        "model_probed": f"{args.arm} / {args.lead}",
        "adjustment": "logit'[e,k] = logit[e,k] + beta[k] * log(sigma_r(e)/c), 5 parameters",
        "c_uv": args.c_uv,
        "seeds": {},
    }

    for seed in args.seeds:
        vmem = val_root[seed] / f"{args.arm}_seed{seed}" / args.lead
        tmem = test_root / f"{args.arm}_seed{seed}" / args.lead
        if not (vmem / "epoch_outputs.npz").exists() or not (tmem / "epoch_outputs.npz").exists():
            report["seeds"][str(seed)] = {"skipped": "member missing",
                                          "val": str(vmem), "test": str(tmem)}
            continue
        vl, vy, vr = load_member(vmem)
        tl, ty, tr = load_member(tmem)
        vz = np.log(np.array([sigma[r] for r in vr]) / c_v)
        tz = np.log(np.array([sigma[r] for r in tr]) / c_v)

        base_val = macro_f1(vl.argmax(1), vy)
        best = None
        for l2 in args.l2:
            beta = fit_beta(vl, vy, vz, l2)
            pv = (vl + np.outer(vz, beta)).argmax(1)
            score = macro_f1(pv, vy)
            if best is None or score > best["val_macro_f1_adjusted"]:
                best = {"l2": l2, "beta": beta.tolist(),
                        "val_macro_f1_adjusted": score}
        beta = np.array(best["beta"])

        pt_base = tl.argmax(1)
        pt_adj = (tl + np.outer(tz, beta)).argmax(1)
        entry = {
            "n_val_epochs": int(len(vy)), "n_test_epochs": int(len(ty)),
            "n_val_records": int(len(set(vr))), "n_test_records": int(len(set(tr))),
            "chosen_l2": best["l2"],
            "beta_per_class": {k: float(b) for k, b in zip(CLASS_NAMES, beta)},
            "val": {"macro_f1_base": base_val,
                    "macro_f1_adjusted": best["val_macro_f1_adjusted"],
                    "delta_pp": 100 * (best["val_macro_f1_adjusted"] - base_val)},
            "test": {
                "macro_f1_base": macro_f1(pt_base, ty),
                "macro_f1_adjusted": macro_f1(pt_adj, ty),
                "delta_macro_f1_pp": 100 * (macro_f1(pt_adj, ty) - macro_f1(pt_base, ty)),
                "n3_f1_base": class_f1(pt_base, ty, N3),
                "n3_f1_adjusted": class_f1(pt_adj, ty, N3),
                "delta_n3_f1_pp": 100 * (class_f1(pt_adj, ty, N3) - class_f1(pt_base, ty, N3)),
            },
        }
        # per-tertile test effect, so a gain concentrated in one stratum cannot hide in the mean
        rec_sigma = np.array([sigma[r] for r in sorted(set(tr))])
        edges = np.percentile(rec_sigma, [100 / 3, 200 / 3])
        tert = {}
        for name, lo, hi in (("low", -np.inf, edges[0]), ("mid", edges[0], edges[1]),
                             ("high", edges[1], np.inf)):
            m = np.array([lo <= sigma[r] < hi for r in tr])
            if m.sum() == 0:
                continue
            tert[name] = {
                "epochs": int(m.sum()),
                "delta_macro_f1_pp": 100 * (macro_f1(pt_adj[m], ty[m]) - macro_f1(pt_base[m], ty[m])),
                "delta_n3_f1_pp": 100 * (class_f1(pt_adj[m], ty[m], N3) - class_f1(pt_base[m], ty[m], N3)),
            }
        entry["test_by_sigma_tertile"] = tert
        report["seeds"][str(seed)] = entry
        print(f"seed {seed}: val {entry['val']['delta_pp']:+.3f} pp | "
              f"test mF1 {entry['test']['delta_macro_f1_pp']:+.3f} pp, "
              f"N3-F1 {entry['test']['delta_n3_f1_pp']:+.3f} pp | beta={np.round(beta, 3).tolist()}",
              flush=True)

    done = [v for v in report["seeds"].values() if "test" in v]
    if done:
        report["mean_test_delta_macro_f1_pp"] = float(
            np.mean([v["test"]["delta_macro_f1_pp"] for v in done]))
        report["mean_test_delta_n3_f1_pp"] = float(
            np.mean([v["test"]["delta_n3_f1_pp"] for v in done]))
        report["all_seeds_positive_macro_f1"] = all(
            v["test"]["delta_macro_f1_pp"] > 0 for v in done)
        print(f"\nmean test ΔmF1 {report['mean_test_delta_macro_f1_pp']:+.3f} pp, "
              f"ΔN3-F1 {report['mean_test_delta_n3_f1_pp']:+.3f} pp, "
              f"all seeds positive: {report['all_seeds_positive_macro_f1']}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "screen.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.output_dir}/screen.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
