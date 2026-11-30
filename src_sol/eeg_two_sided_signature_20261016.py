#!/usr/bin/env python
"""Does the signed two-sided error signature generalise across datasets and architectures?

Prediction, fixed before this script was first run (2026-10-16)
-----------------------------------------------------------------
Section II-H of the paper derives that per-recording scaling turns the fixed 75 uV criterion into a
threshold that moves with the night's own amplitude, so a model trained under it should
  * over-call N3 (N2->N3) most in quiet nights, and
  * miss N3 (N3->N2) most in loud nights.
One statistic carries both halves, computed on the PER-RECORDING arm's own errors:

    G = [N2->N3(low sigma tertile) - N2->N3(high)] + [N3->N2(high) - N3->N2(low)]

The account predicts G > 0. A purely informational account ("a useful scalar is missing")
predicts no particular sign. For each dataset/architecture block the verdict is
  SIGNATURE_PRESENT  if the 95% cluster-bootstrap interval of G lies above zero,
  SIGNATURE_ABSENT   if it lies below zero,
  INCONCLUSIVE       otherwise.
The same G is reported for the constant arm, where the account predicts a smaller value; that part
is descriptive only.

Blocks: SHHS official test (1,639 recordings, our model, C4, 3 seeds), U-Sleep seed-42 pilot on
SHHS official validation (100 recordings, C4), and Sleep-EDF SC-78 pooled out-of-fold
(153 recordings, 78 subjects, Fpz-Cz). Bootstrap unit: recording for SHHS (one recording per
participant in SHHS1), subject for Sleep-EDF (two nights per subject). Archived predictions only;
trains nothing; runs no forward pass.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src_sol"))
from eeg_official5463_rescore import OFFICIAL, load_member, official_mask  # noqa: E402

OUT = ROOT / "runs/analysis/two_sided_signature_20261016"
N2, N3 = 2, 3
RESAMPLES, SEED = 2000, 42


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def per_record_counts(member: dict, mask: np.ndarray) -> dict[str, np.ndarray]:
    """For each record: [#true N2, #N2->N3, #true N3, #N3->N2]."""
    pred = member["logits"].argmax(1)
    y, stems = member["labels"], member["stems"]
    out: dict[str, np.ndarray] = {}
    for s in np.unique(stems[mask]):
        sel = mask & (stems == s)
        t, p = y[sel], pred[sel]
        out[str(s)] = np.array([np.sum(t == N2), np.sum((t == N2) & (p == N3)),
                                np.sum(t == N3), np.sum((t == N3) & (p == N2))], dtype=np.float64)
    return out


def g_stat(counts: np.ndarray, tert: np.ndarray, w: np.ndarray) -> float:
    def rate(group, num, den):
        sel = tert == group
        d = (w[sel] * counts[sel, den]).sum()
        return (w[sel] * counts[sel, num]).sum() / d if d > 0 else np.nan
    return ((rate(0, 1, 0) - rate(2, 1, 0)) + (rate(2, 3, 2) - rate(0, 3, 2)))


def tertile_rates(counts, tert):
    rows = {}
    for g, name in enumerate(("low", "mid", "high")):
        c = counts[tert == g].sum(0)
        rows[name] = {"n2_to_n3_pct": 100 * c[1] / c[0] if c[0] else None,
                      "n3_to_n2_pct": 100 * c[3] / c[2] if c[2] else None,
                      "true_n3_epochs": int(c[2])}
    return rows


def block(name, pairs, sigma_of, cluster_of, use_official):
    """pairs: list of (seed_label, per-recording member dir, constant member dir)."""
    if use_official:
        with np.load(OFFICIAL / "official_epochs.npz") as d:
            official = {k: d[k].astype(np.int64) for k in d.files}
    result = {"block": name, "seeds": []}
    for label, ref_dir, cand_dir in pairs:
        ref, cand = load_member(ref_dir, True), load_member(cand_dir, True)
        if not (np.array_equal(ref["stems"], cand["stems"])
                and np.array_equal(ref["epoch_indices"], cand["epoch_indices"])):
            raise ValueError(f"{ref_dir} and {cand_dir} are not epoch-aligned")
        mask = official_mask(ref, official, set(official))[0] if use_official \
            else np.ones(len(ref["labels"]), bool)
        cr, cc = per_record_counts(ref, mask), per_record_counts(cand, mask)
        stems = sorted(cr)
        sig = np.array([sigma_of(s) for s in stems])
        edges = np.quantile(sig, [1 / 3, 2 / 3])
        tert = np.digitize(sig, edges)
        Cr, Cc = np.stack([cr[s] for s in stems]), np.stack([cc[s] for s in stems])
        clusters = np.array([cluster_of(s) for s in stems])
        uniq = np.unique(clusters)
        idx = {u: np.flatnonzero(clusters == u) for u in uniq}
        rng = np.random.default_rng(SEED)
        boot_r, boot_c = [], []
        for _ in range(RESAMPLES):
            w = np.zeros(len(stems))
            for u in rng.choice(uniq, size=len(uniq), replace=True):
                w[idx[u]] += 1
            boot_r.append(g_stat(Cr, tert, w)); boot_c.append(g_stat(Cc, tert, w))
        ones = np.ones(len(stems))
        gr, gc = g_stat(Cr, tert, ones), g_stat(Cc, tert, ones)
        ci_r = [float(np.nanpercentile(boot_r, 2.5)), float(np.nanpercentile(boot_r, 97.5))]
        ci_c = [float(np.nanpercentile(boot_c, 2.5)), float(np.nanpercentile(boot_c, 97.5))]
        verdict = ("SIGNATURE_PRESENT" if ci_r[0] > 0 else
                   "SIGNATURE_ABSENT" if ci_r[1] < 0 else "INCONCLUSIVE")
        result["seeds"].append({
            "seed": label, "records": len(stems), "clusters": int(len(uniq)),
            "sigma_uv_tertile_edges": [float(e) for e in edges],
            "G_per_recording_pp": 100 * gr, "G_per_recording_ci95_pp": [100 * v for v in ci_r],
            "G_constant_pp": 100 * gc, "G_constant_ci95_pp": [100 * v for v in ci_c],
            "verdict": verdict,
            "per_recording_rates": tertile_rates(Cr, tert), "constant_rates": tertile_rates(Cc, tert),
            "members": {"per_recording": str(ref_dir.relative_to(ROOT)),
                        "constant": str(cand_dir.relative_to(ROOT)),
                        "per_recording_sha256": ref["epoch_outputs_sha256"],
                        "constant_sha256": cand["epoch_outputs_sha256"]},
        })
        print(f"[{name} {label}] G_perrec {100*gr:+.2f} pp {[round(100*v,2) for v in ci_r]} -> {verdict} | "
              f"G_const {100*gc:+.2f} pp", flush=True)
    return result


def main() -> int:
    mapping = {r["record_id"]: r for r in csv.DictReader(
        open(OFFICIAL / "official_mapping.csv", encoding="utf-8"))}
    c4_sigma_cache: dict[str, float] = {}

    def shhs_c4_sigma(stem: str) -> float:
        if stem not in c4_sigma_cache:
            with np.load(mapping[stem]["c4_npz"]) as d:
                c4_sigma_cache[stem] = float(d["record_std"]) * 1e6
        return c4_sigma_cache[stem]

    edf_dir = ROOT / "data/EEG_sleepedf"

    def edf_sigma(stem: str) -> float:
        with np.load(edf_dir / f"{stem}.npz") as d:
            return float(d["record_std"]) * 1e6

    t1 = ROOT / "runs/analysis/official5463_test_once_20261008/members"
    us = ROOT / "runs/analysis/usleep_norm_20261015/members"
    pooled = ROOT / "runs/analysis/card1_norm_controls_20261007/pooled"
    blocks = [
        block("SHHS test, our model, C4", [
            (s, t1 / f"mw_random_lead_seed{s}" / "c4", t1 / f"mw_random_lead_globalnorm_seed{s}" / "c4")
            for s in (42, 3407, 2026)], shhs_c4_sigma, lambda s: s, True),
        block("SHHS val, U-Sleep, C4", [
            (42, us / "u1_perrecording" / "c4", us / "u2_constant" / "c4")], shhs_c4_sigma, lambda s: s, True),
        block("Sleep-EDF SC-78 pooled OOF, our model, Fpz-Cz", [
            ("pooled", pooled / "base", pooled / "global")], edf_sigma, lambda s: s[3:5], False),
    ]
    summary = {"created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
               "command": [sys.executable] + sys.argv, "script_sha256": sha256(Path(__file__)),
               "status": "descriptive mechanism test on archived predictions; prediction fixed in "
                         "the module docstring before first run; trains nothing",
               "statistic": "G = [N2->N3(low) - N2->N3(high)] + [N3->N2(high) - N3->N2(low)], "
                            "per-recording arm; account predicts G > 0",
               "bootstrap": {"resamples": RESAMPLES, "seed": SEED}, "blocks": blocks}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["# Two-sided signature across datasets and architectures", "",
             "| block | seed | n (clusters) | G per-recording pp [95% CI] | verdict | G constant pp |",
             "|---|---|---|---|---|---:|"]
    for b in blocks:
        for s in b["seeds"]:
            lo, hi = s["G_per_recording_ci95_pp"]
            lines.append(f"| {b['block']} | {s['seed']} | {s['records']} ({s['clusters']}) | "
                         f"{s['G_per_recording_pp']:+.2f} [{lo:+.2f},{hi:+.2f}] | {s['verdict']} | "
                         f"{s['G_constant_pp']:+.2f} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
