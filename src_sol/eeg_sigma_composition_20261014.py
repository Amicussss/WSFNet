#!/usr/bin/env python
"""Zero-GPU analysis: is the per-recording normaliser's denominator coupled to the
night's stage composition?

Motivation (traceable, not a guess)
-----------------------------------
`runs/analysis/official5463_test_once_20261008/comparisons/*.json` already contain a
sigma-stratified decomposition of the constant-vs-per-recording effect on the 1,639
recording official test split. Reading it out shows, for the single-derivation
configuration and on all three seeds, that

  * the N3-F1 gain is largest in the LOWEST per-recording sigma tertile, and
  * in that tertile it is almost entirely a collapse of the N2->N3 confusion
    (reference 6.5-9.0 % -> candidate 3.0-3.7 %), bought with N3 recall.

That pattern is what a *mis-calibrated relative criterion* produces, which is a
sharper statement than "record-level scale is unrecoverable": dividing a night by its
own sigma_r makes that night's own loudest epochs look like N3 whatever their physical
amplitude. This script measures the two ingredients of that account directly on the
inputs, with no model involved:

  A. How much does the implied physical N3 threshold move across recordings under each
     normalisation convention?  Under (x-mu_0)/c the 75 uV AASM criterion maps to one
     fixed number for every night; under (x-mu_r)/sigma_r it maps to 75/sigma_r, which
     varies by whatever sigma_r varies by.
  B. Is sigma_r itself a function of the night's *label composition*?  sigma_r is a
     mixture statistic over the night's stages, so a night with more high-amplitude N3
     gets a larger denominator -- the denominator is partly determined by the label it
     is used to predict.  We quantify that coupling and, by reweighting every night to
     a common stage composition, separate it from between-subject gain.

Both are descriptive measurements on the official training split (plus validation, kept
separate).  Nothing here changes any frozen verdict; no checkpoint, prediction or test
split is read.

Outputs
-------
runs/analysis/sigma_composition_20261014/
    sigma_composition.json   machine-readable, every number this script reports
    sigma_composition.md     human-readable summary
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

STAGES = ["Wake", "N1", "N2", "N3", "REM"]
AASM_UV = 75.0
REPO = Path(__file__).resolve().parents[1]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unavailable"


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rho via Pearson on ranks (average ranks for ties)."""
    def rank(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), dtype=np.float64)
        r[order] = np.arange(len(v), dtype=np.float64)
        # average ties
        sv = v[order]
        i = 0
        while i < len(sv):
            j = i
            while j + 1 < len(sv) and sv[j + 1] == sv[i]:
                j += 1
            if j > i:
                r[order[i : j + 1]] = r[order[i : j + 1]].mean()
            i = j + 1
        return r

    ra, rb = rank(a), rank(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


def bootstrap_ci(stat_fn, n: int, rng: np.random.Generator, resamples: int) -> list[float]:
    vals = np.empty(resamples, dtype=np.float64)
    for b in range(resamples):
        idx = rng.integers(0, n, size=n)
        vals[b] = stat_fn(idx)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def load_records(split_csv: Path, wanted_split: str, data_root: Path | None):
    """Return one entry per distinct recording of `wanted_split`.

    split.csv has one row per training window, so paths repeat; we keep the first
    occurrence of each path and read that recording's npz once.
    """
    import csv

    paths: list[Path] = []
    seen: set[str] = set()
    with open(split_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["split"] != wanted_split:
                continue
            p = row["split_path"]
            if p in seen:
                continue
            seen.add(p)
            path = Path(p)
            if data_root is not None:
                path = data_root / path.name
            paths.append(path)
    return paths


def analyse_record(path: Path):
    with np.load(path, allow_pickle=False) as d:
        y = d["y"].astype(np.int64)
        sigma_r = float(d["record_std"])
        mu_r = float(d["record_mean"])
        x = d["x"]
        # per-epoch RMS about the recording mean, in volts
        rms = np.sqrt(np.mean((x.astype(np.float64) - mu_r) ** 2, axis=1))
    frac = np.array([(y == k).mean() for k in range(5)], dtype=np.float64)
    # per-stage mean square about the recording mean -> lets us rebuild sigma_r under
    # an arbitrary stage composition (law of total variance about a fixed centre).
    ms_by_stage = np.full(5, np.nan)
    for k in range(5):
        m = y == k
        if m.any():
            ms_by_stage[k] = float(np.mean(rms[m] ** 2))
    return {
        "record_id": path.stem,
        "sigma_r_v": sigma_r,
        "n_epochs": int(len(y)),
        "stage_frac": frac,
        "ms_by_stage_v2": ms_by_stage,
        "rms_q10_v": float(np.percentile(rms, 10)),
        "rms_median_v": float(np.percentile(rms, 50)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-csv", type=Path,
                    default=REPO / "data/meta_data_shhs_official5463/split.csv")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--data-root", type=Path, default=None,
                    help="override the directory of the npz files (default: use the "
                         "paths recorded in split.csv, i.e. the C3 derivation)")
    ap.add_argument("--lead-name", default="c3",
                    help="label for the derivation being read, for the report only")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", type=Path,
                    default=REPO / "runs/analysis/sigma_composition_20261014")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out: dict = {
        "created_at": __import__("datetime").datetime.now().astimezone().isoformat(),
        "command": [sys.executable] + sys.argv,
        "git_commit": git_commit(),
        "script_sha256": sha256_of(Path(__file__)),
        "numpy_version": np.__version__,
        "lead": args.lead_name,
        "seed": args.seed,
        "bootstrap_resamples": args.bootstrap,
        "reads_checkpoints": False,
        "reads_predictions": False,
        "official_test_touched": False,
        "changes_verdicts": False,
        "splits": {},
    }

    for split in args.splits:
        paths = load_records(args.split_csv, split, args.data_root)
        recs = [analyse_record(p) for p in paths]
        n = len(recs)
        sigma = np.array([r["sigma_r_v"] for r in recs])
        frac = np.stack([r["stage_frac"] for r in recs])
        ms = np.stack([r["ms_by_stage_v2"] for r in recs])
        q10 = np.array([r["rms_q10_v"] for r in recs])
        med = np.array([r["rms_median_v"] for r in recs])
        sigma_uv = sigma * 1e6

        c_uv = float(np.median(sigma_uv))  # the paper's constant, recomputed here

        # ---------- A. how far does the implied 75 uV threshold travel? ----------
        # per-recording convention: 75 uV lands at 75/sigma_r in network units
        thr_perrec = AASM_UV / sigma_uv
        # constant convention: 75 uV lands at 75/c for every recording
        thr_const = AASM_UV / c_uv
        threshold_block = {
            "constant_convention_threshold_network_units": thr_const,
            "constant_convention_spread_ratio_p95_p5": 1.0,
            "per_recording_threshold_network_units": {
                "p5": float(np.percentile(thr_perrec, 5)),
                "median": float(np.percentile(thr_perrec, 50)),
                "p95": float(np.percentile(thr_perrec, 95)),
            },
            "per_recording_spread_ratio_p95_p5": float(
                np.percentile(thr_perrec, 95) / np.percentile(thr_perrec, 5)
            ),
            "interpretation": (
                "under the per-recording convention a single physical criterion maps to "
                "a range of network-unit thresholds this wide; under the constant "
                "convention it maps to one number, by construction"
            ),
        }

        # ---------- B. is sigma_r coupled to label composition? ----------
        # composition-matched counterfactual: rebuild each night's sigma under the
        # cohort-median stage composition, holding its own per-stage amplitudes fixed.
        # sigma_r^2 = sum_k f_k * E[rms^2 | stage k]   (about the fixed recording mean)
        f_bar = np.nanmedian(frac, axis=0)
        f_bar = f_bar / f_bar.sum()
        ms_filled = np.where(np.isnan(ms), np.nanmean(ms, axis=0, keepdims=True), ms)
        sigma_matched_uv = np.sqrt(ms_filled @ f_bar) * 1e6
        sigma_rebuilt_uv = np.sqrt((ms_filled * frac).sum(axis=1)) * 1e6

        n3f = frac[:, 3]
        logs = np.log(sigma_uv)
        logs_matched = np.log(sigma_matched_uv)

        def rho_sigma_n3(idx):
            return spearman(sigma_uv[idx], n3f[idx])

        def rho_matched_n3(idx):
            return spearman(sigma_matched_uv[idx], n3f[idx])

        var_total = float(np.var(logs))
        var_matched = float(np.var(logs_matched))

        composition_block = {
            "rebuild_check_max_abs_rel_error": float(
                np.max(np.abs(sigma_rebuilt_uv - sigma_uv) / sigma_uv)
            ),
            "median_stage_composition": {s: float(v) for s, v in zip(STAGES, f_bar)},
            "spearman_sigma_vs_n3_fraction": {
                "rho": rho_sigma_n3(np.arange(n)),
                "ci95": bootstrap_ci(rho_sigma_n3, n, np.random.default_rng(args.seed),
                                     args.bootstrap),
            },
            "spearman_composition_matched_sigma_vs_n3_fraction": {
                "rho": rho_matched_n3(np.arange(n)),
                "ci95": bootstrap_ci(rho_matched_n3, n,
                                     np.random.default_rng(args.seed), args.bootstrap),
            },
            "var_log_sigma": var_total,
            "var_log_sigma_composition_matched": var_matched,
            "share_of_var_log_sigma_removed_by_matching": float(
                (var_total - var_matched) / var_total
            ),
            "interpretation": (
                "the first rho is the coupling between the denominator actually used and "
                "the N3 fraction it is used to help predict; the second holds every "
                "night at the cohort-median stage composition, so it is the coupling "
                "that survives when composition cannot act"
            ),
        }

        # ---------- C. composition-robust alternatives (for the proposed arm) ----------
        robust_block = {}
        for label, v in (("rms_q10", q10 * 1e6), ("rms_median", med * 1e6)):
            lv = np.log(v)
            robust_block[label] = {
                "median_uv": float(np.median(v)),
                "spearman_vs_n3_fraction": spearman(v, n3f),
                "spearman_vs_sigma": spearman(v, sigma_uv),
                "var_log": float(np.var(lv)),
                "var_log_ratio_to_sigma": float(np.var(lv) / var_total),
            }
        robust_block["interpretation"] = (
            "a denominator whose rank correlation with the N3 fraction is near zero "
            "cannot inject composition bias; q10 is the label-free candidate because "
            "every night contains low-amplitude epochs"
        )

        out["splits"][split] = {
            "n_records": n,
            "constant_c_uv_recomputed": c_uv,
            "sigma_uv": {
                "p5": float(np.percentile(sigma_uv, 5)),
                "median": float(np.median(sigma_uv)),
                "p95": float(np.percentile(sigma_uv, 95)),
                "min": float(sigma_uv.min()),
                "max": float(sigma_uv.max()),
            },
            "n3_fraction": {
                "median": float(np.median(n3f)),
                "p5": float(np.percentile(n3f, 5)),
                "p95": float(np.percentile(n3f, 95)),
            },
            "A_implied_threshold": threshold_block,
            "B_composition_coupling": composition_block,
            "C_composition_robust_denominators": robust_block,
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sigma_composition.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    )

    lines = [
        "# Is the per-recording denominator coupled to stage composition?",
        "",
        f"derivation: `{args.lead_name}` | seed {args.seed} | "
        f"bootstrap {args.bootstrap} | no checkpoint, prediction or test split read",
        "",
    ]
    for split, s in out["splits"].items():
        b = s["B_composition_coupling"]
        a = s["A_implied_threshold"]
        lines += [
            f"## {split} ({s['n_records']} recordings)",
            "",
            f"- recomputed constant `c` = {s['constant_c_uv_recomputed']:.4f} uV; "
            f"sigma_r spans {s['sigma_uv']['min']:.1f}-{s['sigma_uv']['max']:.1f} uV "
            f"(p5 {s['sigma_uv']['p5']:.1f}, p95 {s['sigma_uv']['p95']:.1f})",
            f"- **A.** the 75 uV criterion maps to a single value "
            f"{a['constant_convention_threshold_network_units']:.4f} under constant "
            f"scaling, but to {a['per_recording_threshold_network_units']['p5']:.4f}"
            f"-{a['per_recording_threshold_network_units']['p95']:.4f} "
            f"(p5-p95) under per-recording scaling, a spread of "
            f"{a['per_recording_spread_ratio_p95_p5']:.2f}x",
            f"- **B.** rho(sigma_r, N3 fraction) = "
            f"{b['spearman_sigma_vs_n3_fraction']['rho']:+.3f} "
            f"CI {b['spearman_sigma_vs_n3_fraction']['ci95'][0]:+.3f},"
            f"{b['spearman_sigma_vs_n3_fraction']['ci95'][1]:+.3f}; "
            f"holding composition at the cohort median leaves "
            f"{b['spearman_composition_matched_sigma_vs_n3_fraction']['rho']:+.3f} "
            f"CI {b['spearman_composition_matched_sigma_vs_n3_fraction']['ci95'][0]:+.3f},"
            f"{b['spearman_composition_matched_sigma_vs_n3_fraction']['ci95'][1]:+.3f}",
            f"- **B.** matching composition removes "
            f"{100 * b['share_of_var_log_sigma_removed_by_matching']:.1f}% of "
            f"var(log sigma_r); mixture rebuild checks to "
            f"{b['rebuild_check_max_abs_rel_error']:.2e} relative error",
            "",
            "| denominator | median uV | rho vs N3 frac | rho vs sigma | var(log) / var(log sigma) |",
            "|---|---|---|---|---|",
        ]
        for k in ("rms_q10", "rms_median"):
            r = s["C_composition_robust_denominators"][k]
            lines.append(
                f"| {k} | {r['median_uv']:.2f} | {r['spearman_vs_n3_fraction']:+.3f} | "
                f"{r['spearman_vs_sigma']:+.3f} | {r['var_log_ratio_to_sigma']:.3f} |"
            )
        sg = s["B_composition_coupling"]["spearman_sigma_vs_n3_fraction"]["rho"]
        lines += [
            f"| sigma_r (the convention under test) | "
            f"{s['sigma_uv']['median']:.2f} | {sg:+.3f} | +1.000 | 1.000 |",
            "",
        ]
    (args.output_dir / "sigma_composition.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {args.output_dir}/sigma_composition.{{json,md}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
