#!/usr/bin/env python3
"""Resolution scale (MDE) of the module-ablation verdicts (CPU, val only, no training, no GPU).

Protocol: docs/experiments/module_ablation_mde_preregistration_20261012.md (frozen before the
card-1 / phase-2 aggregates existed).  This script CHANGES NO VERDICT: verdicts stay with the
frozen eeg_official5463_paired_compare.py plus the queue aggregate.

  D1 (primary, exact, no recomputation): t_c = ci95_upper - point.  The pre-registered rule
      "95% CI entirely below zero" is algebraically identical to "point < -t_c", so t_c is the
      exact threshold the point estimate must beat.  Reads frozen comparison JSONs only.
  D2 (secondary, H0-calibrated): record-swap permutation null.  H0 = within each recording the
      candidate and reference confusions are exchangeable.  With S_i = cm_c,i + cm_r,i,
      D_i = cm_c,i - cm_r,i and signs s_i in {-1,+1}, the pooled confusions after swapping are
      (sum S +- sum s_i D_i) / 2, so one permutation costs a single tensordot.  Metric definitions
      are IMPORTED from the frozen modules; nothing is re-implemented here.

Both the comparator's loader (allow_test=False) and an explicit split assertion keep this on the
official val split; the official test is never read.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
PROJECT_ROOT = SRC.parent
sys.path.insert(0, str(SRC))

from eeg_official5463_paired_compare import per_record_confusions  # noqa: E402
from eeg_official5463_rescore import OFFICIAL, confusion_metrics, load_member, official_mask  # noqa: E402
from eeg_train import sha256  # noqa: E402

NAME = re.compile(r"^(?P<arm>.+?)_seed(?P<seed>\d+)_minus_ref_(?P<lead>c3|c4|pair)$")
METRIC_INDEX = {"accuracy": 0, "macro_f1": 1, "kappa": 2}
# Pre-registered gate 2: the manually computed t_c of the arm that motivated this analysis.
GATE2_COMPARISON = "a6_noaux_seed42_minus_ref_c4"
GATE2_THRESHOLD_PP = 0.43053
GATE2_TOLERANCE_PP = 1e-3


def metric_of(cm: np.ndarray, metric: str) -> np.ndarray:
    """Chosen scalar metric from a (..., 5, 5) confusion, using the frozen definitions."""
    return confusion_metrics(cm)[METRIC_INDEX[metric]]


def d1(comparison: dict, metric: str) -> dict:
    """Exact algebraic boundary of the pre-registered rule; no recomputation of point or CI."""
    difference = comparison["differences"][metric]
    point, (low, upper) = difference["point"], difference["ci95"]
    threshold = upper - point
    rule = upper < 0.0
    # Gate 1: "CI entirely below zero" must be identical to "point below -t_c".
    if rule != (point < -threshold) and abs(upper) > 1e-12:
        raise ValueError(f"D1 algebraic identity broken: point={point!r} ci95_upper={upper!r}")
    return {"point_pp": point * 100, "ci95_pp": [low * 100, upper * 100],
            "detection_threshold_pp": threshold * 100, "ci_below_zero": bool(rule)}


def per_record_pair(comparison: dict, official: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Per-recording confusions for candidate and reference, exactly as the frozen comparator does."""
    candidate = load_member(Path(comparison["candidate"]), False)
    reference = load_member(Path(comparison["reference"]), False)
    for member in (candidate, reference):
        # Gate 6: this analysis is val-only by construction, on top of load_member's test guard.
        if member["split"] != "val":
            raise ValueError(f"{member['directory']} has split={member['split']!r}, expected 'val'")
    if not (np.array_equal(candidate["stems"], reference["stems"])
            and np.array_equal(candidate["epoch_indices"], reference["epoch_indices"])
            and np.array_equal(candidate["labels"], reference["labels"])):
        raise ValueError("candidate and reference are not epoch-aligned exports of the same split")
    mask, coverage = official_mask(candidate, official, set(official))
    if coverage["official_epochs_without_prediction"]:
        raise ValueError(f"official epochs without prediction: {coverage}")
    order = sorted(set(candidate["stems"][mask]))
    return (per_record_confusions(candidate, mask, order),
            per_record_confusions(reference, mask, order),
            {"records": len(order),
             "candidate_epoch_outputs_sha256": candidate["epoch_outputs_sha256"],
             "reference_epoch_outputs_sha256": reference["epoch_outputs_sha256"],
             "candidate_split": candidate["split"], "reference_split": reference["split"]})


def swap_null(cm_c: np.ndarray, cm_r: np.ndarray, metric: str, permutations: int, seed: int,
              signs: np.ndarray | None = None) -> np.ndarray:
    """Delta under the record-swap null.  `signs` overrides the draw (used by the acceptance gates)."""
    total = (cm_c + cm_r).astype(np.float64).sum(0)
    delta = (cm_c - cm_r).astype(np.float64)
    if signs is None:
        signs = np.random.default_rng(seed).choice((-1.0, 1.0), size=(permutations, len(delta)))
    shifted = np.tensordot(signs, delta, axes=1)
    return metric_of((total + shifted) / 2.0, metric) - metric_of((total - shifted) / 2.0, metric)


def d2(comparison: dict, metric: str, permutations: int, seed: int, official: dict) -> dict:
    cm_c, cm_r, provenance = per_record_pair(comparison, official)
    null = swap_null(cm_c, cm_r, metric, permutations, seed)
    low, upper = (float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5)))
    sd = float(null.std(ddof=1))
    # Two-sided and sign-agnostic: 95% of the null draws fall below this in absolute value.
    # |-x| is elementwise identical to |x|, so this statistic is bit-invariant under a global
    # candidate/reference swap -- unlike max(|q2.5|, |q97.5|), whose mirrored percentile
    # interpolation weights differ and disagree at the 1e-18 level (protocol section 1.3).
    mde = float(np.percentile(np.abs(null), 95))

    # Gate 5: no swap at all must reproduce the frozen comparator's point estimate.
    identity = float(swap_null(cm_c, cm_r, metric, 1, seed, signs=np.ones((1, len(cm_c))))[0])
    point = comparison["differences"][metric]["point"]
    if abs(identity - point) > 1e-9:
        raise ValueError(f"D2 does not reproduce the frozen point estimate: {identity!r} vs {point!r}")
    # Gate 4: swapping candidate and reference globally must negate the null bit-for-bit, and so
    # leave MDE_D2 and SD bit-identical.
    flipped = swap_null(cm_r, cm_c, metric, permutations, seed)
    if not np.array_equal(flipped, -null):
        raise ValueError(f"D2 null is not exactly negated under swap: max|sum|={np.abs(flipped + null).max()!r}")
    if float(np.percentile(np.abs(flipped), 95)) != mde or float(flipped.std(ddof=1)) != sd:
        raise ValueError("D2 sign invariance broken")
    # Gate 3: the null is centred on zero by construction; check it empirically.
    mean = float(null.mean())
    if abs(mean) >= 0.1 * sd:
        raise ValueError(f"D2 null is not centred: mean={mean!r} sd={sd!r}")
    return {"permutations": permutations, "seed": seed, **provenance,
            "null_mean_pp": mean * 100, "null_sd_pp": sd * 100,
            "null_q2.5_pp": low * 100, "null_q97.5_pp": upper * 100,
            "mde_two_sided_pp": mde * 100, "sd_times_1.96_pp": 1.96 * sd * 100,
            "no_swap_reproduces_point": True, "sign_invariant": True, "null_centred": True}


def collect(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        files.extend(sorted(path.glob("*.json")) if path.is_dir() else [path])
    if not files:
        raise ValueError(f"no comparison JSON found under {[str(p) for p in paths]}")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--comparisons", type=Path, nargs="+", required=True,
                        help="frozen comparison JSONs, or directories of them")
    parser.add_argument("--metric", choices=sorted(METRIC_INDEX), default="macro_f1")
    parser.add_argument("--null-calibrate", action="store_true", help="also run D2 (loads val members)")
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "runs/analysis/ablation_mde_20261012")
    args = parser.parse_args()

    official = None
    if args.null_calibrate:
        with np.load(OFFICIAL / "official_epochs.npz") as data:
            official = {k: data[k].astype(np.int64) for k in data.files}

    inputs, results = {}, {}
    for path in collect(args.comparisons):
        name = path.stem
        parsed = NAME.match(name)
        if parsed is None:
            raise ValueError(f"comparison name does not match the queue convention: {name}")
        comparison = json.loads(path.read_text())
        inputs[name] = {"path": str(path), "sha256": sha256(path)}
        entry = {**parsed.groupdict(), "d1": d1(comparison, args.metric)}
        if name == GATE2_COMPARISON:
            observed = entry["d1"]["detection_threshold_pp"]
            if abs(observed - GATE2_THRESHOLD_PP) > GATE2_TOLERANCE_PP:
                raise ValueError(f"gate 2 failed: t_c={observed!r} pp, expected {GATE2_THRESHOLD_PP} pp")
            entry["d1"]["gate2_matches_preregistered_value"] = True
        if args.null_calibrate:
            entry["d2"] = d2(comparison, args.metric, args.permutations, args.seed, official)
        results[name] = entry
        print(f"{name}: point {entry['d1']['point_pp']:+.3f} pp | t_c {entry['d1']['detection_threshold_pp']:.3f} pp"
              + (f" | MDE_D2 {entry['d2']['mde_two_sided_pp']:.3f} pp" if args.null_calibrate else ""), flush=True)

    arms: dict[str, dict] = {}
    for name, entry in results.items():
        arm = arms.setdefault(entry["arm"], {"leads": {}, "primary_endpoint": "c4"})
        arm["leads"].setdefault(entry["lead"], {})[entry["seed"]] = entry
        if entry["lead"] == "pair":
            arm["primary_endpoint"] = "pair"
    for arm in arms.values():
        primary = arm["leads"].get(arm["primary_endpoint"], {})
        thresholds = [e["d1"]["detection_threshold_pp"] for e in primary.values()]
        points = [e["d1"]["point_pp"] for e in primary.values()]
        arm["seeds_on_primary"] = sorted(primary)
        arm["mde_d1_pp"] = max(thresholds) if thresholds else None
        arm["mean_point_pp"] = float(np.mean(points)) if points else None
        arm["worst_seed_point_pp"] = max(points) if points else None
        arm["ci_below_zero_count"] = sum(e["d1"]["ci_below_zero"] for e in primary.values())
        arm["passes_3of3_rule"] = arm["ci_below_zero_count"] == 3 and len(primary) == 3
        mdes = [e["d2"]["mde_two_sided_pp"] for e in primary.values() if "d2" in e]
        arm["mde_d2_pp"] = max(mdes) if mdes else None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"created_at": datetime.now().astimezone().isoformat(), "command": [sys.executable, *sys.argv],
               "protocol": "docs/experiments/module_ablation_mde_preregistration_20261012.md",
               "metric": args.metric, "changes_verdicts": False, "test_evaluated": False,
               "null_calibrated": bool(args.null_calibrate),
               "script_sha256": sha256(Path(__file__).resolve()),
               "inputs": inputs, "comparisons": results, "arms": arms}
    (args.output_dir / "mde.json").write_text(json.dumps(payload, indent=2))
    (args.output_dir / "inputs_frozen.json").write_text(json.dumps(inputs, indent=2))

    lines = ["# 模块消融判词的分辨力刻度（MDE）", "",
             f"协议：`{payload['protocol']}`；指标 `{args.metric}`；**不改任何判词**；官方 test 未读。", "",
             "`t_c = ci95 上界 − 点估计`，是预注册判据「CI 全在零下」的精确代数边界：点估计必须比 `−t_c` 更负才判正。",
             "臂级 `MDE_D1 = max over seeds t_c`（判正要 3/3 逐 seed，故由最差 seed 决定）。", ""]
    header = "| 臂 | 主终点 | 3-seed 均值 Δ(pp) | 最差 seed Δ(pp) | MDE_D1 (pp) | CI 全负计数 | 过 3/3 规则 |"
    lines += [header, "|---|---|---:|---:|---:|---:|---|"]
    for arm_name, arm in sorted(arms.items()):
        if arm["mde_d1_pp"] is None:
            continue
        lines.append(f"| `{arm_name}` | {arm['primary_endpoint']} | {arm['mean_point_pp']:+.2f} | "
                     f"{arm['worst_seed_point_pp']:+.2f} | {arm['mde_d1_pp']:.2f} | "
                     f"{arm['ci_below_zero_count']}/{len(arm['seeds_on_primary'])} | "
                     f"{'是' if arm['passes_3of3_rule'] else '否'} |")
    if args.null_calibrate:
        lines += ["", "## D2：记录级交换置换零分布（H0 校准，与观测 Δ 符号无关）", "",
                  f"置换 {args.permutations} 次、seed {args.seed}；`MDE_D2 = percentile(|Δ_null|, 95)`。", "",
                  "| 比较 | 零分布 SD (pp) | q2.5 (pp) | q97.5 (pp) | MDE_D2 (pp) | 1.96×SD (pp) |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name, entry in sorted(results.items()):
            two = entry["d2"]
            lines.append(f"| `{name}` | {two['null_sd_pp']:.3f} | {two['null_q2.5_pp']:+.3f} | "
                         f"{two['null_q97.5_pp']:+.3f} | {two['mde_two_sided_pp']:.3f} | "
                         f"{two['sd_times_1.96_pp']:.3f} |")
    lines += ["", "## 逐比较 D1", "", "| 比较 | 点估计 (pp) | ci95 (pp) | t_c (pp) | CI 全负 |",
              "|---|---:|---|---:|---|"]
    for name, entry in sorted(results.items()):
        one = entry["d1"]
        lines.append(f"| `{name}` | {one['point_pp']:+.3f} | [{one['ci95_pp'][0]:+.3f}, {one['ci95_pp'][1]:+.3f}] | "
                     f"{one['detection_threshold_pp']:.3f} | {'是' if one['ci_below_zero'] else '否'} |")
    (args.output_dir / "mde.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {args.output_dir / 'mde.json'} and {args.output_dir / 'mde.md'}", flush=True)


if __name__ == "__main__":
    main()
