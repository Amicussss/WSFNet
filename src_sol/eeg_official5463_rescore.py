#!/usr/bin/env python3
"""Score evaluation members under the official SHHS1-5463 record/epoch rules (CPU, no training).

A member is any directory written by eeg_eval.py / eeg_probability_average.py
(epoch_outputs.npz + evaluation_metadata.json with record_paths).  For each
group in the spec the member probabilities are optionally averaged (arithmetic
mean of softmax, the fixed project ensemble rule) and scored twice with the
canonical ``score_epoch_outputs``:

  as_evaluated    every epoch the member carries (the member's own protocol)
  official_records_all_epochs
                  only records in the official 5463 set, every epoch the member carries
                  (isolates the cohort rule: records lacking one of the five stages are dropped)
  official_rules  only records in the official 5463 set and only epochs listed
                  in data/meta_data_shhs_official5463/official_epochs.npz

Coverage of the official epochs by the member is reported, never imputed:
official epochs without a prediction are counted as missing, not scored.
Spec format (JSON): {"groups": [{"name": ..., "members": [dir, ...], "ensemble": bool}, ...]}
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

from eeg_ensemble import softmax  # noqa: E402
from eeg_train import score_epoch_outputs, sha256  # noqa: E402

N_CLASSES = 5
OFFICIAL = PROJECT_ROOT / "data/meta_data_shhs_official5463"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--official-dir", type=Path, default=OFFICIAL)
    parser.add_argument("--allow-development-test", action="store_true",
                        help="accept members evaluated on split=test (never needed for val work)")
    parser.add_argument("--bootstrap", type=int, default=0,
                        help="record-cluster bootstrap resamples for absolute-metric CIs under official rules (0=off)")
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser.parse_args()


def confusion_metrics(cm: np.ndarray) -> tuple[float, float, float]:
    """Accuracy, macro-F1, Cohen kappa from a (..., 5, 5) confusion (rows=true), same definitions as sklearn."""
    total = cm.sum(axis=(-1, -2))
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    rows, cols = cm.sum(axis=-1), cm.sum(axis=-2)
    denominator = rows + cols
    f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator > 0)
    accuracy = tp.sum(axis=-1) / total
    expected = (rows * cols).sum(axis=-1) / total ** 2
    return accuracy, f1.mean(axis=-1), (accuracy - expected) / (1 - expected)


def record_bootstrap(member: dict, mask: np.ndarray, resamples: int, seed: int) -> dict:
    stems = member["stems"][mask]
    labels, predictions = member["labels"][mask], member["logits"][mask].argmax(axis=1)
    _, record = np.unique(stems, return_inverse=True)
    per_record = np.zeros((record.max() + 1, N_CLASSES, N_CLASSES), dtype=np.int64)
    np.add.at(per_record, (record, labels, predictions), 1)
    rng = np.random.default_rng(seed)
    weights = np.stack([np.bincount(rng.integers(0, len(per_record), len(per_record)), minlength=len(per_record))
                        for _ in range(resamples)])
    accuracy, macro_f1, kappa = confusion_metrics(np.tensordot(weights, per_record, axes=1))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"resamples": resamples, "seed": seed, "unit": "record", "records": int(len(per_record)),
            "accuracy_95ci": ci(accuracy), "macro_f1_95ci": ci(macro_f1), "kappa_95ci": ci(kappa)}


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_member(directory: Path, allow_test: bool) -> dict:
    metadata = json.loads((directory / "evaluation_metadata.json").read_text())
    split = metadata.get("split")
    if split == "test" and not allow_test:
        raise ValueError(f"{directory} is a test member; pass --allow-development-test explicitly")
    with np.load(directory / "epoch_outputs.npz") as data:
        arrays = {k: data[k] for k in ("logits", "labels", "record_ids", "epoch_indices")}
    stems = np.asarray([Path(p).stem for p in metadata["record_paths"]])
    return {"directory": str(directory), "split": split, "stems": stems[arrays["record_ids"]],
            "epoch_indices": arrays["epoch_indices"].astype(np.int64), "labels": arrays["labels"].astype(np.int64),
            "logits": arrays["logits"].astype(np.float32),
            "epoch_outputs_sha256": sha256(directory / "epoch_outputs.npz")}


def combine(members: list[dict]) -> dict:
    first = members[0]
    for other in members[1:]:
        if not (np.array_equal(first["stems"], other["stems"])
                and np.array_equal(first["epoch_indices"], other["epoch_indices"])
                and np.array_equal(first["labels"], other["labels"])):
            raise ValueError(f"members are not epoch-aligned: {first['directory']} vs {other['directory']}")
    probabilities = np.mean(np.stack([softmax(m["logits"]) for m in members]), axis=0)
    return {**first, "logits": np.log(probabilities.clip(min=1e-12)).astype(np.float32)}


def headline(metrics: dict) -> dict:
    return {"accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"], "kappa": metrics["kappa"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "per_class_f1": {k: v["f1"] for k, v in metrics["per_class"].items()},
            "unique_epochs": metrics["unique_epochs"], "confusion_matrix": metrics["confusion_matrix"]}


def official_mask(member: dict, official_epochs, official_records: set[str]) -> tuple[np.ndarray, dict]:
    mask = np.zeros(len(member["stems"]), dtype=bool)
    missing = expected = 0
    stems, inverse = np.unique(member["stems"], return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.searchsorted(inverse[order], np.arange(len(stems) + 1))
    records = 0
    for code, stem in enumerate(stems):
        if stem not in official_records:
            continue
        records += 1
        rows = order[bounds[code]:bounds[code + 1]]
        wanted = official_epochs[stem]
        present = np.isin(member["epoch_indices"][rows], wanted)
        mask[rows[present]] = True
        expected += len(wanted)
        missing += len(wanted) - int(present.sum())
    return mask, {"member_records": len(stems), "official_records": records,
                  "records_outside_official_set": len(stems) - records,
                  "official_epochs_expected": expected, "official_epochs_without_prediction": missing,
                  "member_epochs_dropped_by_rules": int((~mask).sum())}


def main() -> None:
    args = parse_args()
    spec = json.loads(args.spec.read_text())
    with np.load(args.official_dir / "official_epochs.npz") as data:
        official_epochs = {k: data[k].astype(np.int64) for k in data.files}
    official_records = set(official_epochs)
    mapping_split = {}
    with open(args.official_dir / "official_mapping.csv", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            mapping_split[row["record_id"]] = row["split"]

    results = []
    for group in spec["groups"]:
        members = [load_member(resolve(d), args.allow_development_test) for d in group["members"]]
        scored = [combine(members)] if group.get("ensemble") else members
        for member_index, member in enumerate(scored):
            as_evaluated = score_epoch_outputs(member["logits"], member["labels"], N_CLASSES)
            mask, coverage = official_mask(member, official_epochs, official_records)
            in_cohort = np.isin(member["stems"], list(official_records))
            cohort = score_epoch_outputs(member["logits"][in_cohort], member["labels"][in_cohort], N_CLASSES)
            official = score_epoch_outputs(member["logits"][mask], member["labels"][mask], N_CLASSES)
            kept = sorted(set(member["stems"][mask]))
            results.append({
                "name": group["name"] if group.get("ensemble") or len(scored) == 1 else f"{group['name']}[{member_index}]",
                "forward_passes": group.get("forward_passes"),
                "ensemble": bool(group.get("ensemble")),
                "members": [{"directory": m["directory"], "epoch_outputs_sha256": m["epoch_outputs_sha256"]} for m in members]
                           if group.get("ensemble") else [{"directory": member["directory"],
                                                           "epoch_outputs_sha256": member["epoch_outputs_sha256"]}],
                "member_split": member["split"],
                "as_evaluated": headline(as_evaluated),
                "official_records_all_epochs": headline(cohort),
                "official_rules": headline(official),
                "coverage": coverage,
                "official_split_of_kept_records": {s: sum(mapping_split[r] == s for r in kept) for s in ("train", "val", "test")},
            })
            if args.bootstrap > 0:
                results[-1]["official_rules_bootstrap"] = record_bootstrap(member, mask, args.bootstrap, args.bootstrap_seed)
            print(f"{results[-1]['name']:<44} as-eval mF1 {as_evaluated['macro_f1']:.4f} k {as_evaluated['kappa']:.4f} "
                  f"acc {as_evaluated['accuracy']:.4f} | cohort mF1 {cohort['macro_f1']:.4f} k {cohort['kappa']:.4f} "
                  f"acc {cohort['accuracy']:.4f} | official mF1 {official['macro_f1']:.4f} k {official['kappa']:.4f} "
                  f"acc {official['accuracy']:.4f} | missing {coverage['official_epochs_without_prediction']}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"created_at": datetime.now().astimezone().isoformat(), "command": [sys.executable, *sys.argv],
               "spec": spec, "spec_sha256": sha256(args.spec),
               "official_epochs_sha256": sha256(args.official_dir / "official_epochs.npz"),
               "rule": "official_rules = records retained by SleepTransformer preprocessing; epochs after unknown removal, "
                       "Wake trimming and EOG -inf removal; ensemble = arithmetic mean of softmax",
               "results": results}
    args.output.write_text(json.dumps(payload, indent=2))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
