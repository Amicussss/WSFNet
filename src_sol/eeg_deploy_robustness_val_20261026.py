#!/usr/bin/env python3
"""Deployment robustness on official SHHS val: gain miscalibration and lead loss (inference only, CPU).

Protocol: docs/experiments/deploy_robustness_val_20261026.md (written before any forward pass).
New file; nothing frozen is edited.  Every forward goes through the frozen entry point
``eeg_official5463_test_eval_20261008.main`` with split=val; the interventions are process-local
patches on the shared dataset classes of ``eeg_train``, installed *before* that entry point installs
the frozen global-scaling wrapper, so the order is: stored filtered signal -> x g -> frozen scaling.

  gain g        C3 rows: ``EEGSplitDataset._load`` returns g*x and the row (mean, std) are scaled by g;
                C4 files: ``AlternateLeadSplitDataset._load_alternate`` returns (g*x, y, g*mean, g*std).
                Under global scaling the frozen wrapper then replaces the statistics by the training
                constants, so g reaches the network; under per-recording scaling the statistics move with
                the signal, i.e. the recording statistics are recomputed on the rescaled signal.
  lead op       paired input only, applied to the scaled (network-unit) window of shape (T, 2, S),
                lead 0 = C3-A2, lead 1 = C4-A1: dup_c4 (C3 slot <- C4), dup_c3 (C4 slot <- C3),
                zero_c3 / zero_c4 (stress case: that slot set to 0).
  gate export   intact dual arm: forward is called with return_features=True and the softmax lead
                weights are averaged over overlapping windows exactly like the logits.

Subcommands
  forward  --run-dir R --output-dir O [--inference-lead frozen|c4] [--gain G] [--lead-op OP] [--export-gate]
  run      [--seeds 42 3407 2026] [--workers W] [--threads T]   (all arms, rescoring, comparisons, summary)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

PY = sys.executable
OUT = ROOT / "runs/analysis/deploy_robustness_val_20261026"
PROTOCOL = "docs/experiments/deploy_robustness_val_20261026.md"
GAINS = (0.5, 0.71, 1.0, 1.41, 2.0)
LEAD_OPS = ("dup_c4", "dup_c3", "zero_c3", "zero_c4")
ODD_CORES = list(range(1, 48, 2))  # NUMA node 1 physical cores; even cores are used by the latency benchmark
ARCHIVE = {"42": "official5463_card0_20260928", "3407": "n3_multiseed_card0_20260929",
           "2026": "n3_multiseed_card0_20260929"}
CLASSES = ("Wake", "N1", "N2", "N3", "REM")


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gtag(g: float) -> str:
    return "g" + f"{g:g}".replace(".", "p")


def run_dir(name: str, seed: str) -> Path:
    base = ROOT / f"runs/eeg_train_shhs_official5463_{name}_seed{seed}"
    done = [d for d in sorted(base.iterdir()) if (d / "training_summary.json").is_file()]
    if len(done) != 1:
        raise RuntimeError(f"expected exactly one completed run under {base}, found {done}")
    return done[0]


# ----------------------------------------------------------------------------------------- forward
def forward(args: argparse.Namespace) -> None:
    import torch

    import eeg_official5463_test_eval_20261008 as te
    import eeg_train

    torch.set_num_threads(args.threads)
    g = float(args.gain)

    if g != 1.0:
        original_init = eeg_train.EEGSplitDataset.__init__
        original_load = eeg_train.EEGSplitDataset._load
        original_alternate = eeg_train.AlternateLeadSplitDataset._load_alternate

        def init(self, *a, **k):
            original_init(self, *a, **k)
            self.rows = [(p, s, e, g * m, g * sd) for p, s, e, m, sd in self.rows]

        def load(self, path):
            x, y = original_load(self, path)
            return x * np.float32(g), y

        def load_alternate(self, canonical_path):
            x, y, mean, std = original_alternate(self, canonical_path)
            return x * np.float32(g), y, g * mean, g * std

        eeg_train.EEGSplitDataset.__init__ = init
        eeg_train.EEGSplitDataset._load = load
        eeg_train.AlternateLeadSplitDataset._load_alternate = load_alternate

    if args.lead_op:
        original_getitem = eeg_train.AlternateLeadSplitDataset.__getitem__

        def getitem(self, index):
            x, y, record, start = original_getitem(self, index)
            if self.input_mode != "paired" or x.ndim != 3 or x.shape[1] != 2:
                raise ValueError(f"lead op {args.lead_op} requires paired input, got {self.input_mode} {tuple(x.shape)}")
            x = x.clone()
            if args.lead_op == "dup_c4":
                x[:, 0] = x[:, 1]
            elif args.lead_op == "dup_c3":
                x[:, 1] = x[:, 0]
            elif args.lead_op == "zero_c3":
                x[:, 0] = 0.0
            elif args.lead_op == "zero_c4":
                x[:, 1] = 0.0
            else:
                raise ValueError(args.lead_op)
            return x, y, record, start

        eeg_train.AlternateLeadSplitDataset.__getitem__ = getitem

    captured: list[np.ndarray] = []
    batches: list[tuple[np.ndarray, np.ndarray]] = []
    if args.export_gate:
        original_build = te.build_model

        def build_model(*a, **k):
            model = original_build(*a, **k)
            inner = model.forward

            def gated_forward(x, return_features=False):
                out = inner(x, return_features=True)
                captured.append(out["lead_weights"].float().cpu().numpy())
                return out if return_features else out["logits"]

            model.forward = gated_forward
            return model

        original_make = te.make_loader

        class RecordingLoader:
            def __init__(self, loader):
                self.loader = loader

            def __iter__(self):
                for batch in self.loader:
                    batches.append((batch[2].numpy().copy(), batch[3].numpy().copy()))
                    yield batch

            def __len__(self):
                return len(self.loader)

        def make_loader(*a, **k):
            loader, sampler = original_make(*a, **k)
            return RecordingLoader(loader), sampler

        te.build_model = build_model
        te.make_loader = make_loader

    output_dir = Path(args.output_dir).resolve()
    sys.argv = [te.__file__, "--run-dir", str(Path(args.run_dir).resolve()), "--split", "val", "--device", "cpu",
                "--precision", "fp32", "--num-workers", "0", "--inference-lead", args.inference_lead,
                "--output-dir", str(output_dir)]
    started = now()
    te.main()

    if args.export_gate:
        with np.load(output_dir / "epoch_outputs.npz") as data:
            record_ids, epoch_indices = data["record_ids"], data["epoch_indices"]
        if len(captured) != len(batches):
            raise ValueError(f"captured {len(captured)} gate batches for {len(batches)} loader batches")
        # Dense per-record grid (windows need not start at epoch 0); average overlapping windows like the logits.
        n_records = int(record_ids.max()) + 1
        width = max(int(epoch_indices.max()), max(int((s + w.shape[1]).max()) for w, (_, s) in zip(captured, batches))) + 1
        sums = np.zeros((n_records, width, 2), dtype=np.float64)
        counts = np.zeros((n_records, width), dtype=np.int64)
        for weights, (records, starts) in zip(captured, batches):
            cols = starts[:, None] + np.arange(weights.shape[1])[None, :]
            rows = np.broadcast_to(records[:, None], cols.shape)
            np.add.at(sums, (rows.reshape(-1), cols.reshape(-1)), weights.reshape(-1, 2))
            np.add.at(counts, (rows.reshape(-1), cols.reshape(-1)), 1)
        picked = counts[record_ids, epoch_indices]
        if (picked == 0).any():
            raise ValueError("gate export: an exported epoch has no gate value")
        if int((counts > 0).sum()) != len(record_ids):
            raise ValueError("gate export covers epochs that the logit export does not")
        np.savez_compressed(output_dir / "gate.npz", record_ids=record_ids, epoch_indices=epoch_indices,
                            lead_weights=(sums[record_ids, epoch_indices] / picked[:, None]).astype(np.float32))

    (output_dir / "intervention.json").write_text(json.dumps({
        "protocol": PROTOCOL, "script": "src_sol/eeg_deploy_robustness_val_20261026.py",
        "script_sha256": sha256(Path(__file__)), "gain": g, "lead_op": args.lead_op,
        "inference_lead": args.inference_lead, "export_gate": bool(args.export_gate),
        "threads": args.threads, "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "started": started, "finished": now(),
    }, indent=2))
    (output_dir / "forward_done.json").write_text(json.dumps({"finished": now()}))


# ----------------------------------------------------------------------------------------- arms
def arms(seed: str) -> list[dict]:
    single, dual = run_dir("mw_random_lead_globalnorm", seed), run_dir("mwp_paired_globalnorm", seed)
    jobs = [{"name": f"single_c4_{gtag(g)}", "run": single, "lead": "c4", "gain": g} for g in GAINS]
    jobs.append({"name": "single_c3_g1", "run": single, "lead": "frozen", "gain": 1.0})
    jobs += [{"name": f"dual_{gtag(g)}", "run": dual, "lead": "frozen", "gain": g, "gate": g == 1.0} for g in GAINS]
    jobs += [{"name": f"dual_{op}", "run": dual, "lead": "frozen", "gain": 1.0, "op": op} for op in LEAD_OPS]
    if seed == "42":
        perrec = run_dir("mw_random_lead", seed)
        jobs += [{"name": f"perrec_c4_{gtag(g)}", "run": perrec, "lead": "c4", "gain": g} for g in (0.5, 1.0, 2.0)]
    for job in jobs:
        job["seed"] = seed
        job["dir"] = OUT / "members" / f"seed{seed}" / job["name"]
    return jobs


def run_forward(job: dict, cores: list[int], threads: int) -> str:
    out = job["dir"]
    if (out / "forward_done.json").is_file():
        return f"skip {job['seed']}/{job['name']}"
    if out.exists():  # interrupted earlier: keep the evidence, start a fresh directory
        out.rename(out.with_name(out.name + f".interrupted_{datetime.now().strftime('%Y%m%d_%H%M%S')}"))
    out.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": str(threads),
           "MKL_NUM_THREADS": str(threads), "PYTHONHASHSEED": "0"}
    cmd = ["taskset", "-c", ",".join(map(str, cores)), PY, "-u", __file__, "forward",
           "--run-dir", str(job["run"]), "--output-dir", str(out), "--inference-lead", job["lead"],
           "--gain", repr(job["gain"]), "--threads", str(threads)]
    if job.get("op"):
        cmd += ["--lead-op", job["op"]]
    if job.get("gate"):
        cmd.append("--export-gate")
    log = OUT / "logs" / f"seed{job['seed']}_{job['name']}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as handle:
        handle.write(" ".join(cmd) + "\n")
        handle.flush()
        result = subprocess.run(cmd, cwd=SRC, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f"forward failed ({result.returncode}): {job['seed']}/{job['name']}, see {log}")
    return f"done {job['seed']}/{job['name']}"


def rescore(member: Path) -> dict:
    target = member / "official_rescore.json"
    current = sha256(member / "epoch_outputs.npz")
    if target.is_file():
        old = json.loads(target.read_text())
        if old["results"][0]["members"][0]["epoch_outputs_sha256"] == current:
            return old
    spec = member / "rescore_spec.json"
    spec.write_text(json.dumps({"groups": [{"name": member.name, "members": [str(member)], "forward_passes":
                                            2 if member.name == "single_pa_g1" else 1}]}, indent=2))
    subprocess.run([PY, "-u", str(SRC / "eeg_official5463_rescore.py"), "--spec", str(spec), "--output", str(target),
                    "--bootstrap", "2000", "--bootstrap-seed", "42"], cwd=SRC, check=True,
                   env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    return json.loads(target.read_text())


def compare(candidate: Path, reference: Path, scale_lead: str, output: Path) -> dict:
    if output.is_file():
        old = json.loads(output.read_text())
        if (old["candidate_epoch_outputs_sha256"] == sha256(candidate / "epoch_outputs.npz")
                and old["reference_epoch_outputs_sha256"] == sha256(reference / "epoch_outputs.npz")):
            return old
    subprocess.run([PY, "-u", str(SRC / "eeg_official5463_paired_compare.py"), "--candidate", str(candidate),
                    "--reference", str(reference), "--scale-lead", scale_lead, "--output", str(output),
                    "--resamples", "2000", "--seed", "42"], cwd=SRC, check=True,
                   env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    return json.loads(output.read_text())


def arrays(member: Path) -> dict:
    with np.load(member / "epoch_outputs.npz") as data:
        return {k: data[k] for k in data.files}


def backend_check(new: Path, old: Path) -> dict:
    a, b = arrays(new), arrays(old)
    for key in ("labels", "record_ids", "epoch_indices"):
        if not np.array_equal(a[key], b[key]):
            raise ValueError(f"{new} vs {old}: {key} differ")
    return {"new": str(new.relative_to(ROOT)), "archived": str(old.relative_to(ROOT)),
            "epochs": int(len(a["labels"])),
            "max_abs_logit_diff": float(np.abs(a["logits"] - b["logits"]).max()),
            "argmax_disagreements": int((a["logits"].argmax(1) != b["logits"].argmax(1)).sum())}


def official_metrics(member: Path) -> dict:
    r = json.loads((member / "official_rescore.json").read_text())["results"][0]
    o = r["official_rules"]
    cm = np.asarray(o["confusion_matrix"], dtype=float)
    return {"macro_f1": o["macro_f1"], "kappa": o["kappa"], "accuracy": o["accuracy"],
            "n3_f1": o["per_class_f1"]["N3"], "n3_recall": cm[3, 3] / cm[3].sum(),
            "n2_to_n3": cm[2, 3] / cm[2].sum(), "n3_to_n2": cm[3, 2] / cm[3].sum(),
            "per_class_f1": o["per_class_f1"], "ci": r.get("official_rules_bootstrap")}


def gate_summary(member: Path) -> dict:
    from eeg_official5463_rescore import OFFICIAL, load_member, official_mask

    m = load_member(member, False)
    with np.load(member / "gate.npz") as data:
        gate = {k: data[k] for k in data.files}
    a = arrays(member)
    if not (np.array_equal(gate["record_ids"], a["record_ids"]) and np.array_equal(gate["epoch_indices"], a["epoch_indices"])):
        raise ValueError("gate export not aligned with epoch outputs")
    with np.load(OFFICIAL / "official_epochs.npz") as data:
        official = {k: data[k].astype(np.int64) for k in data.files}
    mask, _ = official_mask(m, official, set(official))
    alpha = gate["lead_weights"][mask, 1].astype(np.float64)  # weight on lead 1 = C4-A1
    labels, stems = m["labels"][mask], m["stems"][mask]
    per_stage = {c: {"epochs": int((labels == i).sum()), "mean_alpha_c4": float(alpha[labels == i].mean()),
                     "sd": float(alpha[labels == i].std(ddof=1))} for i, c in enumerate(CLASSES)}
    mapping = {r["record_id"]: r for r in csv.DictReader(open(OFFICIAL / "official_mapping.csv", encoding="utf-8"))}
    order = sorted(set(stems))
    per_record = np.asarray([alpha[stems == s].mean() for s in order])
    ratio = []
    for s in order:
        stds = []
        for lead in ("c3", "c4"):
            with np.load(mapping[s][f"{lead}_npz"]) as data:
                stds.append(float(data["record_std"]))
        ratio.append(np.log(stds[1] / stds[0]))
    from scipy.stats import spearmanr
    rho = spearmanr(per_record, ratio)
    return {"member": str(member.relative_to(ROOT)), "official_epochs": int(mask.sum()), "records": len(order),
            "mean_alpha_c4": float(alpha.mean()), "fraction_epochs_alpha_c4_gt_half": float((alpha > 0.5).mean()),
            "epoch_alpha_c4_percentiles_5_50_95": [float(v) for v in np.percentile(alpha, [5, 50, 95])],
            "per_stage": per_stage,
            "per_record_mean_alpha_c4": {"median": float(np.median(per_record)),
                                         "p5_p95": [float(v) for v in np.percentile(per_record, [5, 95])],
                                         "min_max": [float(per_record.min()), float(per_record.max())]},
            "spearman_record_alpha_c4_vs_log_std_ratio_c4_over_c3": {"rho": float(rho.statistic), "p": float(rho.pvalue)},
            "interpretation": "descriptive only; gate weights are not a physiological attribution"}


def postprocess(seed: str, jobs: list[dict]) -> dict:
    members = {j["name"]: j["dir"] for j in jobs}
    for member in members.values():
        rescore(member)
    pa = OUT / "members" / f"seed{seed}" / "single_pa_g1"
    if not (pa / "epoch_outputs.npz").is_file():
        if pa.exists():
            shutil.rmtree(pa)  # partial output of this script's own CPU-only averaging step
        subprocess.run([PY, "-u", str(SRC / "eeg_probability_average.py"), "--members",
                        str(members["single_c3_g1"]), str(members["single_c4_g1"]), "--output-dir", str(pa),
                        "--label", f"cpu_single_c3_plus_c4_seed{seed}"], cwd=SRC, check=True)
    rescore(pa)
    members["single_pa_g1"] = pa

    cdir = OUT / "comparisons" / f"seed{seed}"
    plan = []
    for g in GAINS:
        if g != 1.0:
            plan.append((f"single_c4_{gtag(g)}", "single_c4_g1", "c4"))
            plan.append((f"dual_{gtag(g)}", "dual_g1", "mean"))
    plan += [("dual_dup_c4", "dual_g1", "mean"), ("dual_dup_c3", "dual_g1", "mean"),
             ("dual_dup_c4", "single_c4_g1", "c4"), ("dual_dup_c3", "single_c3_g1", "c3"),
             ("dual_g1", "single_pa_g1", "mean"),
             ("dual_zero_c3", "dual_g1", "mean"), ("dual_zero_c4", "dual_g1", "mean")]
    comparisons = {}
    for cand, ref, lead in plan:
        key = f"{cand}__minus__{ref}"
        comparisons[key] = compare(members[cand], members[ref], lead, cdir / f"{key}.json")["differences"]

    archive = ROOT / "runs/analysis" / ARCHIVE[seed] / "members"
    checks = [backend_check(members["single_c4_g1"], archive / f"mw_random_lead_globalnorm_seed{seed}/c4"),
              backend_check(members["single_c3_g1"], archive / f"mw_random_lead_globalnorm_seed{seed}/c3"),
              backend_check(members["dual_g1"], archive / f"mwp_paired_globalnorm_seed{seed}/pair")]
    invariance = None
    if seed == "42":
        checks.append(backend_check(members["perrec_c4_g1"], archive / "mw_random_lead_seed42/c4"))
        ref = arrays(members["perrec_c4_g1"])
        invariance = {}
        for g in (0.5, 2.0):
            other = arrays(members[f"perrec_c4_{gtag(g)}"])
            invariance[gtag(g)] = {"max_abs_logit_diff_vs_g1": float(np.abs(other["logits"] - ref["logits"]).max()),
                                   "argmax_disagreements": int((other["logits"].argmax(1) != ref["logits"].argmax(1)).sum()),
                                   "official": official_metrics(members[f"perrec_c4_{gtag(g)}"])}
        invariance["g1_official"] = official_metrics(members["perrec_c4_g1"])
    monotonic = {}
    for prefix in ("single_c4", "dual"):
        series = [official_metrics(members[f"{prefix}_{gtag(g)}"]) for g in GAINS]
        n23, n32 = [s["n2_to_n3"] for s in series], [s["n3_to_n2"] for s in series]
        monotonic[prefix] = {"gains": list(GAINS), "n2_to_n3": n23, "n3_to_n2": n32,
                             "n2_to_n3_increasing_in_g": bool(all(np.diff(n23) > 0)),
                             "n3_to_n2_decreasing_in_g": bool(all(np.diff(n32) < 0))}
    return {"metrics": {name: official_metrics(path) for name, path in members.items()},
            "comparisons": comparisons, "backend_checks": checks, "perrec_invariance": invariance,
            "monotonicity": monotonic, "gate": gate_summary(members["dual_g1"])}


def mean_sd(values: list[float]) -> tuple[float, float]:
    return float(np.mean(values)), (float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"))


def write_summary(per_seed: dict, provenance: dict) -> None:
    seeds = list(per_seed)
    names = sorted(set.intersection(*(set(per_seed[s]["metrics"]) for s in seeds)))
    pooled = {n: {k: mean_sd([100 * per_seed[s]["metrics"][n][k] for s in seeds])
                  for k in ("macro_f1", "kappa", "accuracy", "n3_f1", "n3_recall", "n2_to_n3", "n3_to_n2")}
              for n in names}
    payload = {"created_at": now(), "protocol": PROTOCOL, "split": "val (official SHHS1-5463, 100 records)",
               "test_split_read": False, "backend": "CPU FP32", "seeds_completed": seeds,
               "units": "per_seed metrics are fractions; three_seed is 100x (pp or %), mean and sample SD",
               "three_seed": pooled, "per_seed": per_seed, "provenance": provenance}
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2))

    def row(n):
        cells = [f"{pooled[n][k][0]:.2f} ± {pooled[n][k][1]:.2f}" if len(seeds) > 1 else f"{pooled[n][k][0]:.2f}"
                 for k in ("macro_f1", "kappa", "accuracy", "n3_f1", "n2_to_n3", "n3_to_n2")]
        return f"| {n} | " + " | ".join(cells) + " |"

    lines = [f"# 部署鲁棒性推理检验（官方 val，CPU FP32）", "", f"生成 {now()}；协议 [{PROTOCOL}](../../../{PROTOCOL})；"
             f"完成 seed：{', '.join(seeds)}。官方 test 未读。κ 以 ×100 显示。", "",
             "## 各臂官方规则指标（seed 均值 ± 样本 SD）", "",
             "| arm | macro-F1 % | κ×100 | Acc % | N3-F1 % | N2→N3 % | N3→N2 % |", "|---|---:|---:|---:|---:|---:|---:|"]
    lines += [row(n) for n in names]
    lines += ["", "## 事先固定的配对比较（每 seed，pp，95% 记录级 bootstrap）", "",
              "| comparison | seed | ΔmF1 | Δκ×100 | ΔN3-F1 | ΔN2→N3 | ΔN3→N2 |", "|---|---|---:|---:|---:|---:|---:|"]
    keys = sorted(per_seed[seeds[0]]["comparisons"])
    for key in keys:
        for s in seeds:
            d = per_seed[s]["comparisons"].get(key)
            if d is None:
                continue
            cell = lambda m: f"{100 * d[m]['point']:+.2f} [{100 * d[m]['ci95'][0]:+.2f}, {100 * d[m]['ci95'][1]:+.2f}]"
            lines.append(f"| {key} | {s} | {cell('macro_f1')} | {cell('kappa')} | {cell('n3_f1')} | "
                         f"{cell('n2_to_n3')} | {cell('n3_to_n2')} |")
    lines += ["", "## 校验", ""]
    for s in seeds:
        for c in per_seed[s]["backend_checks"]:
            lines.append(f"- seed{s} CPU vs 归档 GPU `{c['archived']}`：max|Δlogit| {c['max_abs_logit_diff']:.3e}，"
                         f"argmax 不一致 {c['argmax_disagreements']}/{c['epochs']}")
        inv = per_seed[s]["perrec_invariance"]
        if inv:
            for g in ("g0p5", "g2"):
                lines.append(f"- 逐记录臂不变性 {g}：max|Δlogit| {inv[g]['max_abs_logit_diff_vs_g1']:.3e}，"
                             f"argmax 不一致 {inv[g]['argmax_disagreements']}")
        for prefix, m in per_seed[s]["monotonicity"].items():
            lines.append(f"- seed{s} {prefix} 单调性：N2→N3 随 g 递增 {m['n2_to_n3_increasing_in_g']}，"
                         f"N3→N2 随 g 递减 {m['n3_to_n2_decreasing_in_g']}")
    lines += ["", "## 双 EEG 导联门控 α_C4（完整臂，仅描述）", ""]
    for s in seeds:
        gate = per_seed[s]["gate"]
        stage = "，".join(f"{c} {v['mean_alpha_c4']:.3f}" for c, v in gate["per_stage"].items())
        rho = gate["spearman_record_alpha_c4_vs_log_std_ratio_c4_over_c3"]
        lines.append(f"- seed{s}：均值 {gate['mean_alpha_c4']:.3f}；按阶段 {stage}；记录均值中位数 "
                     f"{gate['per_record_mean_alpha_c4']['median']:.3f}（P5–P95 {gate['per_record_mean_alpha_c4']['p5_p95'][0]:.3f}–"
                     f"{gate['per_record_mean_alpha_c4']['p5_p95'][1]:.3f}）；与 log(σC4/σC3) 的 Spearman ρ {rho['rho']:+.3f}（p={rho['p']:.2g}）")
    lines += ["", "说明：增益与导联干预均为测试时干预，只测已训模型的敏感性；导联置零为压力情形。"
              "门控权重不作生理解释。val 兼作早停集且跨 seed 为同一 100 条记录。", ""]
    (OUT / "summary.md").write_text("\n".join(lines))


def run(args: argparse.Namespace) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cores = ODD_CORES[:args.workers * args.threads]
    chunks = [cores[i * args.threads:(i + 1) * args.threads] for i in range(args.workers)]
    provenance = {"created_at": now(), "script": "src_sol/eeg_deploy_robustness_val_20261026.py",
                  "script_sha256": sha256(Path(__file__)), "protocol_sha256": sha256(ROOT / PROTOCOL) if (ROOT / PROTOCOL).is_file() else None,  # protocol document not released
                  "frozen_entry_points": {p: sha256(SRC / p) for p in (
                      "eeg_official5463_test_eval_20261008.py", "eeg_norm_wrapper_20260929.py", "eeg_train.py",
                      "eeg_official5463_rescore.py", "eeg_official5463_paired_compare.py",
                      "eeg_probability_average.py", "eeg_modules_wrapper_20260923.py", "eeg_modules_20260922.py",
                      "eeg_modules_20260923.py", "eeg_model.py")},
                  "cpu": platform.processor() or "", "cpu_model": next(
                      (l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), ""),
                  "workers": args.workers, "threads_per_worker": args.threads, "cores": chunks,
                  "python": sys.version.split()[0], "checkpoints": {}}
    import torch
    provenance["torch"] = torch.__version__
    per_seed = {}
    for seed in args.seeds:
        jobs = arms(seed)
        for name in ("mw_random_lead_globalnorm", "mwp_paired_globalnorm") + (("mw_random_lead",) if seed == "42" else ()):
            rd = run_dir(name, seed)
            ckpt = sha256(rd / "best.pt")
            expected = json.loads((rd / "training_summary.json").read_text())["best_checkpoint_sha256"]
            if ckpt != expected:
                raise ValueError(f"checkpoint hash mismatch {rd}")
            provenance["checkpoints"][f"{name}_seed{seed}"] = {"run_dir": str(rd.relative_to(ROOT)), "best_pt_sha256": ckpt}
        print(f"[{now()}] seed {seed}: {len(jobs)} forwards on {args.workers} workers", flush=True)
        free = list(range(args.workers))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            import threading
            lock = threading.Lock()

            def task(job):
                with lock:
                    slot = free.pop()
                try:
                    return run_forward(job, chunks[slot], args.threads)
                finally:
                    with lock:
                        free.append(slot)

            for message in pool.map(task, jobs):
                print(f"[{now()}] {message}", flush=True)
        per_seed[seed] = postprocess(seed, jobs)
        write_summary(per_seed, provenance)
        (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2))
        print(f"[{now()}] seed {seed} postprocessed", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("forward")
    f.add_argument("--run-dir", type=Path, required=True)
    f.add_argument("--output-dir", type=Path, required=True)
    f.add_argument("--inference-lead", choices=("frozen", "c3", "c4"), default="frozen")
    f.add_argument("--gain", type=float, default=1.0)
    f.add_argument("--lead-op", choices=LEAD_OPS, default=None)
    f.add_argument("--export-gate", action="store_true")
    f.add_argument("--threads", type=int, required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", nargs="+", default=["42", "3407", "2026"])
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("run with CUDA_VISIBLE_DEVICES='' (CPU-only protocol)")
    if args.command == "forward":
        forward(args)
    else:
        if args.workers * args.threads > len(ODD_CORES):
            raise SystemExit(f"at most {len(ODD_CORES)} cores on NUMA node 1")
        run(args)


if __name__ == "__main__":
    main()
