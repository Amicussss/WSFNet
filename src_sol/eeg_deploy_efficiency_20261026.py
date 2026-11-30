#!/usr/bin/env python3
"""CPU deployment-efficiency benchmark for the single- and two-EEG application papers (2026-10-26).

New file; no frozen file is edited.  Measures, for the trained seed-42 constant-scaling checkpoints
(single-EEG M-W, two-EEG M-W-P) and the archived U-Sleep constant-scaling pilot:

  * parameters (total, inference path, per module group),
  * FLOPs per 200-epoch window and per 30-s epoch (torch FlopCounterMode + stated analytic terms),
  * CPU FP32 latency, batch = one 200-epoch window, 1 and 8 threads, median / IQR,
  * peak RSS per configuration (fresh process each),
  * end-to-end wall time on three val recordings (load -> frozen scaling -> windows -> infer ->
    overlap average) with a logit check against the archived GPU-FP32 val outputs,
  * raw-EDF preprocessing time for the same recordings (temporary output, compared with the
    frozen NPZ, then deleted),
  * whole-night CPU-time estimates from official-test window counts (counts only; no test forward).

Every worker runs in its own process pinned with ``taskset`` to physical cores of NUMA node 0
(even CPUs; their HT siblings are 48+), with CUDA hidden.  No timeout, retry or sample limit is
added; repeats are fixed below and recorded.

Usage
  python src_sol/eeg_deploy_efficiency_20261026.py run              # full benchmark (orchestrator)
  python src_sol/eeg_deploy_efficiency_20261026.py <worker> --out <json> [...]   # internal
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import resource
import shutil
import statistics as st
import subprocess
import sys
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

OUT = ROOT / "runs/analysis/deploy_efficiency_20261026"
PY = sys.executable

RUNS = {
    "single": ROOT / "runs/eeg_train_shhs_official5463_mw_random_lead_globalnorm_seed42/20260929_090233",
    "dual": ROOT / "runs/eeg_train_shhs_official5463_mwp_paired_globalnorm_seed42/20260929_141617",
    "usleep": ROOT / "runs/eeg_train_usleep_official5463/u2_constant_seed42_20261015_113802",
}
# the paper's model definitions (lunwen/numbers/_lib/architecture.py); each run's frozen
# eeg_model.yaml must be identical to these, otherwise the benchmark refuses to run
PAPER_CONFIGS = {
    "single": ROOT / "configs/modules_20260922/eeg_model_wavetoken_local.yaml",
    "dual": ROOT / "configs/modules_20260923/eeg_model_teacher_wavetoken_local.yaml",
    "usleep": ROOT / "configs/backbone/usleep_model.yaml",
}
ARCHIVED_VAL = {
    "single_c3": ROOT / "runs/analysis/official5463_card0_20260928/members/mw_random_lead_globalnorm_seed42/c3",
    "single_c4": ROOT / "runs/analysis/official5463_card0_20260928/members/mw_random_lead_globalnorm_seed42/c4",
    "dual_pair": ROOT / "runs/analysis/official5463_card0_20260928/members/mwp_paired_globalnorm_seed42/pair",
    "usleep_c4": ROOT / "runs/analysis/usleep_norm_20261015/members/u2_constant/c4",
}
SPLIT_CSV = ROOT / "data/meta_data_shhs_official5463/split.csv"
MAPPING_CSV = ROOT / "data/meta_data_shhs_official5463/official_mapping.csv"
C4_DIR = ROOT / "data/EEG_shhs_c4"
C3_INDEX = ROOT / "data/EEG_shhs/index.csv"
C4_INDEX = ROOT / "data/EEG_shhs_c4/index.csv"

SEQ_LEN = 200
SEED = 42
WARMUP = 10
REPEATS = 60
E2E_RECORDS = 3                      # directive: first three val ids, sorted
THREAD_SETTINGS = (1, 8)
# physical cores on NUMA node 0 (even CPUs; siblings are 48..94).  cpu0 is left to the
# orchestrator and the kernel; fork 3 of this session uses odd (node-1) cores.
CORES = {1: [2], 8: [2, 4, 6, 8, 10, 12, 14, 16]}
ORCHESTRATOR_CORE = [0]

LATENCY_CONFIGS = (
    "single_c4", "pa_c3c4_sequential", "pa_c3c4_batched", "dual",
    "single_local_only", "dual_local_only",
    "single_encoder_only", "single_context_only", "dual_encoder_only", "dual_context_only",
    "usleep_c4",
)
E2E_CONFIGS = ("single_c4", "pa_c3c4_sequential", "dual", "usleep_c4")


# --------------------------------------------------------------------------- small helpers
def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_yaml(path: Path) -> Any:
    import yaml
    return yaml.safe_load(path.read_text())


def proc_status_kib(field: str) -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1])
    raise KeyError(field)


def set_threads(threads: int) -> None:
    import torch
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    if torch.get_num_threads() != threads:
        raise RuntimeError(f"torch.get_num_threads()={torch.get_num_threads()} != requested {threads}")


def quantiles(values: list[float]) -> dict[str, float]:
    q1, q2, q3 = st.quantiles(values, n=4, method="inclusive")
    return {"median": st.median(values), "q1": q1, "q3": q3, "iqr": q3 - q1,
            "min": min(values), "max": max(values), "mean": st.mean(values), "n": len(values)}


# --------------------------------------------------------------------------- models
def load_run(kind: str):
    """Build the model exactly as the frozen evaluator does and load the hash-checked best.pt."""
    import torch
    from eeg_model import load_model_config
    from eeg_official5463_test_eval_20261008 import build_model

    run = RUNS[kind]
    train_cfg = read_yaml(run / "eeg_train.yaml")
    run_model_cfg = read_yaml(run / "eeg_model.yaml")
    paper_cfg = read_yaml(PAPER_CONFIGS[kind])
    if run_model_cfg != paper_cfg:
        raise ValueError(f"{kind}: run model config differs from the paper config {PAPER_CONFIGS[kind]}")
    expected = json.loads((run / "training_summary.json").read_text())["best_checkpoint_sha256"]
    checkpoint_path = run / "best.pt"
    actual = sha256(checkpoint_path)
    if actual != expected:
        raise ValueError(f"{kind}: checkpoint hash mismatch {actual} != {expected}")
    architecture = str(train_cfg.get("architecture", "single")).lower()
    torch.manual_seed(int(train_cfg["seed"]))          # construction consumes the global RNG
    model = build_model(architecture, load_model_config(run / "eeg_model.yaml"),
                        int(train_cfg["seed"]), torch.device("cpu"))
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = state["model"] if isinstance(state, dict) and "model" in state else state
    model.load_state_dict(state, strict=True)           # raises on any missing/unexpected key
    model.eval()
    norm = train_cfg.get("normalization")
    if norm != "global_per_lead":
        raise ValueError(f"{kind}: expected normalization global_per_lead, got {norm!r}")
    meta = {"run_dir": str(run.relative_to(ROOT)), "checkpoint": str(checkpoint_path.relative_to(ROOT)),
            "checkpoint_sha256": actual, "checkpoint_hash_verified_from_training_summary": True,
            "load_state_dict_strict": True, "class": type(model).__name__,
            "architecture": architecture, "input_mode": train_cfg.get("input_mode"),
            "normalization": norm, "global_norm": {k: float(v) for k, v in train_cfg["global_norm"].items()
                                                   if k in ("c3_mean", "c3_std", "c4_mean", "c4_std")},
            "model_config_sha256": sha256(run / "eeg_model.yaml"), "paper_config": str(PAPER_CONFIGS[kind].relative_to(ROOT))}
    return model, meta


# --------------------------------------------------------------------------- data
def split_windows(split_name: str) -> "OrderedDict[str, list[tuple[int, int]]]":
    """Windows per record in split.csv order (the frozen dataset's record order)."""
    out: OrderedDict[str, list[tuple[int, int]]] = OrderedDict()
    with open(SPLIT_CSV, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == split_name:
                out.setdefault(row["split_path"], []).append((int(row["start_epoch"]), int(row["end_epoch"])))
    if not out:
        raise ValueError(f"no windows for split {split_name}")
    return out


def load_leads(c3_path: str):
    """C3 (canonical split path) and C4 (same file name in data/EEG_shhs_c4) arrays, as the
    frozen AlternateLeadSplitDataset loads them (float32 cast, aligned labels required)."""
    import numpy as np
    with np.load(c3_path) as data:
        c3 = data["x"].astype(np.float32, copy=False)
        y3 = data["y"].astype(np.int64, copy=False)
    c4_path = C4_DIR / Path(c3_path).name
    with np.load(c4_path) as data:
        c4 = data["x"].astype(np.float32, copy=False)
        y4 = data["y"].astype(np.int64, copy=False)
    if c3.shape != c4.shape or not np.array_equal(y3, y4):
        raise ValueError(f"lead mismatch for {Path(c3_path).name}")
    return c3, c4, y3


def scale(x, mean: float, std: float):
    """Frozen global_per_lead scaling (eeg_norm_wrapper_20260929): (x - mean) / std, float32."""
    import numpy as np
    return ((x - mean) / std).astype(np.float32, copy=False)


def first_val_window(global_norm: dict[str, float]):
    """One real 200-epoch window (first val record, first window) for latency inputs."""
    import torch
    path, windows = next(iter(split_windows("val").items()))
    start, end = windows[0]
    c3, c4, _ = load_leads(path)
    c3w = torch.from_numpy(scale(c3[start:end], global_norm["c3_mean"], global_norm["c3_std"])).unsqueeze(0).contiguous()
    c4w = torch.from_numpy(scale(c4[start:end], global_norm["c4_mean"], global_norm["c4_std"])).unsqueeze(0).contiguous()
    return c3w, c4w, {"record": Path(path).stem, "start": start, "end": end}


# --------------------------------------------------------------------------- staged forward
# These restate the models' own forward() for the encoder/context split; equivalence with the
# real forward is checked bit-exactly in the static worker.
def single_encode(model, x):
    b, t, s = x.shape
    return model._encode(x.reshape(b * t, 1, s)).reshape(b, t, -1)


def dual_encode(model, x):
    import torch
    b, t, leads, s = x.shape
    lead_features = model._encode(x.reshape(b * t * leads, 1, s)).reshape(b, t, leads, -1)
    flattened = lead_features.flatten(start_dim=2)
    weights = torch.softmax(model.lead_gate(flattened), dim=-1)
    weighted = (weights.unsqueeze(-1) * lead_features).sum(dim=2)
    return model.lead_norm(weighted + model.lead_residual(flattened))


def context_classify(model, h):
    return model.classifier(model.context_encoder(h))


def local_classify(model, h):
    return model.local_classifier(h)


# --------------------------------------------------------------------------- static: params + FLOPs
PARAM_GROUPS = (   # first matching prefix wins; every parameter must be claimed
    ("waveform_cnn", ("epoch_encoder.waveform.",)),
    ("spectral_branch", ("epoch_encoder.spectral.",)),
    ("wave_token_projection", ("wave_token_projection.",)),
    ("fusion_gate_residual_amplitude", ("epoch_encoder.gate.", "epoch_encoder.residual.",
                                        "epoch_encoder.amplitude_projection.", "epoch_encoder.norm.")),
    ("lead_fusion", ("lead_gate.", "lead_residual.", "lead_norm.")),
    ("bigru_context", ("context_encoder.gru.",)),
    ("local_residual", ("context_encoder.local_projection.", "context_encoder.norm.")),
    ("classifier", ("classifier.",)),
    ("aux_local_classifier", ("local_classifier.",)),
    ("aux_contrastive_head", ("contrastive_head.",)),
)
TRAINING_ONLY = ("aux_local_classifier", "aux_contrastive_head")
LOCAL_ONLY_PATH = ("waveform_cnn", "spectral_branch", "wave_token_projection",
                   "fusion_gate_residual_amplitude", "lead_fusion", "aux_local_classifier")


def parameter_groups(model) -> dict[str, int]:
    groups = {name: 0 for name, _ in PARAM_GROUPS}
    for name, p in model.named_parameters():
        for group, prefixes in PARAM_GROUPS:
            if name.startswith(prefixes):
                groups[group] += p.numel()
                break
        else:
            raise ValueError(f"parameter {name} not claimed by any group")
    return groups


def usleep_groups(model) -> dict[str, int]:
    groups: dict[str, int] = {}
    for name, p in model.named_parameters():
        key = ".".join(name.split(".")[:2])
        groups[key] = groups.get(key, 0) + p.numel()
    return groups


HEAVY_TOKENS = ("mm", "conv", "attention", "gru", "lstm", "rnn", "fft", "einsum", "linear", "matmul")


def count_flops(fn) -> dict[str, Any]:
    """FlopCounterMode with autograd ENABLED and eval-mode modules.

    Under inference_mode the counter sees nothing, and under no_grad the eval-mode
    TransformerEncoderLayer takes its fused fast path (aten._transformer_encoder_layer_fwd),
    which the counter also does not see.  With grad enabled the layer decomposes into
    addmm/mm plus aten._scaled_dot_product_flash_attention_for_cpu, which is not in the
    counter's registry in torch 2.5.1; its two matmuls are added analytically below.
    """
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils.flop_counter import FlopCounterMode, flop_registry

    counter = FlopCounterMode(display=False, depth=None)
    with torch.enable_grad(), counter:
        fn()
    per_op = {str(k): int(v) for k, v in counter.get_flop_counts()["Global"].items()}
    per_module = {k: int(sum(v.values())) for k, v in counter.get_flop_counts().items()}

    registered = {str(k) for k in flop_registry}

    class Log(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.ops: dict[str, int] = {}

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.ops[str(func)] = self.ops.get(str(func), 0) + 1
            return func(*args, **(kwargs or {}))

    log = Log()
    with torch.enable_grad(), log:
        fn()
    uncounted = {op: n for op, n in log.ops.items()
                 if op.rsplit(".", 1)[0] not in registered and any(t in op.lower() for t in HEAVY_TOKENS)}
    return {"counted_total": int(counter.get_total_flops()), "per_op": per_op,
            "per_module": per_module, "uncounted_heavy_ops": uncounted}


def attention_flops(model, fn) -> int:
    """Analytic QK^T and AV matmuls of every nn.MultiheadAttention call: 2 * (2 * B * L^2 * E)."""
    import torch
    total = [0]
    handles = []

    def hook(module, args, kwargs):
        query = args[0] if args else kwargs["query"]
        batch_first = getattr(module, "batch_first", False)
        b, l = (query.shape[0], query.shape[1]) if batch_first else (query.shape[1], query.shape[0])
        total[0] += 4 * b * l * l * module.embed_dim
    for m in model.modules():
        if isinstance(m, torch.nn.MultiheadAttention):
            handles.append(m.register_forward_pre_hook(hook, with_kwargs=True))
    try:
        with torch.enable_grad():
            fn()
    finally:
        for h in handles:
            h.remove()
    return total[0]


def gru_analytic_flops(gru, steps: int, batch: int) -> int:
    """2 FLOPs per MAC; three gates; input and hidden matmuls; both directions; all layers."""
    total = 0
    directions = 2 if gru.bidirectional else 1
    for layer in range(gru.num_layers):
        in_size = gru.input_size if layer == 0 else gru.hidden_size * directions
        total += directions * steps * batch * 3 * 2 * (in_size * gru.hidden_size + gru.hidden_size * gru.hidden_size)
    return total


def worker_static(args) -> dict[str, Any]:
    set_threads(args.threads)
    import torch
    single, single_meta = load_run("single")
    dual, dual_meta = load_run("dual")
    usleep, usleep_meta = load_run("usleep")
    c3w, c4w, window = first_val_window(single_meta["global_norm"])
    pair = torch.stack((c3w, c4w), dim=2)                      # (1, 200, 2, 3000): C3, C4 as trained

    # bit-exact equivalence of the staged split with each model's own forward()
    with torch.inference_mode():
        eq = {
            "single_full_vs_staged_max_abs": float((single(c4w) - context_classify(single, single_encode(single, c4w))).abs().max()),
            "dual_full_vs_staged_max_abs": float((dual(pair) - context_classify(dual, dual_encode(dual, pair))).abs().max()),
        }
        h_single = single_encode(single, c4w)
        h_dual = dual_encode(dual, pair)
    for k, v in eq.items():
        if v != 0.0:
            raise RuntimeError(f"staged forward differs from model forward: {k}={v}")

    for m in (single, dual, usleep):                           # grad needed for full counter coverage
        for p in m.parameters():
            p.requires_grad_(True)

    items = {
        "single_full": (single, lambda: single(c4w)),
        "single_encoder": (single, lambda: single_encode(single, c4w)),
        "single_context_classifier": (single, lambda: context_classify(single, h_single.clone())),
        "single_local_only": (single, lambda: local_classify(single, single_encode(single, c4w))),
        "pa_batched_two_passes": (single, lambda: single(torch.cat((c3w, c4w), dim=0))),
        "dual_full": (dual, lambda: dual(pair)),
        "dual_encoder_incl_lead_fusion": (dual, lambda: dual_encode(dual, pair)),
        "dual_context_classifier": (dual, lambda: context_classify(dual, h_dual.clone())),
        "dual_local_only": (dual, lambda: local_classify(dual, dual_encode(dual, pair))),
        "usleep_c4": (usleep, lambda: usleep(c4w)),
    }
    flops: dict[str, Any] = {}
    for name, (model, fn) in items.items():
        counted = count_flops(fn)
        attn = attention_flops(model, fn)
        attn_counted = any("attention" in op for op in counted["per_op"])
        if attn_counted and attn:
            raise RuntimeError(f"{name}: attention counted by FlopCounterMode; analytic term would double count")
        total = counted["counted_total"] + attn
        flops[name] = {**counted, "analytic_attention_flops_added": attn, "total_flops_per_window": total,
                       "mflops_per_epoch": total / SEQ_LEN / 1e6, "gflops_per_window": total / 1e9}

    # GRU coverage: isolated nn.GRU of the same shape vs analytic, and the in-model GRU entry
    gru = single.context_encoder.gru
    iso = torch.nn.GRU(gru.input_size, gru.hidden_size, num_layers=gru.num_layers,
                       bidirectional=gru.bidirectional, batch_first=True).eval()
    iso_counted = count_flops(lambda: iso(torch.zeros(1, SEQ_LEN, gru.input_size)))["counted_total"]
    analytic = gru_analytic_flops(gru, SEQ_LEN, 1)
    in_model = flops["single_full"]["per_module"].get(f"{type(single).__name__}.context_encoder.gru")
    gru_check = {"isolated_flopcounter": iso_counted, "analytic": analytic,
                 "in_model_flopcounter": in_model, "covered": iso_counted == analytic == in_model}
    if not gru_check["covered"]:
        raise RuntimeError(f"GRU FLOPs not covered by FlopCounterMode: {gru_check}")

    params = {}
    for kind, model in (("single", single), ("dual", dual)):
        groups = parameter_groups(model)
        total = sum(p.numel() for p in model.parameters())
        if sum(groups.values()) != total:
            raise RuntimeError(f"{kind}: parameter groups do not sum to total")
        params[kind] = {"total": total, "groups": groups,
                        "inference_path": total - sum(groups[g] for g in TRAINING_ONLY),
                        "local_head_only_path": sum(groups[g] for g in LOCAL_ONLY_PATH)}
    params["usleep"] = {"total": sum(p.numel() for p in usleep.parameters()), "groups": usleep_groups(usleep),
                        "inference_path": sum(p.numel() for p in usleep.parameters())}
    return {"created_at": now(), "threads": args.threads, "window": window, "equivalence": eq,
            "models": {"single": single_meta, "dual": dual_meta, "usleep": usleep_meta},
            "parameters": params, "flops": flops, "gru_coverage": gru_check,
            "flop_convention": ("2 FLOPs per multiply-accumulate; counted ops = aten mm/addmm/bmm/convolution "
                                "registered in torch.utils.flop_counter (torch 2.5.1) plus the analytic "
                                "QK^T/AV attention matmuls; FFT, softmax, normalisation, activation, pooling, "
                                "interpolation and other elementwise ops are excluded")}


# --------------------------------------------------------------------------- latency
def build_latency_callable(name: str):
    """Return (callable, models_meta, input description) for one deployment configuration."""
    import torch
    kind = "usleep" if name.startswith("usleep") else ("dual" if name.startswith("dual") else "single")
    model, meta = load_run(kind)
    c3w, c4w, window = first_val_window(meta["global_norm"])
    pair = torch.stack((c3w, c4w), dim=2)
    if name == "single_c4" or name == "usleep_c4":
        fn = lambda: model(c4w)
    elif name == "pa_c3c4_sequential":     # deployment rule: softmax average of two single-lead passes
        fn = lambda: 0.5 * (torch.softmax(model(c3w), dim=-1) + torch.softmax(model(c4w), dim=-1))
    elif name == "pa_c3c4_batched":        # same two passes stacked as a batch of two windows
        both = torch.cat((c3w, c4w), dim=0)
        fn = lambda: torch.softmax(model(both), dim=-1).mean(dim=0, keepdim=True)
    elif name == "dual":
        fn = lambda: model(pair)
    elif name == "single_local_only":
        fn = lambda: local_classify(model, single_encode(model, c4w))
    elif name == "dual_local_only":
        fn = lambda: local_classify(model, dual_encode(model, pair))
    elif name == "single_encoder_only":
        fn = lambda: single_encode(model, c4w)
    elif name == "dual_encoder_only":
        fn = lambda: dual_encode(model, pair)
    elif name in ("single_context_only", "dual_context_only"):
        with torch.inference_mode():
            h = single_encode(model, c4w) if kind == "single" else dual_encode(model, pair)
        fn = lambda: context_classify(model, h)
    else:
        raise ValueError(name)
    return fn, meta, window


def worker_latency(args) -> dict[str, Any]:
    set_threads(args.threads)
    import torch
    import numpy  # noqa: F401  (imported before the RSS baseline so every config pays the same)
    import eeg_official5463_test_eval_20261008  # noqa: F401
    import eeg_modules_20260922, eeg_modules_20260923, eeg_usleep_model  # noqa: F401,E401
    rss_baseline = proc_status_kib("VmRSS")
    fn, meta, window = build_latency_callable(args.config)
    rss_after_load = proc_status_kib("VmRSS")
    times = []
    with torch.inference_mode():
        for _ in range(WARMUP):
            fn()
        for _ in range(REPEATS):
            t0 = time.perf_counter_ns()
            fn()
            times.append((time.perf_counter_ns() - t0) / 1e6)
    window_ms = quantiles(times)
    return {"created_at": now(), "config": args.config, "threads": args.threads,
            "torch_threads": torch.get_num_threads(), "affinity": sorted(os.sched_getaffinity(0)),
            "warmup": WARMUP, "repeats": REPEATS, "batch": "one 200-epoch window", "precision": "fp32",
            "window": window, "model": meta,
            "ms_per_window": window_ms,
            "ms_per_epoch": {k: (v / SEQ_LEN if k != "n" else v) for k, v in window_ms.items()},
            "raw_ms_per_window": times,
            "rss_kib": {"baseline_after_imports": rss_baseline, "after_model_load": rss_after_load,
                        "peak_vmhwm": proc_status_kib("VmHWM")}}


# --------------------------------------------------------------------------- end-to-end on val
def archived_record_logits(member: Path, record_path: str):
    import numpy as np
    meta = json.loads((member / "evaluation_metadata.json").read_text())
    rid = meta["record_paths"].index(record_path)
    with np.load(member / "epoch_outputs.npz") as data:
        mask = data["record_ids"] == rid
        order = np.argsort(data["epoch_indices"][mask], kind="stable")
        return data["logits"][mask][order], data["epoch_indices"][mask][order], meta["device"]


def compare(ours, archived) -> dict[str, Any]:
    import numpy as np
    if ours.shape != archived.shape:
        raise ValueError(f"shape mismatch {ours.shape} vs {archived.shape}")
    diff = np.abs(ours.astype(np.float64) - archived.astype(np.float64))
    agree = ours.argmax(-1) == archived.argmax(-1)
    return {"epochs": int(len(ours)), "max_abs_logit_diff": float(diff.max()),
            "mean_abs_logit_diff": float(diff.mean()), "argmax_agreement": float(agree.mean()),
            "argmax_disagreements": int((~agree).sum())}


def worker_e2e(args) -> dict[str, Any]:
    set_threads(args.threads)
    import numpy as np
    import torch
    kind = "usleep" if args.config.startswith("usleep") else ("dual" if args.config == "dual" else "single")
    model, meta = load_run(kind)
    gn = meta["global_norm"]
    val = split_windows("val")
    chosen = sorted(val, key=lambda p: Path(p).stem)[:E2E_RECORDS]
    records = []
    for path in chosen:
        t0 = time.perf_counter()
        c3, c4, labels = load_leads(path)
        t1 = time.perf_counter()
        c3s, c4s = scale(c3, gn["c3_mean"], gn["c3_std"]), scale(c4, gn["c4_mean"], gn["c4_std"])
        t2 = time.perf_counter()
        n, n_classes = len(labels), 5
        sums = {k: np.zeros((n, n_classes), dtype=np.float32) for k in ("c3", "c4", "pair")}
        cover = np.zeros(n, dtype=np.int16)
        with torch.inference_mode():
            for start, end in val[path]:
                x3 = torch.from_numpy(c3s[start:end]).unsqueeze(0)
                x4 = torch.from_numpy(c4s[start:end]).unsqueeze(0)
                if args.config in ("single_c4", "usleep_c4"):
                    sums["c4"][start:end] += model(x4)[0].numpy()
                elif args.config == "pa_c3c4_sequential":
                    sums["c3"][start:end] += model(x3)[0].numpy()
                    sums["c4"][start:end] += model(x4)[0].numpy()
                else:
                    sums["pair"][start:end] += model(torch.stack((x3, x4), dim=2))[0].numpy()
                cover[start:end] += 1
        # split.csv windows span the official scoring range (leading/trailing wake trimmed by the
        # official rule); like eeg_train.collect_epoch_outputs, only covered epochs are emitted.
        covered = cover > 0
        covered_idx = np.nonzero(covered)[0]
        if not np.array_equal(covered_idx, np.arange(covered_idx[0], covered_idx[-1] + 1)):
            raise RuntimeError(f"{Path(path).stem}: covered epochs are not one contiguous range")
        logits = {k: v[covered] / cover[covered, None] for k, v in sums.items() if v.any()}
        if args.config == "pa_c3c4_sequential":   # arithmetic mean of softmax probabilities
            p3 = torch.softmax(torch.from_numpy(logits["c3"]), -1).numpy()
            p4 = torch.softmax(torch.from_numpy(logits["c4"]), -1).numpy()
            final = 0.5 * (p3 + p4)
        else:
            final = next(iter(logits.values()))
        prediction = final.argmax(-1)
        t3 = time.perf_counter()
        sanity = {}
        members = {"single_c4": {"c4": "single_c4"}, "pa_c3c4_sequential": {"c3": "single_c3", "c4": "single_c4"},
                   "dual": {"pair": "dual_pair"}, "usleep_c4": {"c4": "usleep_c4"}}[args.config]
        for lead, member in members.items():
            archived, epoch_idx, device = archived_record_logits(ARCHIVED_VAL[member], path)
            if not np.array_equal(epoch_idx, covered_idx):
                raise ValueError(f"archived epoch indices differ from the covered range for {Path(path).stem}")
            sanity[member] = {**compare(logits[lead], archived), "archived_device": device,
                              "archived_member": str(ARCHIVED_VAL[member].relative_to(ROOT))}
        records.append({"record": Path(path).stem, "npz_epochs": n, "epochs": int(covered.sum()),
                        "outside_official_scoring_range": int((~covered).sum()), "windows": len(val[path]),
                        "seconds": {"load_npz": t1 - t0, "scale": t2 - t1, "infer_and_average": t3 - t2,
                                    "total": t3 - t0},
                        "predicted_epochs": int(len(prediction)), "sanity_vs_archived": sanity})
    return {"created_at": now(), "config": args.config, "threads": args.threads,
            "affinity": sorted(os.sched_getaffinity(0)), "model": meta, "records": records,
            "note": "windows exactly as split.csv (seq_len 200, stride 200, tail window); overlap averaged as "
                    "eeg_train.collect_epoch_outputs; batch = one window"}


# --------------------------------------------------------------------------- raw-EDF preprocessing
def worker_preprocess(args) -> dict[str, Any]:
    """Re-run the unmodified SHHS preprocessing for the e2e val records into a temporary directory,
    time it per stage, compare with the frozen NPZ, then delete the temporary output."""
    import importlib.util
    import numpy as np
    spec = importlib.util.spec_from_file_location("sol_data_preprocess", ROOT / "data/preprocess.py")
    pre = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pre)                        # defines DATASETS / shared params; no side effects
    ep = pre.ep
    timers: dict[str, float] = {}

    def timed(name, fn):
        def wrapper(*a, **k):
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                timers[name] = timers.get(name, 0.0) + time.perf_counter() - t0
        return wrapper
    original = {n: getattr(ep, n) for n in ("load_signal", "process_signal", "save_recording")}
    for n, fn in original.items():
        setattr(ep, n, timed(n, fn))

    index = {}
    for lead, path in (("c3", C3_INDEX), ("c4", C4_INDEX)):
        with open(path, encoding="utf-8") as handle:
            index[lead] = {r["record_id"]: r for r in csv.DictReader(handle)}
    val = split_windows("val")
    chosen = [Path(p).stem for p in sorted(val, key=lambda p: Path(p).stem)[:E2E_RECORDS]]
    tmp = OUT / "tmp"
    tmp.mkdir(parents=True, exist_ok=False)
    results = []
    try:
        for record in chosen:
            for lead, profile_name in (("c3", "shhs_full"), ("c4", "shhs_full_c4")):
                row = index[lead][record]
                edf, label = Path(row["edf_path"]), Path(row["label_path"])
                config = {**pre.load_shared_signal_params(), **pre.DATASETS[profile_name]}
                out_dir = tmp / lead
                out_dir.mkdir(exist_ok=True)
                with open(edf, "rb") as handle:   # advisory: ask the kernel to drop cached pages first
                    os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                timers.clear()
                t0 = time.perf_counter()
                produced, reason = ep.process_recording_shhs(record, edf, label, out_dir, config)
                total = time.perf_counter() - t0
                if reason is not None:
                    raise RuntimeError(f"{record}/{lead}: preprocessing skipped: {reason}")
                with np.load(out_dir / f"{record}.npz") as new, np.load(row["output_path"]) as frozen:
                    identical = {k: bool(np.array_equal(new[k], frozen[k])) for k in ("x", "y", "segments")}
                    max_abs = float(np.abs(new["x"].astype(np.float64) - frozen["x"].astype(np.float64)).max())
                    stats_equal = bool(float(new["record_mean"]) == float(frozen["record_mean"])
                                       and float(new["record_std"]) == float(frozen["record_std"]))
                read_s = timers["load_signal"] - timers["process_signal"]
                results.append({"record": record, "lead": lead, "channel": config["channel"],
                                "edf_bytes": edf.stat().st_size, "original_fs": float(produced["original_fs"]),
                                "epochs": int(produced["epochs"]),
                                "seconds": {"edf_read_and_pick": read_s, "resample_and_filter": timers["process_signal"],
                                            "labels_epoching_and_other": total - timers["load_signal"] - timers["save_recording"],
                                            "save_npz": timers["save_recording"], "total": total},
                                "identical_to_frozen_npz": identical, "max_abs_x_diff": max_abs,
                                "record_stats_equal": stats_equal})
    finally:
        for n, fn in original.items():
            setattr(ep, n, fn)
        shutil.rmtree(tmp)
    return {"created_at": now(), "threads": args.threads, "affinity": sorted(os.sched_getaffinity(0)),
            "temporary_output_deleted": not tmp.exists(), "records": results,
            "note": "process_recording_shhs from src_sol/eeg_preprocess.py via data/preprocess.py profiles "
                    "(shhs_full=C3-A2 'EEG(sec)', shhs_full_c4=C4-A1 'EEG'); posix_fadvise DONTNEED is "
                    "advisory, so 'cold' EDF reads are not guaranteed to bypass every cache"}


# --------------------------------------------------------------------------- orchestrator
def cpu_jiffies(cpus: list[int]) -> dict[int, tuple[int, int]]:
    """(busy, total) jiffies per CPU from /proc/stat."""
    out = {}
    for line in Path("/proc/stat").read_text().splitlines():
        head = line.split()[0]
        if head.startswith("cpu") and head != "cpu" and int(head[3:]) in cpus:
            v = [int(x) for x in line.split()[1:]]
            idle = v[3] + v[4]
            out[int(head[3:])] = (sum(v) - idle, sum(v))
    return out


def busy_fraction(cpus: list[int], seconds: float = 1.0) -> dict[str, float]:
    """Mean busy fraction of the pinned cores over a short idle probe before a worker starts."""
    a = cpu_jiffies(cpus)
    time.sleep(seconds)
    b = cpu_jiffies(cpus)
    fr = [(b[c][0] - a[c][0]) / max(1, b[c][1] - a[c][1]) for c in cpus]
    return {"mean": st.mean(fr), "max": max(fr)}


def launch(worker: str, threads: int, out_json: Path, extra: list[str]) -> dict[str, Any]:
    cores = CORES[threads]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": str(threads),
           "MKL_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads),
           "NUMEXPR_NUM_THREADS": str(threads), "PYTHONHASHSEED": str(SEED)}
    cmd = ["taskset", "-c", ",".join(map(str, cores)), PY, "-B", str(Path(__file__).resolve()),
           worker, "--threads", str(threads), "--out", str(out_json), *extra]
    probe = busy_fraction(cores)
    load_before = os.getloadavg()
    jiff_before = cpu_jiffies(cores)
    ru_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    log = out_json.with_suffix(".log")
    with open(log, "w") as handle:
        proc = subprocess.run(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT)
    wall = time.perf_counter() - t0
    ru_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    jiff_after = cpu_jiffies(cores)
    if proc.returncode != 0:
        raise RuntimeError(f"worker failed ({proc.returncode}): {' '.join(cmd)}; see {log}")
    hz = os.sysconf("SC_CLK_TCK")
    core_busy_s = sum(jiff_after[c][0] - jiff_before[c][0] for c in cores) / hz
    own_s = (ru_after.ru_utime - ru_before.ru_utime) + (ru_after.ru_stime - ru_before.ru_stime)
    result = json.loads(out_json.read_text())
    result["launch"] = {"command": cmd, "cores": cores, "wall_seconds": wall,
                        "pinned_core_busy_fraction_probe_before": probe,
                        "loadavg_before": load_before, "loadavg_after": os.getloadavg(),
                        "pinned_cores_busy_cpu_seconds": core_busy_s, "worker_cpu_seconds": own_s,
                        "estimated_foreign_cpu_seconds_on_pinned_cores": max(0.0, core_busy_s - own_s)}
    out_json.write_text(json.dumps(result, indent=1))
    print(f"[{now()}] {worker} {extra} threads={threads} wall={wall:.1f}s "
          f"foreign={result['launch']['estimated_foreign_cpu_seconds_on_pinned_cores']:.1f}s", flush=True)
    return result


def night_statistics(latency: dict[tuple[str, int], dict]) -> dict[str, Any]:
    """Official-test window/epoch counts per recording (counts only, no predictions or forwards)."""
    import numpy as np
    windows = {Path(p).stem: len(w) for p, w in split_windows("test").items()}
    with open(MAPPING_CSV, encoding="utf-8") as handle:
        mapping = {r["record_id"]: r for r in csv.DictReader(handle) if r["split"] == "test"}
    if set(windows) != set(mapping):
        raise ValueError("split.csv test records differ from official_mapping.csv test records")
    for path, w in split_windows("test").items():   # windows span exactly the official scoring range
        m = mapping[Path(path).stem]
        if (min(s for s, _ in w), max(e for _, e in w)) != (int(m["trim_start"]), int(m["trim_end"])):
            raise ValueError(f"windows of {Path(path).stem} do not span trim_start..trim_end")
    win = np.array([windows[r] for r in sorted(windows)])
    epochs = np.array([int(mapping[r]["npz_epochs"]) for r in sorted(windows)])
    scored = np.array([int(mapping[r]["trim_end"]) - int(mapping[r]["trim_start"]) for r in sorted(windows)])
    out = {"records": int(len(win)), "total_windows": int(win.sum()),
           "npz_epochs": {"median": float(np.median(epochs)), "p95": float(np.percentile(epochs, 95)),
                          "max": int(epochs.max())},
           "windowed_epochs_official_range": {"median": float(np.median(scored)),
                                              "p95": float(np.percentile(scored, 95)), "max": int(scored.max())},
           "windows_per_night": {"median": float(np.median(win)), "p95": float(np.percentile(win, 95)),
                                 "max": int(win.max())},
           "seconds_per_night": {}}
    for (config, threads), res in latency.items():
        ms = res["ms_per_window"]["median"]
        out["seconds_per_night"][f"{config}@{threads}"] = {
            "median_night": float(np.median(win)) * ms / 1e3, "p95_night": float(np.percentile(win, 95)) * ms / 1e3,
            "all_1639_test_nights_hours": float(win.sum()) * ms / 3.6e6}
    out["note"] = ("inference only: windows x median batch-1 window latency; excludes NPZ loading/scaling "
                   "(see end_to_end) and raw-EDF preprocessing (see preprocessing)")
    return out


def environment() -> dict[str, Any]:
    import numpy, scipy, torch, mne, yaml  # noqa: E401
    lscpu = subprocess.run(["lscpu"], capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"}).stdout
    model_name = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                       if l.startswith("model name")), None)
    src_files = ["src_sol/eeg_deploy_efficiency_20261026.py", "src_sol/eeg_model.py",
                 "src_sol/eeg_modules_20260922.py", "src_sol/eeg_modules_20260923.py",
                 "src_sol/eeg_usleep_model.py", "src_sol/eeg_usleep_backbone.py",
                 "src_sol/eeg_official5463_test_eval_20261008.py", "src_sol/eeg_modules_wrapper_20260923.py",
                 "src_sol/eeg_preprocess.py", "data/preprocess.py", "configs/eeg_preprocess.yaml",
                 "data/meta_data_shhs_official5463/split.csv", "data/meta_data_shhs_official5463/official_mapping.csv"]
    return {"created_at": now(), "command": [sys.executable, *sys.argv], "cpu_model": model_name,
            "lscpu": lscpu, "nproc": os.cpu_count(), "kernel": platform.release(),
            "python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__,
            "scipy": scipy.__version__, "mne": mne.__version__, "pyyaml": yaml.__version__,
            "mkldnn_available": bool(torch.backends.mkldnn.is_available()),
            "mkl_available": bool(torch.backends.mkl.is_available()),
            "torch_parallel_info": torch.__config__.parallel_info(),
            "thread_settings": {str(t): {"cores": CORES[t], "torch_threads": t, "interop_threads": 1,
                                         "OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS": t} for t in THREAD_SETTINGS},
            "orchestrator_core": ORCHESTRATOR_CORE, "cuda_visible_devices": "",
            "warmup": WARMUP, "repeats": REPEATS, "seq_len": SEQ_LEN, "seed": SEED,
            "loadavg": os.getloadavg(), "meminfo_total_kib": int(Path("/proc/meminfo").read_text().split()[1]),
            "sha256": {f: sha256(ROOT / f) for f in src_files},
            "checkpoints": {k: {"path": str((v / "best.pt").relative_to(ROOT)), "sha256": sha256(v / "best.pt")}
                            for k, v in RUNS.items()},
            "archived_val_members": {k: str(v.relative_to(ROOT)) for k, v in ARCHIVED_VAL.items()}}


# configuration -> (FLOP item, parameter source) used in the summary table
TABLE_ROWS = (
    ("single_c4", "Single-EEG, one pass (C4)", "single_full", ("single", "inference_path")),
    ("pa_c3c4_sequential", "Single-EEG x2 (C3, C4) + softmax average, sequential", "pa_batched_two_passes", ("single", "inference_path")),
    ("pa_c3c4_batched", "Single-EEG x2 (C3, C4) + softmax average, batched", "pa_batched_two_passes", ("single", "inference_path")),
    ("dual", "Two-EEG joint (C3+C4)", "dual_full", ("dual", "inference_path")),
    ("single_local_only", "Single-EEG local head only (no BiGRU)", "single_local_only", ("single", "local_head_only_path")),
    ("dual_local_only", "Two-EEG local head only (no BiGRU)", "dual_local_only", ("dual", "local_head_only_path")),
    ("usleep_c4", "U-Sleep pilot, one pass (C4)", "usleep_c4", ("usleep", "inference_path")),
)
SPLIT_ROWS = (("single_encoder_only", "single_encoder"), ("single_context_only", "single_context_classifier"),
              ("dual_encoder_only", "dual_encoder_incl_lead_fusion"), ("dual_context_only", "dual_context_classifier"))


def summarise(static, latency, e2e, prep, nights) -> tuple[dict, str]:
    rows = []
    for config, label, flop_item, (pkind, pkey) in TABLE_ROWS:
        row = {"config": config, "label": label,
               "total_params": static["parameters"][pkind]["total"],
               "inference_params": static["parameters"][pkind][pkey],
               "mflops_per_epoch": static["flops"][flop_item]["mflops_per_epoch"],
               "gflops_per_window": static["flops"][flop_item]["gflops_per_window"]}
        for t in THREAD_SETTINGS:
            r = latency[(config, t)]
            row[f"ms_per_epoch_{t}t"] = r["ms_per_epoch"]["median"]
            row[f"ms_per_epoch_iqr_{t}t"] = r["ms_per_epoch"]["iqr"]
            row[f"ms_per_window_{t}t"] = r["ms_per_window"]["median"]
            row[f"peak_rss_mib_{t}t"] = r["rss_kib"]["peak_vmhwm"] / 1024
            row[f"rss_increment_mib_{t}t"] = (r["rss_kib"]["peak_vmhwm"] - r["rss_kib"]["baseline_after_imports"]) / 1024
        rows.append(row)
    split = []
    for config, flop_item in SPLIT_ROWS:
        row = {"config": config, "mflops_per_epoch": static["flops"][flop_item]["mflops_per_epoch"]}
        for t in THREAD_SETTINGS:
            row[f"ms_per_epoch_{t}t"] = latency[(config, t)]["ms_per_epoch"]["median"]
            row[f"ms_per_window_{t}t"] = latency[(config, t)]["ms_per_window"]["median"]
        split.append(row)
    summary = {"created_at": now(), "script": "src_sol/eeg_deploy_efficiency_20261026.py",
               "protocol_doc": "docs/experiments/deploy_efficiency_20261026.md",
               "table": rows, "encoder_context_split": split,
               "parameters": static["parameters"], "gru_coverage": static["gru_coverage"],
               "flop_convention": static["flop_convention"], "staged_forward_equivalence": static["equivalence"],
               "flops": {k: {kk: vv for kk, vv in v.items() if kk != "per_module"} for k, v in static["flops"].items()},
               "latency": {f"{c}@{t}": {k: v for k, v in r.items() if k != "raw_ms_per_window"}
                           for (c, t), r in latency.items()},
               "end_to_end": {f"{c}@{t}": r for (c, t), r in e2e.items()},
               "preprocessing": prep, "whole_night": nights,
               "test_forward_passes": 0, "gpu_used": False}
    f = lambda v, d=2: f"{v:,.{d}f}"
    md = [f"# deploy_efficiency_20261026", "", f"Generated {summary['created_at']}. CPU FP32, batch = one 200-epoch "
          "window, eval + inference_mode; median over "
          f"{REPEATS} repeats after {WARMUP} warm-up. Per-epoch = per-window / 200.", "",
          "| configuration | total params | inference params | MFLOPs/epoch | ms/epoch 1T | ms/epoch 8T | peak RSS MiB 1T | peak RSS MiB 8T |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['label']} | {r['total_params']:,} | {r['inference_params']:,} | {f(r['mflops_per_epoch'])} | "
                  f"{f(r['ms_per_epoch_1t'], 3)} | {f(r['ms_per_epoch_8t'], 3)} | {f(r['peak_rss_mib_1t'], 0)} | "
                  f"{f(r['peak_rss_mib_8t'], 0)} |")
    md += ["", "## Encoder vs context + classifier", "", "| part | MFLOPs/epoch | ms/window 1T | ms/window 8T |", "|---|---:|---:|---:|"]
    for r in split:
        md.append(f"| {r['config']} | {f(r['mflops_per_epoch'])} | {f(r['ms_per_window_1t'], 1)} | {f(r['ms_per_window_8t'], 1)} |")
    md += ["", "## Whole night (official test window counts; inference only)", "",
           f"Median night {nights['windowed_epochs_official_range']['median']:.0f} windowed epochs "
           f"({nights['npz_epochs']['median']:.0f} stored) / {nights['windows_per_night']['median']:.0f} windows; "
           f"p95 {nights['windowed_epochs_official_range']['p95']:.0f} windowed epochs / "
           f"{nights['windows_per_night']['p95']:.0f} windows.", "",
           "| configuration@threads | median night s | p95 night s |", "|---|---:|---:|"]
    for k, v in nights["seconds_per_night"].items():
        md.append(f"| {k} | {v['median_night']:.2f} | {v['p95_night']:.2f} |")
    md += ["", "## End-to-end on 3 val recordings and sanity vs archived GPU-FP32 val logits", "",
           "| configuration@threads | record | epochs | load s | infer s | total s | max abs logit diff | argmax agreement |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for k, r in summary["end_to_end"].items():
        for rec in r["records"]:
            for member, s in rec["sanity_vs_archived"].items():
                md.append(f"| {k} ({member}) | {rec['record']} | {rec['epochs']} | {rec['seconds']['load_npz']:.3f} | "
                          f"{rec['seconds']['infer_and_average']:.3f} | {rec['seconds']['total']:.3f} | "
                          f"{s['max_abs_logit_diff']:.2e} | {s['argmax_agreement']:.6f} |")
    md += ["", "## Raw-EDF preprocessing (temporary output, compared with frozen NPZ, deleted)", "",
           "| record | lead | read s | resample+filter s | total s | identical x/y/segments |", "|---|---|---:|---:|---:|---|"]
    for r in prep["records"]:
        md.append(f"| {r['record']} | {r['lead']} | {r['seconds']['edf_read_and_pick']:.3f} | "
                  f"{r['seconds']['resample_and_filter']:.3f} | {r['seconds']['total']:.3f} | "
                  f"{all(r['identical_to_frozen_npz'].values())} |")
    md += ["", f"GRU FLOP coverage: {static['gru_coverage']}.", "", f"FLOP convention: {static['flop_convention']}.", ""]
    return summary, "\n".join(md)


def orchestrate(args) -> None:
    os.sched_setaffinity(0, set(ORCHESTRATOR_CORE))
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"{OUT} already has content; move it aside explicitly before re-running")
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (OUT / "environment.json").write_text(json.dumps(environment(), indent=1))
    static = launch("static", 8, raw / "static.json", [])
    latency = {}
    for t in THREAD_SETTINGS:
        for config in LATENCY_CONFIGS:
            latency[(config, t)] = launch("latency", t, raw / f"latency_{config}_{t}t.json", ["--config", config])
    e2e = {}
    for t in THREAD_SETTINGS:
        for config in E2E_CONFIGS:
            e2e[(config, t)] = launch("e2e", t, raw / f"e2e_{config}_{t}t.json", ["--config", config])
    prep = launch("preprocess", 1, raw / "preprocess_1t.json", [])
    nights = night_statistics({k: v for k, v in latency.items() if k[0] in {r[0] for r in TABLE_ROWS}})
    summary, md = summarise(static, latency, e2e, prep, nights)
    env = json.loads((OUT / "environment.json").read_text())
    env["loadavg_at_end"] = os.getloadavg()
    env["finished_at"] = now()
    (OUT / "environment.json").write_text(json.dumps(env, indent=1))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    (OUT / "summary.md").write_text(md)
    print(md)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("run", "static", "latency", "e2e", "preprocess"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.action == "run":
        orchestrate(args)
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise RuntimeError("workers must run with CUDA_VISIBLE_DEVICES='' (CPU only)")
    worker = {"static": worker_static, "latency": worker_latency, "e2e": worker_e2e,
              "preprocess": worker_preprocess}[args.action]
    result = worker(args)
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
