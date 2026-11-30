#!/usr/bin/env python3
"""CPU FP32 export of local and final heads from frozen SHHS val/C4 models.

The adapter only concatenates two existing outputs. The unchanged canonical
collect_epoch_outputs averages every overlapping window separately per logit.
There is no optimizer, model change, sample truncation or test inference.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch
import yaml

import eeg_train as training
from eeg_model import load_model_config
from eeg_modules_20260922 import EEG_AmicusWaveToken
from eeg_n2n3_diagnosis_20261020 import digest, dump

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "runs/analysis/official5463_card0_20260928/members"
ARMS = {"constant": "mw_random_lead_globalnorm_seed42", "perrecording": "mw_random_lead_seed42"}


class BothHeads(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.batches = 0
        self.window_epochs = 0
        self.started = time.monotonic()
        self.first_batch_parity = None

    def forward(self, x):
        output = self.model(x, return_features=True)
        if self.first_batch_parity is None:
            plain = self.model(x)
            self.first_batch_parity = torch.equal(plain, output["logits"])
            if not self.first_batch_parity:
                raise AssertionError("return_features changed the original final logits")
        self.batches += 1
        self.window_epochs += x.shape[0] * x.shape[1]
        print(f"batches={self.batches} window_epochs={self.window_epochs} elapsed_s={time.monotonic()-self.started:.1f}", flush=True)
        return torch.cat((output["local_logits"], output["logits"]), dim=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=tuple(ARMS), required=True)
    parser.add_argument("--threads", type=int, default=8, help="CPU thread allocation, recorded; no GPU is used")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/analysis/local_context_val_20261020")
    args = parser.parse_args()
    out = args.output_dir.resolve() / "members" / args.arm
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    source = SOURCES / ARMS[args.arm] / "c4"
    metadata = json.loads((source / "evaluation_metadata.json").read_text())
    if tuple(metadata[k] for k in ("split", "input_mode", "seed", "precision_policy")) != ("val", "c4", 42, "fp32"):
        raise ValueError("Unexpected archived evaluation identity")
    run = Path(metadata["run_dir"])
    config = yaml.safe_load((run / "eeg_train.yaml").read_text())
    model_config = load_model_config(run / "eeg_model.yaml")
    if model_config["wave_token_mode"] != "local" or config["architecture"] != "single":
        raise ValueError("Expected the paper single-EEG WaveToken model")
    source_hashes = {}
    for relative in ("src_sol/eeg_model.py", "src_sol/eeg_modules_20260922.py", "src_sol/eeg_train.py"):
        source_hashes[relative] = digest(ROOT / relative)
        if source_hashes[relative] != metadata["code_snapshot"]["files"][relative]:
            raise ValueError(f"Executable source changed since archived evaluation: {relative}")
    checkpoint = Path(metadata["checkpoint"])
    if digest(checkpoint) != metadata["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    split = training.resolve_path(config["split_csv"])
    if digest(split) != metadata["split_sha256"]:
        raise ValueError("Split hash mismatch")
    if args.arm == "constant":
        import eeg_norm_wrapper_20260929 as norm
        norm.install(config)
    training.set_seed(int(config["seed"]), seed_cuda=False)
    dataset = training.AlternateLeadSplitDataset(
        split_csv=split, split_name="val", cache_size=int(config["cache_size"]),
        alternate_data_dir=ROOT / "data/EEG_shhs_c4", input_mode="c4",
        file_cache_policy=config["file_cache_policy"])
    loader, sampler = training.make_loader(dataset, int(metadata["batch_size"]), 0, int(config["seed"]), False, False)
    model = EEG_AmicusWaveToken(**model_config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    sampler.set_epoch(max(0, int(state.get("best_epoch", 0)) - 1))
    adapter = BothHeads(model)
    provenance = {
        "started_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "command": [sys.executable, *sys.argv], "arm": args.arm, "seed": 42,
        "device": "cpu", "precision": "fp32", "threads": torch.get_num_threads(),
        "batch_size": metadata["batch_size"], "num_workers": 0,
        "split": "val", "input_mode": "c4", "training_started": False, "test_predictions_read": False,
        "checkpoint": str(checkpoint), "checkpoint_sha256": metadata["checkpoint_sha256"],
        "archived_evaluation": str(source), "archive_sha256": digest(source / "epoch_outputs.npz"),
        "archived_metadata_sha256": digest(source / "evaluation_metadata.json"),
        "split_sha256": digest(split), "source_hashes": source_hashes,
        "git_commit": None, "git_note": "SOL has no Git repository; exact source and frozen run hashes retained",
        "export_script_sha256": digest(Path(__file__)), "record_paths": dataset.record_paths,
        "normalization": config.get("normalization", "perrecording"),
        "global_norm": config.get("global_norm"), "auxiliary_loss_weight": config["auxiliary_loss_weight"],
        "label_smoothing": config["label_smoothing"],
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
        "environment": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "aggregation": "canonical FP32 mean of window logits; same coverage and windows for both heads",
    }
    dump(out / "provenance.json", provenance)
    for filename in ("eeg_train.yaml", "eeg_model.yaml"):
        shutil.copyfile(run / filename, out / filename)
    shutil.copyfile(__file__, out / "export_source.py")
    print(f"export {args.arm}: windows={len(dataset)} records={len(dataset.record_paths)} batch={metadata['batch_size']} device=cpu threads={args.threads}", flush=True)
    result = training.collect_epoch_outputs(adapter, loader, dataset, torch.device("cpu"), 10, False)
    arrays = {k: result[k] for k in ("labels", "record_ids", "epoch_indices")}
    arrays.update(local_logits=result["logits"][:, :5], final_logits=result["logits"][:, 5:])
    with np.load(source / "epoch_outputs.npz") as archived:
        for key in ("labels", "record_ids", "epoch_indices"):
            if not np.array_equal(arrays[key], archived[key]):
                raise AssertionError(f"Re-export identity mismatch: {key}")
        delta = arrays["final_logits"] - archived["logits"]
        mismatch = arrays["final_logits"].argmax(1) != archived["logits"].argmax(1)
        provenance["archive_parity"] = {"max_abs_logit_difference": float(np.abs(delta).max()),
            "mean_abs_logit_difference": float(np.abs(delta).mean()),
            "argmax_mismatch_epochs": int(mismatch.sum()), "logits_bitwise_equal": bool(np.array_equal(arrays["final_logits"], archived["logits"])),
            "note": "CPU and archived CUDA FP32 kernels may differ numerically; every prediction discrepancy is retained explicitly"}
        if mismatch.any():
            np.savez_compressed(out / "backend_prediction_discrepancies.npz", **{k: v[mismatch] for k, v in arrays.items()},
                                archived_logits=archived["logits"][mismatch])
    if not all(np.isfinite(arrays[key]).all() for key in ("local_logits", "final_logits")):
        raise FloatingPointError("Nonfinite head logits")
    np.savez_compressed(out / "epoch_outputs.npz", **arrays)
    provenance.update(completed_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                      unique_epochs=len(arrays["labels"]), uncovered_epochs=result["uncovered_epochs"],
                      maximum_window_coverage=result["maximum_window_coverage"],
                      first_batch_return_features_parity=adapter.first_batch_parity,
                      epoch_outputs_sha256=digest(out / "epoch_outputs.npz"))
    dump(out / "provenance.json", provenance)
    print(json.dumps({"arm": args.arm, "epochs": len(arrays["labels"]), "archive_parity": provenance["archive_parity"]}), flush=True)


if __name__ == "__main__":
    main()
