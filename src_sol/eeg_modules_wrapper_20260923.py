#!/usr/bin/env python3
"""(09-23 copy of eeg_modules_wrapper_20260922.py + dual-lead M-W teacher dispatch.)
Process-local wrapper that runs the frozen trainers/evaluator with the TODO_9.22 candidate modules.

Nothing in ``eeg_train.py`` / ``eeg_train_kd.py`` / ``eeg_eval.py`` is modified: the wrapper imports the
module, replaces the ``EEG_Amicus`` / ``EEGMultiLeadTeacher`` *names* it looks up at construction time
with factories for the candidate classes (only when the model YAML carries ``joint_attention`` or
``wave_token_mode``), then calls the frozen ``main()`` with the original CLI.

Usage
  train:  eeg_modules_wrapper_20260923.py train --trainer {train,kd} --config <train yaml> [--resume ...]
  eval:   eeg_modules_wrapper_20260923.py eval  --run-dir <run> [any eeg_eval.py args]
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import yaml

SRC = Path(__file__).resolve().parent
PROJECT_ROOT = SRC.parent
sys.path.insert(0, str(SRC))


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _factories(model_config: dict[str, Any], seed: int) -> dict[str, Any]:
    """Return {name_to_patch: factory} for the candidate implied by the model config."""
    from eeg_modules_20260922 import EEG_AmicusWaveToken, JointTokenDualLeadModel

    if "joint_attention" in model_config:
        return {"EEGMultiLeadTeacher": lambda **kw: JointTokenDualLeadModel(seed=seed, **kw)}
    if "wave_token_mode" in model_config and "n_leads" in model_config:
        from eeg_modules_20260923 import EEGMultiLeadTeacherWaveToken
        return {"EEGMultiLeadTeacher": lambda **kw: EEGMultiLeadTeacherWaveToken(**kw)}
    if "wave_token_mode" in model_config:
        return {"EEG_Amicus": lambda **kw: EEG_AmicusWaveToken(**kw)}
    return {}


def _patch(module_name: str, factories: dict[str, Any]):
    module = importlib.import_module(module_name)
    for name, factory in factories.items():
        if not hasattr(module, name):
            raise AttributeError(f"{module_name} has no symbol {name} to patch")
        setattr(module, name, factory)
    return module


def run_train(argv: list[str]) -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--trainer", choices=("train", "kd"), required=True)
    parser.add_argument("--config", required=True)
    args, passthrough = parser.parse_known_args(argv)
    config = yaml.safe_load(_resolve(args.config).read_text())
    model_config = yaml.safe_load(_resolve(config["model_config"]).read_text())
    factories = _factories(model_config, int(config.get("seed", 42)))
    module_name = "eeg_train" if args.trainer == "train" else "eeg_train_kd"
    module = _patch(module_name, factories)
    print(f"[wrapper] trainer={module_name} patched={sorted(factories)} config={args.config}", flush=True)
    sys.argv = [f"{module_name}.py", "--config", args.config, *passthrough]
    module.main()


def run_eval(argv: list[str]) -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args, _ = parser.parse_known_args(argv)
    run_dir = _resolve(args.run_dir)
    model_config = yaml.safe_load((run_dir / "eeg_model.yaml").read_text())
    train_config = yaml.safe_load((run_dir / "eeg_train.yaml").read_text())
    factories = _factories(model_config, int(train_config.get("seed", 42)))
    module = _patch("eeg_eval", factories)
    print(f"[wrapper] evaluator patched={sorted(factories)} run={run_dir}", flush=True)
    sys.argv = ["eeg_eval.py", *argv]
    module.main()


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "eval"):
        raise SystemExit(__doc__)
    {"train": run_train, "eval": run_eval}[sys.argv[1]](sys.argv[2:])
