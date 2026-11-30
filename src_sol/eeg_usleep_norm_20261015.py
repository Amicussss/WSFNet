#!/usr/bin/env python3
"""U-Sleep training / evaluation entry point with the input-scaling convention selectable.

Why this file exists
--------------------
The mechanism this paper reports is a property of the *input convention*, not of our
architecture, and the way to show that is to run the same single-variable change on a model
that shares none of our design. U-Sleep is the right second model: a fully convolutional
time-domain network with no spectral branch and no explicit amplitude feature, whose published
preprocessing scales "on a global, per-subject and per-channel basis" -- i.e. its own default
is the convention we find harmful.

`src_sol/eeg_train_usleep.py` is the project's existing U-Sleep trainer and is hash-frozen by
completed queues, so it is read-only here. It has no notion of a normalisation mode. It does,
however, import `EEGSplitDataset` and `AlternateLeadSplitDataset` *from* `eeg_train`
(lines 25-26), binding the same class objects the frozen normalisation wrapper patches methods
on. Installing the wrapper before calling `main()` is therefore sufficient, and this file does
exactly that and nothing else.

As in the other wrappers, the mode is never chosen silently: a config declaring
`global_per_lead` can only run constant scaling, a config with no `normalization` key can only
run the frozen per-recording path, and any other value is an error.

Usage
  eeg_usleep_norm_20261015.py train --config <yaml>  [--resume ...]
  eeg_usleep_norm_20261015.py eval  --run-dir <run>  [any eeg_eval.py argument]
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import yaml

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import eeg_modules_wrapper_20260923 as modules_wrapper  # noqa: E402
import eeg_norm_wrapper_20260929 as norm_wrapper  # noqa: E402

ENTRY_POINT = "src_sol/eeg_usleep_norm_20261015.py"


def install_normalisation(config: dict[str, Any]) -> str:
    mode = config.get("normalization")
    if mode is None:
        print("[usleep-norm] normalization absent: frozen per-recording z-scoring "
              "(U-Sleep's own published convention)", flush=True)
        return "per_recording"
    if mode != norm_wrapper.MODE:
        raise ValueError(f"unsupported normalization {mode!r}; this entry point handles "
                         f"{norm_wrapper.MODE!r} or an absent key")
    norm_wrapper.install(config)
    return str(mode)


def run_train(argv: list[str]) -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args, passthrough = parser.parse_known_args(argv)
    config = yaml.safe_load(modules_wrapper._resolve(args.config).read_text())
    if str(config.get("architecture")) != "usleep":
        raise ValueError(f"this entry point trains U-Sleep only; got "
                         f"architecture={config.get('architecture')!r}")
    mode = install_normalisation(config)
    import eeg_train_usleep
    print(f"[usleep-norm] trainer=eeg_train_usleep normalization={mode} "
          f"train_mode={config.get('train_mode')} config={args.config}", flush=True)
    sys.argv = ["eeg_train_usleep.py", "--config", args.config, *passthrough]
    eeg_train_usleep.main()


def run_eval(argv: list[str]) -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args, _ = parser.parse_known_args(argv)
    run_dir = modules_wrapper._resolve(args.run_dir)
    train_config = yaml.safe_load((run_dir / "eeg_train.yaml").read_text())
    mode = install_normalisation(train_config)
    import eeg_eval
    print(f"[usleep-norm] evaluator normalization={mode} run={run_dir}", flush=True)
    sys.argv = ["eeg_eval.py", *argv]
    eeg_eval.main()


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "eval"):
        raise SystemExit(__doc__)
    {"train": run_train, "eval": run_eval}[sys.argv[1]](sys.argv[2:])


if __name__ == "__main__":
    main()
