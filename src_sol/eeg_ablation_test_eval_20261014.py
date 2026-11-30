#!/usr/bin/env python3
"""Official-SHHS1-5463 test entry point for the *module-ablation* arms.

Why this file exists
--------------------
The power extension of `docs/experiments/power_extension_preregistration_20261014.md` needs
the 27 archived ablation checkpoints scored on the 1,639-recording split. Two existing entry
points each supply half of what that needs and neither may be edited (both are hash-frozen by
completed queues):

* `eeg_official5463_test_eval_20261008.py` knows how to score the official test split --
  including the cross-lead C4-A1 row behind `--allow-cross-lead-test` -- but resolves the
  model class through `eeg_modules_wrapper_20260923._factories`, which does not know the
  phase-2 ablation classes.
* `eeg_modules_ablation_20261009.py` knows the ablation classes, but its `run_eval` delegates
  to `eeg_eval.py`, which refuses cross-lead inference outside `--split val`.

So this file composes them. It contains **no scoring logic, no model code and no normalisation
code of its own**: it redirects one function and then calls the 2026-10-08 entry point's
`main()` unchanged. The redirect is a strict superset -- `eeg_modules_ablation_20261009._factories`
delegates to the frozen router whenever the model YAML has no `ablation` key -- so the arms
without a model change (A1, A2, A6, A7, A8) resolve byte-identically to how they resolved on
validation.

Equivalence requirement (enforced by procedure, verified before any test read)
------------------------------------------------------------------------------
`runs/launchers/ablation_power_extension_20261014/pipeline.py prepare` re-exports archived
**validation** members through this entry point and requires the resulting
`epoch_outputs.npz` sha256 to equal the hash recorded in the archived comparison JSONs, for
one arm of each of the four kinds in play (no-`ablation`-key single-lead; `ablation`-key
single-lead under global scaling; `ablation`-key single-lead under per-recording scaling; the
duplicate-lead paired arm). The queue refuses to start otherwise.

Usage
  eeg_ablation_test_eval_20261014.py --run-dir <run> --split test \\
      --allow-development-test --allow-cross-lead-test --inference-lead c4 \\
      --alternate-data-dir data/EEG_shhs_c4 [any eeg_eval.py argument]
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

import eeg_modules_ablation_20261009 as ablation  # noqa: E402
import eeg_modules_wrapper_20260923 as modules_wrapper  # noqa: E402
import eeg_official5463_test_eval_20261008 as test_eval  # noqa: E402

ENTRY_POINT = "src_sol/eeg_ablation_test_eval_20261014.py"

# Captured before the redirect: ``ablation._factories`` falls back to this one for every model
# config without an ``ablation`` key, so assigning ``ablation._factories`` directly onto
# ``modules_wrapper`` would make that fallback call itself.
_FROZEN_FACTORIES = modules_wrapper._factories


def _factories(model_config: dict[str, Any], seed: int) -> dict[str, Any]:
    """Ablation-aware router: phase-2 classes when asked for, the frozen router otherwise."""
    if "ablation" in model_config:
        return ablation._factories(model_config, seed)
    return _FROZEN_FACTORIES(model_config, seed)


def install() -> None:
    """Redirect the frozen test entry point's model router. Idempotent."""
    if modules_wrapper._factories is not _factories:
        modules_wrapper._factories = _factories
    print(f"[power-extension] model router redirected to {ENTRY_POINT} "
          f"(ablation-aware superset of eeg_modules_wrapper_20260923._factories)", flush=True)


def main() -> None:
    install()
    test_eval.main()


if __name__ == "__main__":
    main()
