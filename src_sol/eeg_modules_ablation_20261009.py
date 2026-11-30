#!/usr/bin/env python3
"""Phase-2 module-ablation arms for docs/experiments/module_ablation_preregistration_20261009.md §3.2.

Promised by that protocol (§3.2) and amended by
docs/experiments/module_ablation_amendment_a3_20261010.md.  Nothing frozen is edited: the three arms
are subclasses of ``EEG_AmicusWaveToken`` built with ``super().__init__`` first, so every parameter
the arm shares with the reference model is drawn from the RNG in exactly the same order, and a
measured difference cannot come from a reshuffled initialisation.

Each arm removes exactly one thing, and it does so by **swapping one submodule**, never by copying a
forward method.  That matters: ``_encode`` and ``TemporalContextEncoder.forward`` stay the frozen
implementations, so an arm cannot silently drift from the reference in some second respect.

  ``no_amplitude``        (A3)  replaces ``epoch_encoder.amplitude_projection`` with a parameter-free
                                module that returns exact zeros, so phi(a_e) of eq. (3) cannot reach
                                the fused representation.  -192 parameters.
  ``ungated_fusion``      (A4)  replaces the input-dependent gate ``epoch_encoder.gate`` with a
                                *learned but input-independent* per-dimension gate, sigmoid(w) with
                                w initialised to zero -- so the mixture starts at exactly 0.5/0.5 and
                                stays free to move, but can no longer depend on the epoch.
                                -18,432 parameters.  (Amendment A3: the protocol's first draft said
                                "fixed 0.5 mixture", which would have confounded "input-dependent"
                                with "learned at all", and mis-stated the delta as -9,312.)
  ``no_local_residual``   (A5)  replaces ``context_encoder.local_projection`` with the same
                                parameter-free zero module, removing the W_loc h_e term of eq. (4).
                                -18,624 parameters.

Model dispatch mirrors ``eeg_modules_wrapper_20260923``: this file is both the model source and a
process-local wrapper.  When the training YAML also carries ``normalization: global_per_lead`` the
dataset patch of ``eeg_norm_wrapper_20260929`` is installed as well, so an arm can be run under either
input convention -- A3 is pre-registered under both (A3 global, A3b per-recording).

Usage
  train:  eeg_modules_ablation_20261009.py train --trainer {train,kd} --config <train yaml> [--resume ...]
  eval:   eeg_modules_ablation_20261009.py eval  --run-dir <run> [any eeg_eval.py args]
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn

SRC = Path(__file__).resolve().parent
PROJECT_ROOT = SRC.parent
sys.path.insert(0, str(SRC))

import eeg_modules_wrapper_20260923 as modules_wrapper  # noqa: E402
import eeg_norm_wrapper_20260929 as norm_wrapper  # noqa: E402
from eeg_modules_20260922 import EEG_AmicusWaveToken  # noqa: E402

ABLATIONS = ('no_amplitude', 'ungated_fusion', 'no_local_residual')

# expected parameter delta against the reference single-lead M-W model (521,044 parameters);
# asserted by the phase-2 CPU acceptance script before any GPU time is spent
EXPECTED_DELTA = {'no_amplitude': -192, 'ungated_fusion': -18432, 'no_local_residual': -18624}


class ZeroProjection(nn.Module):
    """Parameter-free stand-in for a Linear projection: returns exact zeros.

    Used where an ablation must delete an additive term without touching the frozen forward method
    that adds it.  ``out_features`` is kept as an attribute so the shape contract is explicit and the
    acceptance script can read it.
    """

    def __init__(self, out_features: int) -> None:
        super().__init__()
        self.out_features = int(out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.new_zeros(*x.shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return f'out_features={self.out_features}, parameters=0'


class InputIndependentGate(nn.Module):
    """Learned per-dimension mixing weight that does not depend on the epoch.

    Replaces ``Sequential(Linear(2d, d), Sigmoid())``.  The logit vector is initialised to zero, so at
    initialisation the gate is exactly 0.5 in every dimension and the fusion of eq. (3) starts as an
    equal mixture of the two branches.  It remains learnable, which is what separates "the weighting
    must depend on the input" from "the weighting must be learned at all".
    """

    def __init__(self, out_features: int) -> None:
        super().__init__()
        self.out_features = int(out_features)
        # zero init consumes no RNG draw, so the shared-parameter initialisation of the reference
        # model is bit-identical in this arm
        self.logit = nn.Parameter(torch.zeros(self.out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.logit).to(dtype=x.dtype, device=x.device)
        return gate.expand(*x.shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return f'out_features={self.out_features}, input_independent=True'


class EEG_AmicusWaveTokenAblation(EEG_AmicusWaveToken):
    """Reference single-lead M-W model with exactly one module removed or de-conditioned."""

    def __init__(self, ablation: str, **kwargs: Any) -> None:
        if ablation not in ABLATIONS:
            raise ValueError(f'ablation must be one of {ABLATIONS}, got {ablation!r}')
        # built first and in full, so every shared parameter is drawn in the reference's RNG order
        super().__init__(**kwargs)
        self.ablation = ablation
        encoder = self.epoch_encoder
        model_dim = encoder.norm.normalized_shape[0]
        if ablation == 'no_amplitude':
            # phi(a_e) in eq. (3) becomes identically zero; the frozen _fuse still adds the term
            encoder.amplitude_projection = ZeroProjection(model_dim)
        elif ablation == 'ungated_fusion':
            encoder.gate = InputIndependentGate(model_dim)
        else:  # no_local_residual
            context = self.context_encoder
            context.local_projection = ZeroProjection(context.out_dim)

    def amplitude_is_severed(self) -> bool:
        """True when no parameterised path carries the log-mean-square scalar into the fusion."""
        projection = self.epoch_encoder.amplitude_projection
        return isinstance(projection, ZeroProjection) and not list(projection.parameters())


def _factories(model_config: dict[str, Any], seed: int) -> dict[str, Any]:
    """Route on the model YAML's ``ablation`` key; otherwise defer to the frozen 09-23 routing."""
    if 'ablation' not in model_config:
        return modules_wrapper._factories(model_config, seed)
    if 'n_leads' in model_config:
        raise ValueError('phase-2 ablation arms are single-lead only (protocol §3.2)')
    if 'wave_token_mode' not in model_config:
        raise ValueError('ablation arms subclass the M-W model, so wave_token_mode must be present')

    def build(**kwargs: Any):
        kwargs = dict(kwargs)
        ablation = kwargs.pop('ablation')
        return EEG_AmicusWaveTokenAblation(ablation=ablation, **kwargs)

    return {'EEG_Amicus': build}


def _install_normalisation(config: dict[str, Any]) -> str:
    """Install the frozen global-scaling dataset patch only when the arm asks for it.

    A3 runs under ``global_per_lead`` and A3b under the per-recording baseline, so this entry point
    must support both -- but it must never choose silently: the mode it installed is printed, and an
    unrecognised value is an error rather than a fallback to the baseline.
    """
    mode = config.get('normalization')
    if mode is None:
        print('[ablation-wrapper] normalization absent: per-recording z-scoring (baseline convention)',
              flush=True)
        return 'per_recording'
    if mode != norm_wrapper.MODE:
        raise ValueError(f'unsupported normalization {mode!r}; this entry point handles '
                         f'{norm_wrapper.MODE!r} or an absent key')
    norm_wrapper.install(config)
    return mode


def run_train(argv: list[str]) -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--trainer', choices=('train', 'kd'), required=True)
    parser.add_argument('--config', required=True)
    args, passthrough = parser.parse_known_args(argv)
    config = yaml.safe_load(modules_wrapper._resolve(args.config).read_text())
    model_config = yaml.safe_load(modules_wrapper._resolve(config['model_config']).read_text())
    mode = _install_normalisation(config)
    factories = _factories(model_config, int(config.get('seed', 42)))
    module_name = 'eeg_train' if args.trainer == 'train' else 'eeg_train_kd'
    module = modules_wrapper._patch(module_name, factories)
    print(f"[ablation-wrapper] trainer={module_name} ablation={model_config.get('ablation')} "
          f'normalization={mode} patched={sorted(factories)} config={args.config}', flush=True)
    sys.argv = [f'{module_name}.py', '--config', args.config, *passthrough]
    module.main()


def run_eval(argv: list[str]) -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    args, _ = parser.parse_known_args(argv)
    run_dir = modules_wrapper._resolve(args.run_dir)
    model_config = yaml.safe_load((run_dir / 'eeg_model.yaml').read_text())
    train_config = yaml.safe_load((run_dir / 'eeg_train.yaml').read_text())
    mode = _install_normalisation(train_config)
    factories = _factories(model_config, int(train_config.get('seed', 42)))
    module = modules_wrapper._patch('eeg_eval', factories)
    print(f"[ablation-wrapper] evaluator ablation={model_config.get('ablation')} "
          f'normalization={mode} patched={sorted(factories)} run={run_dir}', flush=True)
    sys.argv = ['eeg_eval.py', *argv]
    module.main()


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in ('train', 'eval'):
        raise SystemExit(__doc__)
    {'train': run_train, 'eval': run_eval}[sys.argv[1]](sys.argv[2:])
