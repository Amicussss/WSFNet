#!/usr/bin/env python3
"""Candidate modules for TODO_9.22 (2026-09-22). New file; ``eeg_model.py`` is not modified.

Two drop-in model classes, both subclasses of ``EEG_Amicus`` so that every shared
parameter is drawn from the RNG in exactly the same order as the unmodified model
(``super().__init__`` first, new parameters last, from a local generator):

``JointTokenDualLeadModel``  (TODO_9.22 §2.2, dual-lead track)
    Input ``(batch, epochs, 2, samples)``.  The two leads' 30 spectral tokens are
    concatenated (60 tokens) and pass through the *shared* epoch Transformer.
    ``joint_attention='full'`` (M-J) lets every token attend to every token;
    ``'within_lead'`` (C-J) masks cross-lead attention so the two arms differ only
    by a 60x60 boolean mask.  Waveform vectors and log-RMS are averaged over leads
    (parameter-free).  Only new parameter: ``lead_embedding`` (2 x model_dim).

``EEG_AmicusWaveToken``  (TODO_9.22 §2.3, single-lead track)
    The waveform CNN feature map (96 x 75, stride 40 samples) is linearly
    interpolated at the centres of the 1 s spectral windows, u_i = (100 i + 50) / 40,
    giving 30 centre-aligned waveform tokens.  ``wave_token_mode='local'`` (M-W)
    adds ``P(w_tok[i])`` to spectral token i; ``'global'`` (C-Wg) adds
    ``P(mean_j w_tok[j])`` to every token.  ``P`` is a zero-initialised
    Linear(model_dim, model_dim) (weights and bias), so at step 0 both arms are
    numerically identical to the unmodified model.  The global waveform vector
    path is kept (``mean`` over the 75 positions == the original AdaptiveAvgPool1d(1)).
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from eeg_model import EEG_Amicus

LOCAL_INIT_SEED_OFFSET = 100_000


def _log_power(spectral, x: torch.Tensor) -> torch.Tensor:
    """Byte-identical copy of SpectralPatchEncoder's log-power front end."""
    n_epochs, _, n_samples = x.shape
    if n_samples != spectral.expected_samples:
        raise ValueError(f"Expected {spectral.expected_samples} samples per epoch, got {n_samples}")
    patches = x.reshape(n_epochs, spectral.expected_samples).unfold(-1, spectral.patch_size, spectral.hop)
    windowed = patches.float() * spectral.window
    spectrum = torch.fft.rfft(windowed, dim=-1, norm="ortho")
    power = spectrum.real.square() + spectrum.imag.square()
    return torch.log(power.index_select(-1, spectral.frequency_indices).clamp_min(1e-6))


def _fuse(encoder, waveform: torch.Tensor, spectral: torch.Tensor, log_rms: torch.Tensor) -> torch.Tensor:
    """EpochEncoder's gated fusion, given the two branch vectors and the log-RMS scalar."""
    pair = torch.cat([waveform, spectral], dim=-1)
    gate = encoder.gate(pair)
    fused = gate * waveform + (1.0 - gate) * spectral
    amplitude = encoder.amplitude_projection(log_rms)
    return encoder.norm(fused + encoder.residual(pair) + amplitude)


def _heads(model, epoch_features: torch.Tensor, return_features: bool):
    context_features = model.context_encoder(epoch_features)
    logits = model.classifier(context_features)
    if not return_features:
        return logits
    return {
        "logits": logits,
        "local_logits": model.local_classifier(epoch_features),
        "contrastive_features": model.contrastive_head(context_features),
        "epoch_features": epoch_features,
    }


class JointTokenDualLeadModel(EEG_Amicus):
    """M-J / C-J: joint-token dual-lead epoch encoder (TODO_9.22 §2.2)."""

    def __init__(self, n_leads: int = 2, joint_attention: str = "full", seed: int | None = None, **kwargs: Any) -> None:
        if n_leads != 2:
            raise ValueError(f"JointTokenDualLeadModel requires n_leads=2, got {n_leads}")
        if joint_attention not in ("full", "within_lead"):
            raise ValueError(f"joint_attention must be 'full' or 'within_lead', got {joint_attention!r}")
        if kwargs.get("spectral_slow_wave", False) or kwargs.get("readout_mode") is not None:
            raise ValueError("JointTokenDualLeadModel supports neither slow_wave nor readout modes")
        super().__init__(**kwargs)  # shared layers drawn from the RNG exactly as EEG_Amicus
        self.n_leads = 2
        self.joint_attention = joint_attention
        spectral = self.epoch_encoder.spectral
        model_dim = spectral.position.shape[-1]
        n_tokens = spectral.num_patches
        self.lead_embedding = nn.Parameter(torch.zeros(2, model_dim))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(LOCAL_INIT_SEED_OFFSET + (42 if seed is None else int(seed)))
            nn.init.trunc_normal_(self.lead_embedding, std=0.02)
        lead_of_token = torch.arange(2 * n_tokens) // n_tokens
        mask = lead_of_token[:, None] != lead_of_token[None, :]  # True == attention NOT allowed
        self.register_buffer("cross_lead_mask", mask, persistent=False)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 2, samples) -> (N, model_dim)
        encoder = self.epoch_encoder
        spectral = encoder.spectral
        x_a = x[:, 0:1, :]
        x_b = x[:, 1:2, :]
        waveform = 0.5 * (encoder.waveform(x_a) + encoder.waveform(x_b))
        tokens_a = spectral.patch_projection(_log_power(spectral, x_a).to(dtype=x.dtype))
        tokens_b = spectral.patch_projection(_log_power(spectral, x_b).to(dtype=x.dtype))
        position = spectral.position.to(dtype=tokens_a.dtype)
        embedding = self.lead_embedding.to(dtype=tokens_a.dtype)
        tokens = torch.cat([tokens_a + position + embedding[0], tokens_b + position + embedding[1]], dim=1)
        mask = self.cross_lead_mask if self.joint_attention == "within_lead" else None
        tokens = spectral.encoder(tokens, mask=mask)
        pooled = torch.cat([tokens.mean(dim=1), tokens.amax(dim=1)], dim=-1)
        spectral_vector = spectral.pool(pooled)
        log_rms = torch.log(x.float().square().mean(dim=-1).clamp_min(1e-8)).mean(dim=-1, keepdim=True).to(x.dtype)
        return _fuse(encoder, waveform, spectral_vector, log_rms)

    def forward(self, x: torch.Tensor, return_features: bool = False, return_readout_weights: bool = False):
        if x.ndim != 4:
            raise ValueError(f"Expected input shape (batch, epochs, leads, samples), got {tuple(x.shape)}")
        batch_size, n_epochs, n_leads, n_samples = x.shape
        if n_leads != 2:
            raise ValueError(f"Expected 2 leads, got {n_leads}")
        if n_samples != self.expected_samples:
            raise ValueError(f"Expected {self.expected_samples} samples per epoch, got {n_samples}")
        epoch_features = self._encode(x.reshape(batch_size * n_epochs, 2, n_samples)).reshape(batch_size, n_epochs, -1)
        return _heads(self, epoch_features, return_features)


class EEG_AmicusWaveToken(EEG_Amicus):
    """M-W / C-Wg: centre-aligned waveform tokens added to the spectral tokens (TODO_9.22 §2.3)."""

    def __init__(self, wave_token_mode: str = "local", **kwargs: Any) -> None:
        if wave_token_mode not in ("local", "global"):
            raise ValueError(f"wave_token_mode must be 'local' or 'global', got {wave_token_mode!r}")
        if kwargs.get("spectral_slow_wave", False) or kwargs.get("readout_mode") is not None:
            raise ValueError("EEG_AmicusWaveToken supports neither slow_wave nor readout modes")
        super().__init__(**kwargs)
        self.wave_token_mode = wave_token_mode
        spectral = self.epoch_encoder.spectral
        model_dim = spectral.position.shape[-1]
        self.wave_token_projection = nn.Linear(model_dim, model_dim, bias=True)
        nn.init.zeros_(self.wave_token_projection.weight)
        nn.init.zeros_(self.wave_token_projection.bias)
        # Waveform feature-map geometry: probe the CNN body once, in eval mode so that
        # BatchNorm running statistics are left untouched (shared init must stay identical).
        was_training = self.training
        self.eval()
        with torch.no_grad():
            body_len = self.epoch_encoder.waveform.net[:-1](torch.zeros(1, 1, self.expected_samples)).shape[-1]
        self.train(was_training)
        fs = self.expected_samples // 30 if self.expected_samples % 30 == 0 else None
        stride = self.expected_samples / body_len  # 3000 / 75 = 40 samples per position
        n_tokens = spectral.num_patches
        centres = (torch.arange(n_tokens, dtype=torch.float64) * spectral.hop + spectral.patch_size / 2.0) / stride
        lo = torch.floor(centres).long()
        frac = (centres - lo.double()).float()
        if int(lo.max()) + 1 > body_len - 1:
            raise ValueError("waveform token centres fall outside the feature map")
        self.register_buffer("wave_token_lo", lo, persistent=False)
        self.register_buffer("wave_token_frac", frac, persistent=False)
        self.waveform_body_length = int(body_len)
        self.waveform_stride_samples = float(stride)
        del fs

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        encoder = self.epoch_encoder
        spectral = encoder.spectral
        body = encoder.waveform.net[:-1](x)  # (N, model_dim, 75); the CNN runs exactly once
        waveform = encoder.waveform.norm(body.mean(dim=-1))  # == original AdaptiveAvgPool1d(1) path
        lo = self.wave_token_lo
        frac = self.wave_token_frac.to(dtype=body.dtype)
        wave_tokens = ((1.0 - frac) * body[:, :, lo] + frac * body[:, :, lo + 1]).transpose(1, 2)  # (N, 30, model_dim)
        if self.wave_token_mode == "global":
            wave_tokens = wave_tokens.mean(dim=1, keepdim=True).expand(-1, wave_tokens.shape[1], -1)
        tokens = spectral.patch_projection(_log_power(spectral, x).to(dtype=x.dtype))
        tokens = tokens + spectral.position.to(dtype=tokens.dtype) + self.wave_token_projection(wave_tokens.to(dtype=tokens.dtype))
        tokens = spectral.encoder(tokens)
        pooled = torch.cat([tokens.mean(dim=1), tokens.amax(dim=1)], dim=-1)
        spectral_vector = spectral.pool(pooled)
        log_rms = torch.log(x.float().square().mean(dim=-1).clamp_min(1e-8)).to(x.dtype)
        return _fuse(encoder, waveform, spectral_vector, log_rms)

    def forward(self, x: torch.Tensor, return_features: bool = False, return_readout_weights: bool = False):
        if x.ndim != 3:
            raise ValueError(f"Expected input shape (batch, epochs, samples), got {tuple(x.shape)}")
        batch_size, n_epochs, n_samples = x.shape
        if n_samples != self.expected_samples:
            raise ValueError(f"Expected {self.expected_samples} samples per epoch, got {n_samples}")
        epoch_features = self._encode(x.reshape(batch_size * n_epochs, 1, n_samples)).reshape(batch_size, n_epochs, -1)
        return _heads(self, epoch_features, return_features)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    import yaml
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    base = yaml.safe_load(open(root / "configs" / "eeg_model.yaml"))
    teacher_cfg = yaml.safe_load(open(root / "configs" / "eeg_model_teacher_2lead.yaml"))
    for name, model in (
        ("M-J full", JointTokenDualLeadModel(joint_attention="full", **teacher_cfg)),
        ("C-J within", JointTokenDualLeadModel(joint_attention="within_lead", **teacher_cfg)),
        ("M-W local", EEG_AmicusWaveToken(wave_token_mode="local", **base)),
        ("C-Wg global", EEG_AmicusWaveToken(wave_token_mode="global", **base)),
    ):
        print(f"{name:12s} params={count_parameters(model):,}")
