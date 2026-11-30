#!/usr/bin/env python3
"""Dual-lead M-W teacher for the 09-23 follow-up (TODO_9.22 §2.3 "teacher 版"). New file; nothing frozen is modified.

``EEGMultiLeadTeacherWaveToken`` = the D3 ``EEGMultiLeadTeacher`` whose shared per-lead epoch encoder is
replaced by the M-W epoch encoder of ``EEG_AmicusWaveToken`` (centre-aligned waveform tokens added to the
spectral tokens through a zero-initialised Linear).  Waveform tokens are computed per lead with the shared
CNN, exactly as the teacher already encodes each lead separately; the lead gate / lead residual fusion and
everything downstream are unchanged.  Built as ``super().__init__`` first, new parameters last, so every
teacher parameter is drawn from the RNG exactly as in the unmodified teacher, and the zero-initialised
projection makes the model numerically identical to the teacher at step 0.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from eeg_model import EEGMultiLeadTeacher
from eeg_modules_20260922 import EEG_AmicusWaveToken


class EEGMultiLeadTeacherWaveToken(EEGMultiLeadTeacher):
    def __init__(self, wave_token_mode: str = "local", **kwargs: Any) -> None:
        if wave_token_mode not in ("local", "global"):
            raise ValueError(f"wave_token_mode must be 'local' or 'global', got {wave_token_mode!r}")
        if kwargs.get("spectral_slow_wave", False):
            raise ValueError("slow_wave is not supported")
        super().__init__(**kwargs)
        self.wave_token_mode = wave_token_mode
        spectral = self.epoch_encoder.spectral
        model_dim = spectral.position.shape[-1]
        self.wave_token_projection = nn.Linear(model_dim, model_dim, bias=True)
        nn.init.zeros_(self.wave_token_projection.weight)
        nn.init.zeros_(self.wave_token_projection.bias)
        was_training = self.training
        self.eval()
        with torch.no_grad():
            body_len = self.epoch_encoder.waveform.net[:-1](torch.zeros(1, 1, self.expected_samples)).shape[-1]
        self.train(was_training)
        stride = self.expected_samples / body_len
        centres = (torch.arange(spectral.num_patches, dtype=torch.float64) * spectral.hop + spectral.patch_size / 2.0) / stride
        lo = torch.floor(centres).long()
        if int(lo.max()) + 1 > body_len - 1:
            raise ValueError("waveform token centres fall outside the feature map")
        self.register_buffer("wave_token_lo", lo, persistent=False)
        self.register_buffer("wave_token_frac", (centres - lo.double()).float(), persistent=False)

    # identical per-lead encoder to the single-lead M-W (same attribute names -> reuse its implementation)
    _encode = EEG_AmicusWaveToken._encode

    def forward(self, x: torch.Tensor, return_features: bool = False):
        if x.ndim != 4:
            raise ValueError(f"Expected input shape (batch, epochs, leads, samples), got {tuple(x.shape)}")
        batch_size, n_epochs, n_leads, n_samples = x.shape
        if n_leads != self.n_leads:
            raise ValueError(f"Expected {self.n_leads} leads, got {n_leads}")
        if n_samples != self.expected_samples:
            raise ValueError(f"Expected {self.expected_samples} samples per epoch, got {n_samples}")
        lead_features = self._encode(x.reshape(batch_size * n_epochs * n_leads, 1, n_samples)).reshape(
            batch_size, n_epochs, n_leads, -1)
        flattened = lead_features.flatten(start_dim=2)
        lead_weights = torch.softmax(self.lead_gate(flattened), dim=-1)
        weighted = (lead_weights.unsqueeze(-1) * lead_features).sum(dim=2)
        epoch_features = self.lead_norm(weighted + self.lead_residual(flattened))
        context_features = self.context_encoder(epoch_features)
        logits = self.classifier(context_features)
        if not return_features:
            return logits
        return {
            "logits": logits,
            "local_logits": self.local_classifier(epoch_features),
            "contrastive_features": self.contrastive_head(context_features),
            "epoch_features": epoch_features,
            "lead_weights": lead_weights,
        }
