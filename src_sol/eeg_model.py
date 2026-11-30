#!/usr/bin/env python3
"""EEG_Amicus: efficient temporal-spectral sleep staging from single-channel EEG."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn


class SeparableConvBlock(nn.Module):
    """Depthwise temporal filtering followed by pointwise channel mixing."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels,
                in_channels,
                kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                groups=in_channels,
                bias=False,
            ),
            nn.Conv1d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.residual = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x)
        out = self.block(x)
        if residual.shape[-1] != out.shape[-1]:
            residual = residual[..., : out.shape[-1]]
        return out + residual


class WaveformEncoder(nn.Module):
    """Efficient raw-waveform branch for morphology and amplitude cues."""

    def __init__(self, model_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=31, stride=5, padding=15, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            SeparableConvBlock(32, 48, kernel_size=15, stride=2, dropout=dropout),
            SeparableConvBlock(48, 64, kernel_size=11, stride=2, dropout=dropout),
            SeparableConvBlock(64, model_dim, kernel_size=9, stride=2, dropout=dropout),
            nn.AdaptiveAvgPool1d(1),
        )
        self.norm = nn.LayerNorm(model_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.net(x).squeeze(-1))


class SpectralPatchEncoder(nn.Module):
    """Encode a 30 s epoch as an ordered sequence of short-time PSD patches.

    ``patch_seconds``/``hop_seconds`` set the STFT window and stride. The
    defaults (1 s / 1 s) reproduce the original non-overlapping one-second
    patches exactly. A 2 s window with a 1 s hop (T2) doubles the FFT length
    so the real frequency grid resolves 0.5 Hz bins, at the cost of one fewer
    token (``(30-2)/1 + 1 = 29``). ``model_dim`` and the transformer are
    untouched — only the per-patch feature dimension and token count change.
    """

    def __init__(
        self,
        fs: int,
        epoch_seconds: int,
        model_dim: int,
        fmin: float,
        fmax: float,
        num_heads: int,
        num_layers: int,
        dropout: float,
        patch_seconds: int = 1,
        hop_seconds: int = 1,
        slow_wave: bool = False,
        slow_patch_seconds: int = 4,
        slow_hop_seconds: int = 4,
        slow_fmin: float = 0.5,
        slow_fmax: float = 4.0,
        slow_dim: int = 64,
    ) -> None:
        super().__init__()
        self.expected_samples = fs * epoch_seconds
        self.patch_size = fs * patch_seconds
        self.hop = fs * hop_seconds
        if self.patch_size > self.expected_samples:
            raise ValueError(
                f"patch_size {self.patch_size} exceeds epoch samples {self.expected_samples}"
            )
        self.num_patches = (self.expected_samples - self.patch_size) // self.hop + 1

        frequencies = torch.fft.rfftfreq(self.patch_size, d=1.0 / fs)
        frequency_indices = torch.where((frequencies >= fmin) & (frequencies <= fmax))[0]
        self.register_buffer("frequency_indices", frequency_indices, persistent=True)
        self.register_buffer("window", torch.hann_window(self.patch_size), persistent=True)

        n_frequencies = int(frequency_indices.numel())
        self.patch_projection = nn.Sequential(
            nn.LayerNorm(n_frequencies),
            nn.Linear(n_frequencies, model_dim),
            nn.GELU(),
        )
        self.position = nn.Parameter(torch.zeros(1, self.num_patches, model_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=model_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )

        # B3: optional parallel slow-wave (delta) branch. A longer STFT window
        # (default 4 s) resolves the sub-1 Hz slow-wave grid that the 1 s main
        # path cannot see, restricted to the delta band and pooled to a single
        # token. It is *concatenated* to the main pooled vector — the 1 s path is
        # left byte-identical — to attack N3 spectral separability without moving
        # the operating point of the primary spectral representation.
        self.slow_wave = slow_wave
        pool_in = model_dim * 2
        if slow_wave:
            self.slow_patch_size = fs * slow_patch_seconds
            self.slow_hop = fs * slow_hop_seconds
            if self.slow_patch_size > self.expected_samples:
                raise ValueError(
                    f"slow_patch_size {self.slow_patch_size} exceeds epoch samples "
                    f"{self.expected_samples}"
                )
            self.num_slow_patches = (
                self.expected_samples - self.slow_patch_size
            ) // self.slow_hop + 1
            slow_frequencies = torch.fft.rfftfreq(self.slow_patch_size, d=1.0 / fs)
            slow_frequency_indices = torch.where(
                (slow_frequencies >= slow_fmin) & (slow_frequencies <= slow_fmax)
            )[0]
            self.register_buffer(
                "slow_frequency_indices", slow_frequency_indices, persistent=True
            )
            self.register_buffer(
                "slow_window", torch.hann_window(self.slow_patch_size), persistent=True
            )
            n_slow_frequencies = int(slow_frequency_indices.numel())
            self.slow_projection = nn.Sequential(
                nn.LayerNorm(n_slow_frequencies),
                nn.Linear(n_slow_frequencies, slow_dim),
                nn.GELU(),
            )
            pool_in += slow_dim

        self.pool = nn.Sequential(
            nn.Linear(pool_in, model_dim),
            nn.GELU(),
            nn.LayerNorm(model_dim),
        )
        nn.init.trunc_normal_(self.position, std=0.02)

    def forward(
        self, x: torch.Tensor, return_tokens: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        n_epochs, _, n_samples = x.shape
        if n_samples != self.expected_samples:
            raise ValueError(
                f"Expected {self.expected_samples} samples per epoch, got {n_samples}"
            )

        # unfold to (n_epochs, num_patches, patch_size); with hop==patch_size
        # this equals the original non-overlapping reshape, with hop<patch_size
        # it yields overlapping short-time windows.
        patches = x.reshape(n_epochs, self.expected_samples).unfold(
            -1, self.patch_size, self.hop
        )
        # CUDA FFT requires float32 for the 3000-point input when AMP is active.
        windowed = patches.float() * self.window
        spectrum = torch.fft.rfft(windowed, dim=-1, norm="ortho")
        power = spectrum.real.square() + spectrum.imag.square()
        log_power = torch.log(power.index_select(-1, self.frequency_indices).clamp_min(1e-6))

        tokens = self.patch_projection(log_power.to(dtype=x.dtype))
        tokens = self.encoder(tokens + self.position.to(dtype=tokens.dtype))
        pooled = torch.cat([tokens.mean(dim=1), tokens.amax(dim=1)], dim=-1)
        if self.slow_wave:
            slow_patches = x.reshape(n_epochs, self.expected_samples).unfold(
                -1, self.slow_patch_size, self.slow_hop
            )
            slow_windowed = slow_patches.float() * self.slow_window
            slow_spectrum = torch.fft.rfft(slow_windowed, dim=-1, norm="ortho")
            slow_power = slow_spectrum.real.square() + slow_spectrum.imag.square()
            slow_log_power = torch.log(
                slow_power.index_select(-1, self.slow_frequency_indices).clamp_min(1e-6)
            )
            slow_tokens = self.slow_projection(slow_log_power.to(dtype=x.dtype))
            pooled = torch.cat([pooled, slow_tokens.mean(dim=1)], dim=-1)
        projected = self.pool(pooled)
        if return_tokens:
            # ``tokens`` is the post-Transformer intra-epoch sequence that the
            # fixed mean/max pooling above collapses; the readout re-reads it.
            return projected, tokens
        return projected


class EpochEncoder(nn.Module):
    """Fuse complementary waveform and ordered spectral representations."""

    def __init__(
        self,
        fs: int,
        epoch_seconds: int,
        model_dim: int,
        spectral_fmin: float,
        spectral_fmax: float,
        spectral_heads: int,
        spectral_layers: int,
        dropout: float,
        spectral_patch_seconds: int = 1,
        spectral_hop_seconds: int = 1,
        spectral_slow_wave: bool = False,
        spectral_slow_patch_seconds: int = 4,
        spectral_slow_hop_seconds: int = 4,
        spectral_slow_fmin: float = 0.5,
        spectral_slow_fmax: float = 4.0,
        spectral_slow_dim: int = 64,
    ) -> None:
        super().__init__()
        self.waveform = WaveformEncoder(model_dim=model_dim, dropout=dropout)
        self.spectral = SpectralPatchEncoder(
            fs=fs,
            epoch_seconds=epoch_seconds,
            model_dim=model_dim,
            fmin=spectral_fmin,
            fmax=spectral_fmax,
            num_heads=spectral_heads,
            num_layers=spectral_layers,
            dropout=dropout,
            patch_seconds=spectral_patch_seconds,
            hop_seconds=spectral_hop_seconds,
            slow_wave=spectral_slow_wave,
            slow_patch_seconds=spectral_slow_patch_seconds,
            slow_hop_seconds=spectral_slow_hop_seconds,
            slow_fmin=spectral_slow_fmin,
            slow_fmax=spectral_slow_fmax,
            slow_dim=spectral_slow_dim,
        )
        self.gate = nn.Sequential(nn.Linear(model_dim * 2, model_dim), nn.Sigmoid())
        self.residual = nn.Linear(model_dim * 2, model_dim)
        self.amplitude_projection = nn.Sequential(
            nn.Linear(1, model_dim),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(model_dim)

    def forward(
        self, x: torch.Tensor, return_tokens: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        waveform = self.waveform(x)
        if return_tokens:
            spectral, tokens = self.spectral(x, return_tokens=True)
        else:
            spectral = self.spectral(x)
        pair = torch.cat([waveform, spectral], dim=-1)
        gate = self.gate(pair)
        fused = gate * waveform + (1.0 - gate) * spectral
        log_rms = torch.log(x.float().square().mean(dim=-1).clamp_min(1e-8)).to(x.dtype)
        amplitude = self.amplitude_projection(log_rms)
        fused = self.norm(fused + self.residual(pair) + amplitude)
        if return_tokens:
            return fused, tokens
        return fused


class TemporalConvBlock(nn.Module):
    """Two padded 1-D convolutions over the epoch axis (U-Net stage body)."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
        )
        self.residual = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, 1, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x) + self.residual(x)


class TemporalUNet(nn.Module):
    """Symmetric temporal U-Net over the epoch sequence.

    Drop-in replacement for the BiGRU: consumes ``(batch, epochs, model_dim)``
    and returns ``(batch, epochs, out_dim)``. Down/up-sampling happens along the
    epoch axis with skip connections, so each output epoch integrates a
    multi-scale temporal receptive field (minutes of context at the bottleneck)
    rather than the GRU's causal-recurrent accumulation. Encoder-only variant of
    B1 — no transition BCE, experts, or extra prediction paths.
    """

    def __init__(
        self,
        model_dim: int,
        base_channels: int,
        depth: int,
        out_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.depth = depth
        self.stem = TemporalConvBlock(model_dim, base_channels, dropout)

        channels = [base_channels * (2**level) for level in range(depth + 1)]
        self.down_blocks = nn.ModuleList(
            TemporalConvBlock(channels[level], channels[level + 1], dropout)
            for level in range(depth)
        )
        self.pool = nn.MaxPool1d(kernel_size=2, ceil_mode=True)

        self.up_samples = nn.ModuleList(
            nn.ConvTranspose1d(channels[level + 1], channels[level], kernel_size=2, stride=2)
            for level in reversed(range(depth))
        )
        self.up_blocks = nn.ModuleList(
            TemporalConvBlock(channels[level] * 2, channels[level], dropout)
            for level in reversed(range(depth))
        )
        self.head = nn.Conv1d(base_channels, out_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, epochs, model_dim) -> (batch, model_dim, epochs)
        h = self.stem(x.transpose(1, 2))
        skips: list[torch.Tensor] = []
        for block in self.down_blocks:
            skips.append(h)
            h = block(self.pool(h))
        for up_sample, up_block, skip in zip(self.up_samples, self.up_blocks, reversed(skips)):
            h = up_sample(h)
            if h.shape[-1] != skip.shape[-1]:
                # ceil-mode pooling can leave an off-by-one length; align to skip.
                h = h[..., : skip.shape[-1]]
            h = up_block(torch.cat([h, skip], dim=1))
        return self.head(h).transpose(1, 2)


class S4DKernel(nn.Module):
    """Diagonal state-space kernel (S4D), clean-room from the published algorithm.

    Reference (algorithm only, no code reused): Gu, Gupta, Goel & Re,
    "On the Parameterization and Initialization of Diagonal State Space
    Models", NeurIPS 2022. Each of ``d_model`` channels owns an independent
    diagonal SSM of state size ``d_state`` with complex poles. The convolution
    kernel ``K[t] = 2 * Re( sum_n C_n (exp(dt*A_n)-1)/A_n * exp(dt*A_n)^t )``
    is materialized over length ``L`` via a Vandermonde product. S4D-Lin
    initialization ``A_n = -1/2 + i*pi*n`` needs no Cauchy/CUDA extension —
    the diagonal form is plain PyTorch.
    """

    def __init__(self, d_model: int, d_state: int, dt_min: float = 1e-3, dt_max: float = 0.1) -> None:
        super().__init__()
        half = d_state // 2  # conjugate-symmetric: store half the poles, take 2*Re
        # per-channel log timestep, log-uniform in [dt_min, dt_max]
        log_dt = torch.rand(d_model) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        # complex output projection C (real/imag stored separately for real-param optim)
        c = torch.randn(d_model, half, dtype=torch.cfloat)
        # S4D-Lin pole init: real part -1/2, imag part pi * n
        log_a_real = torch.log(0.5 * torch.ones(d_model, half))
        a_imag = math.pi * torch.arange(half).float().expand(d_model, half).contiguous()

        self.log_dt = nn.Parameter(log_dt)
        self.c_real = nn.Parameter(c.real.contiguous())
        self.c_imag = nn.Parameter(c.imag.contiguous())
        self.log_a_real = nn.Parameter(log_a_real)
        self.a_imag = nn.Parameter(a_imag)

    def forward(self, length: int) -> torch.Tensor:
        # Compute everything in float32/complex64; kernel is cast back by caller.
        dt = torch.exp(self.log_dt)                                  # (H)
        c = torch.complex(self.c_real.float(), self.c_imag.float())  # (H, N)
        a = -torch.exp(self.log_a_real.float()) + 1j * self.a_imag.float()  # (H, N)

        dt_a = a * dt.unsqueeze(-1)                                  # (H, N)
        positions = torch.arange(length, device=a.device)           # (L)
        # Vandermonde: exp(dt_a)^t for t=0..L-1  -> (H, N, L)
        vandermonde = torch.exp(dt_a.unsqueeze(-1) * positions)
        c_tilde = c * (torch.exp(dt_a) - 1.0) / a                    # (H, N)
        kernel = 2.0 * torch.einsum("hn,hnl->hl", c_tilde, vandermonde).real
        return kernel                                               # (H, L)


class S4DLayer(nn.Module):
    """Single S4D block: diagonal SSM conv + GLU mixing, pre-norm residual.

    Consumes/returns ``(batch, length, d_model)``. The causal SSM convolution
    is done via FFT; a reversed pass makes it bidirectional so each epoch sees
    full past+future context (sleep staging is offline), matching the BiGRU it
    replaces. ``D`` is the SSM skip (feed-through) term.
    """

    def __init__(self, d_model: int, d_state: int, dropout: float, bidirectional: bool = True) -> None:
        super().__init__()
        self.bidirectional = bidirectional
        self.norm = nn.LayerNorm(d_model)
        n_directions = 2 if bidirectional else 1
        self.kernels = nn.ModuleList(S4DKernel(d_model, d_state) for _ in range(n_directions))
        self.skip = nn.Parameter(torch.randn(d_model))
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        # GLU output projection (channel mixing after the per-channel SSM).
        self.out_projection = nn.Sequential(
            nn.Conv1d(d_model, 2 * d_model, kernel_size=1),
            nn.GLU(dim=-2),
        )

    def _ssm_conv(self, u: torch.Tensor) -> torch.Tensor:
        # u: (B, H, L) real. FFT convolution with per-direction causal kernels.
        length = u.shape[-1]
        forward_kernel = self.kernels[0](length).to(u.dtype)         # (H, L)
        if self.bidirectional:
            backward_kernel = self.kernels[1](length).to(u.dtype)
            # Sum of a causal (forward) and anti-causal (backward) convolution.
            n_fft = 2 * length
            u_f = torch.fft.rfft(u.float(), n=n_fft)
            kf = torch.fft.rfft(forward_kernel.float(), n=n_fft)
            kb = torch.fft.rfft(backward_kernel.float(), n=n_fft)
            forward = torch.fft.irfft(u_f * kf, n=n_fft)[..., :length]
            backward = torch.fft.irfft(u_f * kb, n=n_fft)[..., :length].flip(-1)
            return (forward + backward).to(u.dtype)
        n_fft = 2 * length
        u_f = torch.fft.rfft(u.float(), n=n_fft)
        kf = torch.fft.rfft(forward_kernel.float(), n=n_fft)
        return torch.fft.irfft(u_f * kf, n=n_fft)[..., :length].to(u.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        u = x.transpose(1, 2)                                        # (B, H, L)
        y = self._ssm_conv(u)
        y = y + u * self.skip.unsqueeze(-1)                          # feed-through D
        y = self.dropout(self.activation(y))
        y = self.out_projection(y).transpose(1, 2)                  # (B, L, H)
        return residual + y


class S4DContext(nn.Module):
    """Stack of bidirectional S4D layers over the epoch sequence.

    Drop-in replacement for the BiGRU: consumes ``(batch, epochs, model_dim)``
    and returns ``(batch, epochs, out_dim)``. Diagonal state-space layers model
    long-range temporal structure at full resolution (no down/up-sampling), so
    unlike the U-Net there is no pooling to blur phase boundaries. Encoder-only
    variant of B2 — no transition BCE, experts, or extra prediction paths.
    """

    def __init__(
        self,
        model_dim: int,
        out_dim: int,
        d_state: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(model_dim, out_dim)
        self.layers = nn.ModuleList(
            S4DLayer(out_dim, d_state, dropout, bidirectional=True) for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_projection(x)
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)


class TemporalContextEncoder(nn.Module):
    """Context modeling across consecutive 30 s epochs (BiGRU / U-Net / S4D)."""

    def __init__(
        self,
        model_dim: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        encoder_type: str = "gru",
        unet_base_channels: int = 64,
        unet_depth: int = 3,
        s4_state: int = 64,
        s4_layers: int = 2,
    ) -> None:
        super().__init__()
        self.encoder_type = encoder_type
        self.out_dim = hidden_size * 2
        if encoder_type == "gru":
            self.gru = nn.GRU(
                input_size=model_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                bidirectional=True,
                batch_first=True,
            )
        elif encoder_type == "unet":
            self.unet = TemporalUNet(
                model_dim=model_dim,
                base_channels=unet_base_channels,
                depth=unet_depth,
                out_dim=self.out_dim,
                dropout=dropout,
            )
        elif encoder_type == "s4":
            self.s4 = S4DContext(
                model_dim=model_dim,
                out_dim=self.out_dim,
                d_state=s4_state,
                num_layers=s4_layers,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown temporal encoder_type: {encoder_type!r}")
        self.local_projection = nn.Linear(model_dim, self.out_dim)
        self.norm = nn.LayerNorm(self.out_dim)

    def forward(
        self, x: torch.Tensor, return_plain_context: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.encoder_type == "gru":
            context, _ = self.gru(x)
        elif self.encoder_type == "unet":
            context = self.unet(x)
        else:
            context = self.s4(x)
        fused = self.norm(context + self.local_projection(x))
        if return_plain_context:
            # Same LayerNorm, but without the explicit local_projection(e_t)
            # residual.  Used by the R5 arm to remove the additive e_t term
            # that h_t otherwise carries; the GRU itself has still seen e_t,
            # so this is a partial control, NOT a leave-one-out query.
            return fused, self.norm(context)
        return fused


READOUT_MODES = (
    "capacity",
    "static",
    "content",
    "context",
    "context_no_local",
    "cahan",
)


class ContextGuidedReadout(nn.Module):
    """Second, query-conditioned reading of the preserved intra-epoch tokens.

    The baseline collapses the 30 intra-epoch spectral tokens with a fixed
    mean/max pooling before any cross-epoch modelling happens.  This module
    keeps those tokens and reads them a second time, after the epoch has
    already taken part in the BiGRU, using a query whose source is the
    experimental variable:

    ``capacity``          no token access at all; ``alpha * MLP(h_t)``.  Isolates
                          the effect of simply adding parameters.
    ``static``            a single learned query vector shared by every epoch.
                          Reproduces the attention pooling of SeqSleepNet /
                          XSleepNet / SleepTransformer / FlexSleepTransformer.
    ``content``           query from ``local_projection(e_t)``: current-epoch
                          content only.
    ``context``           query from ``h_t``: the candidate method.
    ``context_no_local``  query from ``norm(context_t)``, i.e. ``h_t`` without
                          its explicit ``local_projection(e_t)`` residual.
    ``cahan``             additive scoring ``u^T tanh(W_s z_i + W_c h_t)``,
                          after Remy et al. (2019); the closest generic prior art.

    All modes are gated by a learnable scalar ``alpha`` initialised to zero, so
    every arm is bit-identical to the unmodified model at step 0 while
    ``alpha`` itself still receives a non-zero gradient on the first backward
    pass.  ``alpha`` and ``W_o`` must never both be zero-initialised: their
    gradients would be mutually locked and the branch would stay frozen.
    """

    def __init__(
        self,
        mode: str,
        token_dim: int,
        context_dim: int,
        readout_dim: int = 96,
        num_heads: int = 4,
        dropout: float = 0.15,
        capacity_hidden: int = 144,
    ) -> None:
        super().__init__()
        if mode not in READOUT_MODES:
            raise ValueError(f"readout mode must be one of {READOUT_MODES}, got {mode!r}")
        if mode != "cahan" and readout_dim % num_heads != 0:
            raise ValueError(
                f"readout_dim {readout_dim} must be divisible by num_heads {num_heads}"
            )
        self.mode = mode
        self.readout_dim = readout_dim
        self.num_heads = num_heads
        self.head_dim = readout_dim // num_heads
        self.dropout = nn.Dropout(dropout)
        # Learnable residual gate, zero-initialised (ReZero-style).
        self.alpha = nn.Parameter(torch.zeros(()))

        if mode == "capacity":
            self.mlp = nn.Sequential(
                nn.Linear(context_dim, capacity_hidden),
                nn.GELU(),
                nn.Linear(capacity_hidden, context_dim),
            )
            return

        self.output_projection = nn.Linear(readout_dim, context_dim)
        if mode == "cahan":
            self.token_score = nn.Linear(token_dim, readout_dim)
            self.context_score = nn.Linear(context_dim, readout_dim)
            self.score_vector = nn.Parameter(torch.zeros(readout_dim))
            nn.init.normal_(self.score_vector, std=readout_dim**-0.5)
            self.value_projection = nn.Linear(token_dim, readout_dim)
            return

        if mode == "static":
            self.static_query = nn.Parameter(torch.zeros(context_dim))
            nn.init.normal_(self.static_query, std=context_dim**-0.5)
        self.query_projection = nn.Linear(context_dim, readout_dim)
        self.key_projection = nn.Linear(token_dim, readout_dim)
        self.value_projection = nn.Linear(token_dim, readout_dim)

    def query_source(
        self,
        context: torch.Tensor,
        plain_context: torch.Tensor | None,
        local: torch.Tensor,
    ) -> torch.Tensor:
        """Pick the arm's query input; all sources share one dimensionality."""
        if self.mode == "static":
            return self.static_query.to(dtype=context.dtype).expand_as(context)
        if self.mode == "content":
            return local
        if self.mode == "context_no_local":
            if plain_context is None:
                raise ValueError("context_no_local readout requires plain_context")
            return plain_context
        return context

    def forward(
        self,
        context: torch.Tensor,
        tokens: torch.Tensor | None = None,
        plain_context: torch.Tensor | None = None,
        local: torch.Tensor | None = None,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "capacity":
            refined = context + self.alpha * self.dropout(self.mlp(context))
            if return_weights:
                raise ValueError("capacity readout has no attention weights")
            return refined

        if tokens is None:
            raise ValueError(f"{self.mode} readout requires intra-epoch tokens")
        batch, n_epochs, n_tokens, _ = tokens.shape

        if self.mode == "cahan":
            query = self.query_source(context, plain_context, local)
            scores = torch.tanh(
                self.token_score(tokens) + self.context_score(query).unsqueeze(-2)
            )
            weights = torch.softmax(scores @ self.score_vector.to(dtype=scores.dtype), dim=-1)
            read = (self.dropout(weights).unsqueeze(-2) @ self.value_projection(tokens)).squeeze(-2)
        else:
            query = self.query_projection(self.query_source(context, plain_context, local))
            keys = self.key_projection(tokens)
            values = self.value_projection(tokens)
            # (batch, epochs, heads, 1|tokens, head_dim)
            query = query.view(batch, n_epochs, 1, self.num_heads, self.head_dim).transpose(2, 3)
            keys = keys.view(batch, n_epochs, n_tokens, self.num_heads, self.head_dim).transpose(2, 3)
            values = values.view(batch, n_epochs, n_tokens, self.num_heads, self.head_dim).transpose(2, 3)
            scores = (query @ keys.transpose(-2, -1)) / math.sqrt(self.head_dim)
            weights = torch.softmax(scores, dim=-1)
            read = (self.dropout(weights) @ values).transpose(2, 3).reshape(
                batch, n_epochs, self.readout_dim
            )
            weights = weights.squeeze(-2)

        refined = context + self.alpha * self.dropout(self.output_projection(read))
        if return_weights:
            return refined, weights
        return refined


class EEG_Amicus(nn.Module):
    """Single-channel sequence-to-sequence sleep staging model."""

    def __init__(
        self,
        n_classes: int = 5,
        fs: int = 100,
        epoch_seconds: int = 30,
        model_dim: int = 96,
        spectral_fmin: float = 0.5,
        spectral_fmax: float = 45.0,
        spectral_heads: int = 4,
        spectral_layers: int = 1,
        sequence_hidden: int = 96,
        sequence_layers: int = 2,
        dropout: float = 0.15,
        contrastive_dim: int = 64,
        spectral_patch_seconds: int = 1,
        spectral_hop_seconds: int = 1,
        spectral_slow_wave: bool = False,
        spectral_slow_patch_seconds: int = 4,
        spectral_slow_hop_seconds: int = 4,
        spectral_slow_fmin: float = 0.5,
        spectral_slow_fmax: float = 4.0,
        spectral_slow_dim: int = 64,
        temporal_encoder: str = "gru",
        unet_base_channels: int = 64,
        unet_depth: int = 3,
        s4_state: int = 64,
        s4_layers: int = 2,
        readout_mode: str | None = None,
        readout_dim: int = 96,
        readout_heads: int = 4,
        readout_capacity_hidden: int = 144,
    ) -> None:
        super().__init__()
        self.expected_samples = fs * epoch_seconds
        self.epoch_encoder = EpochEncoder(
            fs=fs,
            epoch_seconds=epoch_seconds,
            model_dim=model_dim,
            spectral_fmin=spectral_fmin,
            spectral_fmax=spectral_fmax,
            spectral_heads=spectral_heads,
            spectral_layers=spectral_layers,
            dropout=dropout,
            spectral_patch_seconds=spectral_patch_seconds,
            spectral_hop_seconds=spectral_hop_seconds,
            spectral_slow_wave=spectral_slow_wave,
            spectral_slow_patch_seconds=spectral_slow_patch_seconds,
            spectral_slow_hop_seconds=spectral_slow_hop_seconds,
            spectral_slow_fmin=spectral_slow_fmin,
            spectral_slow_fmax=spectral_slow_fmax,
            spectral_slow_dim=spectral_slow_dim,
        )
        self.context_encoder = TemporalContextEncoder(
            model_dim=model_dim,
            hidden_size=sequence_hidden,
            num_layers=sequence_layers,
            dropout=dropout,
            encoder_type=temporal_encoder,
            unet_base_channels=unet_base_channels,
            unet_depth=unet_depth,
            s4_state=s4_state,
            s4_layers=s4_layers,
        )
        self.local_classifier = nn.Linear(model_dim, n_classes)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.context_encoder.out_dim, n_classes),
        )
        self.contrastive_head = nn.Sequential(
            nn.Linear(self.context_encoder.out_dim, self.context_encoder.out_dim),
            nn.GELU(),
            nn.Linear(self.context_encoder.out_dim, contrastive_dim),
        )
        self.readout_mode = readout_mode
        # Built last so every shared-backbone parameter is drawn from the RNG in
        # the same order as the unmodified model: the arms must differ only by
        # the readout, not by a reshuffled initialisation of the backbone.
        self.readout = (
            None
            if readout_mode is None
            else ContextGuidedReadout(
                mode=readout_mode,
                token_dim=model_dim,
                context_dim=self.context_encoder.out_dim,
                readout_dim=readout_dim,
                num_heads=readout_heads,
                dropout=dropout,
                capacity_hidden=readout_capacity_hidden,
            )
        )

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
        return_readout_weights: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(f"Expected input shape (batch, epochs, samples), got {tuple(x.shape)}")
        batch_size, n_epochs, n_samples = x.shape
        if n_samples != self.expected_samples:
            raise ValueError(
                f"Expected {self.expected_samples} samples per epoch, got {n_samples}"
            )

        flat = x.reshape(batch_size * n_epochs, 1, n_samples)
        needs_tokens = self.readout is not None and self.readout_mode != "capacity"
        tokens = None
        if needs_tokens:
            epoch_features, tokens = self.epoch_encoder(flat, return_tokens=True)
            tokens = tokens.reshape(batch_size, n_epochs, tokens.shape[-2], tokens.shape[-1])
        else:
            epoch_features = self.epoch_encoder(flat)
        epoch_features = epoch_features.reshape(batch_size, n_epochs, -1)

        needs_plain = self.readout_mode == "context_no_local"
        if needs_plain:
            context_features, plain_context = self.context_encoder(
                epoch_features, return_plain_context=True
            )
        else:
            context_features = self.context_encoder(epoch_features)
            plain_context = None

        readout_weights = None
        if self.readout is None:
            refined = context_features
        else:
            local = (
                self.context_encoder.local_projection(epoch_features)
                if self.readout_mode == "content"
                else None
            )
            if return_readout_weights and self.readout_mode != "capacity":
                refined, readout_weights = self.readout(
                    context_features,
                    tokens=tokens,
                    plain_context=plain_context,
                    local=local,
                    return_weights=True,
                )
            else:
                refined = self.readout(
                    context_features,
                    tokens=tokens,
                    plain_context=plain_context,
                    local=local,
                )
        # Only the main classifier reads the refined state; the auxiliary local
        # head and the contrastive head keep their original inputs so that this
        # experiment changes one thing at a time.
        logits = self.classifier(refined)

        if not return_features:
            return logits
        features = {
            "logits": logits,
            "local_logits": self.local_classifier(epoch_features),
            "contrastive_features": self.contrastive_head(context_features),
            # Exposed for cross-lead feature distillation; the teacher fuses both
            # leads into this tensor, so it is where privileged content enters.
            "epoch_features": epoch_features,
        }
        if readout_weights is not None:
            features["readout_weights"] = readout_weights
        return features


class EEGMultiLeadTeacher(nn.Module):
    """Shared per-lead encoder with parameter-matched gated residual fusion.

    Real C3+C4 and sham C3+C3 inputs instantiate this exact same model.  Their
    difference therefore measures second-lead content rather than an extra
    encoder branch or parameter budget.  The single-lead student remains the
    byte-identical ``EEG_Amicus`` above.
    """

    def __init__(
        self,
        n_classes: int = 5,
        n_leads: int = 2,
        fs: int = 100,
        epoch_seconds: int = 30,
        model_dim: int = 96,
        spectral_fmin: float = 0.5,
        spectral_fmax: float = 45.0,
        spectral_heads: int = 4,
        spectral_layers: int = 1,
        sequence_hidden: int = 96,
        sequence_layers: int = 2,
        dropout: float = 0.15,
        contrastive_dim: int = 64,
        spectral_patch_seconds: int = 1,
        spectral_hop_seconds: int = 1,
        spectral_slow_wave: bool = False,
        spectral_slow_patch_seconds: int = 4,
        spectral_slow_hop_seconds: int = 4,
        spectral_slow_fmin: float = 0.5,
        spectral_slow_fmax: float = 4.0,
        spectral_slow_dim: int = 64,
        temporal_encoder: str = "gru",
        unet_base_channels: int = 64,
        unet_depth: int = 3,
        s4_state: int = 64,
        s4_layers: int = 2,
    ) -> None:
        super().__init__()
        if n_leads < 2:
            raise ValueError(f"Multi-lead teacher requires at least two leads, got {n_leads}")
        self.n_leads = n_leads
        self.expected_samples = fs * epoch_seconds
        self.epoch_encoder = EpochEncoder(
            fs=fs,
            epoch_seconds=epoch_seconds,
            model_dim=model_dim,
            spectral_fmin=spectral_fmin,
            spectral_fmax=spectral_fmax,
            spectral_heads=spectral_heads,
            spectral_layers=spectral_layers,
            dropout=dropout,
            spectral_patch_seconds=spectral_patch_seconds,
            spectral_hop_seconds=spectral_hop_seconds,
            spectral_slow_wave=spectral_slow_wave,
            spectral_slow_patch_seconds=spectral_slow_patch_seconds,
            spectral_slow_hop_seconds=spectral_slow_hop_seconds,
            spectral_slow_fmin=spectral_slow_fmin,
            spectral_slow_fmax=spectral_slow_fmax,
            spectral_slow_dim=spectral_slow_dim,
        )
        flattened_leads = model_dim * n_leads
        self.lead_gate = nn.Linear(flattened_leads, n_leads)
        self.lead_residual = nn.Linear(flattened_leads, model_dim)
        self.lead_norm = nn.LayerNorm(model_dim)
        self.context_encoder = TemporalContextEncoder(
            model_dim=model_dim,
            hidden_size=sequence_hidden,
            num_layers=sequence_layers,
            dropout=dropout,
            encoder_type=temporal_encoder,
            unet_base_channels=unet_base_channels,
            unet_depth=unet_depth,
            s4_state=s4_state,
            s4_layers=s4_layers,
        )
        self.local_classifier = nn.Linear(model_dim, n_classes)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.context_encoder.out_dim, n_classes),
        )
        self.contrastive_head = nn.Sequential(
            nn.Linear(self.context_encoder.out_dim, self.context_encoder.out_dim),
            nn.GELU(),
            nn.Linear(self.context_encoder.out_dim, contrastive_dim),
        )

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(
                "Expected input shape (batch, epochs, leads, samples), "
                f"got {tuple(x.shape)}"
            )
        batch_size, n_epochs, n_leads, n_samples = x.shape
        if n_leads != self.n_leads:
            raise ValueError(f"Expected {self.n_leads} leads, got {n_leads}")
        if n_samples != self.expected_samples:
            raise ValueError(
                f"Expected {self.expected_samples} samples per epoch, got {n_samples}"
            )

        lead_features = self.epoch_encoder(
            x.reshape(batch_size * n_epochs * n_leads, 1, n_samples)
        ).reshape(batch_size, n_epochs, n_leads, -1)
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
            # Exposed for cross-lead feature distillation; the teacher fuses both
            # leads into this tensor, so it is where privileged content enters.
            "epoch_features": epoch_features,
            "lead_weights": lead_weights,
        }


def load_model_config(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return dict(config)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    config = load_model_config(project_root / "configs" / "eeg_model.yaml")
    model = EEG_Amicus(**config)
    sample = torch.randn(2, 20, model.expected_samples)
    output = model(sample)
    print(output.shape)
    print(f"parameters={sum(parameter.numel() for parameter in model.parameters()):,}")
