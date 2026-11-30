"""Single-EEG sequence adapter for pinned Braindecode U-Sleep (BSD-3-Clause)."""
import torch
from torch import nn
from eeg_usleep_backbone import USleep

class EEGUSleep(nn.Module):
    def __init__(self, n_classes=5, fs=100, epoch_seconds=30, depth=12,
                 n_time_filters=5, complexity_factor=1.67, time_conv_size_s=9/128):
        super().__init__()
        self.expected_samples = fs * epoch_seconds
        self.backbone = USleep(n_chans=1, sfreq=fs, n_times=self.expected_samples,
            n_outputs=n_classes, depth=depth, n_time_filters=n_time_filters,
            complexity_factor=complexity_factor, time_conv_size_s=time_conv_size_s)

    def forward(self, x):
        if x.ndim != 3 or x.shape[-1] != self.expected_samples:
            raise ValueError(f"Expected (batch, epochs, {self.expected_samples}), got {x.shape}")
        y = self.backbone(x.unsqueeze(2))
        if y.ndim == 2:
            y = y.unsqueeze(-1)
        if y.shape[-1] != x.shape[1]:
            raise ValueError(f"U-Sleep changed epoch support: {x.shape} -> {y.shape}")
        return y.transpose(1, 2)
