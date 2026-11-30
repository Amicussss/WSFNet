"""Minimal metadata adapter; network computation is the pinned upstream U-Sleep.
BatchNorm guard below is copied from Braindecode (BSD-3-Clause).
See third_party/braindecode_usleep/LICENSE.txt and ORIGIN.md.
"""
import inspect
from functools import wraps
from torch import nn

class EEGModuleMixin:
    def __init__(self, *, n_outputs, n_chans, chs_info, n_times,
                 input_window_seconds, sfreq):
        super().__init__()
        if chs_info is not None or n_times is None or sfreq is None:
            raise ValueError("This fixed-metadata adapter requires explicit n_times/sfreq and no chs_info")
        self.n_outputs = n_outputs
        self.n_chans = n_chans
        self.n_times = n_times
        self.sfreq = sfreq
        self.input_window_seconds = n_times / sfreq

_BATCH_NORM_MODULES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)

def _disable_batch_norm_training_if_batch_size_one(forward):
    """Temporarily set BatchNorm layers to train(False) for batch size one."""
    forward_signature = inspect.signature(forward)

    @wraps(forward)
    def wrapped(self, *args, **kwargs):
        bound = forward_signature.bind(self, *args, **kwargs)
        x = next(value for name, value in bound.arguments.items() if name != "self")
        batch_norms = []
        if self.training and x.shape[0] == 1:
            batch_norms = [
                layer
                for layer in self.modules()
                if isinstance(layer, _BATCH_NORM_MODULES) and layer.training
            ]
            for batch_norm in batch_norms:
                batch_norm.train(False)
        try:
            return forward(self, *args, **kwargs)
        finally:
            for batch_norm in batch_norms:
                batch_norm.train(True)

    return wrapped
