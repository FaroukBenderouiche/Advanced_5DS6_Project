"""Shared PyTorch/Ultralytics device selection."""

from __future__ import annotations

import torch


def select_device(log=True):
    """Return the selected PyTorch device and Ultralytics device argument."""
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        name = torch.cuda.get_device_name(0)
        torch_device = "cuda"
        ultralytics_device = 0
        label = f"CUDA - {name}"
    else:
        torch_device = "cpu"
        ultralytics_device = "cpu"
        label = "CPU"
    if log:
        print(f"Device selected: {label}")
    return torch_device, ultralytics_device


def log_device():
    """Log the selected device without creating a model."""
    return select_device(log=True)
