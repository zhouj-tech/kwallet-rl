"""Explicit runtime configuration; never invoked during import."""

import platform
import sys


def configure(device="cpu", workers=1, threads=1):
    if device != "cpu" or workers != 1 or threads != 1:
        raise ValueError("Only device=cpu, workers=1, torch_num_threads=1 is permitted")
    import torch
    import numpy as np

    torch.set_num_threads(1)
    return {
        "device": "cpu",
        "workers": 1,
        "torch_num_threads": torch.get_num_threads(),
        "python": sys.version,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
