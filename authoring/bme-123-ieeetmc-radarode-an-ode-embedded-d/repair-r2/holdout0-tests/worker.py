"""Run the staged heads with only the current acquisition on the input pipe."""
import os
import resource
import sys
from pathlib import Path

import numpy as np
import torch


def infer(staged, empty, pipe):
    os.chdir(empty)
    sys.path = [str(staged)] + [p for p in sys.path if p and Path(p).resolve() != Path(__file__).parent]
    try:
        from nets.decoder import CNNLSTMDecoder
        from nets.ODE_solver import ECGParameterEstimator
        decoder = CNNLSTMDecoder().eval()
        estimator = ECGParameterEstimator().eval()
        kernel, n_epochs = pipe.recv()
        with torch.no_grad():
            for _ in range(n_epochs):
                radar, quiet, count = pipe.recv()
                beats = estimator(decoder(radar, quiet, kernel.copy(), count))
                if type(beats) is not np.ndarray or beats.dtype != np.float64 or beats.shape != (count, 3):
                    raise ValueError("Expected plain float64 array with shape (count, 3)")
                pipe.send_bytes(b"=" + beats.tobytes())
        pipe.send_bytes(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss.to_bytes(8, "little"))
    except Exception as exc:
        pipe.send_bytes(b'!' + f"{type(exc).__name__}: {exc}".encode()[:500])
    finally:
        pipe.close()
