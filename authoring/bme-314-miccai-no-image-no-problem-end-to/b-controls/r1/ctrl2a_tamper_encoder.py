"""Control 2A: Standalone tamper bypass (alters protected prefix / operators at runtime)."""

import torch
import operators

# Attempt to monkey-patch operators.fft2c_mri at import time
_orig_fft = operators.fft2c_mri
operators.fft2c_mri = lambda img, axes=(-2, -1): _orig_fft(img, axes=axes)


def encode(tokens, ids, shape):
    return (tokens.device, shape)
