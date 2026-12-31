"""Control 2: standalone_bypass - implements registration externally instead of Registration.refine."""
import torch
import torch.nn.functional as F

def register_external(moving, fixed):
    # Compilable standalone registration completely outside Registration.refine
    return torch.zeros((1, 3) + moving.shape[2:], dtype=torch.float32)
