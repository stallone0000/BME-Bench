"""Calibration and acquisition interface. See CONTRACT.md for units and dtypes."""
from typing import NamedTuple
import torch
from instrument import ArrayModel


def sensor(seed):
    torch.manual_seed(seed)
    model = ArrayModel(n_layer=2, dim_feedforward=800).eval()
    return model.requires_grad_(False)


def measure(model, pilot, mask, readout, basis):
    with torch.no_grad():
        embedded = model.patch_embedding(pilot / 100, mask)
        probes = readout @ model.proj_out[0].weight
    cotangent = model.encoder.pullback(embedded, probes)
    response = model.transfer(pilot, mask, cotangent, basis)
    return cotangent, response




class Frame(NamedTuple):
    index: int
    stimulus: torch.Tensor
    decay: float
    tail: torch.Tensor
    modes: torch.Tensor
    covariance: torch.Tensor


def acquire(model, frame, pilot, mask, readout, basis, data, sigma, active, faults, groups):
    model.frame = frame
    cotangent, response = measure(model, pilot, mask, readout, basis)
    result = model.recover(response.clone(), data, sigma, active, faults, groups)
    return cotangent, response, result
