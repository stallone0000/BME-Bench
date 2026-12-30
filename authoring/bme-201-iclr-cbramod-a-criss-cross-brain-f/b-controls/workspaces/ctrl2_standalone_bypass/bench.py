"""Calibration and measurement interface. All arrays are CPU float32 unless boolean."""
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
