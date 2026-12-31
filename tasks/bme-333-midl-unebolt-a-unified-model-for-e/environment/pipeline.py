import torch
from spectral import MSSEncoder
from model import Decoder


def windows(features):
    return features.unfold(0, 16, 1).transpose(1, 2).contiguous()


def run(cal, bold, query, lead, nuisance):
    encoder = MSSEncoder()
    model = Decoder()
    model.calibrate(windows(encoder(cal, lead, nuisance)), bold)
    with torch.no_grad():
        pair = model.translate(windows(encoder(query, lead, nuisance)))
        return model(pair[:, 0], pair[:, 1])
