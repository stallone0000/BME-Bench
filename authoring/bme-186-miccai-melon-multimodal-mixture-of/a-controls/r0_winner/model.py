# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
import torch
from torch import nn
from readout import Fusion
import preprocess


class Monitor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion = Fusion()

    @torch.inference_mode()
    def forward(self, wrist, witness, noise):
        clean = preprocess.restore(wrist, witness, noise)
        bursts, samples, _ = clean.shape
        windows = samples // 600
        features = np.empty((bursts, windows, 5), dtype=np.float64)
        images = np.full((bursts, windows, 33, 36), -100.0, dtype=np.float64)
        full_windows = np.lib.stride_tricks.sliding_window_view(clean, 1200, axis=1)
        full_windows = np.moveaxis(full_windows[:, ::600], -1, -2)
        features[:, :-1] = preprocess.compute_window_features(full_windows)
        images[:, :-1] = preprocess.create_spectrogram(full_windows)
        tail = clean[:, -600:]
        features[:, -1] = preprocess.compute_window_features(tail)
        tail_image = preprocess.create_spectrogram(tail)
        images[:, -1, :, :tail_image.shape[-1]] = tail_image

        fusion = self.fusion.eval()
        scores = fusion(torch.from_numpy(features.astype(np.float32)),
                        torch.from_numpy(images.astype(np.float32)))
        return clean, features, images, scores.numpy().astype(np.float64)
