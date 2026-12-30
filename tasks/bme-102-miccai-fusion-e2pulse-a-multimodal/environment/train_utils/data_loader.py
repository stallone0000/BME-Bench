import torch
from torch.utils.data import Dataset
import numpy as np


class FusionDataset(Dataset):
    @staticmethod
    def demix(record):
        """Extract the sensor information needed by FusionGenerator.condition."""
        raise NotImplementedError

    def __init__(self, event, rgb):
        self.event_chunk_length = 320
        self.stride = 160
        self.event = event
        self.rgb = rgb
        self.chunks_per_video = (len(event)-self.event_chunk_length)//self.stride+1

    def __len__(self):
        return self.chunks_per_video

    def z_score_norm(self, signal):
        mean = np.mean(signal)
        std = np.std(signal)
        return (signal - mean) / (std + 1e-6)

    def __getitem__(self, idx):
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        event_start = idx * self.stride
        event_end = event_start + self.event_chunk_length
        event_chunk = self.event[event_start:event_end]
        rgb_chunk = self.rgb[event_start:event_end]
        event_chunk = self.z_score_norm(event_chunk)
        rgb_chunk = self.z_score_norm(rgb_chunk)
        return (
            torch.from_numpy(event_chunk.copy()).float().unsqueeze(0),
            torch.from_numpy(rgb_chunk.copy()).float().unsqueeze(0),
        )
