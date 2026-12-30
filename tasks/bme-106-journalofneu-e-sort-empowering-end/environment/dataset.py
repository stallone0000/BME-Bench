# GPL-3.0. Modified 2026-12-30 for in-memory CPU windows and unit calibration.
import torch
from torch.utils.data.dataset import Dataset


class WindowDataset(Dataset):
    def __init__(self, recording, spiketrains, jitter=5):
        self.recording = recording
        self.spiketrains = torch.zeros([len(recording), len(spiketrains)], dtype=torch.bool)
        for neuron_index, spiketrain in enumerate(spiketrains):
            for center_time in spiketrain:
                self.spiketrains[center_time-jitter:center_time+1+jitter, neuron_index] = True
        self.spiketrains = self.spiketrains[29:-30]
        spike_indices = torch.sum(self.spiketrains, dim=1).nonzero().flatten()
        noise_indices = (torch.sum(self.spiketrains, dim=1) == 0).nonzero().flatten()
        noise_indices = noise_indices[torch.randperm(noise_indices.shape[0])[:spike_indices.shape[0]]]
        self.indices = torch.cat([spike_indices, noise_indices])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        index = self.indices[i]
        return self.recording[index:index+60], self.spiketrains[index]


class Calibration:
    def __init__(self, examples, noise, geometry):
        self.examples = examples
        self.noise = noise
        self.geometry = geometry

    # EDIT BELOW
    def estimate(self):
        import numpy as np
        # No-signal starter. Replace this estimate.
        return np.zeros((len(self.examples), 60, self.examples.shape[-1]), dtype=np.float32)
