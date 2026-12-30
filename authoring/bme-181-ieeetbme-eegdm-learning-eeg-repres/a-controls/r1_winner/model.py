import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import IncrementalPCA
from sklearn.preprocessing import StandardScaler


class PCAEmbedder(nn.Module):
    def __init__(self, segment_size, hidden_size, num_components=19):
        super().__init__()
        self.segment_size = segment_size
        self.num_components = num_components
        self.hidden_size = hidden_size
        self.linear = nn.Linear(num_components, hidden_size)

    def pca_encoder(self, data):

        num_channels, num_timepoints = data.shape
        num_segments = num_timepoints // self.segment_size

        segmented_signals = []

        for segment in range(num_segments):
            start = segment * self.segment_size
            end = start + self.segment_size
            signal_segment = data[:, start:end]
            segmented_signals.append(signal_segment)

        combined_signal = np.concatenate(segmented_signals, axis=0)

        scaler = StandardScaler()
        combined_signal = scaler.fit_transform(combined_signal.T).T

        pca = IncrementalPCA(n_components=self.num_components)
        pca_result = pca.fit_transform(combined_signal)

        return pca_result, pca, scaler

    def inv_pca_decoder(self, pca_result, pca, scaler, num_timepoints, num_channels):

        reconstructed_combined_signal = pca.inverse_transform(pca_result)

        reconstructed_combined_signal = scaler.inverse_transform(reconstructed_combined_signal.T).T

        num_segments = num_timepoints // self.segment_size

        reconstructed_signals = []
        for segment in range(num_segments):
            start = segment * num_channels
            end = start + num_channels
            reconstructed_signals.append(reconstructed_combined_signal[start:end, :])

        reconstructed_signal_full = np.concatenate(reconstructed_signals, axis=1)
        return reconstructed_signal_full

    # BEGIN SUBMISSION
    def encode_views(self, spec, views):
        """Return the source likelihood statistics in a 512-coordinate code."""
        from eeg_recovery import encode_source

        return encode_source(spec, views)
