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
        """Encode the Gaussian source likelihood for each patch and contact."""
        from gaussian_diffusion import _pack_source_likelihood

        patches, n_views, channels, samples = views.shape
        contacts = len(spec["mix"])
        dimensions = spec["B"].shape[-1]
        waveforms = np.einsum("ckd,kt->ctd", spec["B"], spec["basis"])
        neural = np.zeros((contacts, n_views, channels, samples, dimensions))
        for contact in range(contacts):
            for view in range(n_views):
                delay = int(spec["delay"][contact, view])
                first, stop = max(0, delay), min(samples, samples + delay)
                if first < stop:
                    neural[contact, view, :, first:stop] = (
                        spec["gain"][view]
                        * np.einsum("ce,etd->ctd", spec["mix"][contact, view],
                                    waveforms[:, first - delay:stop - delay])
                    )

        streams = n_views * channels
        artifact = spec["artifact"].reshape(streams * samples, -1)
        nuisance = artifact.shape[-1]
        neural = neural.reshape(contacts, streams * samples, dimensions)
        observations = views.reshape(patches, streams * samples)
        rho = spec["rho"].reshape(streams)
        sigma = spec["sigma"].reshape(streams)
        precision = np.empty((patches, contacts, dimensions, dimensions))
        natural = np.empty((patches, contacts, dimensions))
        offset = np.empty((patches, contacts))

        for pattern in np.unique(spec["pattern"]):
            rows = np.flatnonzero(spec["pattern"] == pattern)
            valid = np.flatnonzero(spec["masks"][pattern].reshape(-1))
            stream, sample = np.divmod(valid, samples)
            previous = np.arange(len(valid))
            continued = np.flatnonzero(stream[1:] == stream[:-1]) + 1
            previous[continued] -= 1
            ar = np.zeros(len(valid))
            ar[continued] = rho[stream[continued]] ** (
                sample[continued] - sample[previous[continued]]
            )
            # The first available sample in a stream has its stationary
            # variance. Later innovations span the entire intervening gap.
            inv_std = 1 / (sigma[stream] * np.sqrt(1 - ar**2))

            def whiten(values):
                return (values - ar[:, None] * values[previous]) * inv_std[:, None]

            whitened_artifact = whiten(artifact[valid])
            y = np.pad(whiten(observations[np.ix_(rows, valid)].T), ((0, nuisance), (0, 0)))
            for contact in range(contacts):
                # The identity rows encode the shared nuisance's N(0, I)
                # prior. Orthogonal projection marginalizes it across all views.
                design = np.pad(whiten(neural[contact, valid]), ((0, nuisance), (0, 0)))
                colored = whitened_artifact @ spec["color"][contact]
                orthogonal, triangular = np.linalg.qr(np.vstack((colored, np.eye(nuisance))))
                coordinates = orthogonal.T @ y
                design -= orthogonal @ (orthogonal.T @ design)
                residual = y - orthogonal @ coordinates
                precision[rows, contact] = design.T @ design
                natural[rows, contact] = (design.T @ residual).T
                # The omitted observation-only term is common to all contacts.
                offset[rows, contact] = (
                    .5 * np.sum(coordinates**2, axis=0)
                    - np.sum(np.log(np.abs(np.diag(triangular))))
                )

        return _pack_source_likelihood(precision, natural, offset)
