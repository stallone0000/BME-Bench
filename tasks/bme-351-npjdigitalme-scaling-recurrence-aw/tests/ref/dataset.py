"""Clinical visit operators and the local reconciliation interface."""
import numpy as np


class UnifiedSeqEHRDataset:
    def _compute_temporal_weights(self, labels, decay_factor=0.5,min_weight = 0.1):
        n_t, n_classes = labels.shape
        decay_factor = float(decay_factor)


        indices = np.arange(n_t)[:, None]
        mask = labels.astype(bool)

        cumulative_counts = np.cumsum(mask, axis=0) * mask

        positions = cumulative_counts - 1

        decayed_weights = decay_factor ** positions


        weights = np.where(mask, np.maximum(decayed_weights, min_weight), 1)
        return weights

    def _create_attention_matrix(self, days):
        T = len(days)
        attention_matrix = (days[:, None] == days) | (days[:, None] >= days)
        return attention_matrix

    def reconcile(self, panel):
        """Return patient-level information needed for scenario construction."""
        raise NotImplementedError
