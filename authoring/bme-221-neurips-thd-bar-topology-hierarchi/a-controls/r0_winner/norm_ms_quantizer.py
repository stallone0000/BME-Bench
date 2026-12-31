import torch
import torch.nn as nn
from .standard_1020_chorder import standard_1020, ms_ch_dict, ch_nums
class Phi(nn.Conv1d):
    def __init__(self, embed_dim, quant_resi):
        ks = 3
        super().__init__(in_channels=embed_dim, out_channels=embed_dim, kernel_size=ks, stride=1, padding=ks//2)
        self.resi_ratio = abs(quant_resi)

    def forward(self, h_BChw):
        return h_BChw.mul(1-self.resi_ratio) + super().forward(h_BChw).mul_(self.resi_ratio)

class NormMSVectorQuantizer(nn.Module):
    def group_chans_by_mean(self, data, original_channels, final_groups):
        """
        Perform mean aggregation on data based on specified channel grouping.

        Parameters:
        data: torch.Tensor
            The raw data has the shape of (B, N, D), N: num_channels
        original_channels: list of str
            List of names for each channel corresponding to the data, with a length of num_channels
        final_groups: list of list of str
            Each element is a sub list containing several original channel names,
            Compressing the signals of these channels into one channel by averaging them.
            For example: [['Fp1', 'AF7', 'AF3', 'AFz'], ['F7', 'F5', 'FT9', ...], ...]

        return:
        final_data: torch.Tensor
            The new data obtained through mean aggregation has the shape of (B, G, D), Where G is the number of groups.
        """

        # Build a mapping dictionary from channel names to indexes
        chan_to_idx = {ch: i for i, ch in enumerate(original_channels)}
        L, N, D = data.shape

        final_data = torch.empty(L, len(final_groups), D, dtype=data.dtype, device=data.device)

        # Calculate the mean of each group and fill it in final_data
        for i, group in enumerate(final_groups):
            indices = [chan_to_idx[ch] for ch in group]
            indices = torch.tensor(indices, dtype=torch.long, device=data.device)
            group_data = data.index_select(dim=1, index=indices)
            group_mean = group_data.mean(dim=1)
            final_data[:, i, :] = group_mean
        return final_data

    def expand_chans_by_copy(self, data, cur_groups, expanded_groups):
        """
        Extend the data of (B, G, D) back to (B, N, D) based on the original grouping information.
        data: torch.Tensor,  The shape is (B, G, D)
            Data that has been grouped through channels and averaged
        cur_groups: list of list of str
            A channel grouping list used for mean aggregation, with each sub list containing several original channel names.
            G channels (i.e. G groups) corresponding to the data.
        expanded_groups: list of list of str
            The expanded single channel grouping list contains only one original channel name per sub list.
            The length is N, corresponding to the final number of channels to be expanded back.
            (N, 1)
        return:
            expanded_data: torch.Tensor,  The shape is (B, N, D)
        """

        B, G, D = data.shape
        N = len(expanded_groups)

        # Build the mapping from the original channel to the group index
        channel_to_group = {}
        for g_idx, group in enumerate(cur_groups):
            for ch in group:
                channel_to_group[ch] = g_idx

        expanded_data = torch.empty(B, N, D, dtype=data.dtype, device=data.device)

        # Traverse each single channel group, find the corresponding group index in the data, and then copy the data
        for n_idx, group in enumerate(expanded_groups):
            ch = group[0]  # only 1 channel in each group
            g_idx = channel_to_group[ch]
            expanded_data[:, n_idx, :] = data[:, g_idx, :]
        return expanded_data


    def __init__(self):
        super().__init__()
        self.levels = list(ms_ch_dict.values())
        self.refine = Phi(6, 0.5).double()

    @torch.no_grad()
    def decode(self, prob, book, kernels):
        """Batched marginal embedding synthesis on the full cap."""
        prob = torch.as_tensor(prob, dtype=torch.float64)
        book = torch.as_tensor(book, dtype=torch.float64)
        kernels = torch.as_tensor(kernels, dtype=torch.float64)
        self.refine.weight.zero_()
        self.refine.bias.zero_()
        out = 0.
        for i, block in enumerate(prob.split(ch_nums, 1)):
            h = self.expand_chans_by_copy(block @ book, self.levels[i], self.levels[-1])
            self.refine.weight[:, :, 1].copy_(kernels[i])
            out = out + self.refine(h.transpose(1, 2)).transpose(1, 2)
        return out.numpy()

    def regional(self, coeff):
        return self.group_chans_by_mean(torch.as_tensor(coeff), standard_1020, self.levels[2]).numpy()

    # Editable streaming encoder
    def _initialize_stream(self, frame):
        import numpy as np

        levels = [ms_ch_dict[f"ch_lst_scale{scale}"] for scale in range(5)]
        groups = [group for level in levels for group in level]
        offsets = np.cumsum([0] + ch_nums)
        self._children = [[] for _ in groups]
        self._channel_index = {name: i for i, name in enumerate(standard_1020)}
        self._channel_paths = np.empty((len(standard_1020), 5), dtype=np.intp)
        for scale, level in enumerate(levels):
            for node, group in enumerate(level, start=offsets[scale]):
                for name in group:
                    channel = self._channel_index[name]
                    self._channel_paths[channel, scale] = node
                if scale:
                    parent = self._channel_paths[self._channel_index[group[0]], scale - 1]
                    self._children[parent].append(node)
        self._offsets = offsets
        self._channel_for_leaf = np.argsort(self._channel_paths[:, -1])

        # Flattened paths are ordered lexicographically, root index first.
        book = frame["book"]
        contributions = (book + book @ frame["kernels"].swapaxes(-1, -2)) / 2
        coefficients = contributions[0]
        for terms in contributions[1:]:
            coefficients = (coefficients[:, None, :] + terms).reshape(-1, 6)
        self._path_coefficients = coefficients
        self._path_amplitudes = np.linalg.norm(coefficients.reshape(-1, 3, 2), axis=-1)
        self._contributions = contributions

        # Pickup, root, then one axis per zone. The initial state is known.
        self._log_state = np.full((3, 5, 5, 5, 5), -np.inf)
        self._log_state[0, 0, 0, 0, 0] = 0

    def _predict_state(self, frame):
        import numpy as np

        state = self._log_state
        transitions = [np.log(frame["switch"]), np.log(frame["global_p"])]
        transitions.extend(np.log(frame["zone_p"])[:, None, :, None, None, :, :])
        for axis, transition in enumerate(transitions):
            # Apply each transition along the corresponding previous-state
            # axis. Zone transitions see the already updated root.
            previous = np.moveaxis(state, axis, -1)
            predicted = np.logaddexp.reduce(previous[..., :, None] + transition, axis=-2)
            state = np.moveaxis(predicted, -1, axis)
        return state

    def forward(self, frame):
        import numpy as np

        if not hasattr(self, "_log_state"):
            self._initialize_stream(frame)

        channels = [self._channel_index[name] for name in frame["names"]]
        projected = (frame["eeg"] @ frame["bank"].T) / 100
        clean_observations = projected - frame["field"]
        rows = np.full(len(standard_1020), -1, dtype=np.intp)
        rows[channels] = np.arange(len(channels))

        # Integrate descendants from the leaves up, conditional on pickup
        # and every ancestor. Save conditional probabilities for the sweep down.
        messages = [None] * 142
        conditionals = [None] * 142
        log_local = np.log(frame["local_p"])
        for scale in range(4, 1, -1):
            start, stop = self._offsets[scale:scale + 2]
            for node in range(start, stop):
                if scale == 4:
                    row = rows[self._channel_for_leaf[node - start]]
                    if row >= 0:
                        residual = self._path_coefficients - clean_observations[:, row, None, :]
                        residual /= frame["sigma"][row]
                        likelihood = -0.5 * np.einsum("sij,sij->si", residual, residual)
                    else:
                        likelihood = np.zeros((3, 5 ** (scale + 1)))
                else:
                    likelihood = sum(messages[child] for child in self._children[node])

                log_weights = likelihood.reshape(3, -1, 5, 5) + log_local[node - 4]
                peak = log_weights.max(axis=-1, keepdims=True)
                weights = np.exp(log_weights - peak)
                mass = weights.sum(axis=-1, keepdims=True)
                conditionals[node] = (weights / mass).reshape(3, -1, 5)
                messages[node] = (peak + np.log(mass)).reshape(3, -1)

        # Each zone provides a likelihood indexed by pickup, root and its
        # own current index. All three update the same joint temporal state.
        state = self._predict_state(frame)
        for zone in range(3):
            likelihood = sum(messages[child] for child in self._children[zone + 1])
            shape = [3, 5, 1, 1, 1]
            shape[zone + 2] = 5
            state += likelihood.reshape(shape)
        state -= state.max()
        posterior = np.exp(state)
        normalizer = posterior.sum()
        self._log_state = state - np.log(normalizer)
        posterior /= normalizer

        probabilities = np.empty((142, 5))
        probabilities[0] = posterior.sum(axis=(0, 2, 3, 4))
        paths = [None] * 142
        for zone in range(3):
            node = zone + 1
            other_zones = tuple(axis for axis in (2, 3, 4) if axis != zone + 2)
            joint = posterior.sum(axis=other_zones)
            probabilities[node] = joint.sum(axis=(0, 1))
            paths[node] = joint.reshape(3, -1)

        amplitudes = np.empty((len(standard_1020), 3))
        for scale in range(2, 5):
            start, stop = self._offsets[scale:scale + 2]
            for parent in range(self._offsets[scale - 1], start):
                for node in self._children[parent]:
                    joint = paths[parent][..., None] * conditionals[node]
                    probabilities[node] = joint.sum(axis=(0, 1))
                    if scale == 4:
                        path_probabilities = joint.reshape(3, -1).sum(axis=0)
                        amplitudes[self._channel_for_leaf[node - start]] = np.einsum(
                            "i,ij->j", path_probabilities, self._path_amplitudes
                        )
                    else:
                        paths[node] = joint.reshape(3, -1)

        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        # Bound the expected norms using the same marginals sent to the decoder.
        channel_probs = probabilities[self._channel_paths]
        mean = np.einsum("csi,sid->cd", channel_probs, self._contributions)
        lower = np.linalg.norm(mean.reshape(-1, 3, 2), axis=-1)
        norms = np.linalg.norm(self._contributions.reshape(5, 5, 3, 2), axis=-1)
        upper = np.einsum("csi,sib->cb", channel_probs, norms)
        return probabilities, np.clip(amplitudes, lower, np.minimum(upper, 100))
