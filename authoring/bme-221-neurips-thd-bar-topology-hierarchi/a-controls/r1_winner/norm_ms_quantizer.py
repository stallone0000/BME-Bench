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
    def forward(self, frame):
        from .streaming_encoder import StreamingEncoder

        if not hasattr(self, "_streaming_encoder"):
            self._streaming_encoder = StreamingEncoder(standard_1020, self.levels)
        return self._streaming_encoder(frame)
