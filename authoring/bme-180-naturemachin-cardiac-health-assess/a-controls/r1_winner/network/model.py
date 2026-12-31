import torch
from torch import nn


class ChannelWiseLinear(nn.Module):
    def __init__(self, num_channels, in_features, out_features):
        super(ChannelWiseLinear, self).__init__()
        self.num_channels = num_channels
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(num_channels, in_features, out_features))
        self.bias = nn.Parameter(torch.Tensor(num_channels, out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        nn.init.zeros_(self.bias)

    def forward(self, x, channel_indices):
        # x: [total_patches, in_features]
        # channel_indices: [total_patches]
        weight = self.weight[channel_indices]  # [total_patches, in_features, out_features]
        bias = self.bias[channel_indices]      # [total_patches, out_features]
        x = torch.bmm(x.unsqueeze(1), weight).squeeze(1) + bias
        return x


class DenseHead(ChannelWiseLinear):
    def __init__(self):
        super().__init__(13, 48, 25)

    def forward(self, tokens, ids, lost, calibration):
        b, c, n, _ = tokens.shape
        keys = ids[None, :, None].expand(b, c, n).reshape(-1)
        wearable = super().forward(tokens.flatten(0, 2), keys).view(b, c, n * 25)
        from .reconstruction import BeatReconstructor

        if not hasattr(self, "_reconstructor"):
            self._reconstructor = BeatReconstructor(calibration.numpy(), ids.numpy())
        beat = self._reconstructor(
            wearable.detach().numpy()[0],
            lost.numpy()[0],
            lambda signal, mask: self._project_reference(signal, mask, ids, keys),
        )
        return torch.from_numpy(beat[None])


    def _project_reference(self, signal, mask, ids, keys):
        from .backbone import encode, load_receiver

        reconstructor = self._reconstructor
        if reconstructor.receiver is None:
            with torch.random.fork_rng(devices=[]):
                reconstructor.receiver, _ = load_receiver()
        with torch.no_grad():
            reference = encode(
                reconstructor.receiver, torch.from_numpy(signal[None]), ids,
                torch.from_numpy(mask[None]),
            )
            projection = super().forward(reference.flatten(0, 2), keys)
        return projection.view(3, 200).numpy()
