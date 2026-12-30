import torch
import numpy as np


class BaseExtractor:
    def __init__(self):
        pass

    def __call__(self, npz, start: int, end: int, value):
        raise NotImplementedError


def default_extractor(name: str, frames_per_token: int, input_channels, dtype):
    if input_channels == 1:

        def extract(npz, start: int, end: int, value):
            if name in npz:
                result = torch.tensor(
                    npz[name].flatten()[start * frames_per_token : end * frames_per_token]
                ).to(dtype=getattr(torch, dtype))
                assert result.shape[0] == (end - start) * frames_per_token, "invalid frame count"
                return result
            return torch.zeros(
                size=((end - start) * frames_per_token,), dtype=getattr(torch, dtype)
            )

    else:

        def extract(npz, start: int, end: int, value):
            if name in npz:
                return torch.tensor(
                    npz[name][:, start * frames_per_token : end * frames_per_token].T  # seq_len * channel_num
                ).to(dtype=getattr(torch, dtype))
            return torch.zeros(
                ((end - start) * frames_per_token, input_channels),
                dtype=getattr(torch, dtype),
            )

    return extract


class ForceExtractor(BaseExtractor):
    def __call__(self, pad, witness, preload):
        # BEGIN EDIT
        n = len(pad) // 500
        return np.zeros(n*2), np.zeros(n*50), np.zeros(n*400)
        # END EDIT
