import torch.nn as nn
import numpy as np
from sampling import query_view_feats


class EncoderV_mv(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, data, require_2d=False, view_masks=[None]):
        # [B, M, C, W, H]
        x = data['projs']
        b, m = x.shape[:2]
        x = x.reshape(b * m, *x.shape[2:])

        feats_3d_lists = [[] for _ in range(len(view_masks))]
        if require_2d:
            feats_2d_list = []
        for feats in self.encoder(x):
            # [B, M, C', W', H']
            feats = feats.reshape(b, m, *feats.shape[1:])
            if require_2d:
                feats_2d_list.append(feats)

            for i, view_mask in enumerate(view_masks):
                # if not require_2d:
                feats_3d = query_view_feats(
                    view_feats=feats,
                    points_proj=data['points_lr_proj'],
                    fusion='max',
                    view_mask=view_mask
                )
                n_res = np.power(feats_3d.shape[-1], 1 / 3)
                n_res = int(np.round(n_res))
                feats_3d = feats_3d.reshape(*feats_3d.shape[:2], n_res, n_res, n_res)
                feats_3d_lists[i].append(feats_3d)

        if len(feats_3d_lists) == 1:
            feats_3d_lists = feats_3d_lists[0]

        if require_2d:
            # return feats_2d_list
            return feats_3d_lists, feats_2d_list
        else:
            return feats_3d_lists



    # Extension
    def calibrate(self, scan):
        """Return registered sparse enhancement projections and private state."""
        raise NotImplementedError
