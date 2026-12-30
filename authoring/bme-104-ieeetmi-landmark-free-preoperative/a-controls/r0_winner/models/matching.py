import torch
from torch import nn

from .registration import encode_pose, fields, initialize, refine


class Matching(nn.Module):
    @staticmethod
    @torch.no_grad()
    def get_match(conf_matrix, thr, mutual=True):
        mask = conf_matrix > thr
        if mutual:
            mask = mask \
                * (conf_matrix == conf_matrix.max(dim=2, keepdim=True)[0]) \
                * (conf_matrix == conf_matrix.max(dim=1, keepdim=True)[0])
        index = (mask == True).nonzero()
        b_ind, src_ind, tgt_ind = index[:, 0], index[:, 1], index[:, 2]
        mconf = conf_matrix[b_ind, src_ind, tgt_ind]
        return index, mconf, mask

    def forward(self, frame):
        """Return scale, source index per sample and correspondence weights."""
        basis = fields(frame)
        state = initialize(frame, basis)
        if len(frame["target"]) >= 100:
            state = refine(frame, basis, state, iterations=22, remove_remainder=False)
        return encode_pose(frame, state)
