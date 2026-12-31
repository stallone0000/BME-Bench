import torch
from torch import nn
from sampling import query_view_feats, index_3d
from encoder import EncoderV_mv
from point_decoder import PointDecoder
from quant import WrappedEMAVQ3d


class Pyramid(nn.Module):
    def forward(self, x):
        return [nn.functional.avg_pool2d(x, 2), x]


class Model_mv(nn.Module):
    """Fixed, physically scaled fusion trunk."""
    def __init__(self):
        super().__init__()
        self.encoder = EncoderV_mv(Pyramid())
        self.cb = nn.ModuleList()
        self.decoders = nn.ModuleList()
        with torch.no_grad():
            for i in range(2):
                cb = WrappedEMAVQ3d(64, 1)
                cb.freeze()
                for layer in (cb.pre_quant, cb.post_quant):
                    layer.weight.fill_(1)
                    layer.bias.zero_()
                cb.codebook.embedding.weight[:, 0] = torch.arange(64) * .005
                self.cb.append(cb)
                layer = nn.Conv3d(i+1, 1, 3, padding=1, bias=False)
                layer.weight.zero_()
                layer.weight[0, 0, 1, 1, 1] = 1 if not i else .6
                if i:
                    layer.weight[0, 1].fill_(.4/27)
                self.decoders.append(layer)
            self.point_decoder = PointDecoder([3, 1], use_bn=False)
            head = self.point_decoder.mlps[0][0]
            head.weight[0, :, 0] = torch.tensor([.45, .15, .4])
            head.bias.zero_()
        self.eval()

    def encode(self, data):
        loss_vq_all = 0.
        n_layer = 0
        feats_3d, feats_2d = self.encoder(data, require_2d=True)
        for i, feats in enumerate(feats_3d):
            n_layer += 1

            # codebook
            feats, loss_vq = self.cb[i](feats)
            loss_vq_all += loss_vq

            # decoder
            if i > 0:
                feats = torch.cat([feats, feats_out], dim=1)
            feats_out = self.decoders[i](feats)

        return {
            'feats_2d': feats_2d,
            'feats_3d': feats_out,
            'loss_vq': loss_vq_all / n_layer
        }

    def forward_points(self, feats_dict, data):
        p_feats = index_3d(feats_dict['feats_3d'], data['points_ct'])

        for feats_2d in feats_dict['feats_2d']:
            p_feats_2d = query_view_feats(
                view_feats=feats_2d,
                points_proj=data['points_proj'],
                fusion='max',
                view_mask=data['view_mask']
            )
            p_feats = torch.cat([p_feats_2d, p_feats], dim=1)

        p_pred = self.point_decoder(p_feats)
        return p_pred
