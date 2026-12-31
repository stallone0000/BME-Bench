"""Fixed single-exam inference graph. Channel-first tensors, CPU only."""
import torch
import torch.nn.functional as F
from fusion import GaussianBank
from memory import retrieve
from branches import PairedGate


def gate():
    m = PairedGate(5).eval()
    for p in m.parameters():
        p.zero_()
    eye = torch.eye(5)
    m.fc_comb.weight.copy_(torch.cat((eye, eye), 1) * 2)
    for layer in (m.fc_ch1, m.fc_ch2):
        layer.weight.copy_(eye * -1.5)
        layer.bias.fill_(.45)
    for layer in (m.conv_squeeze_ch1, m.conv_squeeze_ch2):
        layer.weight[0, :, 0, 0, 0] = torch.tensor([-1., 1., 1., 1., -1.])
    m.conv_comb.weight.fill_(.5)
    for layer in (m.conv_adjust_ch1, m.conv_adjust_ch2):
        layer.weight.fill_(.09)
    m.bn_fuse_ch1.weight.fill_(.5)
    m.bn_fuse_ch2.weight.fill_(.5)
    return m


def spatial(local):
    low = F.avg_pool3d(local, 2)
    total = torch.zeros_like(low)
    for axis in (1, 2, 3):
        lines = low.transpose(axis, 3).movedim(0, -1)
        v = lines.reshape(-1, 1, lines.size(-2), 5)
        q = .65 + v
        g = torch.ones_like(v[..., :1]).expand(-1,2,-1,-1)
        both = torch.cat((v, v.flip(2)), 1)
        q = torch.cat((q, q.flip(2)), 1)
        out = retrieve(q, q, both, g*0, g*.8)
        out = (out[:, 0] + out[:, 1].flip(1)) / 6
        total += out.reshape(lines.shape).movedim(-1, 0).transpose(axis, 3)
    return F.interpolate(total[None], size=local.shape[1:], mode='trilinear',
                         align_corners=False)[0]


def check(x, shape, lo, hi):
    if not (type(x) is torch.Tensor and x.dtype == torch.float32
            and x.device.type == 'cpu' and x.shape == shape and torch.isfinite(x).all()
            and x.min() >= lo and x.max() <= hi):
        raise ValueError('map contract')


@torch.inference_mode()
def infer(scan, atlas, present, signature, noise, psf):
    bank = GaussianBank()
    pair = gate()
    delta, sd = bank.calibrate(scan.clone(), atlas.clone(), present.clone(),
                               signature.clone(), noise.clone(), psf)
    check(delta, scan.shape, -2, 2)
    check(sd, scan.shape, .005, 1.)
    delta, sd = delta.clone(), sd.clone()
    delta[~present], sd[~present] = 0., 1.
    # The latent channels carry compatibility with the five reference tissues.
    means = -(delta[:, None] - signature.T[:, :, None, None, None]).square() / 2
    prior = torch.zeros_like(means[0])
    variances = sd[:, None].square() + .025**2
    mu, lv = bank([prior, *means], [prior, *variances.log().expand_as(means)],
                  present.nonzero().flatten().tolist())
    local = torch.softmax(mu * (-.88 * lv).exp(), dim=0)
    context = spatial(local)
    a, b = pair.decode(delta, sd, present, signature.clone(), psf, local, context)
    for x in (a, b):
        check(x, local.shape, 0, 1)
        if (x.sum(0)-1).abs().max() > 1.e-4:
            raise ValueError('evidence does not sum to one')
    a, b = pair(a[None], b[None])
    synthesis = (.9*a + .1*b)[0]
    fractions = synthesis / synthesis.sum(0)
    labels = (.9*b + .1*a)[0].argmax(0)
    image = atlas + torch.einsum('kdhw,km->mdhw', fractions, signature)
    return labels, image
