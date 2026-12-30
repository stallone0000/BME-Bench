"""Bidirectional decoder. All spatial component orders are D,H,W."""
import torch
import torch.nn.functional as F
from operators import LocalField, SpatialTransformer, VecInt
from projection import ProjectionLayer
from fusion import RegHead


def check(t, shape):
    if not (type(t) is torch.Tensor and t.dtype == torch.float32 and
            t.device == torch.device('cuda:0') and tuple(t.shape) == shape and
            t.layout == torch.strided and torch.isfinite(t).all()):
        raise ValueError(f'expected finite float32 CUDA tensor {shape}')


def modules():
    return (ProjectionLayer(1, 32).cuda().eval(), RegHead(6, 12).cuda().eval())


@torch.no_grad()
def register(pair, spacing, audit=False):
    """pair is [2,1,D,H,W]. Output is [2,3,D,H,W] in voxels."""
    flow = None
    for factor, iterations in ((4, 4), (2, 4), (1, 5)):
        fixed = F.avg_pool3d(pair, factor, factor)
        moving = fixed.flip(0)
        shape = tuple(fixed.shape[2:])
        size = (2, 3, *shape)
        transformer = SpatialTransformer(shape).cuda()
        integrate = VecInt(shape, nsteps=5).cuda()
        local = LocalField(32, 2).cuda().eval()
        if flow is None:
            flow = pair.new_zeros(size)
        else:
            flow = F.interpolate(2 * flow, size=shape, mode='trilinear', align_corners=False)
        pitch = tuple(s * factor for s in spacing)
        seed = torch.random.get_rng_state()
        gpu_seed = torch.cuda.get_rng_state()
        project, head = modules()
        for step in range(iterations):
            warped = transformer(moving, flow)
            args = (fixed, warped, flow, pitch, factor, step)
            versions = tuple(t._version for t in args[:3])
            q, k, bias = project(*args)
            check(q, (2, *shape, 32))
            check(k, (2, *shape, 32))
            check(bias, (2, 3, 3, 3))
            modes = local(q, k, bias)
            check(modes, (2, 6, *shape))
            mv = modes._version
            v = head(modes, *args)
            check(v, size)
            if audit and step == 0:
                with torch.random.fork_rng(devices=[0]):
                    torch.random.set_rng_state(seed)
                    torch.cuda.set_rng_state(gpu_seed)
                    p0, h0 = modules()
                    p0(*args)
                    null = h0(torch.zeros_like(modes), *args)
                    check(null, size)
                    if (v - null).square().mean().sqrt() <= 1e-5:
                        raise ValueError('first update insensitive to local fields')
            if versions != tuple(t._version for t in args[:3]) or modes._version != mv:
                raise ValueError('module mutated decoder inputs')
            w = integrate(v)
            flow = transformer(flow, w) + w
        check(flow, size)
    return flow
