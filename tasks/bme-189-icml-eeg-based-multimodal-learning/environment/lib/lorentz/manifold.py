import torch


class CustomLorentz:
    def __init__(self, k):
        self.k = torch.as_tensor(k, dtype=torch.float64)

    def inner(self, x, y, keepdim=True):
        return ((x * y).sum(-1, keepdim=keepdim)
                - 2 * (x[..., :1] * y[..., :1]).sum(-1, keepdim=keepdim))

    def check_on_manifold(self, x, atol, rtol):
        ok = (x[..., 0] > 0).all() and torch.allclose(
            -self.inner(x, x), self.k, atol=atol, rtol=rtol)
        return ok, 'invalid point'

    def logmap0(self, x):
        r = self.k.sqrt()
        s = x[..., 1:]
        n = s.norm(dim=-1, keepdim=True)
        return torch.cat([0*x[..., :1], s * (r*torch.asinh(n/r)/n.clamp_min(1e-15))], -1)

    def expmap0(self, v):
        s = v[..., 1:]
        a = s.norm(dim=-1, keepdim=True) / self.k.sqrt()
        return self.add_time(s * (torch.sinh(a)/a.clamp_min(1e-15)))

    def add_time(self, space):
        """ Concatenates time component to given space component. """
        time = self.calc_time(space)
        return torch.cat([time, space], dim=-1)

    def calc_time(self, space):
        """ Calculates time component from given space component. """
        return torch.sqrt(torch.norm(space, dim=-1, keepdim=True)**2+self.k)

    def mid_point(self, x, w=None, eps=1e-8):
        if w is not None:
            # w: (..., M, N), x: (..., N, D+1) -> avg: (..., M, D+1)
            avg = w.matmul(x)
        else:
            # Average over second-to-last dimension
            avg = x.mean(dim=-2)

        denom = (-self.inner(avg, avg, keepdim=True))
        denom = denom.abs().clamp_min(eps).sqrt()

        return torch.sqrt(self.k) * avg / denom
