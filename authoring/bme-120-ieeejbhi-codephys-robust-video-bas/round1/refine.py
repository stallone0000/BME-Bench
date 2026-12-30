def refine(codec, pulse):
    """Optimize discrete moves, then project to a reachable sequence."""
    import torch
    book = codec.codebook.weight
    pos = torch.arange(75)
    x = torch.tensor(pulse, dtype=torch.float32, requires_grad=True)

    def scores():
        y = (x - x.mean()) / x.std(correction=0)
        return 2 * codec.encoder(y[None]) @ book.T - book.square().sum(1)

    affinity = scores().detach()
    base = affinity.argmax(1)
    delta = (book[base, None] - book).square().mean(2) / book.var(correction=0)
    rank = (affinity - 5 * delta).topk(5, dim=1).indices
    anchor = local_rates(pulse[None])
    scale = np.mean(np.diff(pulse)**2)

    # Approximate spectral displacement from the local power derivative.
    clock = np.arange(120)*2*np.pi/1800
    phasor = np.exp(1j * anchor.T * clock) * np.hanning(120)
    op = np.zeros((300, 7, 3), complex)
    for j, row in enumerate(phasor):
        f = row[:, None] * (1j*clock[:, None])**np.arange(3)
        op[j*30:j*30+120, j] = f - f.mean(0)
    proj = op.reshape(300, -1).view(float)

    @torch.no_grad()
    def cost(labels):
        y = codec.decoder(book[labels].reshape(-1, 16)).double().numpy()
        y -= y.mean(1, keepdims=True)
        y /= y.std(1, keepdims=True)
        a, b, c = (y @ proj).view(complex).reshape(-1,7,3).transpose(2,0,1)
        dr = (a.conj()*b).real / np.maximum(-(b.conj()*b+a.conj()*c).real, .1)
        err = y - pulse
        return (np.mean(err**2, 1) + .26*np.mean(np.diff(err,axis=1)**2,1)/scale
                + .38*np.mean(dr**2,1) + .29*delta[pos,labels].mean(1).numpy())

    target = base.clone()
    best = cost(target[None])[0]
    for _ in range(7):
        j, k = torch.where(rank != target[:, None])
        trial = target.repeat(len(j), 1)
        trial[torch.arange(len(j)), j] = rank[j,k]
        loss = cost(trial)
        n = loss.argmin()
        if loss[n] >= best:
            break
        target, best = trial[n], loss[n]
    # A damped projection per active decision surface. Recheck actual codes
    # because moving a token can also move its neighbors across a boundary.
    history = {}
    for _ in range(28):
        z = scores()
        labels = z.detach().argmax(1)
        history[tuple(labels.tolist())] = x.detach().double().numpy()
        if torch.equal(labels, target):
            break
        other = z.detach().clone()
        other[pos,target] = -torch.inf
        competitor = other.argmax(1)
        gap = z[pos,competitor] - z[pos,target] + .045
        violation = gap.clamp_min(0)
        energy = violation.square().sum()
        grad, = torch.autograd.grad(energy, x)
        with torch.no_grad():
            x -= (2.6 * energy / grad.square().sum().clamp_min(1e-10)) * grad
    return list(history.values())[cost(torch.tensor(list(history))).argmin()]


