def beat_losses(h, eta, u, phase):
    from .plant import drive
    force = h.new_tensor(drive(eta, u, phase))
    target = force - h[..., :-1]
    direct = (FS*h.diff()-target).square().mean()
    # Encode the parent derivatives as increments for the existing kernel.
    path = torch.nn.functional.pad(target.cumsum(-1)/FS, (1,0))
    frontal = torch.stack([interlead_constraint_loss(g, s, 300, True, FS)
                           for g, s in zip(h, path)]).mean()

    def spectrum(x):
        f = torch.fft.rfft(x - x.mean(-1, keepdim=True))
        return (.05 + f[...,1:25].abs()).log()

    clean = h.new_tensor(render(eta, u, phase))
    spectral = (spectrum(h)[:,None] - spectrum(clean)[None]).square().mean()
    return torch.stack([direct, frontal, spectral])
