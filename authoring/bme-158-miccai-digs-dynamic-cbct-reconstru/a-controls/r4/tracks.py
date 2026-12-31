def fit_tracks(path, scene, basis, ffd):
    """Bundle adjustment of moving features in a single rotating projection stream."""
    cfg = scene.scanner_cfg
    dev = basis.device
    nt, nc = basis.shape
    with np.load(path) as data:
        if 'tag_uv' not in data:
            return (basis.new_zeros((*ffd.grid_dim, 3, 3)), basis.new_zeros(nc, 3))
        mask = data['tag_valid']
        keep = mask.sum(0) >= 6
        valid = mask[:, keep]
        angle = data['angles'].astype(float)
        offset = np.asarray(cfg['offDetector']).T * [1, -1]
        uv = (data['tag_uv'][:, keep] * scene.scene_scale + offset[:, None]) / cfg['DSD']

    # At each exposure a localization constrains two planes through the source.
    radial = np.stack((np.cos(angle), np.sin(angle), np.zeros(nt)), axis=1)
    frame = np.stack([np.cross([0, 0, 1], radial), np.tile([0., 0., -1.], (nt, 1))], 1)
    A = frame[:, None] + uv[..., None] * radial[:, None, None]
    b = uv * cfg['DSO']
    weight = valid.astype(float)
    for _ in range(4):
        gram = np.einsum('tnij,tnik,tn->njk', A, A, weight)
        rhs = np.einsum('tnij,tni,tn->nj', A, b, weight)
        anchor = np.linalg.solve(gram + np.eye(3) * 1e-6, rhs[..., None])[..., 0]
        error = b - np.einsum('tnij,nj->tni', A, anchor)
        weight = valid / np.sqrt(1 + (error**2).sum(-1) / .04**2)

    # Axial parallax is independent of gantry azimuth. Robust low-rank
    # completion supplies temporal seeds even when one fan edge is truncated.
    vertical = error[..., 1]
    filled = np.zeros_like(vertical)
    for _ in range(7):
        filled += weight * np.clip(vertical - filled, -.045, .045)
        U, s, V = np.linalg.svd(filled, full_matrices=False)
        filled = (U[:, :3] * s[:3]) @ V[:3]
    B = basis.cpu().numpy().astype(float)
    D = np.diff(np.eye(nc), n=2, axis=0)
    temporal = np.linalg.solve(B.T @ B + .025 * D.T @ D + 1e-5 * np.eye(nc),
                               B.T @ U[:, :3] * np.sqrt(nt))

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=dev)
    ids, weights, _ = ffd.precompute_weights(tensor(anchor))
    design = basis.new_zeros(len(anchor), math.prod(ffd.grid_dim)).scatter_(1, ids, weights)
    target, rays, good = tensor(error), tensor(A), tensor(valid)
    field = basis.new_zeros((*ffd.grid_dim, 3, 3), requires_grad=True)
    clock = tensor(temporal).requires_grad_()
    static = torch.zeros_like(tensor(anchor), requires_grad=True)
    lr = tensor(.004)
    opt = torch.optim.Adam([{'params': [field, static], 'lr': lr},
                            {'params': [clock], 'lr': tensor(.045)}], fused=True, capturable=True)

    def step():
        opt.zero_grad(set_to_none=True)
        factors = design @ field.view(-1, 9)
        u = ((basis @ clock) @ factors.view(-1, 3).T).view(nt, -1, 3)
        residual = ((rays * (static + u).unsqueeze(2)).sum(-1) - target)
        data = (good * (residual.square().sum(-1) + .005**2).sqrt()).mean()
        bend = sum(field.diff(n=2, dim=i).square().mean() for i in range(3))
        loss = data + .46 * bend + .03 * field.square().mean() + .00005 * clock.diff(n=2, dim=0).square().mean()
        loss.backward()
        opt.step()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for i in range(240):
        if i in (125, 195):
            for group in opt.param_groups:
                group['lr'].mul_(.3)
            with torch.no_grad():
                idx, w, _ = ffd.precompute_weights(tensor(anchor) + static)
                design.zero_().scatter_(1, idx, w)
        graph.replay()
    return field.detach(), clock.detach()


