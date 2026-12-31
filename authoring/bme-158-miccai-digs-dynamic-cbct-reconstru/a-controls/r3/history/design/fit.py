    # Initialize on a regular grid ranked by measured backprojection.
    fbp, grid = _backproject_init(projs_train, cams, scanner_cfg, n_vox=21)
    select = fbp.flatten().topk(3700).indices
    xyz = torch.nn.Parameter(grid.reshape(-1, 3)[select].clone())
    n_pts = len(xyz)
    sigma = 0.065
    pixel_area = math.prod(scanner_cfg["dDetector"]) * (scanner_cfg["DSO"]/scanner_cfg["DSD"])**2
    integral = projs_train.sum((1,2)).median() * pixel_area
    score = fbp.flatten()[select]
    weights = score + score.mean()*.25
    peak = weights * integral / (weights.sum().clamp_min(1e-9)*(2*math.pi)**1.5*sigma**3)
    density_raw = torch.nn.Parameter(peak[:,None].clamp_min(.0001).log())
    scale_raw = torch.nn.Parameter(xyz.new_full(xyz.shape, math.log(sigma)))
    rot_raw = torch.nn.Parameter(xyz.new_tensor([1.,0.,0.,0.]).repeat(n_pts,1))

    grid_spacing = [nv / 6 for nv in scanner_cfg["nVoxel"]]
    ffd = FFD(scanner_cfg["nVoxel"], scanner_cfg["dVoxel"], grid_spacing,
              off_origin=scanner_cfg["offOrigin"]).to(dev)
    t_spacing = max(1., (nt-1)/19.01)
    t_net = TemporalBSpline(nt, t_spacing).to(dev)
    eye = torch.eye(t_net.nc, device=dev)
    basis = t_net(t_train, eye)
    basis = basis - basis.mean(0)
    # Mass-weighted detector centroid after correcting for flex and magnification.
    height = projs_train.shape[1]
    rows = torch.arange(height, device=dev) + .5 - height/2
    profile = projs_train.sum(-1)
    flex = torch.as_tensor(scanner_cfg["offDetector"][1], device=dev)
    center = (profile @ rows) * scanner_cfg["dDetector"][1] / profile.sum(-1).clamp_min(1e-6) - flex
    trace = (center - center.mean()) * scanner_cfg["DSO"] / scanner_cfg["DSD"]
    curvature = eye.diff(n=2, dim=0)
    gram = basis.T @ basis + .025 * curvature.T @ curvature + .0001*eye
    signal = torch.linalg.solve(gram.cpu(), (basis.T @ trace).cpu()).to(dev)
    signal /= (basis @ signal).square().mean().sqrt().clamp_min(.004)
    t_grid = torch.nn.Parameter(torch.stack([signal, .135*torch.gradient(signal)[0]], -1))
    v_grid = torch.nn.Parameter(xyz.new_zeros((*ffd.grid_dim, 3, 2)))
    rasts = _make_rasterizers(cams)
    params = [xyz, density_raw, scale_raw, rot_raw, v_grid, t_grid]
    rates = [.0032, .068, .016, .020, .005, .017]
    opt = torch.optim.Adam([dict(params=[p], lr=lr) for p,lr in zip(params, rates)], fused=True)
    rng = np.random.default_rng(seed)
    norm = projs_train.amax((1,2)).median().clamp_min(1e-6)
    steps, warm, batch = 205, 32, 4
    order = np.concatenate([rng.permutation(nt) for _ in range(1+steps*batch//nt)])
    identity = torch.eye(3, device=dev)
    screen = torch.zeros_like(xyz)
    # Capture only the fixed-size, differentiable material transform.
    # Each view still uses the native renderer and its backward pass.
    def transport(xyz, density_raw, scale_raw, rot_raw, v_grid, t_grid, ids):
        disp, derivative = ffd.forward_basis(xyz, v_grid)
        dn = density_raw.exp()
        time = basis @ t_grid
        coeff = time[ids]
        moved = xyz + (coeff @ disp.flatten(0,1).T).view(batch,-1,3)
        K = identity + (coeff @ derivative.flatten(0,2).T).view(batch,-1,3,3)
        det = (K[:,:,0]*torch.linalg.cross(K[:,:,1], K[:,:,2])).sum(-1, keepdim=True)
        opacity = dn / det.clamp_min(.1)
        bend = sum(v_grid.diff(n=2,dim=i).square().mean() for i in range(3))
        reg = (.225*bend + .032*v_grid.square().mean() +
               .00014*(time[:,0]-basis@signal).square().mean()+.000008*t_grid.diff(n=2,dim=0).square().mean() +
               .00012*(det-1).square().mean() + .1*F.relu(.5-det).square().mean())
        return moved, opacity, scale_raw.exp(), F.normalize(rot_raw, dim=-1), K, reg

    batches = torch.as_tensor(order[:steps*batch], device=dev).reshape(steps, batch)
    move = torch.cuda.make_graphed_callables(transport, (*params, batches[0]))
    for it in range(steps):
        ids = order[it*batch:(it+1)*batch].tolist()
        frac = max(0, (it-warm)/(steps-warm))
        for j,(group,lr) in enumerate(zip(opt.param_groups, rates)):
            factor = .05 + .95*math.cos(frac*math.pi/2)**2
            if j<4 and warm <= it < warm+38:
                factor *= .22
            group['lr'] = lr * factor
        opt.zero_grad(set_to_none=True)
        if it < warm:
            sc = scale_raw.exp()
            dn = density_raw.exp()
            rt = F.normalize(rot_raw, dim=-1)
            reg = 0.
        else:
            moved, opacity, sc, rt, K, reg = move(*params, batches[it])
        outputs = []
        for j,i in enumerate(ids):
            dynamic = it >= warm
            outputs.append(rasts[i](
                means3D=moved[j] if dynamic else xyz, means2D=screen,
                opacities=opacity[j] if dynamic else dn, scales=sc, rotations=rt,
                deformJacobians=K[j] if dynamic else None)[0][0])
        residual = (torch.stack(outputs)-projs_train[batches[it]])/norm
        loss = .026*(residual.square()+.012**2).sqrt().mean() + .65*residual.square().mean()
        (loss + reg).backward()
        opt.step()

    with torch.no_grad():
        xyz_out = xyz.cpu().numpy()
        dens_out = density_raw.exp().cpu().numpy()
        scale_out = scale_raw.exp().cpu().numpy()
        rot_out = F.normalize(rot_raw, dim=-1).cpu().numpy()
