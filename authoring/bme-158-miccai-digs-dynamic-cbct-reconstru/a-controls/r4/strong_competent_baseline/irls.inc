    # Fix the robust temporal PCA subspace during the geometric stage.
    # Fit each tag's constant correction and three displacement vectors in 3D
    # by robust reprojection regression with a small ridge on motion.
    times = np.column_stack((np.ones(nt), B @ temporal))
    matrix = (A[..., None] * times[:, None, None, None, :]).reshape(nt, -1, 2, 12)
    penalty = np.diag(np.tile([0.001, 0.3, 0.3, 0.3], 3))
    for _ in range(7):
        gram = np.einsum("tnij,tnik,tn->njk", matrix, matrix, weight)
        rhs = np.einsum("tnij,tni,tn->nj", matrix, error, weight)
        fit = np.linalg.solve(gram + penalty, rhs[..., None])[..., 0]
        residual = error - np.einsum("tnij,nj->tni", matrix, fit)
        weight = valid / np.sqrt(1 + (residual**2).sum(-1) / 0.006**2)
    vectors = fit.reshape(-1, 3, 4)
    xyz = tensor(anchor + vectors[..., 0])
    ids, weights, _ = ffd.precompute_weights(xyz)
    design = basis.new_zeros(len(anchor), math.prod(ffd.grid_dim)).scatter_(1, ids, weights)
    # Spatially regularized least-squares projection into the cubic spline space.
    observed = tensor(vectors[..., 1:].reshape(-1, 9))
    confidence = tensor(np.sqrt(weight.mean(0)))[:, None]
    field = basis.new_zeros((*ffd.grid_dim, 3, 3), requires_grad=True)
    opt = torch.optim.LBFGS([field], lr=1., max_iter=75, tolerance_grad=1e-9, tolerance_change=1e-12)
    def objective():
        opt.zero_grad()
        mismatch = confidence * (design @ field.reshape(-1,9) - observed)
        bend = sum(field.diff(n=2, dim=i).square().mean() for i in range(3))
        loss = mismatch.square().mean() + .012 * bend + .001 * field.square().mean()
        loss.backward()
        return loss
    opt.step(objective)
    return field.detach(), tensor(temporal)
