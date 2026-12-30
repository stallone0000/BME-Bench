def _pos_duration(left, right, width):
    """Exact length of {t in interval: affine(t) > 0}; zero on identically zero segments."""
    rising = (left <= 0.0) & (right > 0.0)
    falling = (left > 0.0) & (right <= 0.0)
    frac = ((left > 0.0) & (right > 0.0)).astype(np.float64)
    np.divide(right, right - left, out=frac, where=rising)
    np.divide(left, left - right, out=frac, where=falling)
    return width * frac


def _integral(cam, head, image, chart, regions, image_base, chart_base, chart_first):
    """Exact analytical piecewise-linear path integral from (image_base, chart_base) to (image, chart)."""
    n = len(chart)
    groups = np.r_[6, np.repeat(7, 14), np.repeat(np.arange(8, 14), 2)]
    eye14 = np.eye(14, dtype=np.float64)[groups]

    c0 = chart_base.detach().reshape(1, -1).numpy()
    dc = chart.detach().numpy() - c0

    if cam is None:
        row = np.arange(n)
        start = np.zeros(n, dtype=np.float64)
        dt = np.ones(n, dtype=np.float64)
        b_in = np.broadcast_to(c0, (n, c0.shape[1]))
        x_in = dc
        d_dir = dc[:, :, None] * eye14
    else:
        F = cam.filters.detach().numpy()
        o = cam.offsets.detach().numpy()
        x0 = image_base.detach().reshape(1, -1).numpy()
        dx = image.detach().flatten(1).numpy() - x0
        o_eff = o + (x0 @ F.T)[0]
        p = dx @ F.T
        roots = np.zeros_like(p)
        np.divide(-o_eff[None, :], p, out=roots, where=p != 0.0)
        breaks = np.sort(
            np.concatenate(
                (np.zeros((n, 1), dtype=np.float64), np.clip(roots, 0.0, 1.0), np.ones((n, 1), dtype=np.float64)),
                axis=1,
            ),
            axis=1,
        )
        row, col = np.nonzero(np.diff(breaks, axis=1) > 0.0)
        start = breaks[row, col]
        dt = breaks[row, col + 1] - start
        mid = start + 0.5 * dt
        active = (o_eff[None, :] + mid[:, None] * p[row]) > 0.0
        z_b = active * o_eff[None, :]
        z_x = active * p[row]

        reg_flat = np.tile(regions.ravel(), image.shape[1])
        projections = np.stack(
            [dx[:, reg_flat == g] @ F[:, reg_flat == g].T for g in range(6)], axis=-1
        )
        z_d = np.zeros((len(row), F.shape[0], 14), dtype=np.float64)
        z_d[:, :, :6] = projections[row] * active[:, :, None]

        if chart_first is None:
            b_in, x_in, d_dir = z_b, z_x, z_d
        else:
            cb = np.broadcast_to(c0, (len(row), c0.shape[1]))
            cx = dc[row]
            cd = cx[:, :, None] * eye14
            if chart_first:
                b_in = np.concatenate((cb, z_b), axis=1)
                x_in = np.concatenate((cx, z_x), axis=1)
                d_dir = np.concatenate((cd, z_d), axis=1)
            else:
                b_in = np.concatenate((z_b, cb), axis=1)
                x_in = np.concatenate((z_x, cx), axis=1)
                d_dir = np.concatenate((z_d, cd), axis=1)

    W1 = head[0].weight.detach().numpy()
    b1 = head[0].bias.detach().numpy()
    W2 = head[3].weight.detach().numpy()
    intercept = b1[None, :] + b_in @ W1.T
    slope = x_in @ W1.T
    left = intercept + start[:, None] * slope
    right = left + dt[:, None] * slope
    duration = _pos_duration(left, right, dt[:, None])

    contrast = np.array([-1.0, 1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64) / 3.0
    coeff = contrast @ W2
    jac = (duration * coeff[None, :]) @ W1
    contrib = np.einsum("ij,ijk->ik", jac, d_dir)
    out = np.zeros((n, 14), dtype=np.float64)
    np.add.at(out, row, contrib)
    return out


def explain(panel, weights, image, chart, regions, image_base, chart_base):
    """Exact baseline-referenced simultaneous integrated gradients across all five members."""
    a, b, c, d, e = [float(x) for x in weights]
    result = np.zeros((len(image), 14), dtype=np.float64)
    for w, cam, head, order in (
        (a + 0.5 * e, None, panel.chart.model, True),
        (b + 0.5 * e, panel.fixed, panel.photo.model, None),
        (c, panel.fixed, panel.early.model, True),
        (d, panel.joint.imaging_model, panel.joint.classifier, False),
    ):
        if w != 0.0:
            result += w * _integral(
                cam, head, image, chart, regions, image_base, chart_base, order
            )

    # Verify conservation using the native forward adapters.
    contrast = np.array([-1.0, 1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64) / 3.0

    def scalar_f(X, T):
        with torch.no_grad():
            z = panel.fixed(X).hidden_states
            tab = IntegratedGradientsWrapperVision(panel.chart).custom_forward(T)
            pic = IntegratedGradientsWrapperVision(panel.photo).custom_forward(z)
            combo = IntegratedGradientsWrapperVision(panel.early).custom_forward(
                torch.cat((T, z), dim=1)
            )
            joint = IntegratedGradientsWrapperJoint(panel.joint).custom_forward(X, T)
            mix = (a + 0.5 * e) * tab + (b + 0.5 * e) * pic + c * combo + d * joint
            return mix.numpy() @ contrast

    f_u = scalar_f(image, chart)
    f_0 = scalar_f(image_base.unsqueeze(0), chart_base.unsqueeze(0))[0]
    if np.max(np.abs(result.sum(axis=1) - (f_u - f_0))) > 1e-8:
        raise ArithmeticError("baseline-referenced integrated evidence conservation violated")
    return result
