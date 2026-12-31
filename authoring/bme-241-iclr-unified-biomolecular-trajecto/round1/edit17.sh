python3 - <<'PY'
from pathlib import Path
p=Path('recovery.py')
s=p.read_text()
start=s.index('def _profile')
s=s[:start]+'''def _offset_model(residual, axis, precision, spread):
    """Marginalize clean, axial-offset and general registration components."""
    var = 1 / precision.clip(1e-12) + spread**2
    along = (residual * axis).sum(-1)
    square = (residual**2).sum(-1)
    transverse = np.maximum(square - along**2, 0)
    axial_var = var + 0.45**2
    general_var = var + 2.2**2
    logits = np.stack((
        -0.5 * (square / var) - 1.5 * np.log(var),
        -2.75 - 0.5 * square / general_var - 1.5 * np.log(general_var),
        -3.0 - 0.5 * (transverse / var + (along - 2.75)**2 / axial_var)
        - np.log(var) - 0.5 * np.log(axial_var),
        -3.0 - 0.5 * (transverse / var + (along + 2.75)**2 / axial_var)
        - np.log(var) - 0.5 * np.log(axial_var),
    ), axis=-1)
    top = logits.max(-1)
    prob = np.exp(logits - top[..., None])
    mass = prob.sum(-1)
    p0, pg, pp, pn = np.moveaxis(prob / mass[..., None], -1, 0)
    base = (p0 + pp + pn) / var + pg / general_var
    anisotropy = (pp + pn) * (1 / axial_var - 1 / var)
    bias = 2.75 * (pp - pn) / axial_var
    return base, anisotropy, bias, -top - np.log(mass)


'''+s[start:]
s=s.replace('pose, translation, fault_scale, iteration):','pose, translation, fault_scale, iteration, axis):',1)
a=s.index('    # The common chain displacement')
b=s.index('    jc_frame',a)
s=s[:a]+'''    frac = weight / precision[:, None].clip(1e-12)
    direction = (pose[:, None] @ axis[..., None])[..., 0]
    base, axial, bias, _ = _offset_model(common, direction, precision, fault_scale)

'''+s[b:]
a=s.index('    a = (average')
b=s.index('    hpp =',a)
s=s[:a]+'''    metric = base[..., None, None] * _I + (axial[..., None] * direction)[..., None] * direction[..., None, :]
    weighted = metric @ average
    weighted[..., -1] -= bias[..., None] * direction
    a = average.reshape(n, 12, total)
    wa = weighted.reshape(n, 12, total)
    b = (difference * np.sqrt(weight[:, 0] * frac[:, 1])[..., None, None]).reshape(n, 12, total)
    wjr = (rotation_weight @ jr).reshape(n, 24, total)
    jr = jr.reshape(n, 24, total)
    h = a.transpose(0, 2, 1) @ wa + b.transpose(0, 2, 1) @ b + jr.transpose(0, 2, 1) @ wjr
'''+s[b:]
a=s.index('def _switches')
b=s.index('    change =',a)
s=s[:a]+'''def _switches(bundle, mean, observed, wc, wr, state, pose, translation, pitch):
    """Compare all paired states using the marginalized chain-offset model."""
    f = len(pose)
    candidates = np.concatenate((np.zeros((1, 4)), np.eye(4)*2.72, -np.eye(4)*2.72))
    rest = state.copy()
    rest[:, 3:] = 0.
    center, orient, _, _ = bundle.shape(rest, pitch)
    pos0 = center[:-1] @ pose.swapaxes(-1, -2)
    pos1 = center[1:] @ pose.swapaxes(-1, -2)
    rot0 = pose[:, None] @ orient[:-1]
    rot1 = pose[:, None] @ orient[1:]
    axis0 = (rot0 @ bundle.axis[..., None])[..., 0]
    axis1 = (rot1 @ bundle.axis[..., None])[..., 0]
    slide0 = axis0[:, None] * candidates[None, :, :, None]
    slide1 = axis1[:, None] * candidates[None, :, :, None]
    shift0 = slide0 - slide0.mean(axis=2, keepdims=True)
    shift1 = slide1 - slide1.mean(axis=2, keepdims=True)
    r0 = mean[:, 0] - translation[:, None] - pos0
    r1 = mean[:, 1] - translation[:, None] - pos1
    a0 = _log(observed[:, 0] @ rot0.swapaxes(-1, -2))
    a1 = _log(observed[:, 1] @ rot1.swapaxes(-1, -2))
    a0 = a0[:, None] - slide0 * pitch[:-1, None, :, None]
    a1 = a1[:, None] - slide1 * pitch[1:, None, :, None]
    r0 = r0[:, None] - shift0
    r1 = r1[:, None] - shift1
    wp = wc.sum(1)
    w0 = wc[:, 0] / wp.clip(1e-12)
    w1 = wc[:, 1] / wp.clip(1e-12)
    wd = wc[:, 0] * w1
    cost = np.empty((f, 9, 9))
    # Frame corrections are small because the frame was already fitted with
    # continuous screw coordinates. Profile a fresh correction for each pair.
    for start in range(0, f, 24):
        sl = slice(start, start+24)
        common = (r0[sl, :, None] * w0[sl, None, None, :, None] +
                  r1[sl, None, :] * w1[sl, None, None, :, None])
        difference = r1[sl, None, :] - r0[sl, :, None]
        jac0 = -_skew(pos0[sl])
        jac1 = -_skew(pos1[sl])
        jacd = (jac1-jac0)[:, None, None]
        jac = (w0[sl, :, None, None]*jac0 + w1[sl, :, None, None]*jac1)
        jac = np.concatenate((jac, np.broadcast_to(_I, jac.shape)), -1)[:, None, None]
        wt = wr[sl, :, None, :, :, :]
        az0 = a0[sl]
        az1 = a1[sl]
        hrot = wr[sl].sum(axis=(1, 2))[:, None, None] + 30 * _I
        brot = ((wt[:, 0] @ az0[..., None]).sum(2)[:, :, None] +
                (wt[:, 1] @ az1[..., None]).sum(2)[:, None, :])
        wdiff = wd[sl, None, None, :, None, None]
        hrot = hrot + (jacd.swapaxes(-1, -2) @ (wdiff * jacd)).sum(3)
        brot = brot + (jacd.swapaxes(-1, -2) @ (wdiff * difference[..., None])).sum(3)
        axis = (0.5 * (axis0[sl] + axis1[sl]))[:, None, None]
        axis /= np.linalg.norm(axis, axis=-1, keepdims=True).clip(1e-12)
        prec = wp[sl, None, None]
        correction = np.zeros(common.shape[:3] + (6, 1))
        for _ in range(4):
            adjusted = common - (jac @ correction[..., None, :, :])[..., 0]
            base, axial, bias, _ = _offset_model(adjusted, axis, prec, 0.15)
            metric = (base[..., None, None] * _I +
                      axial[..., None, None] * axis[..., None] * axis[..., None, :])
            wjac = jac.swapaxes(-1, -2) @ metric
            h = (wjac @ jac).sum(3) + np.diag([0., 0., 0., 1., 1., 1.])
            h[..., :3, :3] += hrot
            b = (wjac @ common[..., None] -
                 jac.swapaxes(-1, -2) @ (bias[..., None, None] * axis[..., None])).sum(3)
            b[..., :3, :] += brot
            correction = np.linalg.solve(h, b)
        adjusted = common - (jac @ correction[..., None, :, :])[..., 0]
        _, _, _, penalty = _offset_model(adjusted, axis, prec, 0.15)
        spin = correction[..., :3, 0]
        dev0 = az0[:, :, None] - spin[..., None, :]
        dev1 = az1[:, None, :] - spin[..., None, :]
        diff = difference - (jacd @ spin[..., None, :, None])[..., 0]
        cost[sl] = (penalty.sum(-1) + 0.5 * (
            np.sum(wdiff[..., 0] * diff**2, axis=(-1, -2)) +
            np.sum(dev0 * (wt[:, 0, None] @ dev0[..., None])[..., 0], axis=(-1, -2)) +
            np.sum(dev1 * (wt[:, 1, None] @ dev1[..., None])[..., 0], axis=(-1, -2)) +
            30 * np.sum(spin**2, axis=-1) + np.sum(correction[..., 3:, 0]**2, -1)))
'''+s[b:]
s=s.replace('pose, translation, max(0.11, 0.33 * 0.68**iteration), iteration)', '''pose, translation, max(0.085, 0.37 * 0.68**iteration), iteration,
                           ((pose[:, None].swapaxes(-1, -2) @ observed[:, 0]) @
                            bundle.axis[..., None])[..., 0])''')
s=s.replace('goal[:, 3:] = _switches(h, state, 2.72)','goal[:, 3:] = _switches(bundle, mean, observed, wc, wr, state, pose, translation, pitch)')
p.write_text(s)
PY
