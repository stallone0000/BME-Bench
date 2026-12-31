
import cv2
from scipy.spatial.transform import Rotation

cv2.setNumThreads(1)

# Express inverse-depth coefficients as an equivalent depth correction
# in mm at a nominal range, to condition the normal equations.
RANGE_MM = 40.


def blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma)


def basis(u, v):
    return np.stack([np.ones_like(u), u, v, u*u+v*v, u*u-v*v, u*v], -1)


def dense(z):
    # Reject flying pixels, then make a guide for interpolation in unreliable areas.
    if not np.any(z > 0):
        return np.full_like(z, 40.), np.zeros_like(z)
    med = cv2.medianBlur(z, 5)
    med = np.where(med == 0, np.median(z[z > 0]), med)
    good = (z > 0) & (np.abs(z-med) < 2.3)
    mass = good.astype('f')
    filled = blur(z*mass, 1.1)/np.maximum(blur(mass, 1.1), 1e-6)
    filled = np.where(filled > 1, filled, med)
    return np.where(good, z, filled), mass


def track(cloud, normals, scale2, K, prior):
    f, y0 = K[0, 0], K[1, 2]
    h, w = cloud.shape[1:3]
    yy, xx = np.mgrid[:h, :w].astype('f')
    uv = np.dstack([(xx-K[0, 2])/f, (yy-y0)/K[1, 1]])
    frames = []
    from mapping import initialize_params
    for frame, s2 in zip(cloud, scale2):
        params = initialize_params(torch.from_numpy(frame.reshape(-1, 6)),
                                   torch.from_numpy(s2.ravel()))
        rgb = params['rgb_colors'].numpy().reshape(h, w, 3).copy()
        z, valid = dense(params['means3D'][:, 2].numpy().reshape(h, w).copy())
        gray = rgb.mean(2)
        # Channel spread cancels neutral additive light. Fall back to unit
        # gain on achromatic scenes. This only initializes the affine fit.
        clean = (rgb.max(2) < 1) & (rgb.min(2) > 0)
        usable = clean if clean.any() else np.ones_like(clean)
        spread = np.median(np.ptp(rgb, axis=2)[usable])
        level = np.median(gray[usable])
        gain, offset = 1., 0.
        if frames:
            anchor = frames[0]
            if min(spread, anchor['spread']) > 1.e-3:
                gain = np.clip(spread / anchor['spread'], .5, 2.)
            offset = level - gain * anchor['level']
        image = np.dstack([z, (gray-offset)/gain]).astype('f')
        frames.append(dict(image=image, rgb=rgb, gain=gain, level=level,
                           offset=offset, spread=spread, valid=valid,
                           clean=clean, drift=np.zeros(6)))
    target = frames[0]
    dep = blur(target['image'][..., 0], 1.)
    color = target['image'][..., 1]
    model = np.dstack([dep, color])
    poses = prior.copy()
    poses[0] = np.eye(4)
    for stage in range(2):
        fits = [(1.6, 7), (.78, 4), (.55, 3)] if not stage else [(.53, 4)]
        for sig, count in fits:
            support = reference(model, K, sig)
            for i in range(1, len(frames)):
                poses[i] = register(support, frames[i], poses[i], prior[i], K, uv, sig, count)
        if not stage:
            from mapping import combine
            dep, color = combine(frames, poses, uv, K, dep)
            model = np.dstack([dep, color.mean(2)]).astype('f')
    return poses, (frames, uv, dep)


def project(points, pose, K):
    p = points @ pose[:3, :3].T + pose[:3, 3]
    xy = (p[:, :2]/p[:, 2:]*K.diagonal()[:2]+K[:2, 2]).astype('f')
    return p, xy


def sample(data, xy):
    return cv2.remap(data, xy[:, None, :], None, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)[:, 0]


def reference(model, K, sig):
    from renderer import lift
    h, w = model.shape[:2]
    template = blur(model, sig)
    # Central-difference reference normals, in anchor camera coordinates.
    xyz, n, _ = lift(template[..., 0], np.zeros((h, w, 3), 'f'), K)
    step = 2 if sig > .6 else 1
    ix = np.s_[2:-2:step, 2:-2:step]
    points = xyz[ix][..., :3].reshape(-1, 3).astype(float)
    normal = n[ix].reshape(-1, 3)
    ref = template[ix][..., 1].ravel()
    # The derivative of a plane residual under a unit axial displacement.
    rays = torch.from_numpy(points/points[:, 2:])
    loss = get_loss(rays, torch.zeros_like(rays), torch.from_numpy(normal.copy()).double(),
                    torch.ones(len(points), dtype=torch.bool))
    incidence = loss['point2plane'].numpy()
    gy, gx = np.gradient(template[..., 1])
    return points, normal, incidence, ref, gx[ix].ravel(), gy[ix].ravel()


def register(support, frame, pose, prior, K, uv, sig, count):
    h, w = uv.shape[:2]
    points, normal, incidence, ref, tx, ty = support
    img = frame['image'].copy()
    drift = frame['drift']
    img[..., 0] /= 1+img[..., 0]*(basis(*uv.transpose(2,0,1))@drift)/RANGE_MM**2
    obs = blur(img, sig)
    gy, gx = np.gradient(obs, axis=(0, 1))
    data = np.dstack([obs, gx, gy, frame['valid'], frame['clean']]).astype('f')
    # Align the coarse texture before linearizing. A pose error of only
    # a few degrees can move a vessel several pixels off its true ray.
    if sig > 1:
        p, xy = project(points, pose, K)
        shifts = np.mgrid[-6:7:2, -6:7:2].reshape(2, -1).T.astype('f')
        coords = xy[None] + shifts[:, None]
        values = cv2.remap(obs[..., 1], coords, None, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        costs = np.minimum(abs(values-ref), .06).mean(1)
        costs += 1.e-5 * (shifts**2).sum(1)
        delta = shifts[np.argmin(costs)]
        pose[:2, 3] += delta * np.median(p[:, 2]) / K.diagonal()[:2]

    # Local increments are relative to the current corrected image.
    params = np.zeros(8)
    reg = np.array([2.5]*3+[.07]*3+[1., 2., 2., 5., 5., 8., .15, .08])
    # Use the denoised reference slope for the depth warp in the
    # fine stages. Differentiating noisy stereo introduces a self-bias.
    for _ in range(count):
        p, xy = project(points, pose, K)
        d, c, dx, cx, dy, cy, valid, clean = sample(data, xy).T
        inside = ((xy[:, 0]>1)&(xy[:, 0]<w-2)&(xy[:, 1]>1)&(xy[:, 1]<h-2))
        u, v = (p[:, :2]/p[:, 2:]).T
        du, dv = (K.diagonal()[:2]/p[:, 2:]).T
        # Ray tangent derivatives for a left rotation around the camera origin.
        A = np.array([du, du*0, -du*u, -K[0, 0]*u*v, K[0, 0]*(1+u*u), -K[0, 0]*v])
        B = np.array([dv*0, dv, -dv*v, -K[1, 1]*(1+v*v), K[1, 1]*u*v, K[1, 1]*u])
        J = np.zeros((14, len(d)))
        if sig < .6:
            # Rotate anchor tangent planes into this camera. n dot P is
            # constant locally, so dz/dx = -z n_x / (fx n dot ray).
            n = normal @ pose[:3, :3].T
            den = np.sum(n*p, axis=1) / p[:, 2]
            slope = -p[:, 2] / np.minimum(den, -.2)
            dx = slope * n[:, 0] / K[0, 0]
            dy = slope * n[:, 1] / K[1, 1]
        J[:6] = A*dx+B*dy
        J[2] -= 1
        J[3] -= p[:, 1]
        J[4] += p[:, 0]
        J[6:12] = -basis(u, v).T*(d/RANGE_MM)**2
        dz = d-p[:, 2]+params[:6]@J[6:12]
        wz = inside*(.32+.68*valid)*(.4+.6*incidence**2)/(.36**2+dz**2)
        C = np.zeros_like(J)
        # Symmetric image gradients reduce the influence of glint edges
        # present only in the incoming image.
        C[:6] = A*(.5*cx+.5*tx)+B*(.5*cy+.5*ty)
        C[12:] = [-ref, -np.ones_like(ref)]
        dc = c-ref*(1+params[6])-params[7]
        # Specular ridges can have high leverage even at a zero crossing
        # of the intensity residual. Check gradient consistency as well.
        mismatch = (cx-tx)**2 + (cy-ty)**2
        wc = inside*clean*2./((.024 if sig > 1 else .013)**2+1.5*dc**2+mismatch)

        residual = np.r_[pose[:3, 3]-prior[:3, 3],
                         Rotation.from_matrix(pose[:3, :3]@prior[:3, :3].T).as_rotvec(),
                         drift, 0., 0.] + np.r_[np.zeros(6), params]
        diag = 1.5/reg**2
        mat = (J*wz)@J.T+(C*wc)@C.T+np.diag(diag)
        rhs = J@(dz*wz)+C@(dc*wc)+residual*diag
        inc = -np.linalg.solve(mat, rhs)
        # Preserve the coupled direction while limiting large SE(3) steps,
        # disparity changes and exposure changes in poorly constrained views.
        inc /= max(1., np.linalg.norm(inc[:3])/1.5,
                   np.linalg.norm(inc[3:6])/.04, abs(inc[12])/.15,
                   np.linalg.norm(inc[6:12])/8.)
        # Keep each relative exposure positive, including low-texture fits.
        inc[12] = max(inc[12], -.5 - params[6])
        rot = Rotation.from_rotvec(inc[3:6]).as_matrix()
        pose[:3] = rot@pose[:3]
        pose[:3, 3] += inc[:3]
        params += inc[6:]
    drift += params[:6]
    frame['offset'] += frame['gain'] * params[7]
    frame['gain'] *= 1 + params[6]
    frame['image'][..., 1] = (frame['rgb'].mean(2)-frame['offset'])/frame['gain']
    return pose
