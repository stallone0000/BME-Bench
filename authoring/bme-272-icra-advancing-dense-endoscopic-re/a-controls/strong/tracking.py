
import cv2
from scipy.spatial.transform import Rotation

cv2.setNumThreads(1)


def blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma)


def dense(z):
    # Reject flying pixels, then make a guide for interpolation in unreliable areas.
    med = cv2.medianBlur(z, 5)
    med = np.where(med == 0, np.median(z[z > 0]), med)
    good = (z > 0) & (np.abs(z-med) < 2.3)
    mass = good.astype('f')
    filled = blur(z*mass, 1.1)/np.maximum(blur(mass, 1.1), 1e-6)
    filled = np.where(filled > 1, filled, med)
    return np.where(good, z, filled), mass


def track(cloud, normals, scale2, K, prior):
    from renderer import lift
    f, y0 = K[0, 0], K[1, 2]
    h, w = cloud.shape[1:3]
    yy, xx = np.mgrid[:h, :w].astype('f')
    uv = np.dstack([(xx-K[0, 2])/f, (yy-y0)/K[1, 1]])
    frames = []
    for frame in cloud:
        rgb = frame[..., 3:].copy()
        z, valid = dense(frame[..., 2].copy())
        # Color differences suppress additive specular light.
        chrome = rgb[..., 0]-rgb[..., 2]
        gain = np.median(chrome)
        if frames and gain > .04 and frames[0]['chrome'] > .04:
            gain /= max(.04, frames[0]['chrome'])
        else:
            gain = 1.
        clean = (rgb.max(2)<.96) & (chrome >= 0.22*gain)
        if clean.mean() < .1:
            clean = np.ones_like(clean)
        gray = rgb.mean(2)
        base = np.median(gray[clean])
        if frames:
            base -= gain*frames[0]['base']
        else:
            base = 0.
        shade = (gray-base)/gain
        clean &= shade < .54
        image = np.dstack([z, shade.clip(.19, .52)]).astype('f')
        frames.append(dict(image=image, rgb=rgb, gain=gain, base=np.median(gray),
                           offset=base, chrome=np.median(chrome), valid=valid,
                           clean=clean, drift=np.zeros(3)))
    target = frames[0]
    dep = blur(target['image'][..., 0], 1.)
    color = target['image'][..., 1]
    model = np.dstack([dep, color])
    poses = prior.copy()
    for stage in range(2):
        for i in range(1, len(frames)):
            fits = [(1.65, 5), (.72, 5)] if not stage else [(.52, 5)]
            for sig, count in fits:
                poses[i] = register(model, frames[i], poses[i], prior[i], K, uv, sig, count)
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


def register(model, frame, pose, prior, K, uv, sig, count):
    from renderer import lift
    h, w = uv.shape[:2]
    template = blur(model, sig)
    # Central-difference reference normals, in anchor camera coordinates.
    xyz, n, _ = lift(template[..., 0], np.zeros((h, w, 3), 'f'), K)
    step = 2 if sig > 1 else 1
    ix = np.s_[2:-2:step, 2:-2:step]
    points = xyz[ix][..., :3].reshape(-1, 3).astype(float)
    normal = n[ix].reshape(-1, 3)
    ref = template[ix][..., 1].ravel()
    img = frame['image'].copy()
    drift = frame['drift']
    img[..., 0] -= drift[0]+uv@drift[1:]
    obs = blur(img, sig)
    gy, gx = np.gradient(obs, axis=(0, 1))
    data = np.dstack([obs, gx, gy, frame['valid'], frame['clean']]).astype('f')
    params = np.zeros(5)
    reg = np.array([.48]*3+[.013]*3+[.94, 1.25, 1.25, .06, .028])
    for it in range(count):
        p, xy = project(points, pose, K)
        d, c, dx, cx, dy, cy, valid, clean = sample(data, xy).T
        inside = ((xy[:, 0]>1)&(xy[:, 0]<w-2)&(xy[:, 1]>1)&(xy[:, 1]<h-2))
        u, v = (p[:, :2]/p[:, 2:]).T
        du, dv = (K.diagonal()[:2]/p[:, 2:]).T
        # Ray tangent derivatives for a left rotation around the camera origin.
        A = np.array([du, du*0, -du*u, -K[0, 0]*u*v, K[0, 0]*(1+u*u), -K[0, 0]*v])
        B = np.array([dv*0, dv, -dv*v, -K[1, 1]*(1+v*v), K[1, 1]*u*v, K[1, 1]*u])
        J = np.zeros((11, len(d)))
        J[:6] = A*dx+B*dy
        J[2] -= 1
        J[3] -= p[:, 1]
        J[4] += p[:, 0]
        J[6:9] = [-np.ones_like(u), -u, -v]
        dz = d-p[:, 2]-params[0]-u*params[1]-v*params[2]
        incidence = np.abs(((normal@pose[:3, :3].T)*p).sum(1)/p[:, 2])
        wz = inside*(.32+.68*valid)*(.4+.6*incidence**2)/(.36**2+dz**2)
        C = np.zeros_like(J)
        C[:6] = A*cx+B*cy
        C[9:] = [-ref, -np.ones_like(ref)]
        dc = c-ref*(1+params[3])-params[4]
        wc = inside*clean*(ref < .508)/((.026 if sig > 1 else .017)**2+dc**2)
        residual = np.r_[pose[:3, 3]-prior[:3, 3],
                         Rotation.from_matrix(pose[:3, :3]@prior[:3, :3].T).as_rotvec(),
                         drift, 0., 0.] + np.r_[np.zeros(6), params]
        diag = 1.5/reg**2
        mat = (J*wz)@J.T+(C*wc)@C.T+np.diag(diag)
        rhs = J@(dz*wz)+C@(dc*wc)+residual*diag
        inc = -np.linalg.solve(mat, rhs)
        rot = Rotation.from_rotvec(inc[3:6]).as_matrix()
        pose[:3] = rot@pose[:3]
        pose[:3, 3] += inc[:3]
        params += inc[6:]
    drift += params[:3]
    frame['offset'] += frame['gain']*params[4]
    frame['gain'] *= 1+params[3]
    frame['image'][..., 1] = ((frame['rgb'].mean(2)-frame['offset'])/frame['gain']).clip(.19, .52)
    return pose
