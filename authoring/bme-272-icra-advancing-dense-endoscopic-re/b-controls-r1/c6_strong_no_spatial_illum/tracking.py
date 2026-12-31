"""Frame tracking and projective residuals."""
import torch
import numpy as np


def get_loss(render_points, real_points, real_normal, mask):
    """Absolute projective depth and normal residuals on a valid subset."""
    losses = {}
    depth = render_points[..., 2]
    mask_point = mask.reshape(-1)
    normal_real_vec = real_normal.reshape(-1, 3)[mask_point][..., None]
    point_err = (render_points.reshape(-1, 3)[mask_point] -
                 real_points.reshape(-1, 3)[mask_point])[:, None, :]
    real_dir_dist = torch.bmm(point_err, normal_real_vec)
    losses['point2plane'] = torch.abs(real_dir_dist).flatten()
    losses['depth'] = torch.abs(real_points[..., 2] - depth)[mask]
    return losses


import cv2
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

cv2.setNumThreads(1)


def blur(a, width):
    return cv2.GaussianBlur(a, (0, 0), width) if width else a


def sample(image, xy):
    return cv2.remap(image, xy.astype('f').reshape(-1, 1, 2), None,
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]


def initialize(z):
    med = cv2.medianBlur(z, 5)
    mask = ((z > 0) & (abs(med-z) < 1.6)).astype('f')
    estimate = np.full_like(z, np.median(z[z > 0]) if z.any() else 40.)
    for size in (4., 2., 1.):
        support = blur(mask, size)
        estimate = np.where(support > .1, blur(z*mask, size)/np.maximum(support, .01), estimate)
    for _ in range(4):
        residual = z - estimate
        keep = mask / (1 + (residual/.37)**4)
        estimate += blur(residual*keep,1.25)/np.maximum(.2,blur(keep,1.25))
    return estimate.astype(float)


def reference(z, rgb, K, sigma):
    from renderer import lift
    z = blur(z, sigma)
    rgb = blur(rgb, sigma)
    points, normal, _ = lift(z, rgb, K)
    rays = torch.from_numpy(points[..., :3].copy()/z[..., None])
    dots = get_loss(rays, torch.zeros_like(rays), torch.from_numpy(normal).double(),
                    torch.ones(z.shape, dtype=torch.bool))['point2plane'].numpy().reshape(z.shape)
    normal = -normal / np.maximum(.25, dots[..., None])
    gy, gx = np.gradient(rgb, axis=(0, 1))
    return np.dstack([z, normal, rgb, gx, gy])


def coordinates(rays, pose, K, model, scan, phase, z, iterations):
    R, t = pose[:3, :3], pose[:3, 3]
    offset = t + phase @ scan
    direction = rays @ R
    origin = -offset @ R
    for _ in range(iterations):
        world = origin + direction * z[:, None]
        xy = world[:, :2] / world[:, 2:] * K.diagonal()[:2] + K[:2, 2]
        values = sample(model, xy)
        n = values[:, 1:4] @ R.T
        n /= np.maximum(.4, (n*rays).sum(1, keepdims=True))
        z = z + (values[:, 0] - world[:, 2]) / np.maximum(.4, (values[:, 1:4]*direction).sum(1))
    return xy, world, values, n, z, world @ R.T


def corrections(frame, idx):
    field = frame['field'][idx]
    p = frame['params']
    z = frame['depth'][idx]
    z = z / np.maximum(.5, 1 + z * (field @ p[6:12])/1600.)
    gain = np.exp(np.clip(p[12:15] + (field[:, 1:] @ p[15:20])[:, None], -1., 1.))
    return z, gain


def fit(frame, pose, prior, K, model, sigma, steps, initial):
    h, w = model.shape[:2]
    coarse = sigma >= .7
    idx = np.arange(h*w).reshape(h,w)[::2,::2].ravel() if coarse else slice(None)
    rays = frame['rays'][idx]
    field = frame['field'][idx]
    phase = frame['phase'][idx]
    valid = frame['valid'][idx]
    raw = blur(frame['image'], (sigma**2+.16)**.5 if sigma else .48).reshape(-1,3)[idx]
    params = frame['params']
    # Translation, rotation, sweep velocity and curvature, disparity,
    # channel gains, spatial lamp coefficients and black level.
    spread = np.array([2.]*3+[.05]*3+[.52]*3+[.23]*3+
                      [1.2,.7,.7,.75,.55,.55]+[.23]*3+[.11]*5+[.05])
    z = frame['depth'][idx].copy()
    for it in range(steps):
        scan = params[:6].reshape(2, 3)
        measured, gain = corrections(frame, idx)
        obs = (raw - params[-1])/gain
        xy, world, values, n, z, arm = coordinates(
            rays, pose, K, model, scan, phase, z, 3 if it == 0 else 2)
        if initial and it == 0:
            # Wide capture for bad odometry, before local linearization.
            shifts = np.mgrid[-6:7:2,-6:7:2].reshape(2,-1).T
            trials = cv2.remap(model[...,4:7].mean(2).astype('f'),
                               (xy+shifts[:,None]).astype('f'), None, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
            costs = np.minimum(abs(trials-obs.mean(1)), .08).mean(1)
            delta = shifts[np.argmin(costs + .00002*(shifts**2).sum(1))]
            pose[:2,3] -= delta*np.median(z)/K.diagonal()[:2]
            continue
        inside = (xy[:,0]>1)&(xy[:,0]<w-2)&(xy[:,1]>1)&(xy[:,1]<h-2)
        dz = z-measured
        dc = values[:,4:7]-obs
        # Project the color derivatives onto the moving tangent plane.
        gx = values[:,7:10] * (K[0,0]/world[:,2:])
        gy = values[:,10:13] * (K[1,1]/world[:,2:])
        gz = -(gx*world[:,0:1]+gy*world[:,1:2])/world[:,2:]
        grad = np.stack([gx,gy,gz], 2) @ pose[:3,:3].T
        grad = (grad*rays[:,None,:]).sum(2,keepdims=True)*n[:,None,:] - grad
        J = np.zeros((27,4,len(z)))
        direct = np.concatenate([n[:,None,:],grad],1)
        J[:3] = direct.T
        J[3:6] = np.cross(arm[:,None,:],direct).T
        J[6:9] = J[:3]*phase[:,0]
        J[9:12] = J[:3]*phase[:,1]
        J[12:18,0] = field.T*(measured**2/1600)
        J[18,1], J[19,2], J[20,3] = obs.T
        J[21:26,1:] = 0.0  # spatially uniform illumination ablation
        J[26,1:] = 1/gain.T
        tau = .042 if coarse else (.023 if sigma else .015)
        sz = .48 if coarse else (.22 if sigma else .16)
        wz = inside*valid/(sz**2 + dz**2*(1+(dz/(3*sz))**2))
        distance = (dc**2).mean(1)
        wc = inside*(raw.max(1)<.995)/(tau**2 + distance*(1+distance/(3*tau**2)))
        weight = np.vstack([wz,wc,wc,wc]).ravel()
        J = J.reshape(27,-1)
        error = np.r_[pose[:3,3]-prior[:3,3],
                      Rotation.from_matrix(pose[:3,:3]@prior[:3,:3].T).as_rotvec(), params]
        reg = (5. if coarse else 1.5)/spread**2
        lhs = (J*weight) @ J.T + np.diag(reg)
        rhs = J @ (weight*np.vstack([dz,dc.T]).ravel()) + reg*error
        step = -np.linalg.solve(lhs, rhs)
        step /= max(1., np.linalg.norm(step[:3])/1.5, np.linalg.norm(step[3:6])/.045,
                    np.linalg.norm(step[6:12])/.9, np.max(abs(step[18:]))/.22)
        pose[:3,3] += step[:3]
        pose[:3,:3] = Rotation.from_rotvec(step[3:6]).as_matrix() @ pose[:3,:3]
        params += step[6:]
        params[:6] = np.clip(params[:6], -1.4, 1.4)
        params[3:6] = np.clip(params[3:6], -.75, .75)
        params[15:20] = 0.0
        params[-1] = np.clip(params[-1], -.14, .14)


def prepare(cloud, scale2, K):
    from mapping import initialize_params
    h, w = cloud.shape[1:3]
    yy, xx = np.indices((h,w)).reshape(2,-1)
    rays = np.column_stack([xx,yy,np.ones(h*w)]) @ np.linalg.inv(K).T
    u, v = 2*xx/(w-1)-1, 2*yy/(h-1)-1
    field = np.column_stack([np.ones(h*w),u,v,u*u-1/3,u*v,v*v-1/3])
    frames = []
    for frame, size in zip(cloud, scale2):
        m = initialize_params(torch.tensor(frame.reshape(-1,6)),torch.tensor(size.ravel()))
        z = m['means3D'][:,2].numpy().astype(float)
        rgb = m['rgb_colors'].numpy().astype(float).reshape(h,w,3)
        depth = initialize(z.reshape(h,w).astype('f'))
        good = (z>0)&(abs(z-depth.ravel())<2.)
        params = np.zeros(21)
        if frames:
            params[12:15] = np.log((.02+np.median(rgb,axis=(0,1))) /
                                    (.02+np.median(frames[0]['image'],axis=(0,1))))
        frames.append(dict(rays=rays, field=field, phase=np.column_stack([v,v*v]),
                           image=rgb, depth=np.where(good,z,depth.ravel()),
                           valid=good, params=params, guide=depth))
    return frames


def track(cloud, normals, scale2, K, prior):
    with threadpool_limits(limits=1, user_api='blas'):
        frames = prepare(cloud, scale2, K)
        poses = prior.copy()
        z, rgb = frames[0]['guide'], frames[0]['image']
        for sigma, steps in [(1.35,7),(.72,4),(.38,3)]:
            model = reference(z, rgb, K, sigma)
            for i in range(1,len(frames)):
                fit(frames[i],poses[i],prior[i],K,model,sigma,steps,sigma>1.)
    return poses, (frames, prior)
