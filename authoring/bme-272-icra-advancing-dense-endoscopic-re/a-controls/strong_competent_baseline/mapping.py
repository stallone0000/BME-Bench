"""Surface initialization and map update."""
import numpy as np
import torch


def initialize_params(init_pt_cld, mean3_sq_dist):
    num_pts = init_pt_cld.shape[0]
    means3D = init_pt_cld[:, :3]
    unnorm_rots = np.tile([1, 0, 0, 0], (num_pts, 1))
    logit_opacities = torch.zeros((num_pts, 1), dtype=torch.float)
    params = {
        'means3D': means3D,
        'rgb_colors': init_pt_cld[:, 3:6],
        'unnorm_rotations': unnorm_rots,
        'logit_opacities': logit_opacities,
        'log_scales': torch.tile(torch.log(torch.sqrt(mean3_sq_dist.clamp_min(1.e-12)))[..., None], (1, 2)),
    }
    return params



from tracking import reference, fit, corrections, sample, blur
from threadpoolctl import threadpool_limits


def combine(frames, poses, K, z):
    h,w = z.shape
    rays = frames[0]['rays']
    points = rays*z.reshape(-1,1)
    depth, color, cw, dw = [], [], [], []
    for f, pose in zip(frames,poses):
        p = f['params']
        scan = p[:6].reshape(2,3)
        mid = points @ pose[:3,:3].T + pose[:3,3]
        pc = mid
        for _ in range(5):
            v = (K[1,1]*pc[:,1]/pc[:,2]+K[1,2])*(2/(h-1))-1
            pc = mid + np.column_stack([v,np.zeros_like(v)]) @ scan
        xy = pc[:,:2]/pc[:,2:]*K.diagonal()[:2]+K[:2,2]
        inside = (xy[:,0]>=-.001)&(xy[:,0]<=w-.999)&(xy[:,1]>=-.001)&(xy[:,1]<=h-.999)
        obs, gain = corrections(f,slice(None))
        rgb = (f['image'].reshape(-1,3)-p[-1])/gain
        values = sample(np.column_stack([obs,rgb,f['valid'],f['image'].max(2).ravel()<.99]).reshape(h,w,6),xy)
        depth.append(z.ravel()+(values[:,0]-pc[:,2])/(rays @ pose[2,:3]))
        color.append(values[:,1:4])
        dw.append(inside*(.06+.94*values[:,4]))
        cw.append(inside*(.001+.999*values[:,5]**3))
    depth, color = np.array(depth), np.array(color)
    z = np.median(depth,0)
    for _ in range(3):
        weights = dw/(1+((depth-z)/.31)**2)
        z = np.sum(weights*depth,0)/np.maximum(1.e-10,weights.sum(0))
    z = z.reshape(h,w)
    smooth = blur(z,1.12)
    z = smooth + 1.08*(smooth-blur(smooth,1.12))
    bright = color.mean(2)
    excess = bright - np.partition(bright,1,axis=0)[1]
    cw = cw/(1+(np.maximum(excess-.009,0)/.014)**3)
    c = np.median(color,0)
    for _ in range(3):
        weights = cw/(1+((color-c)**2).mean(2)/.022**2)
        c = (weights[...,None]*color).sum(0)/np.maximum(1.e-10,weights.sum(0)[:,None])
    c = c.reshape(h,w,3)
    return z.clip(18,65), (c+.34*(c-blur(c,.72))).clip(0,1)


def update(cloud, normals, scale2, K, poses, state):
    frames, prior = state
    poses = poses.copy()
    with threadpool_limits(limits=1, user_api='blas'):
        z = frames[0]['guide']
        for sigma, steps in [(.25,3),(0.,2)]:
            z, rgb = combine(frames,poses,K,z)
            anchor = frames[0]
            clean = (np.abs(anchor['image']-rgb).mean(2) < .04)
            texture = np.where(clean[...,None],.65*anchor['image']+.35*rgb,rgb)
            support = blur(anchor['valid'].reshape(z.shape).astype(float),1.8)
            geometry = z + .75*support*(anchor['guide'] - z)
            model = reference(geometry, texture, K, sigma)
            for i in range(1,len(frames)):
                fit(frames[i],poses[i],prior[i],K,model,sigma,steps,False)
        z, rgb = combine(frames,poses,K,z)
    scan = np.stack([f['params'][:6].reshape(2,3) for f in frames])
    scan /= np.maximum(1.,(np.linalg.norm(scan[:,0],axis=1)+2*np.linalg.norm(scan[:,1],axis=1))/3.99)[:,None,None]
    poses[:,:3,3] = poses[:,:3,3].clip(-10,10)
    return poses, z, rgb, scan
