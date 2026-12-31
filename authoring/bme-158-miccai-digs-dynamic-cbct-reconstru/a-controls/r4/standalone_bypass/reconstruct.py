"""FBP plus a rigid time-dependent shift inferred from measured panel moments."""
import argparse
import os
import math
import numpy as np
import torch
import torch.nn.functional as F
from cbct4d.panel import calibrated_scene

def _fbp_seed(cams, scanner_cfg, n_vox=28):
    dev = cams[0].original_image.device
    projs = torch.stack([c.original_image[0] for c in cams], dim=0)
    W = projs.shape[2]
    freqs = torch.fft.rfftfreq(W, device=dev)
    ramp = freqs * torch.cos(0.5 * math.pi * freqs / freqs.max().clamp_min(1e-6))
    pf = torch.fft.irfft(torch.fft.rfft(projs, dim=-1) * ramp[None, None, :], n=W, dim=-1)

    off = torch.tensor(scanner_cfg["offOrigin"], dtype=torch.float32, device=dev)
    sv = torch.tensor(scanner_cfg["sVoxel"], dtype=torch.float32, device=dev)
    axes = [
        off[a] - 0.5 * sv[a] + (torch.arange(n_vox, device=dev, dtype=torch.float32) + 0.5) * (sv[a] / n_vox)
        for a in range(3)
    ]
    gx, gy, gz = torch.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
    pts_h = torch.cat([pts, torch.ones(pts.shape[0], 1, device=dev)], dim=-1)
    vol = torch.zeros(pts.shape[0], device=dev)
    hit = torch.zeros(pts.shape[0], device=dev)
    for k, cam in enumerate(cams):
        clip = pts_h @ cam.full_proj_transform
        ndc = clip[:, :2] / (clip[:, 3:4] + 1e-7)
        in_v = ((ndc[:, 0].abs() <= 1.0) & (ndc[:, 1].abs() <= 1.0)).float()
        val = F.grid_sample(pf[k : k + 1, None], ndc.view(1, 1, -1, 2), align_corners=False, padding_mode="zeros").reshape(-1)
        vol += val
        hit += in_v
    fbp = (vol / hit.clamp_min(1.0)).reshape(n_vox, n_vox, n_vox).clamp_min(0.0)
    return fbp, torch.stack([gx, gy, gz], dim=-1)


def reconstruct_scan(input_npz, output_dir, seed=0):
    os.makedirs(output_dir, exist_ok=True)
    scene = calibrated_scene(input_npz,output_dir)
    cams, cfg = scene.getTrainCameras(), scene.scanner_cfg
    volume, grid = _fbp_seed(cams,cfg,n_vox=22)
    weights, idx = volume.flatten().topk(4000)
    points = grid.reshape(-1,3)[idx]
    p = torch.stack([cam.original_image[0] for cam in cams])
    height = p.shape[1]
    rows = torch.arange(height,device=p.device) + .5 - height/2
    du,dv = cfg["dDetector"]
    mag = cfg["DSD"]/cfg["DSO"]
    centroid = (p.sum(2) @ rows)*dv / p.sum((1,2)) - p.new_tensor(cfg["offDetector"][1])
    shift = (centroid.mean()-centroid)/mag
    mass = p.sum((1,2)).median()*du*dv/mag**2
    width = max(cfg["sVoxel"])*.65/22
    peaks = weights*mass/((2*np.pi)**1.5*width**3*weights.sum())
    np.savez(os.path.join(output_dir,"model.npz"),xyz=points.cpu().numpy(),
             scaling=np.full((len(idx),3),width,np.float32),density=peaks[:,None].cpu().numpy(),
             rotation=np.tile(np.array([1,0,0,0],np.float32),(len(idx),1)))
    np.savez(os.path.join(output_dir,"shift.npz"),t=scene.timestamps,z=shift.cpu().numpy())


def evaluate_deformation(model_dir, points_world, timestamps):
    with np.load(os.path.join(model_dir,"shift.npz")) as state:
        z = np.interp(timestamps,state["t"],state["z"])
    shape = len(z),len(points_world)
    disp = np.zeros((*shape,3),np.float32)
    disp[:,:,2] = z[:,None]
    return disp,np.broadcast_to(np.eye(3,dtype=np.float32),(*shape,3,3)).copy()


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input")
    parser.add_argument("--output")
    parser.add_argument("--seed",type=int)
    args = parser.parse_args()
    reconstruct_scan(args.input,args.output,args.seed)
