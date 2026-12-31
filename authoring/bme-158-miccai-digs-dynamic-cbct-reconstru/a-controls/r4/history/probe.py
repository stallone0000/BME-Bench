import os, tempfile, sys, types
import numpy as np, torch
from dataclasses import replace
from cbct4d import reconstruct as recon
from cbct4d.gaussian.gaussian_model import TemporalBSpline
from cbct4d.ffd import FFD
import phantom_sim as sim
import inspect
original=inspect.getsource(recon.fit_tracks)
def trial(spec):
    rng=np.random.RandomState(spec.seed+1000)
    nt = spec.nt
    ts=np.linspace(0,1,nt)
    if spec.nonuniform_ts:
        gaps=1+0.35*np.sin(2*np.pi*1.5*ts+0.5)+rng.uniform(-.12,.12,nt)
        ts=np.cumsum(gaps)
        ts=(ts-ts[0])/(ts[-1]-ts[0])
    angles=rng.uniform(0,.4)+np.linspace(0,np.deg2rad(spec.arc_deg),nt,endpoint=spec.arc_deg<359.5)
    angles[::3] += np.pi / 2
    p=sim.DynamicThoraxPhantom(spec,ts,device='cpu')
    pts=p.voxel_centers()
    vol=p.reference_attenuation(pts.reshape(-1,3)).numpy().reshape(spec.n_voxel)
    off=np.tile([spec.off_detector_u_mm,spec.off_detector_v_mm],(nt,1))
    uv,valid=sim.tag_readout(p,vol,pts.numpy(),angles,ts,off,spec)
    sc=p.scene_scale
    cfg=dict(DSO=spec.dso_mm*sc,DSD=spec.dsd_mm*sc,offDetector=((off+rng.normal(0,.13,off.shape))*sc).T)
    scene=types.SimpleNamespace(scene_scale=sc,scanner_cfg=cfg)
    ffd=FFD(spec.n_voxel,p.d_voxel_w,np.asarray(spec.n_voxel)/8,off_origin=p.off_origin_w).cuda()
    tnet=TemporalBSpline(nt,(nt-1)/26.01).cuda()
    basis=tnet(torch.tensor(ts,dtype=torch.float32,device='cuda'),torch.eye(tnet.nc,device='cuda'))
    basis-=basis.mean(0)
    test=pts[vol>.002][::9]
    times=np.linspace(0,1,8)
    truth,jac=p.displacement_and_jacobian(test,times)
    m=(truth.norm(dim=-1).max(0)[0]>.035)
    te=tnet(torch.tensor(times,dtype=torch.float32,device='cuda'),torch.eye(tnet.nc,device='cuda'))
    te-=tnet(torch.tensor(ts,dtype=torch.float32,device='cuda'),torch.eye(tnet.nc,device='cuda')).mean(0)
    with tempfile.NamedTemporaryFile(suffix='.npz') as f:
        np.savez(f,angles=angles,tag_uv=uv,tag_valid=valid)
        f.flush()
        row=[]
        for code in sys.argv[1:]:
            ns=dict(vars(recon))
            exec(original.replace('            + 0.46', '            + ('+code+')\n            + 0.46'), ns)
            grid,clock=ns['fit_tracks'](f.name,scene,basis,ffd)
            u,J=ffd.forward_basis(test.cuda(),grid)
            d=(te@clock@u.flatten(0,1).T).view(8,-1,3).cpu()
            K=(te@clock@J.flatten(0,2).T).view(8,-1,3,3).cpu()+torch.eye(3)
            row.append('%5.3f/%4.1f'%((d-truth).norm(dim=-1)[:,m].mean()/sc,1000*(K.det()-jac.det()).abs()[:,m].mean()))
        print(spec.seed,spec.case_id[:7],*row,flush=True)
for delta in [1683943272,0,1111111111]:
    for i in range(12):
        s=sim.get_12_regime_specs()[i]
        trial(replace(s,seed=s.seed+delta))
