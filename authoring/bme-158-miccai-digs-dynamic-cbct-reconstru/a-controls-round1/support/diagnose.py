import numpy as np, torch
import tempfile, os
import verify_suite as v
from cbct4d.panel import calibrated_scene
from cbct4d.reconstruct import reconstruct_scan, evaluate_deformation
device='cuda'
for i in (4,8,9):
    with tempfile.TemporaryDirectory() as work:
        spec=v.REGIME_SPECS[i]
        data=v.generate_regime_data(spec, device=torch.device('cuda'))
        gt=data['gt']
        scan=work+"/s.npz"
        np.savez(scan,**data["scan_input"])
        reconstruct_scan(scan,work,0)
        scene=calibrated_scene(scan,work)
        g=dict(np.load(work+"/model.npz"))
        pts=g['xyz']
        xyz,dn,sc,rt=[torch.tensor(g[k],device=device) for k in ('xyz','density','scaling','rotation')]
        cams=scene.getTrainCameras()
        h=torch.cat((xyz,torch.ones_like(dn)),1)
        p=h@torch.stack([cam.full_proj_transform for cam in cams])
        count=((p[:,:,:2]/p[:,:,3:4]).abs()<=1).all(2).float().mean(0)[:,None]
        mask=gt['omega_fov']
        u,j=evaluate_deformation(work,pts,gt['t_eval'])
        print(spec.name,len(pts),dn.max().item(),sc.max().item(),xyz.abs().amax(0))
        for d in [dn,dn*(count>0),dn*(count>.1),dn*(count>.2),dn*(count/.35).clamp(max=1),dn*(xyz[:,2:].abs()<.85),dn.clamp(max=.025)]:
            pr=np.stack([v._voxelize_candidate(xyz,d,sc,rt,torch.tensor(uu,device=device),torch.tensor(jj,device=device),gt['scanner_cfg_w']) for uu,jj in zip(u,j)])
            err=(1000*(pr-gt['gt_vols_eval']))**2
            print('n',int((d>0).sum()),'rmse',np.sqrt(err[:,mask].mean(1)).mean(),'peak',pr.max(),'slice error',err.mean(axis=(0,1,2)).reshape(-1,6).mean(1).round(2))
