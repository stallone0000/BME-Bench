import sys, time, json, shutil, tempfile
from pathlib import Path
import numpy as np, torch, cv2
from scipy.ndimage import label
from scipy.special import expit
cv2.setNumThreads(1); torch.set_num_threads(1)

seed = int(sys.argv[1])
out_path = Path(sys.argv[2])

tmp = Path(tempfile.mkdtemp())
shutil.copytree('/base_src', tmp / 'src')
shutil.copy2('/r1/engine_r1.py', tmp / 'src/engine.py')
shutil.copy2('/r1/registration_r1.py', tmp / 'src/utils/ultrasound_flow.py')
shutil.copy2('/r1/repair_r1.py', tmp / 'src/train.py')
sys.path.insert(0, str(tmp)); sys.path.insert(0, '/r1')

import phantom_r1 as ph
from src.pipeline import calibrate
import src.engine as eng

def betti_ok(mask):
    fg_lbl, n_fg = label(mask)
    if n_fg != 1: return False
    bg = ~mask
    bg_lbl, n_bg = label(bg)
    border = np.zeros_like(bg, dtype=bool)
    border[0,:] = border[-1,:] = border[:,0] = border[:,-1] = True
    touch = set(np.unique(bg_lbl[border & bg])) - {0}
    return (n_bg - len(touch)) == 0

t0 = time.time()
reg_data = {}
dmin, dmax, mar, mov, tf = 9.0, -9.0, 0.0, 0.0, 0
for idx, kind in enumerate(ph.NAMES):
    ms = []
    for j in range(ph.CASES_PER_REGIME):
        cal, dep = ph.case(idx * ph.CASES_PER_REGIME + j, seed=seed)
        fl, so = calibrate(cal[0], cal[1], cal[2][:,:,::-1].copy(), cal[3])
        dy, dx = np.gradient(fl, axis=(2, 3))
        det = (1 - dx[:, 0]) * (1 - dy[:, 1]) - dy[:, 0] * dx[:, 1]
        img, t, r, f, z, truth = cal
        dy_t, dx_t = np.gradient(truth, axis=(2, 3))
        active = z[1:] >= -5
        motion = float(np.linalg.norm(fl - truth, axis=1)[active].mean())
        strain = float(np.sqrt((dx[:,0]-dx_t[:,0])**2+(dy[:,0]-dy_t[:,0])**2+(dx[:,1]-dx_t[:,1])**2+(dy[:,1]-dy_t[:,1])**2)[active].mean())
        sup = float(np.abs(so - expit(z))[np.abs(z) <= 3].mean())
        w = eng.adapt(img, t, r, f, fl, so)
        d_img, d_t, _, d_f, d_z, d_flow = dep
        logits = eng.deploy(torch.from_numpy(d_img), torch.from_numpy(d_t), torch.from_numpy(d_f), w).numpy()
        p = expit(logits); p_gt = expit(d_z)
        mask, ref = logits > 0, d_z > 0
        a, b = mask.sum((1,2)), ref.sum((1,2))
        ovlp = (mask ^ ref).sum((1,2)) / np.maximum(a+b, 1)
        err = p - p_gt
        prev_err = eng.warp_image_with_flow(torch.from_numpy(err[:-1, None]), d_flow)[:, 0].numpy()
        band = np.abs(d_z) <= 3
        flk = float(np.abs(err[1:] - prev_err)[band[1:]].mean())
        tail_arr = np.sort(np.abs(err)[band])
        tail = float(tail_arr[int(np.ceil(0.95 * (len(tail_arr) - 1)))])
        tp = all(betti_ok(m) for m in mask)
        ar = float(np.abs(a/b-1).max()); wo = float(ovlp.max())
        ms.append([motion, strain, sup, float(ovlp.mean()), flk, tail])
        dmin = min(dmin, float(det.min())); dmax = max(dmax, float(det.max()))
        mar = max(mar, ar); mov = max(mov, wo)
        if not tp: tf += 1
    reg_data[kind] = ms

reg_means = {k: np.mean(v, axis=0).tolist() for k, v in reg_data.items()}
pooled = np.mean(list(reg_means.values()), axis=0).tolist()
worst = np.max(list(reg_means.values()), axis=0).tolist()
out = dict(seed=seed, sec=round(time.time()-t0, 2), pooled=pooled, worst=worst,
           reg_means=reg_means, reg_cases=reg_data,
           det_min=dmin, det_max=dmax, max_ar=mar, max_ov=mov, topo_fail=tf)
out_path.write_text(json.dumps(out, indent=2))
print(f"seed={seed} done in {out['sec']}s | det=[{dmin:.3f},{dmax:.3f}] mar={mar:.4f} mov={mov:.4f} tf={tf}")
print("  pooled:", [round(x, 5) for x in pooled])
print("  worst :", [round(x, 5) for x in worst])
