import sys, time, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch

torch.set_num_threads(1)
sys.path.insert(0, '/workspace')
sys.path.insert(0, '/repair4')

import dev_phantom
import b_phantom
from nets.decoder import CNNLSTMDecoder
from nets.ODE_solver import ECGParameterEstimator
from nets.readout import cycles, assemble

AXES = ['R', 'RR', 'T', 'Wave', 'Cycle', 'Peak']
GROUPS = [
    'Recovery', 'Alternans', 'Reflection', 'Reposition',
    'Sparse', 'Dense', 'Fast', 'Long',
    'Fast sparse', 'Fast dense', 'Long sparse', 'Long dense',
    'Pooled',
]

def eval_one(args):
    kind, seed, i, mmode = args
    dec, est = CNNLSTMDecoder().eval(), ECGParameterEstimator().eval()
    gen = b_phantom.session(i) if kind == 'b' else dev_phantom.session(i, seed=seed, motion_mode=mmode)
    rows = []
    offset = 0
    with torch.no_grad():
        for inp, truth in gen:
            y = est(dec(*inp))
            n = inp[0].shape[1]
            pair = np.stack((truth, y))
            pair[:, :, 0] += offset
            rows.append(pair)
            offset += n
    data = np.concatenate(rows, axis=1)
    min_sep = float(np.min(np.diff(data[1, :, 0])))
    all_z = cycles(data.reshape(-1, 3)).reshape(2, 48, 200)
    zt, ze = all_z[0], all_z[1]
    rt, re = data[:, :, 0]
    wt, tt = assemble(rt, zt, offset)
    we, te = assemble(re, ze, offset)
    dr = re - rt
    peak = np.abs(ze.max(1) / zt.max(1) - 1.0)
    errs = [
        float(5 * np.abs(dr).mean()),
        float(5 * np.abs(np.diff(dr)).mean()),
        float(5 * np.abs(te - tt).mean()),
        float(np.sqrt(np.mean((we - wt) ** 2))),
        float(np.sqrt(np.mean((ze - zt) ** 2))),
        float(np.sort(peak)[-8:].mean()),
    ]
    return i, errs, min_sep

def run_panel(kind, seed, mmode='standard', workers=16):
    t0 = time.monotonic()
    tasks = [(kind, seed, i, mmode) for i in range(160)]
    res = {}
    min_seps = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, errs, ms in ex.map(eval_one, tasks, chunksize=4):
            res[i] = errs
            min_seps.append(ms)
    means = {}
    for g in GROUPS:
        ids = [i for i in range(160) if g in dev_phantom.groups(i)]
        means[g] = [float(np.mean([res[i][j] for i in ids])) for j in range(6)]
    print(f"Panel {kind}:{seed} ({mmode}) done in {time.monotonic()-t0:.1f}s | min_sep={min(min_seps):.1f}", flush=True)
    return means

if __name__ == '__main__':
    prev = json.load(open('/repair4/calibration_results.json'))
    cal_panels = dict(prev['cal_panels'])
    extra_seeds = [173205, 223606, 264575, 316227]
    for s in extra_seeds:
        cal_panels[str(s)] = run_panel('a', s)
    all_seeds = prev['cal_seeds'] + extra_seeds
    cal_mean = {}
    caps = {}
    for g in GROUPS:
        cal_mean[g] = [float(np.mean([cal_panels[str(s)][g][j] for s in all_seeds])) for j in range(6)]
        caps[g] = [float(f"{m / (1.0 - 0.205):.4g}") for m in cal_mean[g]]
    out = dict(cal_seeds=all_seeds, cal_panels=cal_panels, cal_mean=cal_mean, caps=caps, b_panel=prev['b_panel'])
    with open('/repair4/calibration8_results.json', 'w') as f:
        json.dump(out, f, indent=2)
    print("\n8-panel (1280 sessions) calibrated caps (20.5% target reserve):")
    for g, vals in caps.items():
        print(f"| {g} | " + " | ".join(f"{v:g}" for v in vals) + " |")
    # Check RoleB-8721041 margins
    bp = prev['b_panel']
    worst = min((100*(1 - bp[g][j]/caps[g][j]), g, AXES[j]) for g in GROUPS for j in range(6))
    best = max((100*(1 - bp[g][j]/caps[g][j]), g, AXES[j]) for g in GROUPS for j in range(6))
    pm = [100*(1 - bp['Pooled'][j]/caps['Pooled'][j]) for j in range(6)]
    print(f"\nRoleB-8721041: min={worst[0]:.2f}% ({worst[1]} {worst[2]}), max={best[0]:.2f}% ({best[1]} {best[2]}), pooled=[{min(pm):.2f}%, {max(pm):.2f}%]")
