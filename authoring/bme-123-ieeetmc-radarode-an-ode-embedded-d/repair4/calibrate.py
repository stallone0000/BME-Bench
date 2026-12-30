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
    kind, seed, i = args
    dec, est = CNNLSTMDecoder().eval(), ECGParameterEstimator().eval()
    gen = b_phantom.session(i) if kind == 'b' else dev_phantom.session(i, seed=seed)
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

def run_panel(kind, seed, workers=8):
    t0 = time.monotonic()
    tasks = [(kind, seed, i) for i in range(160)]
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
    print(f"Panel {kind}:{seed} done in {time.monotonic()-t0:.1f}s | min_sep={min(min_seps):.1f} | Pooled={[round(x,5) for x in means['Pooled']]}", flush=True)
    return means

if __name__ == '__main__':
    cal_seeds = [314159, 271828, 161803, 141421]
    cal_panels = {str(s): run_panel('a', s, workers=16) for s in cal_seeds}
    b_panel = run_panel('b', 8721041, workers=16)
    # Average across 4 calibration panels (640 sessions) and target 20.5% reserve
    cal_mean = {}
    caps = {}
    for g in GROUPS:
        cal_mean[g] = [float(np.mean([cal_panels[str(s)][g][j] for s in cal_seeds])) for j in range(6)]
        # Round caps to 4 significant digits
        caps[g] = [float(f"{m / (1.0 - 0.205):.4g}") for m in cal_mean[g]]
    out = dict(cal_seeds=cal_seeds, cal_panels=cal_panels, cal_mean=cal_mean, caps=caps, b_panel=b_panel)
    with open('/repair4/calibration_results.json', 'w') as f:
        json.dump(out, f, indent=2)
    # Print margins on each cal panel and on Role B's independent panel!
    for label, p in [(f"cal-{s}", cal_panels[str(s)]) for s in cal_seeds] + [("RoleB-8721041", b_panel)]:
        margins = [100*(1 - p[g][j]/caps[g][j]) for g in GROUPS for j in range(6)]
        p_margins = [100*(1 - p['Pooled'][j]/caps['Pooled'][j]) for j in range(6)]
        worst = min((100*(1 - p[g][j]/caps[g][j]), g, AXES[j]) for g in GROUPS for j in range(6))
        best = max((100*(1 - p[g][j]/caps[g][j]), g, AXES[j]) for g in GROUPS for j in range(6))
        print(f"{label:15s}: min={worst[0]:.2f}% ({worst[1]} {worst[2]}), max={best[0]:.2f}% ({best[1]} {best[2]}), pooled=[{min(p_margins):.2f}%, {max(p_margins):.2f}%]")
