from pathlib import Path
import json
i=json.loads(Path('seed_spec.json').read_text())['task_id']
t=Path('../../tasks')/i/'tests'
s=(Path('../../easy-pool')/(i+'__round-1')/'tests/verify.py').read_text()
panels=s[s.index('PANEL_SPECS ='):s.index('EDGE_SPECS =')]
panels='import numpy as np\n\nSEED = 63620911\n'+panels+'''
def perturb():
    rng = np.random.default_rng(SEED)
    for family, ns, rank, cap, histories in PANEL_SPECS:
        for j, (name, k, seed, ep) in enumerate(histories):
            if name == "48_a_3ep_asym":
                ep[:, 0] *= 1.17
            # Independent clocks and endpoint slopes in each demographic epoch.
            clock = np.exp(rng.uniform(-0.095, 0.095, (len(ep),1)))
            ep[:, :5] *= clock
            ep[:, 5:] /= clock
            slope = rng.uniform(-0.065, 0.065, (len(ep),4))
            ep[:, 1::2] *= np.exp(slope)
            ep[:, 2::2] *= np.exp(-slope)
            assert ep[:, 0].max() <= 1100 and ep[:, 0].sum() <= 3000
            assert ep[:, 1:5].min() >= 800 and ep[:, 1:5].max() <= 20000
            assert ep[:, 5:].min() >= 1e-6 and ep[:, 5:].max() <= 6e-4
            histories[j] = name, k, int(rng.integers(2**31)), ep


perturb()
'''
caps=json.loads(Path('r2/limits.json').read_text())
for v,cap in zip(('0.445','0.485','0.780','0.625'),caps):
 panels=panels.replace('        '+v+',','        '+str(cap)+',')
(t/'panels.py').write_text(panels)
s=s[:s.index('PANEL_SPECS =')]+s[s.index('EDGE_SPECS ='):]
s=s[:s.index('def score_replay')]+Path('r2/score').read_text()+s[s.index('def make_probes'):]
s=s.replace('import hashlib','from panels import PANEL_SPECS\nfrom math import comb\nimport hashlib')
s=s.replace('POOLED_MEAN_LIMIT = 0.480','POOLED_MEAN_LIMIT = np.array('+str(caps[-1])+')')
s=s.replace('    r: int,\n) -> tuple[bool','    r: int,\n    ns: tuple[int, int],\n) -> tuple[bool').replace('d_dp, r_dp\n','d_dp, r_dp, ns_dp\n').replace('D, E, d, rank\n','D, E, d, rank, ns\n')
s=s.replace('    if ortho_u >','''    a, b = ns
    standing = np.zeros((a+1,b+1))
    for total in range(1, a+b):
        for i in range(max(0,total-b), min(a,total)+1):
            standing[i,total-i] = comb(a,i)*comb(b,total-i)/(total*comb(a+b,total))
    prior = standing.ravel()[1:-1] / standing.sum()
    split_max = float(np.abs((H - T_ref) @ prior).max())
    if not np.isfinite([ortho_u, ortho_v, gauge_u, gauge_v, smin_c0, calib_max, cons_max, split_max]).all():
        errs.append("nonfinite invariant")
    if split_max > TOL_CONS:
        errs.append(f"split_max={split_max:.3e} > {TOL_CONS}")
    if ortho_u >''').replace('"cons_max": cons_max,','"cons_max": cons_max,\n        "split_max": split_max,')
s=s.replace('ceiling: float','ceiling: list[float]').replace('channel_scores','axis_scores').replace('ch_scores','axis_scores').replace('(ceiling - np.max(axis_scores)) / ceiling','1 - np.max(axis_scores / ceiling)').replace('float(1 - np.max(axis_scores / ceiling) * 100.0)','float((1 - np.max(axis_scores / ceiling)) * 100.0)').replace('if val > ceiling:', 'if val > ceiling[ci]:').replace('ch{ci}={val:.6f} > {ceiling}', 'axis{ci}={val:.6f} > {ceiling[ci]}')
s=s.replace('history_channel','history_axis').replace('ch{ci}_mean={float(v):.6f} > {POOLED_MEAN_LIMIT}', 'axis{ci}_mean={float(v):.6f} > {POOLED_MEAN_LIMIT[ci]}').replace('if float(v) > POOLED_MEAN_LIMIT','if float(v) > POOLED_MEAN_LIMIT[ci]').replace('"limit": POOLED_MEAN_LIMIT,','"limit": POOLED_MEAN_LIMIT.tolist(),').replace('(POOLED_MEAN_LIMIT - np.max(pooled)) / POOLED_MEAN_LIMIT','(1 - np.max(pooled / POOLED_MEAN_LIMIT))')
(t/'verify.py').write_text(s)
s=s.replace('    # Column-sum conservation', '    # Column-sum conservation')
start=s.index('        det1_first = None')
end=s.index('        # ----',start)
s=s[:start]+'''        _, initial = eval_full_case(
            "exact_dynamics_boundary_and_scale", "edge_5x5_repeat_input",
            det1_ns, det1_r, 4, 601, det1_ep
        )
        det1_first = None if initial is None else tuple(np.array(v, copy=True) for v in initial)
        det1_first_err = "initial call unavailable"

'''+s[end:]
s=s.replace('max_diff = max(\n                    float(np.max(np.abs(x - y))) for x, y in zip(det1_first, det1_second)\n                )','max_diff = repeat_error(det1_first, det1_second)').replace('max_diff = max(\n                    float(np.max(np.abs(x - y))) for x, y in zip(det2_saved, det2_second)\n                )','max_diff = repeat_error(det2_saved, det2_second)')
s=s.replace('def main() -> int:', '''def repeat_error(saved, current):
    if not isinstance(current, tuple) or len(current) != 8:
        raise ValueError("invalid repeated evaluation")
    for prev, cur in zip(saved, current):
        if check_array_spec(cur, prev.shape, "repeat"):
            raise ValueError("invalid array in repeated evaluation")
    return max(float(np.max(np.abs(x-y))) for x,y in zip(saved,current))


def main() -> int:''')
s=s.replace('    ortho_u = float','    ortho_u = float').replace('    # Weighted calibration against', '''    if not np.isfinite(H).all():
        return False, {}, ["nonfinite decoded cache"]

    # Weighted calibration against''')
(t/'verify.py').write_text(s)
