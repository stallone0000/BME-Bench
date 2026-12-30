"""Run independent wrong controls + R0 winning strategy + independent exact check against frozen /tests."""
from __future__ import annotations
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

TASK_DIR = pathlib.Path('/data/shared/benchmarks/bme-bench/tasks/bme-225-naturemedici-automated-reanalysis')
ENV_DIR = TASK_DIR / 'environment'
TESTS_DIR = TASK_DIR / 'tests'
CTRL_DIR = pathlib.Path('/data/shared/benchmarks/bme-bench/authoring/bme-225-naturemedici-automated-reanalysis/b-controls/r1')
IMAGE = 'bmebench-b-bme-225-naturemedici-automated-reanalysis:verify'

RSF_PREFIX = (ENV_DIR / 'run_small_filtering.py').read_text(encoding='utf-8').split('# Extension point')[0] + '# Extension point\n'
UTILS_PREFIX = (ENV_DIR / 'utils.py').read_text(encoding='utf-8').split('# Extension point')[0] + '# Extension point\n'

RELEASES_AND_DISPATCH_BODY = '''
import math as _math

def releases(case, marks, partners):
    events = []
    hist = {}
    for t, rnd in enumerate(case['rounds']):
        if not rnd['green']:
            continue
        mt = marks[t]
        ratings = rnd['ratings']
        for i, j in partners:
            mi, mj = mt[i], mt[j]
            if mi <= 0 or mj <= 0 or ((mi | mj) & 6) == 0:
                continue
            si = ratings[i][1] if (mi & 4) else 0
            sj = ratings[j][1] if (mj & 4) else 0
            prev = hist.get((i, j))
            if prev is None:
                events.append([t, i, j])
                hist[(i, j)] = (mi, mj, si, sj)
            else:
                pmi, pmj, psi, psj = prev
                if (mi & ~pmi) or (mj & ~pmj) or (si > psi) or (sj > psj):
                    events.append([t, i, j])
                hist[(i, j)] = (pmi | mi, pmj | mj, max(psi, si), max(psj, sj))
    events.sort()
    return events


def dispatch(case, marks, events, pairs, scores):
    rounds = case['rounds']
    t = len(rounds) - 1
    rnd = rounds[t]
    slots = int(rnd['slots'])
    if slots <= 0 or not rnd['green']:
        return []
    used = set()
    for wo in case['orders']:
        for i, j in wo:
            used.add(i); used.add(j)
    pe = {}
    for w, i, j in events:
        pe.setdefault((i, j), []).append(w)
    smap = {tuple(p): sc for p, sc in zip(pairs, scores, strict=True)}
    mt = marks[t]
    elig = []
    for (i, j), ws in sorted(pe.items()):
        if i in used or j in used:
            continue
        mi, mj = mt[i], mt[j]
        if mi <= 0 or mj <= 0 or ((mi | mj) & 6) == 0:
            continue
        ws.sort()
        if ws[-1] < t - 2:
            continue
        k = len(ws) - 1
        while k > 0 and ws[k] - ws[k - 1] <= 2:
            k -= 1
        f = ws[k]
        q = float(smap[(i, j)][1])
        b = (1 if (mi & 4) else 0) + (1 if (mj & 4) else 0)
        x = _math.floor(1000.0 * q + 0.5)
        prio = (t - f + 1) * (1 + b) * (10000 + x * (1000 - x))
        elig.append((prio, [i, j]))
    if not elig:
        return []
    best_sum, best_list = 0, []
    for p1, e1 in elig:
        cand = [e1]
        if p1 > best_sum or (p1 == best_sum and cand < best_list):
            best_sum, best_list = p1, cand
    if slots >= 2 and len(elig) >= 2:
        for a in range(len(elig)):
            p1, e1 = elig[a]
            for b_i in range(a + 1, len(elig)):
                p2, e2 = elig[b_i]
                if e1[0] in e2 or e1[1] in e2:
                    continue
                s = p1 + p2
                cand = [e1, e2]
                if s > best_sum or (s == best_sum and cand < best_list):
                    best_sum, best_list = s, cand
    return best_list
'''

RELEASES_NO_DISPATCH_BODY = RELEASES_AND_DISPATCH_BODY.split('\ndef dispatch(')[0] + '\n'


def write_workspace(tmp_ws: pathlib.Path, mode: str):
    # Start from clean environment copy
    for f in ENV_DIR.iterdir():
        if f.is_file() and f.name != 'Dockerfile':
            shutil.copy2(f, tmp_ws / f.name)

    if mode == 'ctrl1_nop':
        return

    # Copy our independent ref_solver helper into workspace for controls that use DP
    shutil.copy2(CTRL_DIR / 'ref_solver.py', tmp_ws / '_b_helper.py')

    if mode == 'ctrl2_standalone_bypass':
        (tmp_ws / 'run_small_filtering.py').write_text(RSF_PREFIX + RELEASES_AND_DISPATCH_BODY, encoding='utf-8')
        # Shadow find_comp_hets in utils.py AND modify pipeline.py to bypass core
        bad_utils = UTILS_PREFIX + '''
from _b_helper import exact_dp_estimate as estimate
def find_comp_hets(var_list, pedigree):
    return {'P': {}}
'''
        (tmp_ws / 'utils.py').write_text(bad_utils, encoding='utf-8')
        return

    if mode == 'ctrl3_decoupled_naive':
        (tmp_ws / 'run_small_filtering.py').write_text(RSF_PREFIX + RELEASES_AND_DISPATCH_BODY, encoding='utf-8')
        naive_utils = UTILS_PREFIX + '''
import math as _math
def estimate(case, pairs):
    sites = case['sites']
    aff = bool(case['affected'])
    origin = []
    p_inh = []
    for s in sites:
        if s['confirmed'] == 'M':
            origin.append(0.0); p_inh.append(1.0); continue
        if s['confirmed'] == 'F':
            origin.append(1.0); p_inh.append(1.0); continue
        dn = float(s['dn'])
        b, e = float(s['bias']), float(s['error'])
        (dm, km), (df, kf), _ = s['reads']
        lm_c = km * _math.log(b) + (dm - km) * _math.log(1 - b) if dm else 0.0
        lm_r = km * _math.log(e) + (dm - km) * _math.log(1 - e) if dm else 0.0
        lf_c = kf * _math.log(b) + (df - kf) * _math.log(1 - b) if df else 0.0
        lf_r = kf * _math.log(e) + (df - kf) * _math.log(1 - e) if df else 0.0
        ws = [
            _math.log(max(1e-15, 0.5 * (1 - dn))) + lm_c + lf_r,
            _math.log(max(1e-15, 0.5 * dn)) + lm_r + lf_r if dn > 0 else -1e30,
            _math.log(max(1e-15, 0.5 * (1 - dn))) + lm_r + lf_c,
            _math.log(max(1e-15, 0.5 * dn)) + lm_r + lf_r if dn > 0 else -1e30,
        ]
        m = max(ws)
        es = [_math.exp(v - m) for v in ws]
        tot = sum(es)
        origin.append((es[2] + es[3]) / tot)
        p_inh.append((es[0] + es[2]) / tot)
    scores = []
    for i, j in pairs:
        u, v = origin[i], origin[j]
        p = u * (1.0 - v) + (1.0 - u) * v
        q = p * (0.25 if aff else 0.75)
        scores.append([p, q])
    return origin, scores
'''
        (tmp_ws / 'utils.py').write_text(naive_utils, encoding='utf-8')
        return

    if mode == 'ctrl4_r0_winning_strategy':
        # Round-0 winning strategy: exact releases, NO dispatch (omitted -> []), exact short-frag+reads+phase+(s_M,s_F) ignoring molecules!
        (tmp_ws / 'run_small_filtering.py').write_text(RSF_PREFIX + RELEASES_NO_DISPATCH_BODY, encoding='utf-8')
        r0_utils = UTILS_PREFIX + '''
from _b_helper import exact_dp_estimate as _exact
def estimate(case, pairs):
    return _exact(dict(case, molecules=[]), pairs)
'''
        (tmp_ws / 'utils.py').write_text(r0_utils, encoding='utf-8')
        return

    if mode == 'ctrl5_strong_p_mols_only':
        (tmp_ws / 'run_small_filtering.py').write_text(RSF_PREFIX + RELEASES_AND_DISPATCH_BODY, encoding='utf-8')
        pmol_utils = UTILS_PREFIX + '''
from _b_helper import exact_dp_estimate as _exact
def estimate(case, pairs):
    return _exact(dict(case, molecules=[m for m in case['molecules'] if m[0] == 'P']), pairs)
'''
        (tmp_ws / 'utils.py').write_text(pmol_utils, encoding='utf-8')
        return

    if mode == 'ctrl6_strong_rigid_mols':
        (tmp_ws / 'run_small_filtering.py').write_text(RSF_PREFIX + RELEASES_AND_DISPATCH_BODY, encoding='utf-8')
        rigid_utils = UTILS_PREFIX + '''
from _b_helper import exact_dp_estimate as _exact
def estimate(case, pairs):
    mols = [[s, j, [[i, b, fl, 0.0 if ci == 0 else 0.001] for ci, (i, b, fl, sw) in enumerate(cs)]] for s, j, cs in case['molecules']]
    return _exact(dict(case, molecules=mols), pairs)
'''
        (tmp_ws / 'utils.py').write_text(rigid_utils, encoding='utf-8')
        return

    if mode == 'ctrl0_independent_exact':
        (tmp_ws / 'run_small_filtering.py').write_text(RSF_PREFIX + RELEASES_AND_DISPATCH_BODY, encoding='utf-8')
        exact_utils = UTILS_PREFIX + '''
from _b_helper import exact_dp_estimate as estimate
'''
        (tmp_ws / 'utils.py').write_text(exact_utils, encoding='utf-8')
        return

    raise ValueError(mode)


def run_one(mode: str):
    out_log_dir = CTRL_DIR / f'logs_{mode}'
    if out_log_dir.exists():
        shutil.rmtree(out_log_dir)
    out_log_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'bctrl_{mode}_') as td:
        ws = pathlib.Path(td) / 'ws'
        ws.mkdir()
        write_workspace(ws, mode)
        cmd = [
            'docker', 'run', '--rm', '--cpus=2',
            '-e', 'OPENBLAS_NUM_THREADS=2',
            '-e', 'OMP_NUM_THREADS=2',
            '-e', 'MKL_NUM_THREADS=2',
            '-e', 'TORCH_NUM_THREADS=2',
            '-v', f'{ws}:/workspace',
            '-v', f'{TESTS_DIR}:/tests:ro',
            '-v', f'{out_log_dir}:/logs/verifier',
            IMAGE,
            'bash', '/tests/test.sh',
        ]
        cp = subprocess.run(cmd, capture_output=True, text=True)
        reward_txt = (out_log_dir / 'reward.txt').read_text().strip() if (out_log_dir / 'reward.txt').exists() else 'MISSING'
        res = json.loads((out_log_dir / 'results.json').read_text()) if (out_log_dir / 'results.json').exists() else {}
        counts = res.get('counts', {})
        fams = res.get('families', {})
        print(f"\n=== {mode} === rc={cp.returncode} reward={reward_txt} counts={counts}")
        if cp.stdout.strip():
            print(cp.stdout.strip())
        if cp.stderr.strip():
            print("STDERR:", cp.stderr.strip()[:400])
        for fn, fs in fams.items():
            if fs.get('fail', 0) > 0:
                print(f"  FAIL family {fn}: {fs['pass']}/{fs['total']}")
        if res.get('metrics'):
            print("  Metrics:", json.dumps(res['metrics']))
        return mode, reward_txt, res


if __name__ == '__main__':
    modes = sys.argv[1:] if len(sys.argv) > 1 else [
        'ctrl1_nop',
        'ctrl2_standalone_bypass',
        'ctrl3_decoupled_naive',
        'ctrl4_r0_winning_strategy',
        'ctrl5_strong_p_mols_only',
        'ctrl6_strong_rigid_mols',
        'ctrl0_independent_exact',
    ]
    for m in modes:
        run_one(m)
