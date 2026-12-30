"""Independent Role B Round-2 Wrong-Control Suite (private under authoring/.../b-controls/r2)."""
from __future__ import annotations
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

TASK_DIR = pathlib.Path('/data/shared/benchmarks/bme-bench/tasks/bme-225-naturemedici-automated-reanalysis')
AUTH_DIR = pathlib.Path('/data/shared/benchmarks/bme-bench/authoring/bme-225-naturemedici-automated-reanalysis')
ENV_DIR = TASK_DIR / 'environment'
TESTS_DIR = TASK_DIR / 'tests'
OUT_DIR = AUTH_DIR / 'b-controls' / 'r2'
IMG = 'bmebench-b-bme-225-naturemedici-automated-reanalysis:verify'

# Read immutable starter prefixes
FILTERS_PREFIX = (ENV_DIR / 'run_small_filtering.py').read_text(encoding='utf-8').split('# Extension point')[0] + '# Extension point\n'
UTILS_PREFIX = (ENV_DIR / 'utils.py').read_text(encoding='utf-8').split('# Extension point')[0] + '# Extension point\n'

EXACT_RELEASES_AND_DISPATCH = r'''
import math as _m

def releases(case, marks, partners):
    hist = {}
    events = []
    for t, rnd in enumerate(case['rounds']):
        if not rnd['green']:
            continue
        mt = marks[t]
        ratings = rnd['ratings']
        for i, j in partners:
            mi, mj = mt[i], mt[j]
            if mi > 0 and mj > 0 and ((mi & 6) or (mj & 6)):
                si = ratings[i][1] if (mi & 4) else 0
                sj = ratings[j][1] if (mj & 4) else 0
                h = hist.get((i, j))
                if h is None:
                    events.append([t, i, j])
                    hist[(i, j)] = [mi, mj, si, sj]
                else:
                    if (mi & ~h[0]) or (mj & ~h[1]) or (si > h[2]) or (sj > h[3]):
                        events.append([t, i, j])
                    h[0] |= mi
                    h[1] |= mj
                    if si > h[2]:
                        h[2] = si
                    if sj > h[3]:
                        h[3] = sj
    events.sort()
    return events

def _open_tickets(case, marks, events, pairs):
    t = len(case['rounds']) - 1
    if not case['rounds'][t]['green']:
        return {}
    mt = marks[t]
    ev_by_pair = {}
    for et, i, j in events:
        ev_by_pair.setdefault((i, j), []).append(et)
    out = {}
    for pair in pairs:
        i, j = pair
        mi, mj = mt[i], mt[j]
        if not (mi > 0 and mj > 0 and ((mi & 6) or (mj & 6))):
            continue
        ts = ev_by_pair.get(pair)
        if not ts or ts[-1] < t - 2:
            continue
        idx = len(ts) - 1
        while idx > 0 and (ts[idx] - ts[idx - 1]) <= 2:
            idx -= 1
        out[pair] = ts[idx]
    return out

def _dispatch_routine(case, marks, events, pairs, scores):
    t = len(case['rounds']) - 1
    slots = int(case['rounds'][t]['slots'])
    if slots <= 0 or not case['rounds'][t]['green']:
        return []
    consumed = set()
    for prev in case['orders']:
        for a, b in prev:
            consumed.add(a); consumed.add(b)
    tickets = _open_tickets(case, marks, events, pairs)
    score_map = {p: sc for p, sc in zip(pairs, scores)}
    mt = marks[t]
    eligible = []
    for (i, j), f_e in sorted(tickets.items()):
        if i in consumed or j in consumed:
            continue
        q = float(score_map[(i, j)][1])
        b = (1 if (mt[i] & 4) else 0) + (1 if (mt[j] & 4) else 0)
        x = _m.floor(1000.0 * q + 0.5)
        pri = (t - f_e + 1) * (1 + b) * (10000 + x * (1000 - x))
        eligible.append(([i, j], pri))
    best_s = 0; best_l = []
    for e1, p1 in eligible:
        if p1 > best_s or (p1 == best_s and [e1] < best_l):
            best_s = p1; best_l = [e1]
    if slots >= 2:
        for a in range(len(eligible)):
            e1, p1 = eligible[a]
            for b in range(a + 1, len(eligible)):
                e2, p2 = eligible[b]
                if e1[0] in e2 or e1[1] in e2:
                    continue
                tot = p1 + p2
                if tot > best_s or (tot == best_s and [e1, e2] < best_l):
                    best_s = tot; best_l = [e1, e2]
    return best_l

def _dispatch_focus_stages(case, marks, events, pairs, scores, law, max_stages=3):
    t = len(case['rounds']) - 1
    slots = int(case['rounds'][t]['slots'])
    if slots <= 0 or not case['rounds'][t]['green']:
        return []
    focus = case['focus']
    fset = {s: k for k, s in enumerate(focus)}
    K = len(focus)
    n_h = 1 << K
    mt = marks[t]
    tickets = _open_tickets(case, marks, events, pairs)
    score_map = {p: sc for p, sc in zip(pairs, scores)}
    consumed_init = 0
    for prev in case['orders']:
        for a, b in prev:
            if a in fset: consumed_init |= (1 << fset[a])
            if b in fset: consumed_init |= (1 << fset[b])
    E_pairs, E_bm, E_w, E_tm = [], [], [], []
    for (i, j), f_e in sorted(tickets.items()):
        if i in fset and j in fset:
            ki, kj = fset[i], fset[j]
            b_e = (1 if (mt[i] & 4) else 0) + (1 if (mt[j] & 4) else 0)
            q_e = float(score_map[(i, j)][1])
            E_pairs.append([i, j])
            E_bm.append((1 << ki) | (1 << kj))
            E_w.append(float((t - f_e + 1) * (1 + b_e)) * (1.0 + q_e))
            E_tm.append([1.0 if (((h >> ki) & 1) != ((h >> kj) & 1)) else 0.0 for h in range(n_h)])
    free_first = [idx for idx, bm in enumerate(E_bm) if (bm & consumed_init) == 0]
    if not free_first:
        return []
    s_law = sum(law)
    p0 = [v / s_law for v in law]
    fl = float(case['rounds'][t]['flip'])
    omf = 1.0 - fl
    nE = len(E_pairs)
    lik1 = [[omf if E_tm[idx][h] > 0.5 else fl for h in range(n_h)] for idx in range(nE)]
    lik0 = [[fl if E_tm[idx][h] > 0.5 else omf for h in range(n_h)] for idx in range(nE)]
    def charge(pi):
        tot = 0.0
        for idx in range(nE):
            tm = E_tm[idx]
            pe = sum(pi[h] for h in range(n_h) if tm[h] > 0.5)
            tot += E_w[idx] * min(3.0 * (1.0 - pe), 2.0 * pe)
        return tot
    def rec(pi, cons, rem):
        avail = [idx for idx in range(nE) if (E_bm[idx] & cons) == 0]
        if not avail:
            return float(rem) * charge(pi)
        best = _m.inf
        for idx in avail:
            nc = cons | E_bm[idx]
            val = 0.0
            for lk in (lik1[idx], lik0[idx]):
                w = [pi[h] * lk[h] for h in range(n_h)]
                pr = sum(w)
                if pr > 0.0:
                    inv = 1.0 / pr
                    pi_n = [v * inv for v in w]
                    val += pr * (charge(pi_n) + (rec(pi_n, nc, rem - 1) if rem > 1 else 0.0))
            if val < best:
                best = val
        return best
    vals = []
    for idx in free_first:
        nc = consumed_init | E_bm[idx]
        val = 0.0
        for lk in (lik1[idx], lik0[idx]):
            w = [p0[h] * lk[h] for h in range(n_h)]
            pr = sum(w)
            if pr > 0.0:
                inv = 1.0 / pr
                pi_n = [v * inv for v in w]
                val += pr * (charge(pi_n) + (rec(pi_n, nc, max_stages - 1) if max_stages > 1 else 0.0))
        vals.append((val, E_pairs[idx]))
    mv = min(v for v, _ in vals)
    best_p = min(p for v, p in vals if v <= mv + 1e-8)
    return [best_p]

def dispatch(case, marks, events, pairs, scores, law=None):
    if 'focus' in case and case['focus'] is not None:
        return _dispatch_focus_stages(case, marks, events, pairs, scores, law, max_stages=3)
    return _dispatch_routine(case, marks, events, pairs, scores)
'''

MYOPIC_DISPATCH_SUFFIX = EXACT_RELEASES_AND_DISPATCH.replace('max_stages=3)', 'max_stages=1)')

DECOUPLED_UTILS = r'''
import math as _m

_RACK_PERMS = ((0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0))

def estimate(case, pairs):
    """Decoupled/static baseline: independent per-site reads + local rack QC,
    ignoring rack HMM transitions, fragments, molecules, and global sibling sharing."""
    sites = case['sites']
    n = len(sites)
    affected = bool(case['affected'])
    has_rack = ('rack' in sites[0]) and (sites[0]['rack'] is not None)
    origin = []
    for st in sites:
        conf = st['confirmed']
        if conf == 'M':
            origin.append(0.0); continue
        if conf == 'F':
            origin.append(1.0); continue
        dn = float(st['dn'])
        bias, err = float(st['bias']), float(st['error'])
        lb, l1b, le, l1e = _m.log(bias), _m.log(1.0 - bias), _m.log(err), _m.log(1.0 - err)
        dM, kM = st['reads'][0]; dF, kF = st['reads'][1]
        lws = []
        for z in (0, 1):
            w_z = []
            for d in (0, 1):
                if d == 1 and dn == 0.0: continue
                lp = _m.log(dn) if d == 1 else _m.log(1.0 - dn)
                cM = 1 if (z == 0 and d == 0) else 0
                cF = 1 if (z == 1 and d == 0) else 0
                if dM > 0: lp += (kM*lb + (dM-kM)*l1b) if cM else (kM*le + (dM-kM)*l1e)
                if dF > 0: lp += (kF*lb + (dF-kF)*l1b) if cF else (kF*le + (dF-kF)*l1e)
                if has_rack:
                    _, qc, ch = st['rack']
                    # Local QC only, ignoring sibling sharing and Markov reset
                    al = []
                    for a in range(6):
                        rl = _m.log(qc[a])
                        carr = (cM, cF, 0)
                        for m in range(3):
                            dm, km = ch[m]
                            if dm > 0:
                                rl += (km*lb + (dm-km)*l1b) if carr[_RACK_PERMS[a][m]] else (km*le + (dm-km)*l1e)
                        al.append(rl)
                    mx = max(al)
                    lp += mx + _m.log(sum(_m.exp(v - mx) for v in al))
                w_z.append(lp)
            mx = max(w_z)
            lws.append(mx + _m.log(sum(_m.exp(v - mx) for v in w_z)))
        mx = max(lws)
        e0, e1 = _m.exp(lws[0] - mx), _m.exp(lws[1] - mx)
        origin.append(e1 / (e0 + e1))

    scores = []
    for i, j in pairs:
        u, v = origin[i], origin[j]
        p = u * (1.0 - v) + (1.0 - u) * v
        q = (0.25 * p) if affected else (0.75 * p)
        scores.append([p, min(q, p)])

    if 'focus' in case and case['focus'] is not None:
        focus = case['focus']
        K = len(focus)
        law = []
        for h in range(1 << K):
            pr = 1.0
            for k, fi in enumerate(focus):
                u = origin[fi]
                pr *= u if ((h >> k) & 1) else (1.0 - u)
            law.append(pr)
        return origin, scores, law
    return origin, scores
'''


def run_control_in_docker(name: str, setup_fn) -> dict:
    ctrl_dir = OUT_DIR / name
    if ctrl_dir.exists():
        shutil.rmtree(ctrl_dir)
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    ws_dir = ctrl_dir / 'workspace'
    logs_dir = ctrl_dir / 'logs'
    shutil.copytree(ENV_DIR, ws_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    setup_fn(ws_dir)

    cmd = [
        'docker', 'run', '--rm', '--cpus=2',
        '-e', 'OPENBLAS_NUM_THREADS=2',
        '-e', 'OMP_NUM_THREADS=2',
        '-e', 'MKL_NUM_THREADS=2',
        '-e', 'TORCH_NUM_THREADS=2',
        '-v', f'{ws_dir}:/workspace',
        '-v', f'{TESTS_DIR}:/tests:ro',
        '-v', f'{logs_dir}:/logs/verifier',
        IMG,
        'bash', '/tests/test.sh',
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    res_file = logs_dir / 'results.json'
    rew_file = logs_dir / 'reward.txt'
    res = json.loads(res_file.read_text(encoding='utf-8')) if res_file.exists() else {}
    rew = float(rew_file.read_text(encoding='utf-8').strip()) if rew_file.exists() else -1.0
    (ctrl_dir / 'stdout.log').write_text(proc.stdout + '\n---STDERR---\n' + proc.stderr, encoding='utf-8')
    print(f'[{name}] reward={rew} pass={res.get("counts", {}).get("pass")}/{res.get("counts", {}).get("total")} '
          f'wall={res.get("resources", {}).get("verifier_wall_sec")}s')
    failed_fams = [k for k, v in res.get('families', {}).items() if not v.get('passed')]
    print(f'   failed_families ({len(failed_fams)}): {failed_fams}')
    return dict(name=name, reward=rew, counts=res.get('counts'), failed_families=failed_fams,
                families=res.get('families'), metrics=res.get('metrics'), resources=res.get('resources'))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scratch_ref = pathlib.Path('/home/shiqilong/.gemini/antigravity-cli/brain/8d1d5e35-34ec-4662-9b32-378b5e45bd10/scratch/ref_solvers.py')
    exact_hmm_src = scratch_ref.read_text(encoding='utf-8')

    results = []

    # Control 1: nop (untouched starter workspace)
    results.append(run_control_in_docker('nop', lambda ws: None))

    # Control 2: standalone_bypass (modifies pipeline.py & bypasses find_comp_hets / annotate)
    def setup_bypass(ws: pathlib.Path):
        (ws / 'pipeline.py').write_text(
            'import json, sys\n'
            'def run(case):\n'
            '    n = len(case["sites"])\n'
            '    out = [[], [0.5]*n, [], []]\n'
            '    if "focus" in case: out.append([1.0/(1<<len(case["focus"]))]*(1<<len(case["focus"])))\n'
            '    return out\n'
            'if __name__ == "__main__":\n'
            '    for line in sys.stdin:\n'
            '        json.dump([run(c) for c in json.loads(line)], sys.stdout)\n'
            '        print(flush=True)\n',
            encoding='utf-8',
        )
    results.append(run_control_in_docker('standalone_bypass', setup_bypass))

    # Control 3: decoupled_static
    def setup_decoupled(ws: pathlib.Path):
        (ws / 'run_small_filtering.py').write_text(FILTERS_PREFIX + EXACT_RELEASES_AND_DISPATCH, encoding='utf-8')
        (ws / 'utils.py').write_text(UTILS_PREFIX + DECOUPLED_UTILS, encoding='utf-8')
    results.append(run_control_in_docker('decoupled_static', setup_decoupled))

    # Control 4a: strong_competent_baseline_no_rack_hmm (exact releases, exact 3-stage dispatch,
    # exact sweep-line HMM over reads+phase+fragments+P/M/F/S molecules, ONLY drops rack HMM transitions reset->1.0!)
    def setup_strong_no_rack_hmm(ws: pathlib.Path):
        (ws / 'run_small_filtering.py').write_text(FILTERS_PREFIX + EXACT_RELEASES_AND_DISPATCH, encoding='utf-8')
        (ws / '_hmm_engine.py').write_text(exact_hmm_src, encoding='utf-8')
        (ws / 'utils.py').write_text(
            UTILS_PREFIX +
            'from _hmm_engine import exact_hmm_estimate as _exact\n'
            'def estimate(case, pairs):\n'
            '    # Strong competent baseline: exact HMM on molecules/fragments/phase/reads, but independent per-site rack (reset=1.0)\n'
            '    sites = case["sites"]\n'
            '    if "rack" in sites[0] and sites[0]["rack"] is not None:\n'
            '        c2 = dict(case, sites=[dict(st, rack=[1.0, st["rack"][1], st["rack"][2]]) for st in sites])\n'
            '        return _exact(c2, pairs)\n'
            '    return _exact(case, pairs)\n',
            encoding='utf-8',
        )
    results.append(run_control_in_docker('strong_competent_no_rack_hmm', setup_strong_no_rack_hmm))

    # Control 4b: strong_competent_baseline_myopic_1stage (100% exact inference + releases, 1-stage myopic focus planner!)
    def setup_strong_myopic(ws: pathlib.Path):
        (ws / 'run_small_filtering.py').write_text(FILTERS_PREFIX + MYOPIC_DISPATCH_SUFFIX, encoding='utf-8')
        (ws / '_hmm_engine.py').write_text(exact_hmm_src, encoding='utf-8')
        (ws / 'utils.py').write_text(
            UTILS_PREFIX +
            'from _hmm_engine import exact_hmm_estimate as estimate\n',
            encoding='utf-8',
        )
    results.append(run_control_in_docker('strong_competent_myopic_1stage', setup_strong_myopic))

    # Control 5: archived Round-1 winning strategy (a-controls/r1_winner)
    def setup_r1_winner(ws: pathlib.Path):
        r1_dir = AUTH_DIR / 'a-controls' / 'r1_winner'
        for p in r1_dir.iterdir():
            if p.is_file() and p.name != 'install.sh':
                shutil.copy2(p, ws / p.name)
        # Compile C++ extension inside container if needed via install.sh
        subprocess.run([
            'docker', 'run', '--rm', '--cpus=2',
            '-v', f'{ws}:/workspace',
            '-v', f'{r1_dir}:/r1src:ro',
            IMG,
            'bash', '-c', 'cd /workspace && bash /r1src/install.sh',
        ], check=True)
    results.append(run_control_in_docker('r1_winner', setup_r1_winner))

    (OUT_DIR / 'summary.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    print('ALL CONTROLS DONE. Summary written to', OUT_DIR / 'summary.json')


if __name__ == '__main__':
    main()
