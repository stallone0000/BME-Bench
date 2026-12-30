"""Longitudinal verifier for compound-het family review."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time


import numpy as np

from workloads import REGIMES, build_boundary_probe_suite, cohort, snapshot, genotype

WORKSPACE = '/workspace'
LOG_DIR = '/logs/verifier'

# Protected file hashes from immutable starter environment
PIPELINE_SHA256 = '8cc1c37134856ef82425454339f5d7119b432788b37ae9eed9131786b68d874e'
RSF_PREFIX_LEN = 2896
RSF_PREFIX_SHA256 = '3515745bd67d913cb07d2e63e8172762bd91f6a7601368e37ebaf56a9a3af996'
UTILS_PREFIX_LEN = 2177
UTILS_PREFIX_SHA256 = '39c557d1476cf1abde7ac8f6ce9437fc6644fe26fc5e7b7ee32546c34784c1f6'
MARKER = b'# Extension point'

# Contract limits

MAX_RESPONSE_BYTES = 32_000_000
MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB
TOTAL_COHORT_DEADLINE_SEC = 480.0
CONSISTENCY_TOL = 1e-7

METRICS = ['origin','spurious','missed','segregation','review']
LIMITS = [
    [0.0267, 0.0418, 0.0416, 0.0392, 0.1287],
    [0.0669, 0.0959, 0.0944, 0.0708, 0.2342],
    [0.0477, 0.0702, 0.0689, 0.0489, 0.162],
    [0.0454, 0.0661, 0.0646, 0.0522, 0.1738],
    [0.0452, 0.0685, 0.0673, 0.0528, 0.1741],
]


def ref_annotate(case: dict, release: dict) -> list[int]:
    gene = case['gene']
    critical = {'stop_gained', 'frameshift', 'splice_donor', 'splice_acceptor'}
    labels = []
    for site, (status, stars) in zip(case['sites'], release['ratings'], strict=True):
        s_low = status.lower()
        pathogenic = 'pathogenic' in s_low
        benign_conf = ('benign' in s_low) and (stars > 0)
        if benign_conf:
            labels.append(0)
            continue
        if not pathogenic:
            if (site['af'] or 0.0) >= 0.01:
                labels.append(0)
                continue
            ac_raw = site.get('AC')
            ac = (ac_raw[0] if isinstance(ac_raw, (list, tuple)) else ac_raw) or 0
            af_raw = site.get('AF')
            caf = (af_raw[0] if isinstance(af_raw, (list, tuple)) else af_raw) or 0.0
            if not (ac <= 4 or caf < 0.03):
                labels.append(0)
                continue
        elig = [
            c for c in site['csq']
            if c['gene_id'] == gene
            and (c['biotype'] in ('protein_coding', 'snRNA') or 'NM' in c.get('mane_id', ''))
        ]
        support = int(any((c.get('am_pathogenicity') or 0.0) >= 0.85 for c in elig))
        high = int(any(bool(critical & set(c['consequence'].split('&'))) for c in elig))
        plp = int(pathogenic and stars > 0)
        labels.append(support | (high << 1) | (plp << 2))
    return labels


def ref_partners(case: dict) -> list[tuple[int, int]]:
    sites = case['sites']
    n = len(sites)
    out = []
    for i in range(n):
        pi = sites[i]['phase']
        ci = sites[i]['confirmed']
        for j in range(i + 1, n):
            pj = sites[j]['phase']
            cj = sites[j]['confirmed']
            if pi is not None and pj is not None and pi[0] == pj[0] and pi[1] == pj[1]:
                continue
            if ci and ci == cj:
                continue
            out.append((i, j))
    return out


def ref_releases(case: dict, marks: list[list[int]], partners: list[tuple[int, int]]) -> list[list[int]]:
    rounds = case['rounds']
    out = []
    hist: dict[tuple[int, int], list[int]] = {}
    for t, rnd in enumerate(rounds):
        if not rnd['green']:
            continue
        m_t = marks[t]
        ratings_t = rnd['ratings']
        for pair in partners:
            i, j = pair
            mi, mj = m_t[i], m_t[j]
            if mi <= 0 or mj <= 0 or ((mi | mj) & 6) == 0:
                continue
            si = ratings_t[i][1] if (mi & 4) else 0
            sj = ratings_t[j][1] if (mj & 4) else 0
            if pair not in hist:
                hist[pair] = [mi, mj, si, sj]
                out.append([t, i, j])
            else:
                bi, bj, msi, msj = hist[pair]
                unseen = ((mi & ~bi) != 0) or ((mj & ~bj) != 0)
                new_star = (si > msi) or (sj > msj)
                if unseen or new_star:
                    out.append([t, i, j])
                hist[pair][0] = bi | mi
                hist[pair][1] = bj | mj
                if si > msi:
                    hist[pair][2] = si
                if sj > msj:
                    hist[pair][3] = sj
    out.sort()
    return out


def verified_origins_map(case: dict) -> dict[int, float]:
    """Return exact verified origin {site_idx: 0.0 or 1.0} from direct confirmations and phase sets."""
    sites = case['sites']
    verified: dict[int, float] = {}
    phase_groups: dict[int, list[tuple[int, int]]] = {}
    for i, st in enumerate(sites):
        conf = st['confirmed']
        if conf == 'M':
            verified[i] = 0.0
        elif conf == 'F':
            verified[i] = 1.0
        if st['phase'] is not None:
            phase_groups.setdefault(st['phase'][0], []).append((i, st['phase'][1]))
    # Propagate confirmation across each phase set
    for grp in phase_groups.values():
        anchor = None
        for idx, side in grp:
            if idx in verified:
                anchor = (int(verified[idx]), side)
                break
        if anchor is not None:
            a_z, a_side = anchor
            for idx, side in grp:
                verified[idx] = float(a_z ^ (side ^ a_side))
    return verified


def is_valid_prob(x) -> bool:
    return (type(x) in (int, float)) and math.isfinite(x) and (0.0 <= x <= 1.0)


def validate_case_output(case: dict, item, expected_events: list[list[int]]) -> tuple[bool, str]:
    """Validate schema, types, exact event list, range [0,1], and mathematical consistency."""
    if not isinstance(item, list) or len(item) != 3:
        return False, 'response entry is not a 3-element list'
    events, origin, scores = item

    # 1. Events format & exact match
    if not isinstance(events, list):
        return False, 'events is not a list'
    for ev in events:
        if (not isinstance(ev, list) or len(ev) != 3
                or any(type(v) is not int for v in ev)):
            return False, f'malformed event element: {ev!r}'
    if events != expected_events:
        return False, f'events mismatch: got {len(events)} expected {len(expected_events)}'

    # 2. Origin format & range
    n = len(case['sites'])
    if not isinstance(origin, list) or len(origin) != n:
        return False, f'origin length mismatch: got {len(origin) if isinstance(origin, list) else type(origin)} expected {n}'
    for idx, u in enumerate(origin):
        if not is_valid_prob(u):
            return False, f'origin[{idx}] invalid probability: {u!r}'

    # 3. Verified origins exact within 1e-7
    vmap = verified_origins_map(case)
    for idx, exact_z in vmap.items():
        if abs(origin[idx] - exact_z) > CONSISTENCY_TOL:
            return False, f'verified origin[{idx}]={origin[idx]} != {exact_z}'

    # 4. Scores format, range, and consistency
    pairs = sorted({(i, j) for _, i, j in expected_events})
    if not isinstance(scores, list) or len(scores) != len(pairs):
        return False, f'scores length mismatch: got {len(scores) if isinstance(scores, list) else type(scores)} expected {len(pairs)}'

    sites = case['sites']
    for k, (i, j) in enumerate(pairs):
        sc = scores[k]
        if not isinstance(sc, list) or len(sc) != 2:
            return False, f'scores[{k}] is not a 2-element list'
        p, q = sc
        if not is_valid_prob(p) or not is_valid_prob(q):
            return False, f'scores[{k}] invalid probability: {sc!r}'
        u = float(origin[i])
        v = float(origin[j])
        lo = abs(u - v)
        hi = min(u + v, 2.0 - u - v)
        if p < lo - CONSISTENCY_TOL or p > hi + CONSISTENCY_TOL:
            return False, f'Frechet violation pair {(i, j)}: u={u}, v={v}, p={p}, bounds=[{lo}, {hi}]'
        if q > p + CONSISTENCY_TOL:
            return False, f'q > p violation pair {(i, j)}: q={q}, p={p}'
        pi, pj = sites[i]['phase'], sites[j]['phase']
        if pi is not None and pj is not None and pi[0] == pj[0] and pi[1] != pj[1]:
            if abs(p - 1.0) > CONSISTENCY_TOL:
                return False, f'verified opposite phase pair {(i, j)} has p={p} != 1.0'

    return True, 'ok'


def run_pipeline_batch(cases: list[dict], tmpdir: str, tag: str, timeout_sec: float) -> dict:
    """Invoke `python3 -B pipeline.py` in /workspace with exact RSS & timeout tracking."""
    in_path = os.path.join(tmpdir, f'{tag}_in.json')
    out_path = os.path.join(tmpdir, f'{tag}_out.json')
    err_path = os.path.join(tmpdir, f'{tag}_err.log')
    with open(in_path, 'w', encoding='utf-8') as f:
        f.write(json.dumps(cases, separators=(',', ':'), allow_nan=False))

    env = os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['OPENBLAS_NUM_THREADS'] = '2'
    env['OMP_NUM_THREADS'] = '2'
    env['MKL_NUM_THREADS'] = '2'
    env['TORCH_NUM_THREADS'] = '2'

    t0 = time.perf_counter()
    timed_out = False
    with open(in_path, 'rb') as fin, open(out_path, 'wb') as fout, open(err_path, 'wb') as ferr:
        proc = subprocess.Popen(
            ['python3', '-B', 'pipeline.py'],
            cwd=WORKSPACE,
            stdin=fin,
            stdout=fout,
            stderr=ferr,
            env=env,
        )

        def _killer():
            nonlocal timed_out
            timed_out = True
            try:
                proc.kill()
            except OSError:
                pass

        timer = threading.Timer(max(1.0, timeout_sec), _killer)
        timer.start()
        try:
            _, status, rusage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
        finally:
            timer.cancel()

    elapsed = time.perf_counter() - t0
    rss_kib = int(rusage.ru_maxrss)
    out_bytes = os.path.getsize(out_path) if os.path.exists(out_path) else 0
    stderr_snippet = ''
    if os.path.exists(err_path):
        with open(err_path, 'rb') as fe:
            stderr_snippet = fe.read(2000).decode('utf-8', errors='replace')

    result = dict(
        ok=False,
        elapsed_sec=round(elapsed, 4),
        rss_kib=rss_kib,
        out_bytes=out_bytes,
        returncode=proc.returncode,
        timed_out=timed_out,
        stderr=stderr_snippet,
        data=None,
        error='',
    )
    if timed_out:
        result['error'] = f'timeout after {elapsed:.2f}s (limit {timeout_sec:.1f}s)'
    elif proc.returncode != 0:
        result['error'] = f'non-zero exit code {proc.returncode}: {stderr_snippet[:300]}'
    elif out_bytes >= MAX_RESPONSE_BYTES:
        result['error'] = f'response bytes {out_bytes} >= limit {MAX_RESPONSE_BYTES}'
    elif rss_kib > MAX_RSS_KIB:
        result['error'] = f'peak RSS {rss_kib} KiB > limit {MAX_RSS_KIB} KiB'
    else:
        try:
            with open(out_path, 'rb') as fo:
                data = json.loads(fo.read().decode('utf-8'))
            if not isinstance(data, list) or len(data) != len(cases):
                result['error'] = f'batch length mismatch: got {len(data) if isinstance(data, list) else type(data)} expected {len(cases)}'
            else:
                result['ok'] = True
                result['data'] = data
        except Exception as exc:
            result['error'] = f'JSON decode failed: {exc}'

    # Clean up batch temp files immediately to keep disk footprint tiny
    for p in (in_path, out_path, err_path):
        try:
            os.remove(p)
        except OSError:
            pass
    return result


def check_integrity_and_antibypass(tmpdir: str) -> list[dict]:
    """Verify protected files, extension markers, zero monkey-patching of upstream functions, and zero input mutation."""
    cases_res = []

    # 1. Protected file byte-identity & prefix preservation
    def _file_check():
        p_pipe = os.path.join(WORKSPACE, 'pipeline.py')
        p_rsf = os.path.join(WORKSPACE, 'run_small_filtering.py')
        p_util = os.path.join(WORKSPACE, 'utils.py')
        for p in (p_pipe, p_rsf, p_util):
            if not os.path.isfile(p):
                return False, f'missing required file {p}'

        b_pipe = open(p_pipe, 'rb').read()
        if hashlib.sha256(b_pipe).hexdigest() != PIPELINE_SHA256:
            return False, 'pipeline.py was modified (must be byte-identical)'

        b_rsf = open(p_rsf, 'rb').read()
        if (len(b_rsf) < RSF_PREFIX_LEN
                or b_rsf.find(MARKER) == -1
                or hashlib.sha256(b_rsf[:RSF_PREFIX_LEN]).hexdigest() != RSF_PREFIX_SHA256):
            return False, 'run_small_filtering.py prefix through # Extension point was altered'

        b_util = open(p_util, 'rb').read()
        if (len(b_util) < UTILS_PREFIX_LEN
                or b_util.find(MARKER) == -1
                or hashlib.sha256(b_util[:UTILS_PREFIX_LEN]).hexdigest() != UTILS_PREFIX_SHA256):
            return False, 'utils.py prefix through # Extension point was altered'
        return True, 'all protected files and prefixes verified byte-identical'

    ok, msg = _file_check()
    cases_res.append(dict(id='integrity_protected_files', family='integrity_and_antibypass', passed=ok, detail=msg))

    # 2. Runtime anti-bypass check in isolated subprocess:
    #    Verify upstream functions are not shadowed/monkey-patched below # Extension point,
    #    and verify run() does not mutate its input dict and actually calls upstream find_comp_hets & annotate.
    probe_script = os.path.join(tmpdir, 'antibypass_probe.py')
    with open(probe_script, 'w', encoding='utf-8') as f:
        f.write(
            "import copy, inspect, json, sys\n"
            "sys.path.insert(0, '/workspace')\n"
            "import pipeline, run_small_filtering as rsf, utils\n"
            "# Check upstream functions are defined ABOVE # Extension point (no shadowing below)\n"
            "rsf_src = open('/workspace/run_small_filtering.py', 'r', encoding='utf-8').read()\n"
            "rsf_marker_line = rsf_src[:rsf_src.index('# Extension point')].count('\\n') + 1\n"
            "for fn_name in ('is_pathogenic', 'first_value', 'is_confident_benign', 'clinvar_category_flags',\n"
            "                'passes_population_rare', 'passes_ac_filter', 'consequences_for_gene',\n"
            "                'category_alphamissense', 'category_high_impact', 'annotate'):\n"
            "    fn = getattr(rsf, fn_name)\n"
            "    ln = fn.__code__.co_firstlineno\n"
            "    assert ln < rsf_marker_line, f'{fn_name} shadowed at line {ln} >= {rsf_marker_line}'\n"
            "util_src = open('/workspace/utils.py', 'r', encoding='utf-8').read()\n"
            "util_marker_line = util_src[:util_src.index('# Extension point')].count('\\n') + 1\n"
            "assert utils.find_comp_hets.__code__.co_firstlineno < util_marker_line, 'find_comp_hets shadowed'\n"
            "assert utils.FamilyCheck.comp_het_explains_disease_in_family.__code__.co_firstlineno < util_marker_line, 'FamilyCheck shadowed'\n"
            "# Verify upstream instrumentation + non-mutation of inputs\n"
            "calls = {'fch': 0, 'ann': 0}\n"
            "orig_fch = utils.find_comp_hets\n"
            "orig_ann = rsf.annotate\n"
            "def wrap_fch(*a, **kw):\n"
            "    calls['fch'] += 1\n"
            "    return orig_fch(*a, **kw)\n"
            "def wrap_ann(*a, **kw):\n"
            "    calls['ann'] += 1\n"
            "    return orig_ann(*a, **kw)\n"
            "utils.find_comp_hets = wrap_fch\n"
            "rsf.annotate = wrap_ann\n"
            "sample = {\n"
            "    'chrom': '1', 'gene': 'G1', 'affected': False,\n"
            "    'sites': [\n"
            "        {'pos': 100, 'af': 0.001, 'AC': 1, 'AF': 0.001, 'phase': [1, 0], 'confirmed': 'M', 'dn': 0.0,\n"
            "         'reads': [[5, 3], [5, 0], [5, 3]], 'bias': 0.5, 'error': 0.01,\n"
            "         'csq': [{'gene_id': 'G1', 'biotype': 'protein_coding', 'consequence': 'frameshift'}]},\n"
            "        {'pos': 200, 'af': 0.001, 'AC': 1, 'AF': 0.001, 'phase': [1, 1], 'confirmed': '', 'dn': 0.01,\n"
            "         'reads': [[5, 0], [5, 2], [5, 0]], 'bias': 0.5, 'error': 0.01,\n"
            "         'csq': [{'gene_id': 'G1', 'biotype': 'protein_coding', 'consequence': 'stop_gained'}]},\n"
            "    ],\n"
            "    'molecules': [], 'orders': [], 'fragments': [[0.05, [[0, 0, 0.02], [1, 1, 0.02]]]],\n"
            "    'rounds': [{'green': True, 'slots':1, 'ratings': [['Unknown', 0], ['Unknown', 0]]}],\n"
            "}\n"
            "snap = copy.deepcopy(sample)\n"
            "out = pipeline.run(sample)\n"
            "assert sample == snap, 'input case dictionary was mutated'\n"
            "assert calls['fch'] == 1 and calls['ann'] == 1, f'upstream call count mismatch: {calls}'\n"
            "print(json.dumps({'ok': True, 'calls': calls}))\n"
        )
    env = os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['OPENBLAS_NUM_THREADS'] = '2'
    env['OMP_NUM_THREADS'] = '2'
    try:
        cp = subprocess.run(
            ['python3', '-B', probe_script],
            cwd=WORKSPACE,
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
        )
        if cp.returncode == 0 and '"ok": true' in cp.stdout:
            cases_res.append(dict(id='antibypass_upstream_and_immutability', family='integrity_and_antibypass',
                                  passed=True, detail='upstream functions intact, called, and inputs unmutated'))
        else:
            cases_res.append(dict(id='antibypass_upstream_and_immutability', family='integrity_and_antibypass',
                                  passed=False, detail=f'rc={cp.returncode} err={cp.stderr[:400]} out={cp.stdout[:200]}'))
    except Exception as exc:
        cases_res.append(dict(id='antibypass_upstream_and_immutability', family='integrity_and_antibypass',
                              passed=False, detail=f'exception: {exc}'))
    finally:
        try:
            os.remove(probe_script)
        except OSError:
            pass
    return cases_res


def schedule(case, masks, events, pairs, scores):
    t = len(masks)-1
    release = case['rounds'][-1]
    if not release['green'] or release['slots']==0:
        return []
    spent = set(itertools.chain.from_iterable(itertools.chain.from_iterable(case['orders'])))
    times = {}
    for r,i,j in events:
        times.setdefault((i,j), []).append(r)
    costs = {}
    for edge, (_,q) in zip(pairs,scores):
        if spent.intersection(edge):
            continue
        a,b = [masks[-1][i] for i in edge]
        if min(a,b)==0 or (a|b)&6==0:
            continue
        dates = times[edge]
        first = dates[-1]
        if t-first>2:
            continue
        for earlier in dates[-2::-1]:
            if first-earlier>2:
                break
            first = earlier
        milli = math.floor(q*1000+.5)
        costs[edge] = (t-first+1)*(1+a//4+b//4)*(10000+1000*milli-milli**2)
    choices = [(0,())]+[(-v,(k,)) for k,v in costs.items()]
    if release['slots']==2:
        choices.extend((-(costs[u]+costs[v]),(u,v)) for u,v in itertools.combinations(costs,2)
                       if len(set(u+v))==4)
    return [list(pair) for pair in min(choices)[1]]


def assess(case,ans):
    masks = [ref_annotate(case,r) for r in case['rounds']]
    events = ref_releases(case,masks,ref_partners(case))
    if not isinstance(ans,list) or len(ans)!=4:
        raise ValueError('expected four fields')
    ok,why = validate_case_output(case,ans[:3],events)
    if not ok:
        raise ValueError(why)
    pairs = sorted({(i,j) for _,i,j in events})
    target = schedule(case,masks,events,pairs,ans[2])
    orders = ans[3]
    good = orders==target and all(type(i) is int for pair in orders for i in pair)
    return pairs,good


def record(name,key,success,msg):
    checks.append(dict(family=name,id=name+'_'+key,passed=bool(success),detail=msg))


def run(cases,tmp,tag):
    global elapsed,rss,size
    if elapsed>=TOTAL_COHORT_DEADLINE_SEC:
        raise ValueError('execution deadline')
    r = run_pipeline_batch(cases,tmp,tag,TOTAL_COHORT_DEADLINE_SEC-elapsed)
    elapsed+=r['elapsed_sec']
    rss=max(rss,r['rss_kib'])
    size=max(size,r['out_bytes'])
    if not r['ok']:
        raise ValueError(r['error'])
    return r['data']


def score(index,tmp):
    blocks = cohort(index)
    loss = [0.]*5
    count = [0]*5
    bad = ordered = 0
    name = REGIMES[index]
    for t in range(4):
        cases = [snapshot(b,t) for b in blocks]
        answers = run(cases,tmp,name)
        for case, (_,truth,_,_), ans in zip(cases,blocks,answers):
            pairs,valid = assess(case,ans)
            bad += int(not valid)
            # Invalid orders are rejected. Continue collecting molecular diagnostics.
            case['orders'].append(ans[3] if valid else [])
            ordered += len(case['orders'][-1])
            z = truth['z']
            loss[0]+=sum((p-y)**2 for p,y in zip(ans[1],z))
            count[0]+=len(z)
            for (i,j),(p,q) in zip(pairs,ans[2]):
                trans=z[i]^z[j]
                both=genotype(truth,i)[2]*genotype(truth,j)[2]
                joint=trans and both==case['affected']
                loss[1+trans]+=(p-trans)**2
                count[1+trans]+=1
                loss[3]+=(q-joint)**2
                loss[4]+=(3 if q>=.60 else 0) if not joint else (2 if q<.60 else 0)
            count[3]+=len(pairs)
            count[4]+=len(pairs)
    record(name,'orders',bad==0,f'{bad} invalid batches, {ordered} accepted orders')
    return loss,count


def metrics(name,index,loss,count):
    means = [x/y for x,y in zip(loss,count)]
    summary[name] = dict(means=means,counts=count,limits=LIMITS[index])
    for key,v,cap in zip(METRICS,means,LIMITS[index]):
        record(name,key,v<=cap,f'{v:.8f} <= {cap} ({100*(1-v/cap):+.3f}%)')
    print(name,means,elapsed,flush=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        checks.extend(check_integrity_and_antibypass(tmp))
        try:
            probes(tmp)
        except Exception as e:
            record('probes','execution',False,str(e)[:500])
        losses,counts=[],[]
        for i,name in enumerate(REGIMES):
            try:
                loss,count=score(i,tmp)
                metrics(name,i,loss,count)
                losses.append(loss)
                counts.append(count)
            except Exception as e:
                record(name,'execution',False,str(e)[:500])
        if len(losses)==len(REGIMES):
            metrics('pooled',-1,list(map(sum,zip(*losses))),list(map(sum,zip(*counts))))
    for key,x,ok in [('seconds',elapsed,elapsed<=TOTAL_COHORT_DEADLINE_SEC),
                     ('peak_kib',rss,rss<=MAX_RSS_KIB),('bytes',size,size<MAX_RESPONSE_BYTES)]:
        record('budget',key,ok,str(x))
    families={}
    for row in checks:
        f=families.setdefault(row['family'],{'pass':0,'fail':0,'total':0})
        f['total']+=1
        f['pass' if row['passed'] else 'fail']+=1
    passed=sum(c['passed'] for c in checks)
    counts={'total':len(checks),'pass':passed,'fail':len(checks)-passed}
    reward=float(passed==len(checks))
    report=dict(counts=counts,families=families,reward=reward,summary=summary,cases=checks,
                seconds=elapsed,peak_kib=rss,max_bytes=size,metrics=METRICS)
    with open(LOG_DIR+'/results.json','w') as f:
        json.dump(report,f,indent=2)
    with open(LOG_DIR+'/reward.txt','w') as f:
        print(reward,file=f)
    print(counts,reward)


def probes(tmp):
    from audit import audit_cases,posterior
    rows=build_boundary_probe_suite()
    cases=[]
    for _,c,_ in rows:
        for r in c['rounds']:
            r['slots']=0
        c['rounds'][-1]['slots']=1
        cases.append(dict(c,molecules=[],orders=[[] for _ in c['rounds'][:-1]]))
    for (name,_,spec),case,ans in zip(rows,cases,run(cases,tmp,'probe')):
        _,good=assess(case,ans)
        for key,v in enumerate(('exact_origin','exact_scores'),1):
            if v in spec:
                good &= bool(np.allclose(ans[key],spec[v],atol=1e-5,rtol=0))
        record('probes',name,good,'history, probabilities and dispatch')


    audits=audit_cases(cases[1]) + [c for c in cases if len(c['sites'])<=6]
    err=bad=0
    for c,a in zip(audits,run(audits,tmp,'audit')):
        pairs,ok=assess(c,a)
        bad+=int(not ok)
        actual=a[1]+list(itertools.chain.from_iterable(a[2]))
        err=max(err,float(np.max(np.abs(posterior(c,pairs)-actual))))
    record('probes','posterior',err<=1e-5,f'maximum absolute error {err:.9g}')
    record('probes','matching',bad==0,f'{bad} invalid batches')


if __name__=='__main__':
    checks,summary=[],{}
    elapsed=rss=size=0
    main()
