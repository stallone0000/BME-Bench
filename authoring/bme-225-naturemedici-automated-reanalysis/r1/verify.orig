"""Blind independent hidden verifier for compound-het family review."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS

import numpy as np

from workloads import COHORT_SPECS, build_boundary_probe_suite, generate_cohort

WORKSPACE = '/workspace'
LOG_DIR = '/logs/verifier'

# Protected file hashes from immutable starter environment
PIPELINE_SHA256 = '458ebae7219d7aee7cf3e79323b32e5db7ea9814755b646164a54f664d0344e8'
RSF_PREFIX_LEN = 2896
RSF_PREFIX_SHA256 = '3515745bd67d913cb07d2e63e8172762bd91f6a7601368e37ebaf56a9a3af996'
UTILS_PREFIX_LEN = 2177
UTILS_PREFIX_SHA256 = '39c557d1476cf1abde7ac8f6ce9437fc6644fe26fc5e7b7ee32546c34784c1f6'
MARKER = b'# Extension point'

# Contract limits
N_BLOCKS_PER_COHORT = 1760
MAX_RESPONSE_BYTES = 32_000_000
MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB
TOTAL_COHORT_DEADLINE_SEC = 540.0
CONSISTENCY_TOL = 1e-7

CEIL_POOLED = {
    'origin': 0.0375,
    'spurious_trans': 0.062,
    'missed_trans': 0.061,
    'segregation': 0.048,
    'review_cost': 0.161,
}
CEIL_COHORT = {
    'origin': 0.0545,
    'spurious_trans': 0.084,
    'missed_trans': 0.083,
    'segregation': 0.0865,
    'review_cost': 0.289,
}


# ---------------------------------------------------------------------------
# Independent reference upstream logic (purely from CONTRACT.md) for checking
# ---------------------------------------------------------------------------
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
        json.dump(cases, f, separators=(',', ':'), allow_nan=False)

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
            "    'fragments': [[0.05, [[0, 0, 0.02], [1, 1, 0.02]]]],\n"
            "    'rounds': [{'green': True, 'ratings': [['Unknown', 0], ['Unknown', 0]]}],\n"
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


def run_boundary_probes(tmpdir: str) -> list[dict]:
    """Run deterministic boundary, longitudinal-history, and causality probes via pipeline.py."""
    probes = build_boundary_probe_suite()
    cases = [c for _, c, _ in probes]
    res = run_pipeline_batch(cases, tmpdir, 'boundary_probes', timeout_sec=60.0)
    out_cases = []
    if not res['ok']:
        for name, _, _ in probes:
            out_cases.append(dict(id=f'probe_{name}', family='boundary_and_longitudinal_invariants',
                                  passed=False, detail=res['error']))
        return out_cases

    data = res['data']
    causality_buckets: dict[str, list[tuple[int, list[list[int]]]]] = {}

    for (name, case, meta), item in zip(probes, data, strict=True):
        marks = [ref_annotate(case, r) for r in case['rounds']]
        partners = ref_partners(case)
        exp_events = ref_releases(case, marks, partners)
        ok, msg = validate_case_output(case, item, exp_events)
        if ok:
            events, origin, scores = item
            if meta.get('expect_empty_pairs') and (events != [] or scores != []):
                ok, msg = False, f'expected empty events/scores, got {events}, {scores}'
            if ok and 'exact_origin' in meta:
                for idx, val in enumerate(meta['exact_origin']):
                    if abs(origin[idx] - val) > 1e-4:
                        ok, msg = False, f'exact origin[{idx}] expected {val}, got {origin[idx]}'
                        break
            if ok and 'exact_scores' in meta:
                for k, (ep, eq) in enumerate(meta['exact_scores']):
                    if abs(scores[k][0] - ep) > 1e-4 or abs(scores[k][1] - eq) > 1e-4:
                        ok, msg = False, f'exact scores[{k}] expected [{ep}, {eq}], got {scores[k]}'
                        break
            if 'causality_group' in meta:
                plen = meta['prefix_len']
                prefix_ev = [e for e in events if e[0] < plen]
                causality_buckets.setdefault(meta['causality_group'], []).append((plen, prefix_ev))
        out_cases.append(dict(id=f'probe_{name}', family='boundary_and_longitudinal_invariants',
                              passed=ok, detail=msg))

    # Verify zero-lookahead causality across paired prefix probes
    for grp, entries in causality_buckets.items():
        if len(entries) == 2:
            same = (entries[0][1] == entries[1][1])
            out_cases.append(dict(
                id=f'probe_causality_{grp}',
                family='boundary_and_longitudinal_invariants',
                passed=same,
                detail='prefix events identical across divergent futures' if same else f'lookahead leak: {entries[0][1]} != {entries[1][1]}',
            ))
    return out_cases


def main() -> int:
    os.makedirs(LOG_DIR, exist_ok=True)
    all_cases: list[dict] = []
    cohort_summaries: dict[str, dict] = {}

    with tempfile.TemporaryDirectory(prefix='bme225_verify_') as tmpdir:
        # Family 0: Integrity & anti-bypass
        integ_cases = check_integrity_and_antibypass(tmpdir)
        all_cases.extend(integ_cases)

        # Family 1: Boundary, longitudinal state-machine & causality invariants
        probe_cases = run_boundary_probes(tmpdir)
        all_cases.extend(probe_cases)

        # Families 2..11: 10 distinct hidden cohorts (1760 blocks each)
        pool_orig_sum = 0.0
        pool_orig_cnt = 0
        pool_cis_sum = 0.0
        pool_cis_cnt = 0
        pool_trans_sum = 0.0
        pool_trans_cnt = 0
        pool_seg_sum = 0.0
        pool_seg_cnt = 0
        pool_cost_sum = 0.0
        pool_cost_cnt = 0

        total_cohort_sec = 0.0
        max_rss_kib = 0
        max_out_bytes = 0
        all_cohorts_ran = True
        max_cohort_means = {k: 0.0 for k in CEIL_COHORT}

        for c_idx, spec in enumerate(COHORT_SPECS):
            cname = spec['name']
            fam_name = f'cohort_{c_idx}_{cname}'
            remaining = TOTAL_COHORT_DEADLINE_SEC - total_cohort_sec
            if remaining <= 1.0:
                all_cohorts_ran = False
                all_cases.append(dict(id=f'{cname}_execution', family=fam_name, passed=False,
                                      detail=f'540s total cohort deadline exhausted before cohort {c_idx}'))
                continue

            cases, truths = generate_cohort(spec, N_BLOCKS_PER_COHORT)
            res = run_pipeline_batch(cases, tmpdir, f'cohort_{c_idx}', timeout_sec=remaining)
            total_cohort_sec += res['elapsed_sec']
            max_rss_kib = max(max_rss_kib, res['rss_kib'])
            max_out_bytes = max(max_out_bytes, res['out_bytes'])

            if not res['ok']:
                all_cohorts_ran = False
                all_cases.append(dict(id=f'{cname}_execution', family=fam_name, passed=False, detail=res['error']))
                cohort_summaries[cname] = dict(status='exec_failed', error=res['error'],
                                               elapsed_sec=res['elapsed_sec'], rss_kib=res['rss_kib'])
                continue

            data = res['data']
            valid_ok = True
            first_err = ''
            c_orig_sum = 0.0
            c_orig_cnt = 0
            c_cis_sum = 0.0
            c_cis_cnt = 0
            c_trans_sum = 0.0
            c_trans_cnt = 0
            c_seg_sum = 0.0
            c_seg_cnt = 0
            c_cost_sum = 0.0
            c_cost_cnt = 0

            for b_idx, (case, truth, item) in enumerate(zip(cases, truths, data, strict=True)):
                marks = [ref_annotate(case, r) for r in case['rounds']]
                partners = ref_partners(case)
                exp_events = ref_releases(case, marks, partners)
                ok_b, msg_b = validate_case_output(case, item, exp_events)
                if not ok_b:
                    valid_ok = False
                    if not first_err:
                        first_err = f'block {b_idx}: {msg_b}'
                    continue

                _, origin, scores = item
                z = truth['z']
                d = truth['d']
                sm, sf, aff = truth['sm'], truth['sf'], truth['affected']
                for i, zi in enumerate(z):
                    diff = float(origin[i]) - float(zi)
                    c_orig_sum += diff * diff
                    c_orig_cnt += 1

                pairs = sorted({(i, j) for _, i, j in exp_events})
                for k, (i, j) in enumerate(pairs):
                    p = float(scores[k][0])
                    q = float(scores[k][1])
                    is_trans = (z[i] != z[j])
                    bi = (sm if z[i] == 0 else sf) if d[i] == 0 else 0
                    bj = (sm if z[j] == 0 else sf) if d[j] == 0 else 0
                    both = (bi == 1 and bj == 1)
                    conc = both if aff else (not both)
                    J = 1.0 if (is_trans and conc) else 0.0

                    if is_trans:
                        et = (1.0 - p) * (1.0 - p)
                        c_trans_sum += et
                        c_trans_cnt += 1
                    else:
                        ec = p * p
                        c_cis_sum += ec
                        c_cis_cnt += 1

                    es = (q - J) * (q - J)
                    c_seg_sum += es
                    c_seg_cnt += 1

                    acc = (q >= 0.60)
                    if acc and J == 0.0:
                        c_cost_sum += 3.0
                    elif (not acc) and J == 1.0:
                        c_cost_sum += 2.0
                    c_cost_cnt += 1

            all_cases.append(dict(
                id=f'{cname}_contract_and_consistency',
                family=fam_name,
                passed=valid_ok,
                detail=f'all {N_BLOCKS_PER_COHORT} blocks valid' if valid_ok else first_err,
            ))

            if not valid_ok or c_cis_cnt == 0 or c_trans_cnt == 0 or c_seg_cnt == 0:
                all_cohorts_ran = False
                cohort_summaries[cname] = dict(status='invalid_output', error=first_err,
                                               elapsed_sec=res['elapsed_sec'], rss_kib=res['rss_kib'])
                continue

            m_orig = c_orig_sum / c_orig_cnt
            m_cis = c_cis_sum / c_cis_cnt
            m_trans = c_trans_sum / c_trans_cnt
            m_seg = c_seg_sum / c_seg_cnt
            m_cost = c_cost_sum / c_cost_cnt

            pool_orig_sum += c_orig_sum
            pool_orig_cnt += c_orig_cnt
            pool_cis_sum += c_cis_sum
            pool_cis_cnt += c_cis_cnt
            pool_trans_sum += c_trans_sum
            pool_trans_cnt += c_trans_cnt
            pool_seg_sum += c_seg_sum
            pool_seg_cnt += c_seg_cnt
            pool_cost_sum += c_cost_sum
            pool_cost_cnt += c_cost_cnt

            c_means = {
                'origin': m_orig,
                'spurious_trans': m_cis,
                'missed_trans': m_trans,
                'segregation': m_seg,
                'review_cost': m_cost,
            }
            for k, val in c_means.items():
                max_cohort_means[k] = max(max_cohort_means[k], val)
                passed_k = (val <= CEIL_COHORT[k])
                all_cases.append(dict(
                    id=f'{cname}_sla_{k}',
                    family=fam_name,
                    passed=passed_k,
                    detail=f'{val:.6f} <= {CEIL_COHORT[k]}' if passed_k else f'{val:.6f} > {CEIL_COHORT[k]}',
                ))

            cohort_summaries[cname] = dict(
                status='ok',
                elapsed_sec=res['elapsed_sec'],
                rss_kib=res['rss_kib'],
                out_bytes=res['out_bytes'],
                sites=c_orig_cnt,
                cis_pairs=c_cis_cnt,
                trans_pairs=c_trans_cnt,
                means=c_means,
            )

        # Family 12: Pooled SLAs & resource/budget limits
        pooled_means = {}
        if all_cohorts_ran and pool_orig_cnt > 0 and pool_cis_cnt > 0 and pool_trans_cnt > 0 and pool_seg_cnt > 0:
            pooled_means = {
                'origin': pool_orig_sum / pool_orig_cnt,
                'spurious_trans': pool_cis_sum / pool_cis_cnt,
                'missed_trans': pool_trans_sum / pool_trans_cnt,
                'segregation': pool_seg_sum / pool_seg_cnt,
                'review_cost': pool_cost_sum / pool_cost_cnt,
            }
            for k, val in pooled_means.items():
                passed_k = (val <= CEIL_POOLED[k])
                headroom_pct = (1.0 - val / CEIL_POOLED[k]) * 100.0
                all_cases.append(dict(
                    id=f'pooled_sla_{k}',
                    family='pooled_sla_and_resources',
                    passed=passed_k,
                    detail=f'{val:.6f} <= {CEIL_POOLED[k]} (headroom {headroom_pct:+.1f}%)',
                ))
        else:
            for k in CEIL_POOLED:
                all_cases.append(dict(
                    id=f'pooled_sla_{k}',
                    family='pooled_sla_and_resources',
                    passed=False,
                    detail='skipped because one or more cohorts failed execution or validation',
                ))

        time_ok = (total_cohort_sec <= TOTAL_COHORT_DEADLINE_SEC)
        mem_ok = (max_rss_kib <= MAX_RSS_KIB)
        size_ok = (max_out_bytes < MAX_RESPONSE_BYTES)
        all_cases.append(dict(
            id='resource_total_runtime',
            family='pooled_sla_and_resources',
            passed=time_ok,
            detail=f'{total_cohort_sec:.2f}s <= {TOTAL_COHORT_DEADLINE_SEC:.1f}s',
        ))
        all_cases.append(dict(
            id='resource_peak_memory',
            family='pooled_sla_and_resources',
            passed=mem_ok,
            detail=f'{max_rss_kib} KiB <= {MAX_RSS_KIB} KiB',
        ))
        all_cases.append(dict(
            id='resource_max_response_bytes',
            family='pooled_sla_and_resources',
            passed=size_ok,
            detail=f'{max_out_bytes} bytes < {MAX_RESPONSE_BYTES} bytes',
        ))

    # Aggregate results
    n_total = len(all_cases)
    n_pass = sum(1 for c in all_cases if c['passed'])
    n_fail = n_total - n_pass

    families: dict[str, dict] = {}
    for c in all_cases:
        f = families.setdefault(c['family'], {'total': 0, 'pass': 0, 'fail': 0})
        f['total'] += 1
        if c['passed']:
            f['pass'] += 1
        else:
            f['fail'] += 1

    reward = 1.0 if (n_total > 0 and n_fail == 0) else 0.0

    report = {
        'counts': {'total': n_total, 'pass': n_pass, 'fail': n_fail},
        'reward': reward,
        'summary': {
            'total_cohort_sec': round(total_cohort_sec, 4),
            'max_rss_kib': max_rss_kib,
            'max_out_bytes': max_out_bytes,
            'pooled_means': pooled_means,
            'max_cohort_means': max_cohort_means if all_cohorts_ran else {},
            'ceilings_pooled': CEIL_POOLED,
            'ceilings_cohort': CEIL_COHORT,
            'cohorts': cohort_summaries,
        },
        'families': families,
        'cases': all_cases,
    }

    with open(os.path.join(LOG_DIR, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(LOG_DIR, 'reward.txt'), 'w', encoding='utf-8') as f:
        f.write(f'{reward:.1f}\n')

    print(f'Verifier complete: pass={n_pass}/{n_total} fail={n_fail} reward={reward:.1f} total_cohort_sec={total_cohort_sec:.2f}s max_rss_kib={max_rss_kib}')
    if pooled_means:
        for k, val in pooled_means.items():
            hp = (1.0 - val / CEIL_POOLED[k]) * 100.0
            mc = max_cohort_means[k]
            hc = (1.0 - mc / CEIL_COHORT[k]) * 100.0
            print(f'  {k:15s}: pooled={val:.5f}/{CEIL_POOLED[k]} ({hp:+5.1f}%) | max_cohort={mc:.5f}/{CEIL_COHORT[k]} ({hc:+5.1f}%)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
