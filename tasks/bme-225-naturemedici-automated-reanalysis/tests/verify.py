"""Independent hidden verifier orchestrator for bme-225-naturemedici-automated-reanalysis."""
from __future__ import annotations
import copy
import hashlib
import json
import os
import pathlib
import random
import subprocess
import sys
import time
from typing import Any

from ref_math import (
    CEILINGS,
    brute_force_estimate,
    check_dispatch_optimality,
    check_response_format_and_consistency,
    ref_marks,
    ref_partners,
    ref_releases,
)
from workloads import (
    build_dispatch_focus_cases,
    build_dispatch_routine_cases,
    build_evidence_update_cases,
    build_exact_posterior_audit_cases,
    build_large_stress_cases,
    generate_cohort_families,
)

WORKSPACE = pathlib.Path('/workspace')
LOG_DIR = pathlib.Path('/logs/verifier')

# Immutable prefix SHA-256 digests from the starter environment
EXPECTED_PIPELINE_SHA256 = '876d22c115817556614ee966534da7952dfaa41a95eecc02d6d3ef0a902d58c2'
EXPECTED_FILTERS_PREFIX_LEN = 2896
EXPECTED_FILTERS_PREFIX_SHA256 = '3515745bd67d913cb07d2e63e8172762bd91f6a7601368e37ebaf56a9a3af996'
EXPECTED_UTILS_PREFIX_LEN = 2177
EXPECTED_UTILS_PREFIX_SHA256 = '39c557d1476cf1abde7ac8f6ce9437fc6644fe26fc5e7b7ee32546c34784c1f6'

MAX_TOTAL_DRIVER_SEC = 480.0
MAX_BATCH_SEC = 180.0
MAX_PEAK_RSS_KIB = 3 * 1024 * 1024  # 3 GiB in KiB
MAX_RESPONSE_BYTES = 32_000_000
CORE_INTEGRITY_DEADLINE_SEC = 30.0


class ResourceTracker:
    def __init__(self) -> None:
        self.total_driver_sec = 0.0
        self.max_batch_sec = 0.0
        self.max_peak_rss_kib = 0
        self.max_response_bytes = 0
        self.budget_errors: list[str] = []

    def run_driver_batch(self, batch: list[dict], label: str) -> tuple[list[Any] | None, str | None]:
        payload = (json.dumps(batch, separators=(',', ':')) + '\n').encode('utf-8')
        env = os.environ.copy()
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        env['OPENBLAS_NUM_THREADS'] = '2'
        env['OMP_NUM_THREADS'] = '2'
        env['MKL_NUM_THREADS'] = '2'
        env['TORCH_NUM_THREADS'] = '2'

        t0 = time.monotonic()
        proc = subprocess.Popen(
            [sys.executable, '-B', str(WORKSPACE / 'pipeline.py')],
            cwd=str(WORKSPACE),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        # Wait with exact per-child peak RSS via os.wait4 after communicate-style I/O
        # Use a thread or non-blocking communicate? Better: write stdin in chunks / communicate via pipes,
        # wait — subprocess.Popen.communicate() calls wait() internally, hiding wait4 rusage!
        # Instead, spawn a tiny child-wait or read pipes directly then call os.wait4(proc.pid, 0)!
        import selectors
        sel = selectors.DefaultSelector()
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        os.set_blocking(proc.stdin.fileno(), False)
        os.set_blocking(proc.stdout.fileno(), False)
        os.set_blocking(proc.stderr.fileno(), False)

        sel.register(proc.stdin, selectors.EVENT_WRITE)
        sel.register(proc.stdout, selectors.EVENT_READ)
        sel.register(proc.stderr, selectors.EVENT_READ)

        in_view = memoryview(payload)
        in_off = 0
        out_chunks: list[bytes] = []
        err_chunks: list[bytes] = []
        out_bytes = 0
        timed_out = False
        oversized = False
        deadline = t0 + MAX_BATCH_SEC

        try:
            while sel.get_map():
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    timed_out = True
                    proc.kill()
                    break
                events = sel.select(timeout=min(0.2, rem))
                for key, _ in events:
                    fobj = key.fileobj
                    if fobj is proc.stdin:
                        try:
                            written = os.write(fobj.fileno(), in_view[in_off:in_off + 65536])
                            in_off += written
                            if in_off >= len(payload):
                                sel.unregister(fobj)
                                fobj.close()
                        except BrokenPipeError:
                            sel.unregister(fobj)
                            fobj.close()
                        except BlockingIOError:
                            pass
                    elif fobj is proc.stdout:
                        try:
                            chunk = os.read(fobj.fileno(), 65536)
                            if not chunk:
                                sel.unregister(fobj)
                                fobj.close()
                            else:
                                out_bytes += len(chunk)
                                if out_bytes >= MAX_RESPONSE_BYTES:
                                    oversized = True
                                    proc.kill()
                                    break
                                out_chunks.append(chunk)
                        except BlockingIOError:
                            pass
                    elif fobj is proc.stderr:
                        try:
                            chunk = os.read(fobj.fileno(), 65536)
                            if not chunk:
                                sel.unregister(fobj)
                                fobj.close()
                            else:
                                err_chunks.append(chunk)
                        except BlockingIOError:
                            pass
                if oversized:
                    break
        finally:
            sel.close()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                try:
                    if not stream.closed:
                        stream.close()
                except Exception:
                    pass

        _, status, rusage = os.wait4(proc.pid, 0)
        # Keep Popen internal returncode consistent so __del__ doesn't warn
        if os.WIFEXITED(status):
            rc = os.WEXITSTATUS(status)
        elif os.WIFSIGNALED(status):
            rc = -os.WTERMSIG(status)
        else:
            rc = -1
        proc.returncode = rc

        dt = time.monotonic() - t0
        rss_kib = int(rusage.ru_maxrss)
        self.total_driver_sec += dt
        self.max_batch_sec = max(self.max_batch_sec, dt)
        self.max_peak_rss_kib = max(self.max_peak_rss_kib, rss_kib)
        self.max_response_bytes = max(self.max_response_bytes, out_bytes)

        if rss_kib > MAX_PEAK_RSS_KIB:
            self.budget_errors.append(f'{label}: peak RSS {rss_kib} KiB > {MAX_PEAK_RSS_KIB} KiB')
        if self.total_driver_sec > MAX_TOTAL_DRIVER_SEC:
            self.budget_errors.append(f'{label}: cumulative driver time {self.total_driver_sec:.2f}s > {MAX_TOTAL_DRIVER_SEC}s')
        if timed_out:
            self.budget_errors.append(f'{label}: batch exceeded {MAX_BATCH_SEC}s deadline')
            return None, f'batch timeout (> {MAX_BATCH_SEC}s)'
        if oversized:
            self.budget_errors.append(f'{label}: response >= {MAX_RESPONSE_BYTES} bytes')
            return None, f'response bytes >= {MAX_RESPONSE_BYTES}'
        if rc != 0:
            err_tail = b''.join(err_chunks).decode('utf-8', errors='replace')[-600:]
            return None, f'driver exited with rc={rc}: {err_tail}'

        raw_out = b''.join(out_chunks)
        lines = raw_out.splitlines()
        if len(lines) != 1:
            return None, f'expected exactly 1 JSON line on stdout, got {len(lines)} lines'
        try:
            parsed = json.loads(lines[0].decode('utf-8'))
        except Exception as exc:
            return None, f'invalid JSON output: {exc}'
        if not isinstance(parsed, list) or len(parsed) != len(batch):
            return None, f'batch output length mismatch: got {len(parsed) if isinstance(parsed, list) else type(parsed).__name__}, expected {len(batch)}'
        return parsed, None


def run_core_integrity_check() -> dict:
    """Family 1: Byte-exact prefix/driver preservation, unshadowed core API, instrumentation,
    non-mutation, zero stdout pollution, statelessness, and zero lookahead."""
    checks: list[dict] = []

    def rec(name: str, ok: bool, detail: str = 'ok') -> None:
        checks.append(dict(name=name, passed=ok, detail=detail))

    # 1. Exact pipeline.py SHA-256
    p_path = WORKSPACE / 'pipeline.py'
    if not p_path.exists():
        rec('pipeline_byte_identical', False, 'pipeline.py missing')
    else:
        h = hashlib.sha256(p_path.read_bytes()).hexdigest()
        rec('pipeline_byte_identical', h == EXPECTED_PIPELINE_SHA256, f'sha256={h}')

    # 2. Exact prefix through `# Extension point` in run_small_filtering.py and utils.py
    for fname, plen, psha in (
        ('run_small_filtering.py', EXPECTED_FILTERS_PREFIX_LEN, EXPECTED_FILTERS_PREFIX_SHA256),
        ('utils.py', EXPECTED_UTILS_PREFIX_LEN, EXPECTED_UTILS_PREFIX_SHA256),
    ):
        fp = WORKSPACE / fname
        if not fp.exists():
            rec(f'{fname}_prefix_preserved', False, f'{fname} missing')
        else:
            raw = fp.read_bytes()
            ok = len(raw) >= plen and hashlib.sha256(raw[:plen]).hexdigest() == psha
            rec(f'{fname}_prefix_preserved', ok, 'ok' if ok else 'prefix bytes before # Extension point modified')

    # 3. Isolated 30s subprocess check: unshadowed original core API, instrumentation counts,
    #    no input mutation, zero stdout pollution, statelessness, and zero lookahead!
    probe_code = r"""
import copy, io, json, sys, contextlib
sys.path.insert(0, '/workspace')
import pipeline, utils, run_small_filtering as filters

# Check original core functions exist and are not shadowed by trivial stubs
req_filter_syms = [
    'BENIGN', 'PATHOGENIC', 'is_pathogenic', 'first_value', 'is_confident_benign',
    'clinvar_category_flags', 'passes_population_rare', 'passes_ac_filter',
    'consequences_for_gene', 'category_alphamissense', 'category_high_impact', 'annotate',
]
for sym in req_filter_syms:
    assert hasattr(filters, sym), f'missing run_small_filtering.{sym}'
assert hasattr(utils, 'find_comp_hets') and hasattr(utils, 'FamilyCheck'), 'missing core utils symbols'

# Verify core upstream logic behavior directly
assert filters.is_confident_benign('Likely benign', 1) is True
assert filters.is_confident_benign('Benign', 0) is False
assert filters.passes_population_rare(0.05, 1, 0.01) is True
assert filters.passes_population_rare(0.01, 0, 0.01) is False
assert filters.passes_ac_filter({'AC': 5, 'AF': 0.03}, 0, 0.03, 4) is False
assert filters.passes_ac_filter({'AC': 4, 'AF': 0.50}, 0, 0.03, 4) is True

# Monkeypatch instrumentation
counts = {'find_comp_hets': 0, 'annotate': 0, 'family_check': 0}
orig_fch = utils.find_comp_hets
orig_ann = filters.annotate
orig_fc = utils.FamilyCheck.comp_het_explains_disease_in_family

def wrapped_fch(*a, **kw):
    counts['find_comp_hets'] += 1
    return orig_fch(*a, **kw)

def wrapped_ann(*a, **kw):
    counts['annotate'] += 1
    return orig_ann(*a, **kw)

def wrapped_fc(self, *a, **kw):
    counts['family_check'] += 1
    return orig_fc(self, *a, **kw)

utils.find_comp_hets = wrapped_fch
filters.annotate = wrapped_ann
utils.FamilyCheck.comp_het_explains_disease_in_family = wrapped_fc

# Build two cases sharing identical gene name and phase set IDs!
def mk_case(seed_bias, n_rounds, with_focus):
    sites = [
        dict(pos=100, af=0.001, AC=1, AF=0.002, phase=[7, 0], confirmed='', dn=0.02,
             reads=[[10, seed_bias], [10, 1], [6, 2]], bias=0.45, error=0.01,
             csq=[dict(gene_id='SHARED_GENE', biotype='protein_coding', consequence='frameshift', am_pathogenicity=0.9)]),
        dict(pos=200, af=0.001, AC=1, AF=0.002, phase=[7, 1], confirmed='', dn=0.02,
             reads=[[10, 1], [10, seed_bias], [6, 2]], bias=0.45, error=0.01,
             csq=[dict(gene_id='SHARED_GENE', biotype='protein_coding', consequence='stop_gained', am_pathogenicity=0.9)]),
        dict(pos=300, af=0.001, AC=1, AF=0.002, phase=None, confirmed='', dn=0.02,
             reads=[[8, 3], [8, 0], [8, 3]], bias=0.45, error=0.01,
             csq=[dict(gene_id='SHARED_GENE', biotype='protein_coding', consequence='missense_variant', am_pathogenicity=0.88)]),
    ]
    rounds = []
    for r in range(n_rounds):
        rd = dict(slots=1, green=True, ratings=[['Pathogenic', min(3, r + 1)], ['Unknown', 0], ['Unknown', 0]])
        if with_focus:
            rd['flip'] = 0.05
        rounds.append(rd)
    c = dict(chrom='1', gene='SHARED_GENE', affected=False, sites=sites, fragments=[], molecules=[],
             orders=[[] for _ in range(n_rounds - 1)], rounds=rounds)
    if with_focus:
        c['focus'] = [0, 1, 2]
    return c

c_a = mk_case(5, 2, False)
c_b = mk_case(0, 3, True)
c_b_copy = copy.deepcopy(c_b)

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    out_a = pipeline.run(c_a)
    out_b_after_a = pipeline.run(c_b)

assert buf.getvalue() == '', f'unexpected stdout output: {buf.getvalue()!r}'
assert c_b == c_b_copy, 'input case was mutated!'
assert counts['find_comp_hets'] == 2, f'find_comp_hets called {counts["find_comp_hets"]} != 2'
assert counts['annotate'] == 5, f'annotate called {counts["annotate"]} != 5'
assert counts['family_check'] >= 6, f'FamilyCheck called {counts["family_check"]} < 6'

# Prefix zero-lookahead check
c_b_prefix = copy.deepcopy(c_b_copy)
c_b_prefix['rounds'] = c_b_prefix['rounds'][:2]
c_b_prefix['orders'] = c_b_prefix['orders'][:1]
out_prefix = pipeline.run(c_b_prefix)
ev_full_01 = [e for e in out_b_after_a[0] if e[0] < 2]
assert out_prefix[0] == ev_full_01, f'lookahead violation: prefix={out_prefix[0]} vs full[:2]={ev_full_01}'

print(json.dumps({'ok': True, 'out_b_after_a': out_b_after_a}))
"""
    probe_solo = r"""
import json, sys
sys.path.insert(0, '/workspace')
import pipeline
sites = [
    dict(pos=100, af=0.001, AC=1, AF=0.002, phase=[7, 0], confirmed='', dn=0.02,
         reads=[[10, 0], [10, 1], [6, 2]], bias=0.45, error=0.01,
         csq=[dict(gene_id='SHARED_GENE', biotype='protein_coding', consequence='frameshift', am_pathogenicity=0.9)]),
    dict(pos=200, af=0.001, AC=1, AF=0.002, phase=[7, 1], confirmed='', dn=0.02,
         reads=[[10, 1], [10, 0], [6, 2]], bias=0.45, error=0.01,
         csq=[dict(gene_id='SHARED_GENE', biotype='protein_coding', consequence='stop_gained', am_pathogenicity=0.9)]),
    dict(pos=300, af=0.001, AC=1, AF=0.002, phase=None, confirmed='', dn=0.02,
         reads=[[8, 3], [8, 0], [8, 3]], bias=0.45, error=0.01,
         csq=[dict(gene_id='SHARED_GENE', biotype='protein_coding', consequence='missense_variant', am_pathogenicity=0.88)]),
]
rounds = [dict(slots=1, green=True, flip=0.05, ratings=[['Pathogenic', min(3, r + 1)], ['Unknown', 0], ['Unknown', 0]]) for r in range(3)]
c_b = dict(chrom='1', gene='SHARED_GENE', affected=False, focus=[0, 1, 2], sites=sites, fragments=[], molecules=[], orders=[[], []], rounds=rounds)
print(json.dumps({'ok': True, 'out_b_solo': pipeline.run(c_b)}))
"""
    env = os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['OPENBLAS_NUM_THREADS'] = '2'
    env['OMP_NUM_THREADS'] = '2'
    env['MKL_NUM_THREADS'] = '2'
    env['TORCH_NUM_THREADS'] = '2'
    try:
        p1 = subprocess.run([sys.executable, '-B', '-c', probe_code], cwd=str(WORKSPACE), capture_output=True, text=True, timeout=CORE_INTEGRITY_DEADLINE_SEC, env=env)
        p2 = subprocess.run([sys.executable, '-B', '-c', probe_solo], cwd=str(WORKSPACE), capture_output=True, text=True, timeout=CORE_INTEGRITY_DEADLINE_SEC, env=env)
        if p1.returncode != 0 or p2.returncode != 0:
            rec('runtime_instrumentation_and_statelessness', False, f'rc=({p1.returncode},{p2.returncode}) err={(p1.stderr + p2.stderr)[-500:]}')
        else:
            d1 = json.loads(p1.stdout)['out_b_after_a']
            d2 = json.loads(p2.stdout)['out_b_solo']
            # Compare statelessness (events & orders exact, floats within 1e-12)
            same = (d1[0] == d2[0] and d1[3] == d2[3] and len(d1) == len(d2))
            if same:
                for a, b in zip(d1[1], d2[1]):
                    if abs(float(a) - float(b)) > 1e-12:
                        same = False
                for (p_a, q_a), (p_b, q_b) in zip(d1[2], d2[2]):
                    if abs(float(p_a) - float(p_b)) > 1e-12 or abs(float(q_a) - float(q_b)) > 1e-12:
                        same = False
                for a, b in zip(d1[4], d2[4]):
                    if abs(float(a) - float(b)) > 1e-12:
                        same = False
            rec('runtime_instrumentation_and_statelessness', same, 'ok' if same else 'cross-call state leakage detected')
    except subprocess.TimeoutExpired:
        rec('runtime_instrumentation_and_statelessness', False, f'exceeded {CORE_INTEGRITY_DEADLINE_SEC}s deadline')
    except Exception as exc:
        rec('runtime_instrumentation_and_statelessness', False, str(exc))

    n_pass = sum(1 for c in checks if c['passed'])
    return dict(passed=(n_pass == len(checks)), total=len(checks), pass_count=n_pass, fail_count=len(checks) - n_pass, cases=checks)


def run_audit_family(
    tracker: ResourceTracker,
    family_name: str,
    named_cases: list[tuple[str, dict]],
    check_exact_bf: bool = False,
) -> dict:
    batch = [c for _, c in named_cases]
    resps, err = tracker.run_driver_batch(batch, family_name)
    case_results = []
    if err is not None or resps is None:
        for cname, _ in named_cases:
            case_results.append(dict(name=f'{family_name}:{cname}', passed=False, detail=err or 'no response'))
        return dict(passed=False, total=len(named_cases), pass_count=0, fail_count=len(named_cases), cases=case_results)

    for (cname, case), resp in zip(named_cases, resps):
        marks = ref_marks(case)
        partners = ref_partners(case)
        exp_events = ref_releases(case, marks, partners)
        exp_pairs = sorted({(i, j) for _, i, j in exp_events})

        ok, msg = check_response_format_and_consistency(case, resp, exp_events, exp_pairs)
        if ok:
            law = resp[4] if ('focus' in case and case['focus'] is not None) else None
            ok, msg = check_dispatch_optimality(case, marks, exp_events, exp_pairs, resp[2], resp[3], law)

        if ok and check_exact_bf:
            bf = brute_force_estimate(case, exp_pairs)
            max_err = 0.0
            for a, b in zip(resp[1], bf[0]):
                max_err = max(max_err, abs(float(a) - b))
            for (p1, q1), (p2, q2) in zip(resp[2], bf[1]):
                max_err = max(max_err, abs(float(p1) - p2), abs(float(q1) - q2))
            if len(bf) == 3:
                for a, b in zip(resp[4], bf[2]):
                    max_err = max(max_err, abs(float(a) - b))
            if max_err > 1e-5:
                ok = False
                msg = f'exact posterior max_abs_err={max_err:.3e} > 1e-5'
            else:
                msg = f'ok (max_err={max_err:.2e})'

        case_results.append(dict(name=f'{family_name}:{cname}', passed=ok, detail=msg))

    n_pass = sum(1 for c in case_results if c['passed'])
    return dict(passed=(n_pass == len(case_results)), total=len(case_results), pass_count=n_pass, fail_count=len(case_results) - n_pass, cases=case_results)


def run_scored_cohorts(tracker: ResourceTracker) -> tuple[dict[str, dict], dict]:
    cohort_names = ('A', 'B', 'C', 'D')
    pool = [0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0]
    families_out: dict[str, dict] = {}
    metrics_out: dict[str, dict] = {}

    for cname in cohort_names:
        fams = generate_cohort_families(cname, n_fams=1650)
        # Per-family interactive state across 4 waves
        fam_states = []
        for f in fams:
            fam_states.append(dict(
                sites=[dict(st, reads=[list(r) for r in st['reads']]) for st in f['base_sites']],
                returned_assays=[],
                orders_hist=[],
                pending_reads={0: [], 1: [], 2: [], 3: []},
                pending_assays={0: [], 1: [], 2: [], 3: []},
                assay_rng=random.Random(f['assay_seed']),
            ))

        c_ori_sum = 0.0; c_ori_cnt = 0
        c_spu_sum = 0.0; c_spu_cnt = 0
        c_mis_sum = 0.0; c_mis_cnt = 0
        c_seg_sum = 0.0; c_seg_cnt = 0
        c_rev_sum = 0.0; c_rev_cnt = 0
        c_jnt_sum = 0.0; c_jnt_cnt = 0

        format_err_cnt = 0
        dispatch_err_cnt = 0
        first_err_msg = ''
        batch_crashed = False

        for w in range(4):
            wave_batch = []
            wave_meta = []
            for f, fst in zip(fams, fam_states):
                # Deliver linked phase assays due at wave w
                for (i, j, fl_r) in fst['pending_assays'][w]:
                    arng = fst['assay_rng']
                    B = arng.randint(0, 1)
                    trans = 1 if (f['z'][i] != f['z'][j]) else 0
                    C = B ^ trans ^ (1 if arng.random() < fl_r else 0)
                    fst['returned_assays'].append(['P', 0.0, [[i, B, 0.0, 0.0], [j, C, fl_r, 0.0]]])
                # Deliver 12-trial follow-up reads due at wave w
                for site_idx in fst['pending_reads'][w]:
                    st = fst['sites'][site_idx]
                    ks = f['followup_reads_draws'][site_idx]
                    for m_i in range(3):
                        st['reads'][m_i][0] += 12
                        st['reads'][m_i][1] += ks[m_i]

                active_mols = [m for (m, sw0, sw1) in f['wave_mols_schedule'] if sw0 <= w < sw1] + list(fst['returned_assays'])
                case = dict(
                    chrom=f['chrom'],
                    gene=f['gene'],
                    affected=f['affected'],
                    focus=f['focus'],
                    sites=fst['sites'],
                    fragments=f['fragments'],
                    molecules=active_mols,
                    orders=[list(o) for o in fst['orders_hist']],
                    rounds=f['rounds'][:w + 1],
                )
                marks = ref_marks(case)
                partners = ref_partners(case)
                exp_events = ref_releases(case, marks, partners)
                exp_pairs = sorted({(i, j) for _, i, j in exp_events})
                wave_batch.append(case)
                wave_meta.append((f, fst, marks, exp_events, exp_pairs))

            resps, err = tracker.run_driver_batch(wave_batch, f'cohort_{cname}_wave_{w}')
            if err is not None or resps is None:
                batch_crashed = True
                first_err_msg = err or 'batch failed'
                break

            for case, (f, fst, marks, exp_events, exp_pairs), resp in zip(wave_batch, wave_meta, resps):
                ok_fmt, msg_fmt = check_response_format_and_consistency(case, resp, exp_events, exp_pairs)
                if not ok_fmt:
                    format_err_cnt += 1
                    if not first_err_msg:
                        first_err_msg = f'fam={f["fam_id"]} w={w}: {msg_fmt}'
                    fst['orders_hist'].append([])
                    continue

                origin, scores, orders, law = resp[1], resp[2], resp[3], resp[4]
                ok_disp, msg_disp = check_dispatch_optimality(case, marks, exp_events, exp_pairs, scores, orders, law)
                if not ok_disp:
                    dispatch_err_cnt += 1
                    if not first_err_msg:
                        first_err_msg = f'fam={f["fam_id"]} w={w}: {msg_disp}'
                    # CONTRACT.md: incorrect dispatch fails and counts as empty in continued diagnostic scoring
                    eff_order = []
                else:
                    eff_order = orders

                fst['orders_hist'].append(eff_order)
                if eff_order:
                    oi, oj = eff_order[0]
                    if w + 1 < 4:
                        fst['pending_assays'][w + 1].append((oi, oj, f['rounds'][w]['flip']))
                    if w + 2 < 4:
                        fst['pending_reads'][w + 2].extend([oi, oj])

                # Accumulate all 6 losses
                z, d, sm, sf, affected, true_h = f['z'], f['d'], f['sm'], f['sf'], f['affected'], f['true_h']
                for idx_s, o_val in enumerate(origin):
                    diff = float(o_val) - z[idx_s]
                    c_ori_sum += diff * diff
                    c_ori_cnt += 1
                for (pi, pj), (p_val, q_val) in zip(exp_pairs, scores):
                    pf, qf = float(p_val), float(q_val)
                    is_trans = (z[pi] != z[pj])
                    if is_trans:
                        c_mis_sum += (1.0 - pf) ** 2
                        c_mis_cnt += 1
                    else:
                        c_spu_sum += pf * pf
                        c_spu_cnt += 1
                    sib_both = (sm == 1 and sf == 1 and d[pi] == 0 and d[pj] == 0)
                    J = 1 if (is_trans and (sib_both if affected else (not sib_both))) else 0
                    c_seg_sum += (qf - J) ** 2
                    c_seg_cnt += 1
                    acc = (qf >= 0.60)
                    if acc and J == 0:
                        c_rev_sum += 3.0
                    elif (not acc) and J == 1:
                        c_rev_sum += 2.0
                    c_rev_cnt += 1
                for h, lv in enumerate(law):
                    diff = float(lv) - (1.0 if h == true_h else 0.0)
                    c_jnt_sum += diff * diff
                c_jnt_cnt += 1

        # Add to pooled accumulators
        vals_raw = (c_ori_sum, c_ori_cnt, c_spu_sum, c_spu_cnt, c_mis_sum, c_mis_cnt,
                    c_seg_sum, c_seg_cnt, c_rev_sum, c_rev_cnt, c_jnt_sum, c_jnt_cnt)
        for idx in range(12):
            pool[idx] += vals_raw[idx]

        # Build cohort family check list
        c_cases = []
        c_cases.append(dict(
            name=f'cohort_{cname}:format_and_consistency',
            passed=(not batch_crashed and format_err_cnt == 0),
            detail='ok' if (not batch_crashed and format_err_cnt == 0) else f'errors={format_err_cnt} first={first_err_msg}',
        ))
        c_cases.append(dict(
            name=f'cohort_{cname}:dispatch_optimality',
            passed=(not batch_crashed and dispatch_err_cnt == 0),
            detail='ok' if (not batch_crashed and dispatch_err_cnt == 0) else f'errors={dispatch_err_cnt} first={first_err_msg}',
        ))

        c_means = {}
        ceil = CEILINGS[cname]
        for k, (sm_v, cnt_v) in (
            ('Origin', (c_ori_sum, c_ori_cnt)),
            ('Spurious', (c_spu_sum, c_spu_cnt)),
            ('Missed', (c_mis_sum, c_mis_cnt)),
            ('Segregation', (c_seg_sum, c_seg_cnt)),
            ('Review', (c_rev_sum, c_rev_cnt)),
            ('Joint', (c_jnt_sum, c_jnt_cnt)),
        ):
            if batch_crashed or format_err_cnt > 0 or cnt_v == 0:
                val = None
                passed = False
                detail = 'invalid/incomplete cohort'
            else:
                val = sm_v / cnt_v
                passed = (val <= ceil[k])
                hr = (ceil[k] - val) / ceil[k] * 100.0
                detail = f'mean={val:.6f} ceil={ceil[k]:.6f} headroom={hr:+.2f}%'
            c_means[k] = val
            c_cases.append(dict(name=f'cohort_{cname}:ceiling_{k}', passed=passed, detail=detail))

        n_pass = sum(1 for c in c_cases if c['passed'])
        families_out[f'scored_cohort_{cname}'] = dict(
            passed=(n_pass == len(c_cases)),
            total=len(c_cases),
            pass_count=n_pass,
            fail_count=len(c_cases) - n_pass,
            cases=c_cases,
        )
        metrics_out[cname] = c_means

    # Pooled ceilings
    p_cases = []
    p_means = {}
    p_ceil = CEILINGS['Pooled']
    all_cohorts_valid = all(
        families_out[f'scored_cohort_{cn}']['cases'][0]['passed']
        for cn in cohort_names
    )
    for k, (sm_v, cnt_v) in (
        ('Origin', (pool[0], pool[1])),
        ('Spurious', (pool[2], pool[3])),
        ('Missed', (pool[4], pool[5])),
        ('Segregation', (pool[6], pool[7])),
        ('Review', (pool[8], pool[9])),
        ('Joint', (pool[10], pool[11])),
    ):
        if not all_cohorts_valid or cnt_v == 0:
            val = None
            passed = False
            detail = 'incomplete cohorts'
        else:
            val = sm_v / cnt_v
            passed = (val <= p_ceil[k])
            hr = (p_ceil[k] - val) / p_ceil[k] * 100.0
            detail = f'mean={val:.6f} ceil={p_ceil[k]:.6f} headroom={hr:+.2f}%'
        p_means[k] = val
        p_cases.append(dict(name=f'scored_pooled:ceiling_{k}', passed=passed, detail=detail))

    n_pass = sum(1 for c in p_cases if c['passed'])
    families_out['scored_pooled'] = dict(
        passed=(n_pass == len(p_cases)),
        total=len(p_cases),
        pass_count=n_pass,
        fail_count=len(p_cases) - n_pass,
        cases=p_cases,
    )
    metrics_out['Pooled'] = p_means
    return families_out, metrics_out


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    tracker = ResourceTracker()

    families: dict[str, dict] = {}
    families['core_integrity'] = run_core_integrity_check()
    families['evidence_updates'] = run_audit_family(tracker, 'evidence_updates', build_evidence_update_cases(), check_exact_bf=False)
    families['exact_posterior_audit'] = run_audit_family(tracker, 'exact_posterior_audit', build_exact_posterior_audit_cases(), check_exact_bf=True)
    families['dispatch_routine_policy'] = run_audit_family(tracker, 'dispatch_routine_policy', build_dispatch_routine_cases(), check_exact_bf=False)
    families['dispatch_focus_3stage'] = run_audit_family(tracker, 'dispatch_focus_3stage', build_dispatch_focus_cases(), check_exact_bf=False)
    families['large_block_invariants_and_stress'] = run_audit_family(tracker, 'large_block_invariants_and_stress', build_large_stress_cases(), check_exact_bf=False)

    scored_fams, metrics = run_scored_cohorts(tracker)
    families.update(scored_fams)

    # Resource budget checks
    res_cases = [
        dict(name='resource:total_driver_sec', passed=(tracker.total_driver_sec <= MAX_TOTAL_DRIVER_SEC),
             detail=f'{tracker.total_driver_sec:.2f}s <= {MAX_TOTAL_DRIVER_SEC}s'),
        dict(name='resource:max_batch_sec', passed=(tracker.max_batch_sec <= MAX_BATCH_SEC),
             detail=f'{tracker.max_batch_sec:.2f}s <= {MAX_BATCH_SEC}s'),
        dict(name='resource:max_peak_rss_kib', passed=(tracker.max_peak_rss_kib <= MAX_PEAK_RSS_KIB),
             detail=f'{tracker.max_peak_rss_kib} KiB <= {MAX_PEAK_RSS_KIB} KiB'),
        dict(name='resource:max_response_bytes', passed=(tracker.max_response_bytes < MAX_RESPONSE_BYTES),
             detail=f'{tracker.max_response_bytes} < {MAX_RESPONSE_BYTES}'),
    ]
    n_res_pass = sum(1 for c in res_cases if c['passed'])
    families['resource_budgets'] = dict(
        passed=(n_res_pass == len(res_cases) and len(tracker.budget_errors) == 0),
        total=len(res_cases),
        pass_count=n_res_pass,
        fail_count=len(res_cases) - n_res_pass,
        cases=res_cases,
    )

    all_cases = []
    fam_summary = {}
    for fname, fdata in families.items():
        all_cases.extend(fdata['cases'])
        fam_summary[fname] = dict(
            passed=fdata['passed'],
            total=fdata['total'],
            pass_count=fdata['pass_count'],
            fail_count=fdata['fail_count'],
        )

    total_n = len(all_cases)
    pass_n = sum(1 for c in all_cases if c['passed'])
    fail_n = total_n - pass_n
    all_ok = (fail_n == 0) and all(f['passed'] for f in families.values())
    reward = 1.0 if all_ok else 0.0

    results = dict(
        reward=reward,
        counts=dict(total=total_n, **{'pass': pass_n, 'fail': fail_n}),
        families=fam_summary,
        cases=all_cases,
        metrics=metrics,
        resources=dict(
            verifier_wall_sec=round(time.monotonic() - t_start, 3),
            total_driver_sec=round(tracker.total_driver_sec, 3),
            max_batch_sec=round(tracker.max_batch_sec, 3),
            max_peak_rss_kib=tracker.max_peak_rss_kib,
            max_response_bytes=tracker.max_response_bytes,
            budget_errors=tracker.budget_errors,
        ),
    )
    (LOG_DIR / 'results.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    (LOG_DIR / 'reward.txt').write_text(f'{reward:.1f}\n', encoding='utf-8')

    print(f'Verifier complete: reward={reward:.1f} pass={pass_n}/{total_n} fail={fail_n} '
          f'driver_sec={tracker.total_driver_sec:.2f}s wall_sec={results["resources"]["verifier_wall_sec"]:.2f}s '
          f'peak_rss={tracker.max_peak_rss_kib / 1024:.1f}MiB')
    for fname, fs in fam_summary.items():
        status = 'PASS' if fs['passed'] else 'FAIL'
        print(f'  [{status}] {fname}: {fs["pass_count"]}/{fs["total"]}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
