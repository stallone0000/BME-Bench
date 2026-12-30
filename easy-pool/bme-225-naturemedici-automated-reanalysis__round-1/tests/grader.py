"""Blind independent verifier for family reanalysis benchmark."""
from __future__ import annotations
import ast
import hashlib
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import threading
import time
import numpy as np

from exact_ref import CEILINGS, validate_case_output
from workloads import (
    build_f2_releases_audit,
    build_f3_exact_and_invariants_audit,
    build_f4_dispatch_audit,
    generate_cohort,
)

WORKSPACE = pathlib.Path('/workspace')
LOG_DIR = pathlib.Path('/logs/verifier')

# Exact protected SHA-256 digests from environment/
EXPECTED_PIPELINE_LEN = 1732
EXPECTED_PIPELINE_SHA = '8cc1c37134856ef82425454339f5d7119b432788b37ae9eed9131786b68d874e'
EXPECTED_RSF_PREFIX_LEN = 2896
EXPECTED_RSF_PREFIX_SHA = '3515745bd67d913cb07d2e63e8172762bd91f6a7601368e37ebaf56a9a3af996'
EXPECTED_UTILS_PREFIX_LEN = 2177
EXPECTED_UTILS_PREFIX_SHA = '39c557d1476cf1abde7ac8f6ce9437fc6644fe26fc5e7b7ee32546c34784c1f6'

PROTECTED_RSF_NAMES = {
    'BENIGN', 'PATHOGENIC', 'is_pathogenic', 'first_value', 'is_confident_benign',
    'clinvar_category_flags', 'passes_population_rare', 'passes_ac_filter',
    'consequences_for_gene', 'category_alphamissense', 'category_high_impact', 'annotate',
}
PROTECTED_UTILS_NAMES = {'NO_COMP_HET_CHROMS', 'X_CHROMOSOME', 'find_comp_hets', 'FamilyCheck'}

MAX_COMBINED_DRIVER_SEC = 480.0
MAX_RSS_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB
MAX_RESP_BYTES = 32_000_000  # strictly less than 32,000,000
CORE_INTEGRITY_TIMEOUT = 30.0


class ResourceTracker:
    def __init__(self):
        self.total_driver_sec = 0.0
        self.max_rss_bytes = 0
        self.max_resp_bytes = 0
        self.process_logs = []

    def record(self, tag: str, wall_sec: float, rss_bytes: int, resp_bytes: int, rc: int):
        self.total_driver_sec += wall_sec
        self.max_rss_bytes = max(self.max_rss_bytes, rss_bytes)
        self.max_resp_bytes = max(self.max_resp_bytes, resp_bytes)
        self.process_logs.append(dict(
            tag=tag, wall_sec=round(wall_sec, 4),
            rss_mib=round(rss_bytes / (1024 * 1024), 2),
            resp_bytes=resp_bytes, returncode=rc,
        ))

    def remaining_budget(self) -> float:
        return max(5.0, (MAX_COMBINED_DRIVER_SEC + 15.0) - self.total_driver_sec)


def run_driver_batch(cases: list[dict], tag: str, tracker: ResourceTracker, chunk_size: int = 165) -> tuple[bool, list | None, str]:
    """Run python3 -B /workspace/pipeline.py on cases in JSON-line chunks, tracking wall time, RSS, and response bytes."""
    lines = []
    for start in range(0, len(cases), chunk_size):
        lines.append(json.dumps(cases[start:start + chunk_size], separators=(',', ':'), allow_nan=False))
    payload = ('\n'.join(lines) + '\n').encode('utf-8')

    timeout_sec = min(180.0, tracker.remaining_budget())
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
        start_new_session=True,
    )

    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []
    write_err: list[Exception] = []

    def _writer():
        try:
            assert proc.stdin is not None
            proc.stdin.write(payload)
            proc.stdin.flush()
            proc.stdin.close()
        except Exception as exc:
            write_err.append(exc)

    def _reader(stream, sink):
        try:
            while True:
                buf = stream.read(65536)
                if not buf:
                    break
                sink.append(buf)
        except Exception:
            pass

    tw = threading.Thread(target=_writer, daemon=True)
    to = threading.Thread(target=_reader, args=(proc.stdout, out_chunks), daemon=True)
    te = threading.Thread(target=_reader, args=(proc.stderr, err_chunks), daemon=True)
    tw.start()
    to.start()
    te.start()

    timed_out = False
    deadline = t0 + timeout_sec
    while to.is_alive():
        rem = deadline - time.monotonic()
        if rem <= 0:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            break
        to.join(timeout=min(0.25, rem))

    tw.join(timeout=1.0)
    to.join(timeout=1.0)
    te.join(timeout=1.0)

    try:
        _, status, rusage = os.wait4(proc.pid, 0)
        rc = os.waitstatus_to_exitcode(status)
        rss_bytes = int(rusage.ru_maxrss) * 1024
        proc.returncode = rc
    except ChildProcessError:
        rc = proc.poll() if proc.poll() is not None else -1
        rss_bytes = 0

    wall_sec = time.monotonic() - t0
    stdout_bytes = b''.join(out_chunks)
    stderr_text = b''.join(err_chunks).decode('utf-8', errors='replace')[:1000]
    tracker.record(tag, wall_sec, rss_bytes, len(stdout_bytes), rc)

    if timed_out:
        return False, None, f"Driver process '{tag}' timed out after {wall_sec:.1f}s"
    if rc != 0:
        return False, None, f"Driver process '{tag}' exited with code {rc}: {stderr_text}"
    if len(stdout_bytes) >= MAX_RESP_BYTES:
        return False, None, f"Response size {len(stdout_bytes)} >= {MAX_RESP_BYTES} bytes"
    if rss_bytes > MAX_RSS_BYTES:
        return False, None, f"Peak RSS {rss_bytes} > {MAX_RSS_BYTES} bytes"

    # Parse JSON lines (reject NaN/Infinity strictly)
    def _no_const(c):
        raise ValueError(f"Invalid JSON constant: {c}")

    try:
        text = stdout_bytes.decode('utf-8')
        resp_lines = [ln for ln in text.splitlines() if ln.strip() != '']
        if len(resp_lines) != len(lines):
            return False, None, f"Expected {len(lines)} JSON lines, got {len(resp_lines)}"
        results = []
        for ln in resp_lines:
            chunk_res = json.loads(ln, parse_constant=_no_const)
            if not isinstance(chunk_res, list):
                return False, None, "JSON line is not a list"
            results.extend(chunk_res)
        if len(results) != len(cases):
            return False, None, f"Expected {len(cases)} responses, got {len(results)}"
        return True, results, ''
    except Exception as exc:
        return False, None, f"Malformed JSON stdout in '{tag}': {exc}"


def _check_ast_no_shadow(path: pathlib.Path, prefix_len: int, protected_names: set[str]) -> tuple[bool, str]:
    try:
        src_bytes = path.read_bytes()
        tree = ast.parse(src_bytes.decode('utf-8'))
        # Count occurrences of top-level definitions/assignments to protected names
        # Everything in prefix is verified byte-identical; check any node whose start line is after prefix!
        prefix_lines = src_bytes[:prefix_len].count(b'\n') + 1
        for node in tree.body:
            if getattr(node, 'lineno', 0) <= prefix_lines:
                continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name in protected_names:
                    return False, f"Shadowed protected symbol '{node.name}' at line {node.lineno} of {path.name}"
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id in protected_names:
                        return False, f"Reassigned protected symbol '{tgt.id}' at line {node.lineno} of {path.name}"
            elif isinstance(node, ast.AnnAssign):
                if isinstance(node.target, ast.Name) and node.target.id in protected_names:
                    return False, f"Reassigned protected symbol '{node.target.id}' at line {node.lineno} of {path.name}"
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    bound = alias.asname or alias.name.split('.')[0]
                    if bound in protected_names:
                        return False, f"Imported over protected symbol '{bound}' at line {node.lineno} of {path.name}"
        return True, 'ok'
    except Exception as exc:
        return False, f"AST check failed on {path.name}: {exc}"


def run_f1_integrity(tracker: ResourceTracker) -> list[dict]:
    cases_out = []

    # 1. Exact protected bytes check
    def _check_file_prefix(fname, exp_len, exp_sha, exact_full=False):
        p = WORKSPACE / fname
        if not p.is_file():
            return False, f"Missing {fname}"
        data = p.read_bytes()
        if exact_full:
            if len(data) != exp_len or hashlib.sha256(data).hexdigest() != exp_sha:
                return False, f"{fname} modified (len={len(data)}, sha={hashlib.sha256(data).hexdigest()[:12]})"
        else:
            if len(data) < exp_len or hashlib.sha256(data[:exp_len]).hexdigest() != exp_sha:
                return False, f"{fname} protected prefix modified"
        return True, 'ok'

    ok_p, msg_p = _check_file_prefix('pipeline.py', EXPECTED_PIPELINE_LEN, EXPECTED_PIPELINE_SHA, exact_full=True)
    cases_out.append(dict(name='f1_pipeline_byte_identical', family='F1_integrity_and_anti_bypass', passed=ok_p, detail=msg_p))

    ok_r, msg_r = _check_file_prefix('run_small_filtering.py', EXPECTED_RSF_PREFIX_LEN, EXPECTED_RSF_PREFIX_SHA)
    if ok_r:
        ok_r, msg_r = _check_ast_no_shadow(WORKSPACE / 'run_small_filtering.py', EXPECTED_RSF_PREFIX_LEN, PROTECTED_RSF_NAMES)
    cases_out.append(dict(name='f1_run_small_filtering_prefix_unshadowed', family='F1_integrity_and_anti_bypass', passed=ok_r, detail=msg_r))

    ok_u, msg_u = _check_file_prefix('utils.py', EXPECTED_UTILS_PREFIX_LEN, EXPECTED_UTILS_PREFIX_SHA)
    if ok_u:
        ok_u, msg_u = _check_ast_no_shadow(WORKSPACE / 'utils.py', EXPECTED_UTILS_PREFIX_LEN, PROTECTED_UTILS_NAMES)
    cases_out.append(dict(name='f1_utils_prefix_unshadowed', family='F1_integrity_and_anti_bypass', passed=ok_u, detail=msg_u))

    # 2. Runtime spy check (30s deadline): core calls, no mutation, no stdout, no cross-call state
    spy_script = r"""
import copy, io, json, sys, contextlib
sys.path.insert(0, '/workspace')
import pipeline, utils, run_small_filtering as filters

counts = {'find_comp_hets': 0, 'family_check': 0, 'annotate': 0}
orig_fch = utils.find_comp_hets
orig_ann = filters.annotate
orig_fc_method = utils.FamilyCheck.comp_het_explains_disease_in_family

def spy_fch(*a, **kw):
    counts['find_comp_hets'] += 1
    return orig_fch(*a, **kw)

def spy_ann(*a, **kw):
    counts['annotate'] += 1
    return orig_ann(*a, **kw)

def spy_fc(self, *a, **kw):
    counts['family_check'] += 1
    return orig_fc_method(self, *a, **kw)

utils.find_comp_hets = spy_fch
filters.annotate = spy_ann
utils.FamilyCheck.comp_het_explains_disease_in_family = spy_fc

site_a = dict(af=0.001, AC=1, AF=0.002, phase=None, confirmed='', dn=0.02,
              reads=[[10, 5], [10, 0], [8, 4]], bias=0.48, error=0.01,
              csq=[dict(gene_id='GA', biotype='protein_coding', consequence='frameshift')])
site_b = dict(af=0.001, AC=1, AF=0.002, phase=None, confirmed='', dn=0.02,
              reads=[[10, 0], [10, 5], [8, 0]], bias=0.48, error=0.01,
              csq=[dict(gene_id='GA', biotype='protein_coding', consequence='stop_gained')])
case_a = dict(
    chrom='1', gene='GA', affected=False,
    sites=[dict(site_a, pos=100), dict(site_b, pos=200), dict(site_a, pos=300)],
    fragments=[[0.05, [[0, 1, 0.02], [1, 0, 0.02]]]],
    molecules=[['P', 0.05, [[0, 1, 0.02, 0.0], [1, 0, 0.02, 0.05], [2, 1, 0.02, 0.05]]]],
    orders=[[]],
    rounds=[
        dict(slots=1, green=True, ratings=[['Unknown', 0], ['Unknown', 0], ['Unknown', 0]]),
        dict(slots=1, green=True, ratings=[['Pathogenic', 1], ['Unknown', 0], ['Unknown', 0]]),
    ],
)
case_b = dict(
    chrom='2', gene='GB', affected=True,
    sites=[dict(site_b, pos=500, confirmed='F', csq=[dict(gene_id='GB', biotype='protein_coding', consequence='frameshift')]),
           dict(site_a, pos=600, confirmed='', csq=[dict(gene_id='GB', biotype='protein_coding', consequence='stop_gained')])],
    fragments=[], molecules=[['M', 0.02, [[0, 0, 0.01, 0.0], [1, 1, 0.01, 0.02]]]],
    orders=[],
    rounds=[dict(slots=1, green=True, ratings=[['Unknown', 0], ['Unknown', 0]])],
)

snap_a = copy.deepcopy(case_a)
snap_b = copy.deepcopy(case_b)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    out_a1 = pipeline.run(case_a)
    out_b1 = pipeline.run(case_b)
    out_a2 = pipeline.run(case_a)

out = {
    'counts': counts,
    'mutated': (case_a != snap_a) or (case_b != snap_b),
    'stdout_len': len(buf.getvalue()),
    'state_leak': (out_a1 != out_a2),
}
print(json.dumps(out))
"""
    t0 = time.monotonic()
    try:
        env = os.environ.copy()
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        env['OPENBLAS_NUM_THREADS'] = '2'
        env['OMP_NUM_THREADS'] = '2'
        cp = subprocess.run(
            [sys.executable, '-B', '-c', spy_script],
            cwd=str(WORKSPACE), capture_output=True, text=True,
            timeout=CORE_INTEGRITY_TIMEOUT, env=env,
        )
        elapsed = time.monotonic() - t0
        if cp.returncode != 0:
            detail = f"Core spy failed (rc={cp.returncode}): {(cp.stderr or cp.stdout)[:400]}"
            cases_out.append(dict(name='f1_runtime_core_calls_and_isolation', family='F1_integrity_and_anti_bypass', passed=False, detail=detail))
        else:
            info = json.loads(cp.stdout.strip().splitlines()[-1])
            errs = []
            if info['counts']['find_comp_hets'] != 3:
                errs.append(f"find_comp_hets calls={info['counts']['find_comp_hets']} != 3")
            if info['counts']['family_check'] < 3:
                errs.append(f"family_check calls={info['counts']['family_check']} < 3")
            if info['counts']['annotate'] != 5:
                errs.append(f"annotate calls={info['counts']['annotate']} != 5")
            if info['mutated']:
                errs.append("Input case was mutated")
            if info['stdout_len'] != 0:
                errs.append(f"Unexpected stdout bytes={info['stdout_len']}")
            if info['state_leak']:
                errs.append("Cross-call state leak detected")
            passed = (len(errs) == 0)
            cases_out.append(dict(
                name='f1_runtime_core_calls_and_isolation',
                family='F1_integrity_and_anti_bypass',
                passed=passed,
                detail='ok' if passed else '; '.join(errs),
                elapsed_sec=round(elapsed, 3),
            ))
    except subprocess.TimeoutExpired:
        cases_out.append(dict(
            name='f1_runtime_core_calls_and_isolation',
            family='F1_integrity_and_anti_bypass',
            passed=False, detail=f"Core integrity check exceeded {CORE_INTEGRITY_TIMEOUT}s",
        ))
    return cases_out


def run_audit_family(family_name: str, named_cases: list[tuple[str, dict]], tracker: ResourceTracker, check_exact_bf: bool = False) -> tuple[list[dict], list | None]:
    raw_cases = [c for _, c in named_cases]
    ok, resps, err = run_driver_batch(raw_cases, family_name, tracker, chunk_size=len(raw_cases))
    out = []
    if not ok or resps is None:
        for nm, _ in named_cases:
            out.append(dict(name=nm, family=family_name, passed=False, detail=err))
        return out, None
    for (nm, case), resp in zip(named_cases, resps):
        v = validate_case_output(case, resp, check_exact_bf=check_exact_bf)
        passed = v['format_ok'] and v['events_ok'] and v['consistency_ok'] and v['exact_ok'] and v['dispatch_ok']
        out.append(dict(name=nm, family=family_name, passed=passed, detail='ok' if passed else '; '.join(v['errors'][:3])))
    return out, resps


def run_cohort_family(cohort_name: str, family_name: str, tracker: ResourceTracker) -> tuple[list[dict], dict, tuple]:
    """Run 1,650 families x 4 waves for one cohort. Returns (case_records, metrics_dict, raw_arrays)."""
    families = generate_cohort(cohort_name, n_families=1650)
    n_fam = len(families)
    fam_orders: list[list[list[list[int]]]] = [[] for _ in range(n_fam)]
    fam_reads = [[[list(x) for x in s['reads']] for s in f['sites']] for f in families]

    origin_sq = []
    spurious_sq = []
    missed_sq = []
    seg_sq = []
    review_loss = []

    format_fails = 0
    event_fails = 0
    consist_fails = 0
    dispatch_fails = 0
    sample_err = ''
    driver_ok_all = True

    for w in range(4):
        batch = []
        for fi, f in enumerate(families):
            if w >= 2 and fam_orders[fi][w - 2]:
                for i, j in fam_orders[fi][w - 2]:
                    for site_idx in (i, j):
                        fd = f['followup_draws'][site_idx]
                        for s_idx in range(3):
                            fam_reads[fi][site_idx][s_idx][0] += 12
                            fam_reads[fi][site_idx][s_idx][1] += fd[s_idx]
            sites_w = [dict(s, reads=fam_reads[fi][si]) for si, s in enumerate(f['sites'])]
            batch.append(dict(
                chrom=f['chrom'], gene=f['gene'], affected=f['affected'],
                sites=sites_w, fragments=f['fragments'], molecules=f['wave_mols'][w],
                orders=[list(o) for o in fam_orders[fi]],
                rounds=f['rounds'][:w + 1],
            ))

        ok, resps, err = run_driver_batch(batch, f'cohort_{cohort_name}_w{w}', tracker, chunk_size=165)
        if not ok or resps is None:
            driver_ok_all = False
            sample_err = err
            break

        for fi, (f, case_w, resp) in enumerate(zip(families, batch, resps)):
            v = validate_case_output(case_w, resp, check_exact_bf=False)
            if not v['format_ok']:
                format_fails += 1
                if not sample_err:
                    sample_err = f"w{w} fam{fi}: {v['errors'][:2]}"
            if not v['events_ok']:
                event_fails += 1
                if not sample_err:
                    sample_err = f"w{w} fam{fi}: {v['errors'][:2]}"
            if not v['consistency_ok']:
                consist_fails += 1
                if not sample_err:
                    sample_err = f"w{w} fam{fi}: {v['errors'][:2]}"
            if not v['dispatch_ok']:
                dispatch_fails += 1
                if not sample_err:
                    sample_err = f"w{w} fam{fi}: {v['errors'][:2]}"

            fam_orders[fi].append(v['sanitized_orders'])

            if v['format_ok'] and v['events_ok']:
                Z, D, sm, sf, aff = f['Z'], f['D'], f['sm'], f['sf'], f['affected']
                for i, u in enumerate(v['origin']):
                    origin_sq.append((u - Z[i]) ** 2)
                for (i, j), (p, q) in zip(v['pairs'], v['scores']):
                    trans = (Z[i] != Z[j])
                    if trans:
                        missed_sq.append((1.0 - p) ** 2)
                    else:
                        spurious_sq.append(p ** 2)
                    both_sib = trans and (D[i] == 0) and (D[j] == 0) and (sm == 1) and (sf == 1)
                    J = (1 if both_sib else 0) if aff else (1 if (trans and not both_sib) else 0)
                    seg_sq.append((q - J) ** 2)
                    acc = (q >= 0.60)
                    review_loss.append(3.0 if (acc and J == 0) else (2.0 if ((not acc) and J == 1) else 0.0))

    cases_out = []
    if not driver_ok_all:
        cases_out.append(dict(name=f'cohort_{cohort_name}_driver_exec', family=family_name, passed=False, detail=sample_err))
        metrics = {k: float('nan') for k in ('origin', 'spurious', 'missed', 'segregation', 'review')}
        return cases_out, metrics, (origin_sq, spurious_sq, missed_sq, seg_sq, review_loss)

    cases_out.append(dict(
        name=f'cohort_{cohort_name}_format_events_invariants_dispatch',
        family=family_name,
        passed=(format_fails == 0 and event_fails == 0 and consist_fails == 0 and dispatch_fails == 0),
        detail='ok' if (format_fails + event_fails + consist_fails + dispatch_fails == 0) else
               f"fmt={format_fails} ev={event_fails} cons={consist_fails} disp={dispatch_fails}; {sample_err}",
    ))

    def _mean(arr):
        return float(np.mean(arr)) if arr else float('nan')

    metrics = dict(
        origin=_mean(origin_sq),
        spurious=_mean(spurious_sq),
        missed=_mean(missed_sq),
        segregation=_mean(seg_sq),
        review=_mean(review_loss),
    )
    ceil = CEILINGS[cohort_name]
    for metric_k in ('origin', 'spurious', 'missed', 'segregation', 'review'):
        val = metrics[metric_k]
        lim = ceil[metric_k]
        ok_m = (not np.isnan(val)) and (val <= lim)
        cases_out.append(dict(
            name=f'cohort_{cohort_name}_{metric_k}_ceiling',
            family=family_name,
            passed=ok_m,
            detail=f"{val:.6f} <= {lim:.6f}" if ok_m else f"{val:.6f} > {lim:.6f}",
        ))
    return cases_out, metrics, (origin_sq, spurious_sq, missed_sq, seg_sq, review_loss)


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    tracker = ResourceTracker()
    all_cases: list[dict] = []
    cohort_metrics: dict[str, dict] = {}

    # Family 1: Integrity & Anti-Bypass
    f1_cases = run_f1_integrity(tracker)
    all_cases.extend(f1_cases)
    f1_ok = all(c['passed'] for c in f1_cases)

    # Family 2: Releases & Evidence Audit (+ Prefix Causality)
    f2_inputs = build_f2_releases_audit()
    f2_cases, f2_resps = run_audit_family('F2_releases_and_evidence_audit', f2_inputs, tracker, check_exact_bf=False)
    # Check prefix causality across the 3 prefix triples
    if f2_resps is not None:
        idx_by_name = {nm: i for i, (nm, _) in enumerate(f2_inputs)}
        causal_ok = True
        causal_err = 'ok'
        for k in range(3):
            ev1 = f2_resps[idx_by_name[f'f2_prefix_causality_{k}_len1']][0]
            ev3 = f2_resps[idx_by_name[f'f2_prefix_causality_{k}_len3']][0]
            ev5 = f2_resps[idx_by_name[f'f2_prefix_causality_{k}_len5']][0]
            if [e for e in ev3 if e[0] < 1] != ev1 or [e for e in ev5 if e[0] < 3] != ev3:
                causal_ok = False
                causal_err = f"Prefix causality violation in series {k}"
                break
        f2_cases.append(dict(name='f2_prefix_causality_cross_wave', family='F2_releases_and_evidence_audit', passed=causal_ok, detail=causal_err))
    else:
        f2_cases.append(dict(name='f2_prefix_causality_cross_wave', family='F2_releases_and_evidence_audit', passed=False, detail='driver failed'))
    all_cases.extend(f2_cases)

    # Family 3: Exact Posterior (<=6 unconfirmed) & Large-Block Invariants Audit
    f3_exact_in, f3_large_in = build_f3_exact_and_invariants_audit()
    f3_exact_cases, _ = run_audit_family('F3_exact_posterior_and_invariants_audit', f3_exact_in, tracker, check_exact_bf=True)
    f3_large_cases, _ = run_audit_family('F3_exact_posterior_and_invariants_audit', f3_large_in, tracker, check_exact_bf=False)
    all_cases.extend(f3_exact_cases)
    all_cases.extend(f3_large_cases)

    # Family 4: Follow-Up Dispatch & Ticket Audit
    f4_inputs = build_f4_dispatch_audit()
    f4_cases, _ = run_audit_family('F4_dispatch_and_ticket_audit', f4_inputs, tracker, check_exact_bf=False)
    all_cases.extend(f4_cases)

    # Families 5–8: 4 Scored Cohorts (1,650 families x 4 waves each) + Pooled + Resource Budgets
    pooled_raw = [[], [], [], [], []]
    cohort_fam_map = [
        ('A', 'F5_cohort_A_baseline_trio_reanalysis'),
        ('B', 'F6_cohort_B_low_depth_artifact_stress'),
        ('C', 'F7_cohort_C_sibling_coupling_multimolecule'),
        ('D', 'F8_cohort_D_dynamic_churn_and_pooled_budgets'),
    ]
    all_cohorts_ran = True
    for cname, fname in cohort_fam_map:
        ccases, cmetrics, craw = run_cohort_family(cname, fname, tracker)
        all_cases.extend(ccases)
        cohort_metrics[cname] = cmetrics
        if any(np.isnan(v) for v in cmetrics.values()):
            all_cohorts_ran = False
        for k in range(5):
            pooled_raw[k].extend(craw[k])

    # Pooled 5 ceilings (attached to F8)
    pooled_metrics = {}
    for k, mname in enumerate(('origin', 'spurious', 'missed', 'segregation', 'review')):
        val = float(np.mean(pooled_raw[k])) if (all_cohorts_ran and pooled_raw[k]) else float('nan')
        pooled_metrics[mname] = val
        lim = CEILINGS['Pooled'][mname]
        ok_m = (not np.isnan(val)) and (val <= lim)
        all_cases.append(dict(
            name=f'pooled_{mname}_ceiling',
            family='F8_cohort_D_dynamic_churn_and_pooled_budgets',
            passed=ok_m,
            detail=f"{val:.6f} <= {lim:.6f}" if ok_m else f"{val:.6f} > {lim:.6f}",
        ))
    cohort_metrics['Pooled'] = pooled_metrics

    # Resource budget checks (attached to F8)
    all_cases.append(dict(
        name='budget_combined_driver_wall_sec',
        family='F8_cohort_D_dynamic_churn_and_pooled_budgets',
        passed=(tracker.total_driver_sec <= MAX_COMBINED_DRIVER_SEC),
        detail=f"{tracker.total_driver_sec:.2f}s <= {MAX_COMBINED_DRIVER_SEC:.1f}s",
    ))
    all_cases.append(dict(
        name='budget_peak_rss_3gib',
        family='F8_cohort_D_dynamic_churn_and_pooled_budgets',
        passed=(tracker.max_rss_bytes <= MAX_RSS_BYTES),
        detail=f"{tracker.max_rss_bytes / (1024**2):.1f} MiB <= 3072.0 MiB",
    ))
    all_cases.append(dict(
        name='budget_response_bytes_32m',
        family='F8_cohort_D_dynamic_churn_and_pooled_budgets',
        passed=(tracker.max_resp_bytes < MAX_RESP_BYTES),
        detail=f"{tracker.max_resp_bytes} < {MAX_RESP_BYTES}",
    ))

    # Aggregate results
    families_summary: dict[str, dict] = {}
    for c in all_cases:
        fam = families_summary.setdefault(c['family'], {'total': 0, 'pass': 0, 'fail': 0})
        fam['total'] += 1
        if c['passed']:
            fam['pass'] += 1
        else:
            fam['fail'] += 1

    total = len(all_cases)
    passed_cnt = sum(1 for c in all_cases if c['passed'])
    failed_cnt = total - passed_cnt
    reward = 1.0 if (failed_cnt == 0 and total > 0 and f1_ok) else 0.0

    # Replace NaNs with None for valid JSON
    clean_metrics = {
        cname: {k: (None if (v is None or np.isnan(v)) else round(float(v), 6)) for k, v in m.items()}
        for cname, m in cohort_metrics.items()
    }

    report = dict(
        reward=reward,
        counts=dict(total=total, **{'pass': passed_cnt, 'fail': failed_cnt}),
        families=families_summary,
        metrics=clean_metrics,
        ceilings=CEILINGS,
        resources=dict(
            verifier_total_sec=round(time.monotonic() - t_start, 3),
            combined_driver_sec=round(tracker.total_driver_sec, 3),
            max_rss_mib=round(tracker.max_rss_bytes / (1024 * 1024), 2),
            max_resp_bytes=tracker.max_resp_bytes,
            processes=tracker.process_logs,
        ),
        cases=all_cases,
    )

    (LOG_DIR / 'results.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (LOG_DIR / 'reward.txt').write_text(f"{reward:.1f}\n", encoding='utf-8')

    print(f"Verifier complete: reward={reward:.1f}, pass={passed_cnt}/{total}, driver_sec={tracker.total_driver_sec:.2f}s, total_sec={time.monotonic()-t_start:.2f}s")
    for fname, fs in families_summary.items():
        print(f"  {fname}: {fs['pass']}/{fs['total']}")


if __name__ == '__main__':
    main()
