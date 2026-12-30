"""Independent hidden grader for the moving access phantom task."""
import hashlib
import json
import os
import pwd
import resource
import shutil
import subprocess
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fixtures as fx
import physics as ph

FIXED_HASHES = {
    'cc_robot.py': '9d0cf2cfa9e2969206e127d590d6343d8574d2656bd61d27f875accdf3e1ff3b',
    '__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
}
REQUIRED_FILES = ('cc_robot.py', '__init__.py', 'tdcr_robot.py', 'traj_optimizer.py')
KEYS = ('start', 'goal', 'position', 'rotation', 'lag', 'gain', 'bias', 'centers', 'radii')
WORKSPACE_ARM = '/workspace/arm'
LOG_DIR = '/logs/verifier'
WORKER_TIMEOUT_SEC = 510.0
WORKER_AS_BYTES = 2500 * 1024 * 1024


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def check_and_stage(pkg_dir):
    """Verify fixed files byte-for-byte and stage ONLY regular .py files read-only."""
    errors = []
    if not os.path.isdir(WORKSPACE_ARM) or os.path.islink(WORKSPACE_ARM):
        return ['missing_or_symlink_arm_dir']

    for req in REQUIRED_FILES:
        p = os.path.join(WORKSPACE_ARM, req)
        if not os.path.isfile(p) or os.path.islink(p):
            errors.append(f'missing_or_nonregular:{req}')

    for name, expected in FIXED_HASHES.items():
        p = os.path.join(WORKSPACE_ARM, name)
        if os.path.isfile(p) and not os.path.islink(p):
            actual = sha256_file(p)
            if actual != expected:
                errors.append(f'tampered_fixed_file:{name}')

    dst_arm = os.path.join(pkg_dir, 'arm')
    os.makedirs(dst_arm, exist_ok=True)
    staged_count = 0
    for root, dirs, files in os.walk(WORKSPACE_ARM, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d != '__pycache__' and not os.path.islink(os.path.join(root, d)))
        rel = os.path.relpath(root, WORKSPACE_ARM)
        dst_root = dst_arm if rel == '.' else os.path.join(dst_arm, rel)
        os.makedirs(dst_root, exist_ok=True)
        for fn in sorted(files):
            if not fn.endswith('.py'):
                continue
            src = os.path.join(root, fn)
            if os.path.islink(src) or not os.path.isfile(src):
                continue
            shutil.copyfile(src, os.path.join(dst_root, fn))
            staged_count += 1

    if staged_count < len(REQUIRED_FILES):
        errors.append('insufficient_staged_python_files')

    # Make staged package completely read-only for unprivileged worker
    for root, dirs, files in os.walk(pkg_dir):
        for fn in files:
            os.chmod(os.path.join(root, fn), 0o444)
        for dn in dirs:
            os.chmod(os.path.join(root, dn), 0o555)
    os.chmod(pkg_dir, 0o555)
    return errors


def check_array(arr, dtype_str, shape, name, errs):
    if arr is None:
        errs.append(f'missing:{name}')
        return False
    if dtype_str != 'float64' or arr.dtype != np.float64:
        errs.append(f'dtype:{name}:{dtype_str}')
        return False
    if tuple(arr.shape) != tuple(shape):
        errs.append(f'shape:{name}:{list(arr.shape)}')
        return False
    if not np.isfinite(arr).all():
        errs.append(f'nonfinite:{name}')
        return False
    return True


def main():
    tmpdir = sys.argv[1]
    os.makedirs(LOG_DIR, exist_ok=True)

    pkg_dir = os.path.join(tmpdir, 'pkg')
    in_dir = os.path.join(tmpdir, 'in')
    out_dir = os.path.join(tmpdir, 'out')
    empty_cwd = os.path.join(tmpdir, 'work')
    for d in (pkg_dir, in_dir, out_dir, empty_cwd):
        os.makedirs(d, exist_ok=True)
    os.chmod(tmpdir, 0o755)
    os.chmod(in_dir, 0o555)
    os.chmod(empty_cwd, 0o555)

    integrity_errors = check_and_stage(pkg_dir)

    # Generate all 18 hidden cases deterministically
    cases_data = [fx.generate(i)[0] for i in range(fx.COUNT)]
    npz_payload = {'count': np.array([fx.COUNT], dtype=np.int64)}
    for i, c in enumerate(cases_data):
        for k in KEYS:
            npz_payload[f'c{i}_{k}'] = c[k]
    in_npz = os.path.join(in_dir, 'cases.npz')
    os.chmod(in_dir, 0o755)
    np.savez(in_npz, **npz_payload)
    os.chmod(in_npz, 0o444)
    os.chmod(in_dir, 0o555)

    worker_dst = os.path.join(tmpdir, 'worker.py')
    shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'worker.py'), worker_dst)
    os.chmod(worker_dst, 0o444)

    nobody = pwd.getpwnam('nobody')
    os.chown(out_dir, nobody.pw_uid, nobody.pw_gid)
    os.chmod(out_dir, 0o700)

    worker_info = {
        'returncode': None,
        'timed_out': False,
        'elapsed_sec': 0.0,
        'integrity_errors': integrity_errors,
        'stderr_tail': '',
    }

    if not integrity_errors:
        def preexec():
            resource.setrlimit(resource.RLIMIT_AS, (WORKER_AS_BYTES, WORKER_AS_BYTES))
            os.setgid(nobody.pw_gid)
            os.setuid(nobody.pw_uid)

        env = {
            'PATH': '/usr/local/bin:/usr/bin:/bin',
            'OPENBLAS_NUM_THREADS': '1',
            'OMP_NUM_THREADS': '1',
            'MKL_NUM_THREADS': '1',
            'NUMEXPR_NUM_THREADS': '1',
            'PYTHONDONTWRITEBYTECODE': '1',
            'HOME': empty_cwd,
        }
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, '-I', worker_dst, pkg_dir, in_npz, out_dir],
                cwd=empty_cwd,
                env=env,
                preexec_fn=preexec,
                timeout=WORKER_TIMEOUT_SEC,
                capture_output=True,
                text=True,
            )
            worker_info['returncode'] = int(proc.returncode)
            worker_info['stderr_tail'] = proc.stderr[-1500:] if proc.stderr else ''
        except subprocess.TimeoutExpired as exc:
            worker_info['timed_out'] = True
            worker_info['returncode'] = -1
            if exc.stderr:
                worker_info['stderr_tail'] = (
                    exc.stderr.decode('utf-8', 'replace') if isinstance(exc.stderr, bytes) else exc.stderr
                )[-1500:]
        worker_info['elapsed_sec'] = float(time.perf_counter() - t0)

    import_err_path = os.path.join(out_dir, 'import_error.txt')
    if os.path.isfile(import_err_path):
        with open(import_err_path) as f:
            worker_info['import_error'] = f.read()[-1500:]

    # Independently evaluate all 18 scans + pooled
    case_reports = []
    family_counts = {fam: {'total': 0, 'pass': 0, 'fail': 0} for fam in fx.FAMILIES}
    family_counts['pooled'] = {'total': 1, 'pass': 0, 'fail': 0}
    all_powers = []

    for i, c in enumerate(cases_data):
        fam = fx.FAMILIES[i // fx.PER]
        family_counts[fam]['total'] += 1
        errs = list(integrity_errors)
        if worker_info['timed_out']:
            errs.append('worker_timeout')
        elif worker_info['returncode'] not in (0, None):
            errs.append(f"worker_rc:{worker_info['returncode']}")

        meta_path = os.path.join(out_dir, f'meta_{i:02d}.json')
        npz_path = os.path.join(out_dir, f'case_{i:02d}.npz')
        metrics = None
        elapsed = None

        if not os.path.isfile(meta_path):
            errs.append('missing_worker_output')
        else:
            with open(meta_path) as f:
                meta = json.load(f)
            elapsed = meta.get('elapsed_sec')
            if meta.get('error'):
                errs.append('worker_exception:' + meta['error'].strip().splitlines()[-1][:160])
            dtypes = meta.get('dtypes', {})
            arrs = np.load(npz_path) if os.path.isfile(npz_path) else {}

            def get(k):
                return arrs[k] if k in arrs else None

            n = fx.N
            u = get('u')
            u_ok = check_array(u, dtypes.get('u'), (n, 4, 2), 'u', errs)
            if u_ok:
                if float(np.max(np.abs(u[0] - c['start']))) > 1e-9:
                    errs.append('endpoint_start')
                if float(np.max(np.abs(u[-1] - c['goal']))) > 1e-9:
                    errs.append('endpoint_goal')

            u_ramp = np.linspace(c['start'], c['goal'], n).astype(np.float64)
            u_zero = np.zeros((n, 4, 2), dtype=np.float64)

            probes = [('ramp', u_ramp), ('zero', u_zero)]
            if u_ok:
                probes.insert(0, ('plan', u))

            for tag, cmd in probes:
                q_ref = ph.response(cmd, c)
                l_ref = ph.lengths(cmd)
                t_ref = ph.poses(q_ref)

                q_sub = get(f'q_{tag}')
                if check_array(q_sub, dtypes.get(f'q_{tag}'), (3, n, 4, 2), f'q_{tag}', errs):
                    if float(np.max(np.abs(q_sub - q_ref))) > 1e-8:
                        errs.append(f'mismatch_response:{tag}')

                l_sub = get(f'l_{tag}')
                if check_array(l_sub, dtypes.get(f'l_{tag}'), (n, 4, 3), f'l_{tag}', errs):
                    if float(np.max(np.abs(l_sub - l_ref))) > 1e-8:
                        errs.append(f'mismatch_lengths:{tag}')

                t_sub = get(f't_{tag}')
                if check_array(t_sub, dtypes.get(f't_{tag}'), (3, n, 37, 4, 4), f't_{tag}', errs):
                    pos_err = float(np.max(np.abs(t_sub[..., :3, 3] - t_ref[..., :3, 3])))
                    rot_err = float(np.max(np.abs(t_sub[:, :, -1, :3, :3] - t_ref[:, :, -1, :3, :3])))
                    if pos_err > 1e-8:
                        errs.append(f'mismatch_fk_pos:{tag}')
                    if rot_err > 1e-8:
                        errs.append(f'mismatch_fk_rot:{tag}')

            if u_ok:
                metrics, pwr = ph.score(c, u)
                all_powers.append(pwr)
                errs.extend(ph.failures(metrics))

        passed = (len(errs) == 0)
        family_counts[fam]['pass' if passed else 'fail'] += 1
        case_reports.append({
            'id': f'scan_{i:02d}_{fam}',
            'index': i,
            'family': fam,
            'passed': passed,
            'elapsed_sec': elapsed,
            'metrics': metrics,
            'failures': errs,
        })

    # Pooled evaluation (mandatory 19th case)
    pooled_errs = list(integrity_errors)
    pooled_vals = None
    pooled_headroom = None
    if len(all_powers) != fx.COUNT:
        pooled_errs.append(f'incomplete_scans:{len(all_powers)}/{fx.COUNT}')
    else:
        arr_p = np.asarray(all_powers, dtype=np.float64)
        vals = (np.mean(arr_p, axis=0)) ** (1.0 / ph.ORDERS)
        pooled_vals = {k: float(v) for k, v in zip(ph.NAMES, vals)}
        pooled_headroom = {k: float(100.0 * (lim - v) / lim) for k, v, lim in zip(ph.NAMES, vals, ph.POOL)}
        for k, v, lim in zip(ph.NAMES, vals, ph.POOL):
            if not (v <= lim):
                pooled_errs.append(f'pooled_{k}')

    if worker_info['timed_out']:
        pooled_errs.append('worker_timeout')
    elif worker_info['returncode'] not in (0, None):
        pooled_errs.append(f"worker_rc:{worker_info['returncode']}")

    pooled_pass = (len(pooled_errs) == 0)
    family_counts['pooled']['pass' if pooled_pass else 'fail'] += 1
    case_reports.append({
        'id': 'pooled_suite',
        'index': fx.COUNT,
        'family': 'pooled',
        'passed': pooled_pass,
        'metrics': pooled_vals,
        'headroom_pct': pooled_headroom,
        'failures': pooled_errs,
    })

    total = len(case_reports)
    n_pass = sum(1 for r in case_reports if r['passed'])
    n_fail = total - n_pass
    reward = 1.0 if (n_fail == 0 and n_pass == total and not integrity_errors) else 0.0

    results = {
        'counts': {'total': total, 'pass': n_pass, 'fail': n_fail},
        'families': family_counts,
        'worker': worker_info,
        'pooled': {
            'metrics': pooled_vals,
            'limits': dict(zip(ph.NAMES, ph.POOL.tolist())),
            'headroom_pct': pooled_headroom,
            'failures': pooled_errs,
        },
        'cases': case_reports,
    }

    with open(os.path.join(LOG_DIR, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(LOG_DIR, 'reward.txt'), 'w') as f:
        f.write(f'{reward:.1f}\n')

    print(f'VERIFIER: pass={n_pass}/{total} fail={n_fail} reward={reward:.1f} worker_sec={worker_info["elapsed_sec"]:.2f}')


if __name__ == '__main__':
    main()
