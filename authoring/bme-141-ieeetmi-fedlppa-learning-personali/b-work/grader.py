"""Role B hidden verifier for the retinal contour client."""
import argparse
import hashlib
import io
import json
import os
import resource
import select
import shutil
import signal
import struct
import subprocess
import sys
import time
import traceback

os.environ.setdefault('OMP_NUM_THREADS', '1')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
torch.set_num_threads(1)

import phantom  # noqa: E402
import score  # noqa: E402
from context_ref import features, broadcast  # noqa: E402

CONTEXT_SHA = '7b1d896a08107c1051aaa54a29985c570ae3a233c8a03210f30f8fecc4d0b3c6'
WS = os.environ.get('BME_WORKSPACE', '/workspace')
LOGDIR = os.environ.get('BME_LOGDIR', '/logs/verifier')
BUDGET = float(os.environ.get('BME_BUDGET', '540'))
MEM_LIMIT_MB = 3072.0
KKT_TOL = 1e-5
SEED_ROOT = 0x5EED141B
T_START = time.time()


class Worker:
    def __init__(self, work):
        self.work = work
        self.alive = False
        self.rss_kb = 0
        self.log = open(os.path.join(work, 'worker.log'), 'wb')
        ws = os.path.join(work, 'ws')
        run = os.path.join(work, 'run')
        home = os.path.join(work, 'home')
        shutil.copytree(WS, ws, symlinks=True, ignore=shutil.ignore_patterns('__pycache__'))
        os.makedirs(run)
        os.makedirs(home)
        shutil.copy(os.path.join(HERE, 'worker.py'), os.path.join(run, 'worker.py'))
        unpriv = os.geteuid() == 0
        if unpriv:
            for root, dirs, files in os.walk(work):
                for d in dirs:
                    os.chmod(os.path.join(root, d), 0o755)
                for f in files:
                    p = os.path.join(root, f)
                    if not os.path.islink(p):
                        os.chmod(p, 0o644)
            os.chmod(work, 0o711)
            os.chown(home, 65534, 65534)
            os.chmod(home, 0o700)
        env = {'PATH': '/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
               'HOME': home, 'TMPDIR': home, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
               'MKL_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'NVIDIA_VISIBLE_DEVICES': 'void',
               'CUDA_VISIBLE_DEVICES': '', 'PYTHONHASHSEED': '0', 'LANG': 'C.UTF-8'}
        kw = dict(user=65534, group=65534, extra_groups=[]) if unpriv else {}
        self.p = subprocess.Popen([sys.executable, os.path.join(run, 'worker.py'), ws], cwd=ws, env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                  start_new_session=True, **kw)
        self.alive = True
        msg = self._recv(deadline=time.time() + 120)
        self.ready = msg is not None and int(msg['ready'][0]) == 1

    def _recv(self, deadline):
        fd = self.p.stdout.fileno()
        buf = b''
        need = 8
        size = None
        while True:
            left = deadline - time.time()
            if left <= 0:
                self.kill()
                return None
            r, _, _ = select.select([fd], [], [], min(left, 5.0))
            if not r:
                if self.p.poll() is not None:
                    self.alive = False
                    return None
                continue
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                self.alive = False
                return None
            buf += chunk
            if size is None and len(buf) >= 8:
                (size,) = struct.unpack('<Q', buf[:8])
                if size > (1 << 30):
                    self.kill()
                    return None
                need = 8 + size
            if size is not None and len(buf) >= need:
                try:
                    with np.load(io.BytesIO(buf[8:need]), allow_pickle=False) as z:
                        return {k: np.array(z[k]) for k in z.files}
                except Exception:
                    self.kill()
                    return None

    def call(self, case, deadline):
        if not self.alive:
            return None
        bio = io.BytesIO()
        np.savez(bio, **case)
        data = bio.getvalue()
        try:
            self.p.stdin.write(struct.pack('<Q', len(data)) + data)
            self.p.stdin.flush()
        except Exception:
            self.kill()
            return None
        return self._recv(deadline)

    def kill(self):
        if self.p.poll() is None:
            try:
                os.killpg(self.p.pid, signal.SIGKILL)
            except Exception:
                pass
        self.alive = False

    def close(self):
        try:
            self.p.stdin.close()
        except Exception:
            pass
        try:
            _, status, ru = os.wait4(self.p.pid, 0) if self._wait(20) else (0, 0, None)
            if ru is not None:
                self.rss_kb = ru.ru_maxrss
        except ChildProcessError:
            pass
        self.p.returncode = 0
        self.log.close()

    def _wait(self, sec):
        t = time.time() + sec
        while time.time() < t:
            try:
                pid, status, ru = os.wait4(self.p.pid, os.WNOHANG)
            except ChildProcessError:
                return False
            if pid:
                self.rss_kb = ru.ru_maxrss
                return False
            time.sleep(0.05)
        self.kill()
        try:
            pid, status, ru = os.wait4(self.p.pid, 0)
            self.rss_kb = ru.ru_maxrss
        except ChildProcessError:
            pass
        return False


def valid_output(res, N, A):
    if res is None:
        return False, 'no response (crash/timeout)'
    try:
        W, D, fl = res['W'], res['D'], res['flags']
    except KeyError:
        return False, 'malformed response'
    if W.dtype != np.float64 or W.shape != (2, 2, 13) or D.dtype != np.float64 or D.shape != (N, A, 2):
        return False, 'bad dtype/shape'
    if not (np.isfinite(W).all() and np.isfinite(D).all()):
        return False, 'non-finite'
    names = ['calibrate output invalid', 'refine output invalid', 'calibrate mutated inputs',
             'refine mutated inputs', 'refine mutated gates']
    for i, nm in enumerate(names):
        if int(fl[i]) != 1:
            return False, nm
    if int(fl[5]) != 0:
        return False, 'exception'
    return True, ''


def evaluate(case, res):
    """Return dict with validity, kkt, constraint, P."""
    N, A = case['base'].shape[:2]
    ok, why = valid_output(res, N, A)
    out = dict(valid=ok, why=why, kkt=float('inf'), cons=False, gate_range=False, P=None, D=None, W=None)
    if not ok:
        return out
    W, D = res['W'], res['D']
    out['gate_range'] = bool(np.all(W >= 0.0) and np.all(W <= 1.0))
    out['kkt'] = score.kkt(case, W)
    P = score.final_radius(case, W, D)
    cv = score.constraint_violation(case, P)
    out['cons'] = cv['ok']
    out['cv'] = cv
    out['P'], out['D'], out['W'] = P, D, W
    return out


class Results:
    def __init__(self):
        self.cases = []

    def add(self, family, name, passed, **detail):
        d = dict(family=family, name=name, pass=bool(passed))
        for k, v in detail.items():
            if isinstance(v, (np.floating, np.integer)):
                v = v.item()
            d[k] = v
        self.cases.append(d)

    def write(self, extra):
        fam = {}
        for c in self.cases:
            f = fam.setdefault(c['family'], dict(total=0, pass=0, fail=0))
            f['total'] += 1
            f['pass' if c['pass'] else 'fail'] += 1
        P = sum(c['pass'] for c in self.cases)
        T = len(self.cases)
        allok = T > 0 and P == T
        doc = dict(counts=dict(total=T, pass=P, fail=T - P), families=fam, reward=1.0 if allok else 0.0,
                   cases=self.cases, summary=extra)
        os.makedirs(LOGDIR, exist_ok=True)
        for nm in ('results.json', 'reward.txt'):
            p = os.path.join(LOGDIR, nm)
            if os.path.lexists(p):
                os.remove(p)
        with open(os.path.join(LOGDIR, 'results.json'), 'w') as f:
            json.dump(doc, f, indent=1, default=float)
        with open(os.path.join(LOGDIR, 'reward.txt'), 'w') as f:
            f.write('1.0\n' if allok else '0.0\n')
        return allok


def public_smoke_case():
    image = np.ones((1, 16, 32, 3)) * .4
    bank = np.ones((2, 4, 4))
    heads = np.zeros((2, 2, 13))
    case = dict(image=image, mixing=np.eye(3), sigma=np.ones(2), base=np.full((1, 16, 2), [20., 10.]),
                labels=np.full((1, 16, 2, 32), -1, dtype=np.int8), x=features(image, bank[0], bank[1], 0),
                local=heads, remote=broadcast(bank[0], bank, heads, [1, 1], 0))
    case['labels'][0, 0, :, 4] = 1
    case['labels'][0, 0, :, 25] = 0
    return case


def tidy(case):
    out = {}
    for k, v in case.items():
        if k == 'labels':
            out[k] = np.ascontiguousarray(v, dtype=np.int8)
        else:
            out[k] = np.ascontiguousarray(v, dtype=np.float64)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    args = ap.parse_args()
    res = Results()
    summ = {}
    deadline_all = T_START + BUDGET

    # ---- F1: frozen module
    ctx = os.path.join(WS, 'context.py')
    sha = hashlib.sha256(open(ctx, 'rb').read()).hexdigest() if os.path.isfile(ctx) else 'missing'
    res.add('F1_interface_integrity', 'frozen_context_sha256', sha == CONTEXT_SHA, sha=sha)
    has_dec = os.path.isfile(os.path.join(WS, 'decoder.py'))
    res.add('F1_interface_integrity', 'decoder_present', has_dec)

    worker = Worker(args.work)
    res.add('F1_interface_integrity', 'worker_import', worker.ready)

    def run(case, name):
        if not worker.ready or time.time() > deadline_all:
            return None
        return worker.call(case, deadline_all)

    # ---- F6 boundary: public interface example and hidden small-shape example
    sc = tidy(public_smoke_case())
    ev = evaluate(sc, run(sc, 'smoke'))
    res.add('F6_boundary_stress', 'public_interface_example', ev['valid'] and ev['kkt'] <= KKT_TOL and ev['cons']
            and ev['gate_range'], kkt=ev['kkt'], why=ev['why'], cons=ev['cons'])

    small = phantom.boundary_small(SEED_ROOT + 11, features, broadcast)
    ev = evaluate(small, run(small, 'small'))
    res.add('F6_boundary_stress', 'small_shape_degenerate_endpoints', ev['valid'] and ev['kkt'] <= KKT_TOL
            and ev['cons'] and ev['gate_range'], kkt=ev['kkt'], why=ev['why'], cons=ev['cons'])

    # ---- scored regimes
    regime_scores = []
    keep = {}
    for ri, (rname, cfg) in enumerate(phantom.REGIMES):
        eyes = []
        nvalid = 0
        kmax = 0.0
        cons_all = True
        grange = True
        whys = []
        for fed in range(2):
            seed = SEED_ROOT + 1009 * ri + 31 * fed
            sites = phantom.make_federation(seed, cfg, features, broadcast)
            for si, (case, T) in enumerate(sites):
                case = tidy(case)
                r = run(case, rname)
                ev = evaluate(case, r)
                if ev['valid']:
                    nvalid += 1
                    kmax = max(kmax, ev['kkt'])
                    cons_all &= ev['cons']
                    grange &= ev['gate_range']
                    eyes.append(score.eye_metrics(ev['P'], T, ev['D']))
                else:
                    whys.append(ev['why'])
                    cons_all = False
                    kmax = float('inf')
                    eyes.append(np.full((case['base'].shape[0], 5), np.inf))
                if (ri, fed, si) in ((3, 0, 2), (7, 1, 4), (10, 0, 0)):
                    keep[(ri, fed, si)] = (case, T, ev)
        eyes = np.concatenate(eyes)
        m = eyes.mean(0)
        regime_scores.append(m)
        res.add('F1_interface_integrity', f'{rname}:valid_outputs_and_readonly_inputs', nvalid == 10,
                n_valid=nvalid, why=sorted(set(whys))[:3])
        res.add('F2_calibration_kkt', f'{rname}:gates_in_box_and_kkt', grange and kmax <= KKT_TOL,
                max_kkt=kmax if np.isfinite(kmax) else None, tol=KKT_TOL)
        res.add('F3_hard_geometry', f'{rname}:range_nesting_marks', cons_all)
        for i, mn in enumerate(score.METRICS):
            val = float(m[i])
            res.add('F5_regime_accuracy', f'{rname}:{mn}', np.isfinite(val) and val <= score.REGIME_MAX[i],
                    value=val if np.isfinite(val) else None, limit=float(score.REGIME_MAX[i]))
        summ[rname] = [float(v) if np.isfinite(v) else None for v in m]
        print(f'[{time.time() - T_START:7.1f}s] {rname}: ' + ' '.join(f'{v:.5f}' for v in m), flush=True)

    pooled = np.mean(regime_scores, 0)
    for i, mn in enumerate(score.METRICS):
        val = float(pooled[i])
        res.add('F4_pooled_accuracy', f'pooled:{mn}', np.isfinite(val) and val <= score.POOLED_MAX[i],
                value=val if np.isfinite(val) else None, limit=float(score.POOLED_MAX[i]))
    summ['pooled'] = [float(v) if np.isfinite(v) else None for v in pooled]

    # ---- F6 boundary stress (hard constraints + KKT only)
    for name, builder, seed in (('single_observation', phantom.boundary_single_observation, 21),
                                ('saturated_endpoints', phantom.boundary_saturated, 22),
                                ('tight_marks_thin_rim', phantom.boundary_tight, 23)):
        case = tidy(builder(SEED_ROOT + seed, features, broadcast))
        ev = evaluate(case, run(case, name))
        res.add('F6_boundary_stress', name, ev['valid'] and ev['kkt'] <= KKT_TOL and ev['cons'] and ev['gate_range'],
                kkt=ev['kkt'] if np.isfinite(ev['kkt']) else None, why=ev['why'], cons=ev['cons'])

    # ---- F7 determinism and eye-order equivariance
    det_ok, det_dev = True, 0.0
    for key in [(10, 0, 0), (3, 0, 2), (7, 1, 4)]:
        if key not in keep:
            det_ok = False
            continue
        case, T, ev0 = keep[key]
        ev = evaluate(case, run(case, 'replay'))
        if not (ev0['valid'] and ev['valid']):
            det_ok = False
            continue
        dev = max(np.max(np.abs(ev['W'] - ev0['W'])), np.max(np.abs(ev['D'] - ev0['D'])))
        det_dev = max(det_dev, float(dev))
        det_ok &= dev <= 1e-8
    res.add('F7_determinism_equivariance', 'replay_after_other_batches_identical', det_ok, max_dev=det_dev, tol=1e-8)

    perm_ok, perm_dev = False, None
    if (3, 0, 2) in keep:
        case, T, ev0 = keep[(3, 0, 2)]
        perm = np.array([5, 2, 7, 0, 3, 6, 1, 4])
        pc = dict(case)
        for k in ('image', 'labels', 'x', 'base'):
            pc[k] = np.ascontiguousarray(case[k][perm])
        ev = evaluate(pc, run(pc, 'perm'))
        if ev0['valid'] and ev['valid']:
            perm_dev = float(np.max(np.abs(ev['P'] - ev0['P'][perm])))
            perm_ok = ev['kkt'] <= KKT_TOL and ev['cons'] and perm_dev <= 0.05
    res.add('F7_determinism_equivariance', 'eye_order_equivariance', perm_ok, max_dev_px=perm_dev, tol_px=0.05)

    elapsed = time.time() - T_START
    in_time = elapsed <= BUDGET and worker.alive
    worker.close()
    rss_parent = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    rss_worker = worker.rss_kb / 1024.0
    res.add('F8_resources', 'completed_within_budget', in_time, elapsed_s=elapsed, budget_s=BUDGET)
    res.add('F8_resources', 'peak_memory_below_3GiB', rss_worker > 0 and rss_parent + rss_worker <= MEM_LIMIT_MB,
            worker_mb=rss_worker, verifier_mb=rss_parent, limit_mb=MEM_LIMIT_MB)
    summ['elapsed_s'] = elapsed
    ok = res.write(summ)
    print('REWARD', 1.0 if ok else 0.0, 'pass', sum(c['pass'] for c in res.cases), '/', len(res.cases))
    for c in res.cases:
        if not c['pass']:
            print('FAIL', c['family'], c['name'], {k: v for k, v in c.items() if k not in ('family', 'name', 'pass')})


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        r = Results()
        r.add('F0_grader', 'grader_internal_error', False)
        r.write({'error': traceback.format_exc()[-2000:]})
