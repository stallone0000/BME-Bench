"""Hidden verifier for the heated tendon probe commissioning task."""
import hashlib
import json
import os
import select
import shutil
import stat
import struct
import subprocess
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rig  # noqa: E402
import scenarios  # noqa: E402

OUT = '/logs/verifier'
WORKSPACE = os.environ.get('BME_WORKSPACE', '/workspace')
GUARD = 560.0
MEM = 3 * 1024 ** 3
NOBODY = 65534
STARTER = {
    'cosserat.py': '09d45073dc3e78e9c91526463d9c9994d6b5bcd4fd5a34bcd9c07bca1b310f80',
    'control_node.py': '7ec1636b214ee5c68e3530d12a06743276d2eecee29900fb98b887b0209fc2a9',
}
CLEAN = ('__init__.py', 'config.py', 'runtime.py')
RUNS = [(r // 2, 52417 + 7919 * r) for r in range(14)]
R = rig.RATE
C = rig.TRAVEL
PER_RUN = dict(backbone=0.139, tracking=0.64, sleeve=0.98, jerk=0.0478, thermal=1.02, aim=1.055)
POOLED = dict(backbone=0.11, tracking=0.439, sleeve=0.65, jerk=0.0355, thermal=0.895, aim=0.484)
TIP_MAX, S_MIN, D_MAX, W_MAX = 1.745, 4.93, 68.0, 73.5


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


class Worker:
    def __init__(self, cand, host, log):
        cpus = sorted(os.sched_getaffinity(0))[:2]
        env = dict(PATH='/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin', HOME=cand + '/.home',
                   TMPDIR=cand + '/.tmp', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   PYTHONDONTWRITEBYTECODE='1', LANG='C.UTF-8')
        cmd = ['prlimit', f'--as={MEM}', '--', 'setpriv', f'--reuid={NOBODY}', f'--regid={NOBODY}',
               '--clear-groups', '--no-new-privs', '--', 'taskset', '-c', ','.join(map(str, cpus)),
               'python3', '-I', '-B', host]
        self.p = subprocess.Popen(cmd, cwd=cand, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=log, start_new_session=True, bufsize=0)
        self.deadline = time.monotonic() + GUARD
        self.peak = 0

    def rss(self):
        kids, total = {self.p.pid}, 0
        try:
            stats = []
            for d in os.listdir('/proc'):
                if d.isdigit():
                    try:
                        s = open(f'/proc/{d}/stat').read()
                        stats.append((int(d), int(s[s.rindex(')') + 2:].split()[1])))
                    except OSError:
                        pass
            grew = True
            while grew:
                grew = False
                for pid, ppid in stats:
                    if ppid in kids and pid not in kids:
                        kids.add(pid)
                        grew = True
            for pid in kids:
                try:
                    for line in open(f'/proc/{pid}/status'):
                        if line.startswith('VmRSS:'):
                            total += int(line.split()[1]) * 1024
                except OSError:
                    pass
        except OSError:
            pass
        self.peak = max(self.peak, total)
        return total

    def send(self, data):
        self.p.stdin.write(data)
        self.p.stdin.flush()

    def recv(self):
        def read(n):
            buf = b''
            while len(buf) < n:
                left = self.deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError('worker exceeded the 560 s guard')
                r, _, _ = select.select([self.p.stdout], [], [], left)
                if not r:
                    continue
                chunk = os.read(self.p.stdout.fileno(), n - len(buf))
                if not chunk:
                    raise EOFError(f'worker exited (code {self.p.poll()})')
                buf += chunk
            return buf
        tag = read(1)
        n = struct.unpack('<I', read(4))[0]
        if n > 1 << 20:
            raise ValueError('oversized worker message')
        return tag, read(n)

    def close(self):
        try:
            self.p.stdin.write(b'Q')
            self.p.stdin.close()
            self.p.wait(timeout=5)
        except Exception:
            pass
        try:
            os.killpg(self.p.pid, 9)
        except Exception:
            pass
        try:
            self.p.wait(timeout=5)
        except Exception:
            pass
        return self.p.returncode


def prepare(work):
    """Clean private rig for the phantom and a candidate copy for the unprivileged worker."""
    src = os.path.join(HERE, 'rig_src')
    priv = os.path.join(work, 'rig')
    os.makedirs(priv + '/wbc')
    os.makedirs(priv + '/cpp/build')
    for f in CLEAN + ('cosserat.py',):
        shutil.copy(os.path.join(src, 'wbc', f), priv + '/wbc/' + f)
    shutil.copy(src + '/coefficients.bin', priv)
    srcs = sorted(os.path.join(src, 'cpp/src', f) for f in os.listdir(src + '/cpp/src'))
    subprocess.run(['g++', '-O3', '-std=c++17', '-pthread', '-fPIC', '-shared', '-I' + src + '/cpp/include', *srcs,
                    '-o', priv + '/cpp/build/libwbc.so'], check=True, stdout=sys.stderr)
    problems = []
    wbc = os.path.join(WORKSPACE, 'wbc')
    cand = os.path.join(work, 'cand')
    os.makedirs(cand + '/wbc')
    os.makedirs(cand + '/cpp/build')
    os.makedirs(cand + '/.home')
    os.makedirs(cand + '/.tmp')
    for f in STARTER:
        path = os.path.join(wbc, f)
        try:
            st = os.lstat(path)
        except OSError:
            problems.append(f'missing wbc/{f}')
            continue
        if not stat.S_ISREG(st.st_mode):
            problems.append(f'wbc/{f} is not a regular file')
        elif sha(path) == STARTER[f]:
            problems.append(f'wbc/{f} is unchanged')
    copied = []
    if os.path.isdir(wbc) and not os.path.islink(wbc):
        for f in sorted(os.listdir(wbc)):
            path = os.path.join(wbc, f)
            if not f.endswith('.py') or f in CLEAN:
                continue
            st = os.lstat(path)
            if stat.S_ISREG(st.st_mode):
                shutil.copyfile(path, cand + '/wbc/' + f)
                copied.append(f)
    else:
        problems.append('wbc/ is missing or a symlink')
    for f in CLEAN:
        shutil.copyfile(priv + '/wbc/' + f, cand + '/wbc/' + f)
    shutil.copyfile(priv + '/coefficients.bin', cand + '/coefficients.bin')
    shutil.copyfile(priv + '/cpp/build/libwbc.so', cand + '/cpp/build/libwbc.so')
    host = os.path.join(work, 'host')
    os.makedirs(host)
    shutil.copyfile(os.path.join(HERE, 'runner.py'), host + '/runner.py')
    os.chmod(host, 0o755)
    os.chmod(host + '/runner.py', 0o644)
    for root, dirs, files in os.walk(cand):
        os.chown(root, NOBODY, NOBODY)
        for f in files:
            os.chown(os.path.join(root, f), NOBODY, NOBODY)
    os.chmod(work, 0o711)
    os.chmod(priv, 0o700)
    return priv, cand, host + '/runner.py', problems, copied


def score(xs, limit):
    v = float(np.sqrt(np.mean(xs))) if len(xs) else float('inf')
    return v, bool(v <= limit)


def main(work):
    t0 = time.monotonic()
    cases, families, notes = [], {}, {}

    def case(name, fam, ok, **info):
        cases.append(dict(name=name, family=fam, pass_=bool(ok), **info))
        families.setdefault(fam, True)
        families[fam] = families[fam] and bool(ok)

    priv, cand, host, problems, copied = prepare(work)
    notes['candidate_modules'] = copied
    sys.path.insert(0, priv)
    from wbc.cosserat import CosseratRobot
    from wbc.runtime import Firmware, Frame
    sim = CosseratRobot.real()
    fw = Firmware()
    log = open(os.path.join(work, 'worker.log'), 'wb')
    worker = Worker(cand, host, log)
    integ = list(problems)
    resources = []
    pooled = {k: [] for k in POOLED}
    extremes = dict(trim=0.0, inc=0.0, cmd=0.0, tip=0.0, S=np.inf, D=0.0, W=0.0, drive_err=0.0)
    per_run = []
    alive = True
    n_complete = 0
    for i, (reg, seed) in enumerate(RUNS):
        scen = scenarios.make(sim, seed, reg)
        name = f"{scen['name']}/{i}"
        fails = []
        rec = {k: [] for k in POOLED}
        ext = dict(trim=0.0, inc=0.0, cmd=0.0, tip=0.0, S=np.inf, D=0.0, W=0.0)
        complete = False
        if alive:
            try:
                obs = np.random.default_rng([seed, 1])
                bxyz = rig.bench(sim, scen, np.random.default_rng([seed, 2]))
                plant = rig.Plant(sim, scen)
                bq = scen['bench_q']
                worker.send(b'R' + np.concatenate([scen['response'], [scen['weight']], bq.ravel(), bxyz.ravel()])
                            .astype('<f8').tobytes())
                tag, msg = worker.recv()
                if tag != b'K':
                    raise RuntimeError(msg.decode('utf-8', 'replace')[-1500:])
                d_hist = [np.zeros(9), np.zeros(9)]
                for k in range(scen['K']):
                    if worker.rss() > MEM:
                        resources.append(f'{name} k={k}: worker RSS {worker.peak} B > 3 GiB')
                        raise RuntimeError('memory budget exceeded')
                    mk = plant.markers(obs, k)
                    prior = fw.predict(plant.e)
                    goal, zone, axis, slv = scen['goals'][k], scen['zones'][k], scen['axis'][k], scen['sleeves'][k]
                    worker.send(b'F' + np.concatenate([[k], plant.c, plant.e, mk.ravel(), prior.ravel(), goal,
                                                       zone.ravel(), axis, slv.ravel()]).astype('<f8').tobytes())
                    tag, msg = worker.recv()
                    if tag != b'O':
                        raise RuntimeError(f'k={k}: ' + msg.decode('utf-8', 'replace')[-1500:])
                    v = np.frombuffer(msg, '<f8')
                    if v.shape != (93 + 9 + 9 + 3,) or not np.isfinite(v[:102]).all():
                        raise RuntimeError(f'k={k}: invalid worker output')
                    corr, trim, drv, flags = v[:93].reshape(31, 3), v[93:102], v[102:111], v[111:]
                    B = prior + corr
                    frame = Frame(k, plant.c.copy(), plant.e.copy(), scen['response'], scen['weight'], mk, prior,
                                  np.tile(goal, (14, 1)), np.tile(zone, (14, 1, 1)), bq, bxyz, axis, slv)
                    drive = fw.drive(frame, B, B[3::3])
                    derr = float(np.max(np.abs(drv - drive))) if np.isfinite(drv).all() else np.inf
                    extremes['drive_err'] = max(extremes['drive_err'], derr)
                    if not derr <= 1e-10:
                        raise RuntimeError(f'k={k}: advance received drive off by {derr:.3g} mm')
                    if not (flags[0] == 1 and flags[1] == 1 and flags[2] == 1):
                        raise RuntimeError(f'k={k}: advance was not called with the current frame and unmodified estimate')
                    d = drive + trim
                    ext['trim'] = max(ext['trim'], float(np.max(np.abs(trim) / (1.02 * R))))
                    ext['inc'] = max(ext['inc'], float(np.max(np.abs(d) / (0.76 * R))))
                    ext['cmd'] = max(ext['cmd'], float(np.max(np.abs(plant.c + d) / (0.87 * C))))
                    if np.any(np.abs(trim) > 1.02 * R + rig.TOL):
                        fails.append(f'k={k}: trim beyond 1.02 R')
                    if np.any(np.abs(d) > 0.76 * R + rig.TOL):
                        fails.append(f'k={k}: increment beyond 0.76 R')
                    if np.any(np.abs(plant.c + d) > 0.87 * C + rig.TOL):
                        fails.append(f'k={k}: command beyond 0.87 C')
                    dsim = np.clip(plant.c + np.clip(d, -R, R), -C, C) - plant.c
                    Ppre = plant.P
                    out = plant.step(dsim, k)
                    Pn = out['P']
                    ext['S'] = min(ext['S'], float(out['S'].min()))
                    ext['D'] = max(ext['D'], float(out['D'].max()))
                    ext['W'] = max(ext['W'], float(out['W'].max()))
                    if out['S'].min() < S_MIN:
                        fails.append(f"k={k}: buffered clearance {out['S'].min():.4f} < {S_MIN}")
                    if out['D'].max() > D_MAX:
                        fails.append(f"k={k}: exposure {out['D'].max():.3f} > {D_MAX}")
                    if out['W'].max() > W_MAX:
                        fails.append(f"k={k}: sleeve work {out['W'].max():.3f} > {W_MAX}")
                    if k >= scenarios.APPROACH:
                        tip = float(np.linalg.norm(Pn[30] - goal))
                        ext['tip'] = max(ext['tip'], tip)
                        if tip > TIP_MAX:
                            fails.append(f'k={k}: tip error {tip:.4f} > {TIP_MAX}')
                        V = Pn[30] - Pn[25]
                        V = V / np.linalg.norm(V)
                        rec['backbone'].append(float(np.mean(np.sum((B[1:] - Ppre[1:]) ** 2, 1))))
                        rec['tracking'].append(tip ** 2)
                        rec['sleeve'].append(float(out['L'].mean()))
                        rec['jerk'].append(float(np.mean(((d - 2 * d_hist[-1] + d_hist[-2]) / R) ** 2)))
                        rec['thermal'].append(float(np.mean(out['T'] ** 2)))
                        rec['aim'].append(float((30 * np.linalg.norm(V - axis)) ** 2))
                    d_hist = [d_hist[-1], d]
                complete = True
                n_complete += 1
            except (TimeoutError, EOFError, BrokenPipeError, OSError) as exc:
                fails.append(f'worker: {exc}')
                alive = False
            except Exception as exc:
                fails.append(f'{exc}'[-1600:])
        else:
            fails.append('worker unavailable')
        metrics = {}
        perf_fail = []
        for key, lim in PER_RUN.items():
            val, ok = score(rec[key], lim) if complete else (float('inf'), False)
            metrics[key] = val
            if not ok:
                perf_fail.append(f'{key} {val:.6g} > {lim}')
            if complete:
                pooled[key].extend(rec[key])
        for key in ext:
            if key == 'S':
                extremes[key] = min(extremes[key], ext[key])
            else:
                extremes[key] = max(extremes[key], ext[key])
        fam = scen['name']
        case(name + '/safety', fam, complete and not fails, failures=fails[:12], n_failures=len(fails),
             extremes={k: float(v) for k, v in ext.items()}, scored=len(rec['tracking']))
        case(name + '/performance', fam, complete and not perf_fail and not fails, failures=perf_fail,
             metrics=metrics)
        per_run.append(dict(name=name, metrics=metrics, extremes={k: float(v) for k, v in ext.items()}))
    rc = worker.close()
    elapsed = time.monotonic() - t0
    pooled_vals = {}
    for key, lim in POOLED.items():
        val, ok = score(pooled[key], lim)
        pooled_vals[key] = val
        case(f'pooled/{key}', 'pooled', ok and n_complete == len(RUNS), value=val, limit=lim, ticks=len(pooled[key]),
             complete_runs=n_complete)
    if rc not in (0, None, -9):
        integ.append(f'worker exit code {rc}')
    case('integration', 'integration', not integ, failures=integ)
    case('resources', 'resources', not resources and worker.peak <= MEM, failures=resources,
         peak_rss_bytes=int(worker.peak), guard_seconds=GUARD)
    log.close()
    tail = open(os.path.join(work, 'worker.log'), 'rb').read()[-3000:].decode('utf-8', 'replace')
    return cases, families, dict(pooled=pooled_vals, extremes={k: float(v) for k, v in extremes.items()},
                                 per_run=per_run, seconds=elapsed, worker_log_tail=tail, **notes)


def write(cases, families, extra):
    for c in cases:
        c['pass'] = c.pop('pass_')
    n = len(cases)
    p = sum(c['pass'] for c in cases)
    ok = n > 0 and p == n
    res = dict(counts=dict(total=n, pass_=p, fail=n - p), families=families, cases=cases, reward=1.0 if ok else 0.0,
               **extra)
    res['counts']['pass'] = res['counts'].pop('pass_')
    with open(os.path.join(OUT, 'results.json'), 'w') as f:
        json.dump(res, f, indent=1, default=float)
    with open(os.path.join(OUT, 'reward.txt'), 'w') as f:
        f.write('1.0\n' if ok else '0.0\n')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    try:
        cs, fams, extra = main(sys.argv[1])
    except Exception:
        cs = [dict(name='verification', family='integration', pass_=False, failures=[traceback.format_exc()[-3000:]])]
        fams, extra = dict(integration=False), {}
    write(cs, fams, extra)
