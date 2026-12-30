"""Serial plasma assay. Only the selected observations ever leave the verifier."""
import hashlib
import json
import os
import select
import subprocess
import sys
import time
import numpy as np

# Purity, residual fraction, turnover, probability of a fresh founder.
MODES = {
    'dilution': ((.11,.21), (.35,.55), (.35,.60), .31),
    'retention': ((.32,.52), (.62,.78), (.42,.66), .23),
    'replacement': ((.18,.32), (.33,.52), (.50,.70), .51),
    'slow': ((.30,.48), (.24,.44), (.18,.31), .18),
}
REPEATS = 24
EPOCHS = 12
PANEL = 32
ACTIVE = 8


def indices(response, limit, count):
    if not isinstance(response, list) or len(response) != count or any(
            type(x) is not int or not 0 <= x < limit for x in response) or len(set(response)) != count:
        raise ValueError('invalid probe selection')
    return np.array(response)


def evaluate(ask, truth, inferred, seed):
    m, n = truth.shape
    rng = np.random.default_rng(seed)
    error = rng.uniform(.0005, .011, m)
    depth = rng.integers(2600, 8201, m)
    panel = indices(ask('design', capacity=PANEL, error=error.tolist(), depth=depth.tolist()), m, PANEL)
    out = {}
    for label, (p_bounds, l_bounds, r_bounds, switch) in MODES.items():
        se = []
        for _ in range(REPEATS):
            current = residue = truth.mean(1)
            reported = inferred.mean(1)
            background = current
            stock = np.full(m, 3)
            for t in range(EPOCHS):
                purity = rng.uniform(*p_bounds)
                lag = rng.uniform(*l_bounds)
                renewal = rng.uniform(*r_bounds)
                chosen = indices(ask('select', first=t==0, count=ACTIVE, renewal=renewal,
                                     lag=lag, purity=purity, switch=switch), m, ACTIVE)
                if not set(chosen) <= set(panel):
                    raise ValueError('probe outside immutable panel')
                if t == 0 or rng.random() < switch:
                    j = rng.integers(n)
                influx = truth[:, j]
                current = (1-renewal)*current + renewal*influx
                residue = lag*residue + (1-lag)*current
                if t == 0 or rng.random() < .30:
                    k = rng.integers(n)
                background = .22*background + .78*truth[:, k]
                # Both fractions are generated in full, regardless of the policy.
                share = np.array([.56, .24])[:, None]
                mixed = share*residue + (1-share)*background
                total = rng.poisson(depth, size=(2,m))
                total[rng.random((2,m)) < .06] = 0
                prob = error + (1-2*error) * (purity/2) * mixed
                alt = rng.binomial(total, prob)
                lane = np.arange(ACTIVE)//4
                live = stock[chosen] > 0
                stock[chosen[live]] -= 1
                a = ask('update', alt=(alt[lane,chosen]*live).tolist(),
                        total=(total[lane,chosen]*live).tolist())
                if not isinstance(a, list) or any(type(v) not in (int,float) for v in a):
                    raise ValueError('update reply must be a JSON array')
                weights = np.asarray(a)
                if (weights.dtype.kind not in 'iuf' or weights.shape != (inferred.shape[1],)
                        or not np.isfinite(weights).all() or np.any(weights < 0)
                        or abs(weights.sum(dtype=float)-1) > 1.e-7):
                    raise ValueError('invalid singlet simplex')
                predicted = inferred @ weights
                reported = (1-renewal)*reported + renewal*predicted
                se.append([np.mean((influx-predicted)**2), np.mean((current-reported)**2)])
        loss = np.asarray(se).reshape(REPEATS,EPOCHS,2)
        out[label] = [*loss.mean(axis=(0,1)), loss[:, -4:, 1].mean()]
    return out


def run_monitor(inp, atlas, truth, inferred, seed):
    deadline = time.monotonic()+120
    proc = subprocess.Popen([sys.executable, '-u', '-m', 'clt_infer.monitor',
                             '--input', inp, '--atlas', atlas],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, bufsize=0,
                            env=dict(os.environ, PYTHONPATH="/workspace"))
    digest = hashlib.sha256()

    def ask(op, **msg):
        query = json.dumps(dict(op=op, **msg)).encode()+b'\n'
        view = memoryview(query)
        os.set_blocking(proc.stdin.fileno(), False)
        while view:
            if not select.select([], [proc.stdin], [], max(0, deadline-time.monotonic()))[1]:
                raise TimeoutError('monitor blocked')
            sent = os.write(proc.stdin.fileno(), view)
            view = view[sent:]
        result = b''
        while True:
            if not select.select([proc.stdout], [], [], max(0, deadline-time.monotonic()))[0]:
                raise TimeoutError('monitor deadline')
            data = os.read(proc.stdout.fileno(), 65537)
            result += data
            if not data or len(result) > 65536:
                raise ValueError(f'no valid {op} reply')
            if b'\n' in data:
                if result.count(b'\n') != 1 or not result.endswith(b'\n'):
                    raise ValueError('expected one line per reply')
                digest.update(result)
                def _bad_const(c):
                    raise ValueError(f'non-standard JSON constant: {c}')
                return json.loads(result, parse_constant=_bad_const)
    try:
        scores = evaluate(ask, truth, inferred, seed)
        proc.stdin.close()
        os.set_blocking(proc.stdout.fileno(), False)
        if proc.wait(timeout=max(.01, deadline-time.monotonic())) != 0 or proc.stdout.read(1):
            raise ValueError('monitor failed')
        return scores, digest.hexdigest()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdin.close()
        proc.stdout.close()
