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
    'dilution': ((.08,.15), (.52,.73), (.27,.54), .35),
    'retention': ((.19,.36), (.68,.84), (.32,.54), .26),
    'replacement': ((.11,.20), (.45,.70), (.38,.58), .56),
    'slow': ((.15,.30), (.35,.58), (.12,.25), .18),
}
REPEATS = 12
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
    depth = rng.integers(350, 1801, m)
    panel = indices(ask('design', capacity=PANEL, error=error.tolist(), depth=depth.tolist()), m, PANEL)
    out = {}
    for label, (p_bounds, l_bounds, r_bounds, switch) in MODES.items():
        se = []
        for _ in range(REPEATS):
            current = residue = truth.mean(1)
            reported = inferred.mean(1)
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
                # Coupled potential outcomes for all policies, fixed before indexing.
                total = rng.poisson(depth)
                total[rng.random(m) < .08] = 0
                prob = error + (1-2*error) * (purity/2) * residue
                alt = rng.binomial(total, prob)
                a = ask('update', alt=alt[chosen].tolist(), total=total[chosen].tolist())
                if not isinstance(a, list):
                    raise ValueError('update reply must be a JSON array')
                weights = np.asarray(a)
                if (weights.dtype.kind not in 'iuf' or weights.shape != (inferred.shape[1],)
                        or not np.isfinite(weights).all() or np.any(weights < 0)
                        or abs(weights.sum(dtype=float)-1) > 1.e-7):
                    raise ValueError('invalid singlet simplex')
                predicted = inferred @ weights
                reported = (1-renewal)*reported + renewal*predicted
                se.append([np.mean((influx-predicted)**2), np.mean((current-reported)**2)])
        out[label] = np.mean(se, axis=0).tolist()
    return out


def run_monitor(inp, atlas, truth, inferred, seed):
    deadline = time.monotonic()+90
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
        if proc.wait(timeout=max(.01, deadline-time.monotonic())) != 0:
            raise ValueError('monitor failed')
        return scores, digest.hexdigest()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdin.close()
        proc.stdout.close()
