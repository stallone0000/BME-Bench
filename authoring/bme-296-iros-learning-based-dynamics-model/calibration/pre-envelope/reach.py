import sys
import io
import time
import json
import subprocess
import hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from phantom import Bench, geometry, B, N, PROFILES

LIMIT = [0.58, 0.076, 1.74, 0.326, 0.342]
CAP = [0.735, 0.097, 2.2, 0.425, 0.415]


def exchange(proc, data, shape):
    for x in data:
        buf = io.BytesIO()
        np.save(buf, x, allow_pickle=False)
        proc.stdin.write(buf.getbuffer())
    proc.stdin.flush()
    n = 8*int(np.prod(shape))
    y = np.frombuffer(proc.stdout.read(n), '<f8').reshape(shape)
    if not np.isfinite(y).all():
        raise ValueError('nonfinite output')
    return y


def errors(reference, actual):
    pos = np.linalg.norm(reference[..., :3] - actual[..., :3], axis=-1)
    chord = np.linalg.norm(reference[..., 3:] - actual[..., 3:], axis=-1)
    angle = np.degrees(2*np.arcsin(np.minimum(1, chord/np.sqrt(8))))
    return pos, angle


def measure(proc, seed):
    bench = Bench(seed)
    calibration, _ = bench.excite(10, 112, False)
    (warm, u, w), q = bench.excite(12, 112, True)
    pred = exchange(proc, (*calibration, warm[:, :, :65], u, w), (B, 12, 48, 6))
    if abs(pred).max() > 20:
        raise ValueError('forecast range')
    a, b = errors(geometry(q[:, :, 64:]), geometry(pred))
    ref, loads = bench.path()
    obs = bench.reset(1)[:, 0]
    last = np.zeros((B, 9))
    commands, bends, strokes = [], [], []
    for start in range(0, 120, 30):
        cmd = exchange(proc, (obs, last, ref[:, start:start+45], loads[:, start:start+45]), (B, 30, 9))
        if abs(cmd).max() > 10+1e-8 or abs(cmd.reshape(-1, 3).sum(1)).max() > 1e-8:
            raise ValueError('drive interlock')
        for i, ui in enumerate(cmd.transpose(1, 0, 2)):
            obs = bench.step(ui[:, None], loads[:, start+i:start+i+1])[:, 0]
            strokes.append(abs(obs[:, :9]).max())
            bends.append(bench.q[:, 0])
        commands.append(cmd)
        last = cmd[:, -1]
    c, d = errors(ref[:, :120], geometry(np.stack(bends, 1)))
    e = np.diff(np.concatenate(commands, 1), axis=1, prepend=0.)
    print("reach", (c + 200*np.sin(np.deg2rad(d)/2)).max(), flush=True)
    peak = [float(max(strokes)), float(c.max()), float(d.max()), float(abs(e).max())]
    stats = np.stack([(x.reshape(B, -1)**2).mean(1) for x in (a,b,c,d,e)], axis=1)
    cases = np.sqrt(stats[np.argsort(bench.order)].reshape(len(PROFILES), N, 5).mean(1))
    pooled = np.sqrt(stats.mean(0))
    return cases, pooled, peak


def run(seed):
    begin = time.monotonic()
    for name, digest in json.loads((ROOT/'locked.json').read_text()).items():
        raw = Path('/workspace/models', name).read_bytes()
        if hashlib.sha256(raw.split(b'# EDIT BELOW')[0]).hexdigest() != digest:
            raise ValueError('protected module changed')
    with subprocess.Popen([sys.executable, '-IB', str(ROOT/'worker.py'), str(B)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            cases, pooled, peak = measure(proc, seed)
            if proc.wait() != 0:
                raise ValueError('worker failed')
        finally:
            if proc.poll() is None:
                proc.kill()
    ok = bool(np.all(pooled <= LIMIT) and np.all(cases <= CAP) and np.all(np.array(peak) <= [3.75, 11, 2, 3.95]))
    result = dict(cases=cases.tolist(), pooled=pooled.tolist(), peak=peak, passed=ok,
                  seconds=time.monotonic()-begin)
    print(json.dumps(result), flush=True)
    return ok


if __name__ == '__main__':
    sys.exit(0 if run(1591037) else 1)
