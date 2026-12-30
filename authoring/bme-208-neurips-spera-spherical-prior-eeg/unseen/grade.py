import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SEED = 376194829
COUNT = 10
POOL = np.array([.500, .335, .246, .700, .202, .700])
WORST = np.array([.610, .412, .296, .761, .510, .822])
KEYS = ['voltage', 'latent', 'relation', 'power', 'clock', 'contact']


def trusted(folder):
    dst = Path(folder)/'eeg'
    dst.mkdir()
    for name, expected in json.loads((HERE/'hashes.json').read_text()).items():
        source = Path('/workspace/eeg')/name
        assert source.is_file() and source.stat().st_size < 2**20
        body = source.read_bytes()
        if name in ('encoder.py', 'spatial.py'):
            body = body.split(b'    # BEGIN EXTENSION\n')[0]
        assert hashlib.sha256(body).hexdigest() == expected, name
        (dst/name).write_bytes(body)
    sys.path.insert(0, folder)


def predict(p, r, G, shape):
    payload = io.BytesIO()
    np.savez(payload, **r)
    p.stdin.write(struct.pack('<I', payload.tell())+payload.getvalue())
    p.stdin.flush()
    check = np.frombuffer(p.stdout.read(G.size*8), '<f8')
    assert check.size == G.size and np.allclose(check, G.ravel(), rtol=0, atol=2e-5), 'lead field'
    n, = struct.unpack('<I', p.stdout.read(4))
    assert 1 <= n <= 32
    data = np.frombuffer(p.stdout.read(8*n*np.prod(shape)), '<f8').reshape(n, *shape)
    assert np.isfinite(data).all() and np.abs(data).max() <= 15, 'range'
    assert np.abs(data.mean(axis=1)).max() <= 2e-5, 'reference'
    probs = []
    for cols in [int(r['gap'][0])+1, len(G)+1]:
        B = len(r['y'])
        prob = np.frombuffer(p.stdout.read(8*B*cols), '<f8').reshape(B, cols)
        assert (prob >= 0).all() and (prob <= 1.000001).all()
        assert np.max(np.abs(prob.sum(1)-1)) <= 1e-6
        probs.append(prob)
    return data, probs


@torch.no_grad()
def evaluate(net, r, x, labels, prediction):
    samples, probs = prediction
    from eeg.views import encode_teacher_targets, compute_logspec_view
    mu = samples.mean(0)
    rel = lambda u, v: np.sqrt(np.mean((u-v)**2)/np.mean(v**2))
    wave = rel(mu, x)
    errors, logs = [], []
    for prob, label in zip(probs, labels.T):
        logs.append(-np.log(prob[np.arange(len(label)), label].clip(1e-12, 1.)).mean())
        errors.append(np.mean(np.sum((prob-np.eye(prob.shape[1])[label])**2, axis=1)))
    data = torch.tensor(np.concatenate((x[None], samples)), dtype=torch.float32)
    N = data.shape[0]
    xyz = torch.tensor(r['xyz'], dtype=torch.float32)[None].expand(N, -1, -1)
    c, t = [torch.tensor(v)[None].expand(N, -1) for v in np.where(r['target'])]
    z, patches = encode_teacher_targets(net, data, xyz, c, t, torch.zeros_like(c, dtype=torch.bool))
    latent = (z[1:].mean(0)-z[0]).abs().mean()
    s = compute_logspec_view(patches.flatten(0, 1), 200).view(N, c.size(1), -1)
    unit = F.normalize(s, dim=-1, eps=1e-6)
    logits = (unit @ unit.mT)/.1
    logits.diagonal(dim1=1, dim2=2).fill_(-torch.inf)
    p = logits.softmax(-1)
    kl = F.kl_div(p[1:].mean(0).clamp_min(1e-30).log(), p[0], reduction='batchmean')
    w = torch.hann_window(200)
    fft = torch.fft.rfft((patches-patches.mean(-1, keepdim=True))*w)
    logp = fft[..., 1:46].abs().square().clamp_min(1e-6).log()
    ordered = logp[1:].sort(0).values
    n = N-1
    delta = (2*torch.arange(n)+1-n).float()[:, None, None]/n
    crps = ((ordered-logp[0]).abs()-delta*ordered).mean()
    return np.array([wave, latent.item(), kl.item(), crps.item(), *logs, *errors])


def transform(row):
    return np.r_[row[:4], np.sqrt(row[6:])]


def run():
    from phantom import REGIMES, generate
    from eeg.views import instrument
    torch.set_num_threads(2)
    net = instrument()
    table = []
    with subprocess.Popen(['/usr/bin/python3', '-I', '-B', '-c', (HERE/'worker.py').read_text()],
                          user=65534, group=65534, extra_groups=[], cwd='/tmp',
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            for k in range(len(REGIMES)):
                scores = []
                for j in range(COUNT):
                    r, G, x, labels = generate(k, j, SEED)
                    scores.append(evaluate(net, r, x, labels, predict(proc, r, G, x.shape)))
                table.append(np.mean(scores, axis=0))
                print(k, *transform(table[-1]), flush=True)
            proc.stdin.close()
            assert proc.wait(timeout=10) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
    pooled = np.mean(table, axis=0)[:6]
    table = np.array([transform(r) for r in table])
    worst = np.max(table, axis=0)
    print('pooled', *pooled)
    print('worst', *worst)
    print('exceeded', *(np.array(table) > WORST).sum(0))
    return (pooled <= POOL).all() and (worst <= WORST).all()


if __name__ == '__main__':
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as directory:
        trusted(directory)
        ok = run()
    print('seconds', time.monotonic()-started)
    sys.exit(0 if ok else 1)
