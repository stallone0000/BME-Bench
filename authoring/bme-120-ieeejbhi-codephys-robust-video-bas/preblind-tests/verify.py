import hashlib
import io
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from phantom import CASES, generate

ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
LOCK = {
    "pulse.py": "f6190aa6e955b5cec217ff4eb1a5741188039b6325a5c88cc7b03af96723bc70",
    "spatial.py": "f858c6b50e8371066753aee4616e532139c67942be30c33632cbd09100dd2a9b",
    "bench.py": "841c634646b4292622aa56662f3c3ab98936ea5c8ce74a6cfc8f443a15522bc3",
    "calibration.npy": "0c10bbd778858ada74a7e5d7bf07aa2e9ba680f4601745446b8da2b97617ab89",
}


def trusted():
    modules = {}
    for path, digest in LOCK.items():
        data = (ROOT / path).read_bytes()
        if path in ("spatial.py", "pulse.py"):
            a, b = b"        # BEGIN SUBMISSION\n", b"        # END SUBMISSION\n"
            left, body = data.split(a)
            _, right = body.split(b)
            data = left + a + b"        raise NotImplementedError\n" + b + right
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Protected code or calibration changed in " + path)
        if path.endswith(".py"):
            name = path[:-3]
            m = modules[name] = sys.modules[name] = ModuleType(name)
            m.__file__ = str(ROOT / path)
            exec(compile(data, m.__file__, "exec"), m.__dict__)
    return modules["bench"]


def rates(x):
    windows = np.lib.stride_tricks.sliding_window_view(x, 120)[::30]
    w = (windows - windows.mean(axis=1, keepdims=True)) * np.hanning(120)
    power = abs(np.fft.rfft(w, n=3600, axis=1)) ** 2
    return (power[:, 80:361].argmax(axis=1) + 80) * 0.5


def score(api, front, model, row, sample):
    inputs, pulse, gain = sample
    if not np.isfinite(row).all():
        raise ValueError("Nonfinite output")
    mask = inputs["reference"]
    est = api.read_map(front, row[:64].reshape(8, 8), mask)
    y, idx = api.read_signal(model, row[64:])
    _, labels = api.read_signal(model, pulse)
    r = rates(y) - rates(pulse)
    bank = model.codebook.weight.detach().double().numpy()
    distance = np.mean((bank[idx] - bank[labels]) ** 2) ** 0.5 / bank.std()
    errors = np.array(
        [
            np.mean((pulse - y) ** 2) ** 0.5,
            np.linalg.norm(np.diff(y - pulse)) / np.linalg.norm(np.diff(pulse)),
            np.mean(abs(r)),
            distance,
            np.mean((est - gain)[~mask] ** 2) ** 0.5,
        ]
    )
    return errors, np.array(
        [max(abs(r)), max(abs(y)), max(abs(np.diff(y))), max(abs(est - gain).ravel())]
    )


LIMIT = np.array([0.212, 0.370, 0.52, 0.292, 0.625])
WORST = np.array([0.273, 0.465, 1.0, 0.397, 0.917])
HARD = np.array([2.5, 2.55, 1.89, 3.87])


def main():
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    api = trusted()
    front, model = api.WeightMapGenerator().eval(), api.instrument()
    samples = [generate(j, s) for j in range(len(CASES)) for s in range(3)]
    stream = io.BytesIO()
    np.savez(stream, **{k: np.stack([s[0][k] for s in samples]) for k in samples[0][0]})
    proc = subprocess.run(
        [sys.executable, "-IB", str(HERE / "worker.py")],
        input=stream.getvalue(),
        stdout=subprocess.PIPE,
        check=True,
        timeout=500,
    )
    rows = np.frombuffer(proc.stdout, "<f8").reshape(len(samples), 364)
    res, hard = zip(*(score(api, front, model, row, sample) for row, sample in zip(rows, samples)))
    group = np.mean(np.reshape(res, (-1, 3, 5)), axis=1)
    safety = np.max(np.reshape(hard, (-1, 3, 4)), axis=1)
    print(
        "regime        wave       slope      rate       latent     map        max-rate  peak      slew      tile"
    )

    def report(name, vals):
        print(f"{name:13s}", " ".join(f"{v:10.6f}" for v in vals))

    for name, v, h in zip(CASES, group, safety):
        report(name, np.r_[v, h])
    pooled = group.mean(axis=0)
    report("pooled", pooled)
    report("worst", np.r_[group.max(axis=0), safety.max(axis=0)])
    print("Output SHA256", hashlib.sha256(proc.stdout).hexdigest())
    print("Elapsed seconds", round(time.monotonic() - start, 3))
    return (pooled <= LIMIT).all() and (group <= WORST).all() and (safety <= HARD).all()


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
