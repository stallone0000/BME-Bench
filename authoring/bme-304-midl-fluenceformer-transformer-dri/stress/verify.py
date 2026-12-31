import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.extend([str(Path(__file__).parent), "/workspace"])
from phantom import phantom, profiles
from measure import measure
from predict import predict_patient_9_fluences

POOL = np.array([0.057, 0.175, 0.00192, 0.0215, 0.00625, 0.00337])
WORST = np.array([0.062, 0.180, 0.00225, 0.0272, 0.00705, 0.00375])
SAFETY = np.array([0.021, 0.021])


def evaluate(seed):
    torch.manual_seed(173)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    scores = []
    process = subprocess.Popen(
        [sys.executable, "-IB", "/tests/worker.py"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    digest = hashlib.sha256()
    try:
        for i in range(12 * len(profiles)):
            args, target, truth = phantom(seed + i, i % len(profiles))
            A, obs, valid, ptv, organ, angles, features, drafts, aperture = args
            nominal = predict_patient_9_fluences(features, angles)
            buf = io.BytesIO()
            np.savez(
                buf,
                obs,
                valid,
                ptv,
                organ,
                angles,
                nominal,
                drafts,
                aperture,
                a=A.data,
                i=A.indices,
                j=A.indptr,
            )
            payload = buf.getvalue()
            process.stdin.write(len(payload).to_bytes(8, "little") + payload)
            process.stdin.flush()
            raw = process.stdout.read(1728 * 8)
            digest.update(raw)
            field = np.frombuffer(raw, dtype="<f8").reshape(9, 12, 16)
            scores.append(measure(args, target, truth, field))
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("recovery worker failed")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    data = np.asarray(scores).reshape(-1, len(profiles), 8)
    pooled = data[:, :, :6].mean((0, 1))
    regimes = data[:, :, :6].mean(0)
    safety = data[:, :, 6:].max((0, 1))
    print(
        json.dumps(
            dict(
                pooled=pooled.tolist(),
                regimes=regimes.tolist(),
                safety=safety.tolist(),
                sha256=digest.hexdigest(),
            )
        )
    )
    return bool(
        (pooled <= POOL).all() and (regimes <= WORST).all() and (safety <= SAFETY).all()
    )


if __name__ == "__main__":
    t = time.monotonic()
    passed = evaluate(340789221)
    print("seconds", time.monotonic() - t)
    sys.exit(0 if passed else 1)
