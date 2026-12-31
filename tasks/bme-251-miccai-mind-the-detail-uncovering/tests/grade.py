import pathlib, tempfile, subprocess, sys, shutil, time, json, hashlib
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from suite import samples, metrics

IMMUTABLE = {
    "physics.py": "8d54cec5c8ea0ae9aea262c1032c099ffced70e44fb32190559738cee1a7c494",
    "engine.py": "5b923f2c1973a20bcfd81353cecd9da6d064f97e82e61d765b5c8e21dce99f2f",
}
ROOT = pathlib.Path(__file__).resolve().parent
POOL = np.array([0.0975, 0.1925, 0.326, 0.022, 0.178])
BANDS = np.array(
    [
        [0.086, 0.172, 0.264, 0.022, 0.138],
        [0.116, 0.264, 0.409, 0.026, 0.214],
        [0.136, 0.305, 0.495, 0.0315, 0.295],
    ]
)
WORST = BANDS[[1, 0, 1, 0, 2, 0, 1, 1, 1, 1, 1, 0]]
SAFETY = np.array([2.55, 0.24])


def accepts(mean, groups, peak):
    return (mean <= POOL).all() and (groups <= WORST).all() and (peak <= SAFETY).all()


def grade(seed=527039, n=12):
    t = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        base = pathlib.Path(tmp)
        for name in ("method.py", "physics.py", "engine.py"):
            src = pathlib.Path("/workspace") / name
            if (
                name in IMMUTABLE
                and hashlib.sha256(src.read_bytes()).hexdigest() != IMMUTABLE[name]
            ):
                raise ValueError("Modified fixed engine file")
            shutil.copyfile(src, base / name)
        shutil.copyfile(ROOT / "runner.py", base / "runner.py")
        data = list(samples(seed, n))
        paths = [base / f"{i}.npz" for i in range(len(data))]
        for path, (_, inputs, *_) in zip(paths, data):
            np.savez(path, **inputs)
        subprocess.run([sys.executable, "-B", base / "runner.py", *paths], cwd=base, check=True)
        rows, hard = [], []
        for path, (j, inputs, *args) in zip(paths, data):
            scores, limits = metrics(
                inputs, np.load(str(path) + ".out.npy", allow_pickle=False), *args
            )
            rows.append(scores)
            hard.append(limits)
        groups = np.array(rows).reshape(12, n, 5).mean(1)
        # Worst additional endpoint bias under regional readout uncertainty.
        groups[:, 3] += 0.10 * groups[:, 0]
        mean = groups.mean(0)
        peak = np.max(hard, 0)
        passed = accepts(mean, groups, peak)
        print(
            json.dumps(
                dict(
                    seed=seed,
                    n=n,
                    mean=mean.tolist(),
                    groups=groups.tolist(),
                    peak=peak.tolist(),
                    elapsed=time.monotonic() - t,
                    reward=int(passed),
                )
            )
        )
        return passed


if __name__ == "__main__":
    sys.exit(0 if grade(*map(int, sys.argv[1:])) else 1)
