from pathlib import Path
import hashlib
import sys
import subprocess
import tempfile
import time
import resource
import numpy as np
from phantom import generate, groups

ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
CUT = b"# EXTEND BELOW\n"
LOCKS = {'pipeline.py': ('fd1498c0011c2196e1d84672650c22667fbfdbdb445a8190f0eb3cf4c12adcf2', ''), 'scores.py': ('f63b1fed80276da8a090c92ca955d1272189a55d98e9d1890559fa9c216565ce', '13494cfb18c047b6c98edd72298e08bfee38528eaa70ea5f0487718860076724'), 'vn_g.py': ('2f4ffdfee41ef1a457ef9b44fb3fb237490a6907d7aeb76eea8b0d31e932a1b7', '9a9493e5d659917aa494bf75ad53b67528e3b69c746cf14ed47a4d8f260029e7')}
COUNT = 448
SEED = 4150021
LIMITS = np.array([[0.284, 0.00553, 0.000706, 0.18, 0.023, 0.00334], [0.284, 0.00553, 0.000706, 0.18, 0.031, 0.00577], [0.284, 0.00553, 0.000706, 0.18, 0.028, 0.00455], [0.284, 0.00553, 0.000706, 0.18, 0.025, 0.00412], [0.284, 0.00553, 0.000706, 0.18, 0.031, 0.00742], [0.284, 0.00553, 0.000706, 0.18, 0.028, 0.0038], [0.284, 0.00553, 0.000706, 0.18, 0.0318, 0.00726], [0.284, 0.00553, 0.000706, 0.18, 0.028, 0.00526], [0.284, 0.00553, 0.000706, 0.18, 0.029, 0.00581], [0.284, 0.00553, 0.000706, 0.18, 0.0345, 0.0076], [0.284, 0.00553, 0.000706, 0.18, 0.027, 0.00471], [0.284, 0.00553, 0.000706, 0.18, 0.035, 0.00572], [0.112, 0.00354, 0.000462, 0.0945, 0.0254, 0.00539]])


def read_locked():
    for name, (digest, original) in LOCKS.items():
        code = (ROOT/name).read_bytes()
        if original:
            prefix, mark, impl = code.partition(CUT)
            if hashlib.sha256(impl.strip()).hexdigest() == original:
                raise ValueError("starter still in place: " + name)
            code = prefix + mark
        if hashlib.sha256(code).hexdigest() != digest:
            raise ValueError("changed fixed code: " + name)
        if name == 'scores.py':
            exec(compile(code, name, 'exec'), globals())


def summary(raw, f):
    peak = f.max(axis=1)
    level, par = raw["level"], raw["parent"]
    m = (peak[:, None] >= [1e-6, .25, .5, .75, 1.]).sum(1)/5
    paths = np.flatnonzero(level == 4)
    q = (peak[paths] >= .25)*.5 + (peak[paths] >= .75)*.5
    for _ in range(3):
        paths = par[paths]
        x = peak[paths]
        q = np.where(x > .25, .5 + .5*(x >= .75), q)
    return np.array([q.mean(), m[level < 4].mean(), m[level == 4].mean(), m.mean()])


def measure(raw, truth, field, true_d, d):
    n = len(truth)
    if d.shape != (n,) or d.dtype != np.int64 or d.min() < -3 or d.max() > 3:
        raise ValueError("offset")
    if field.shape != truth.shape or field.dtype != np.float64 or not np.isfinite(field).all() or field.min()<0 or field.max()>1:
        raise ValueError("obstruction")
    g = groups(raw["level"], raw["parent"])
    if np.any((g[:, None] == g) & (d[:, None] != d)):
        raise ValueError("nonrigid block")
    graph = nx.DiGraph()
    for i, p in enumerate(raw["parent"].tolist()):
        graph.add_edge(p, i, level=int(raw["level"][i]), transversal_obstruction_max=field[i].max())
    scores = np.array([qanadli(graph)] + [mastora(graph, scope) for scope in ("central", "peripheral", "global")])
    if np.max(abs(scores-summary(raw, field))) > 1e-12:
        raise ValueError("index disagreement")
    delta = abs(scores-summary(raw, truth))
    cell = np.pi * raw["radius"][:, 0, 4:36]**2 * raw["spacing"][:, None]/1000
    ref = np.sum(cell*truth)
    est = np.sum(cell*field)
    if not (0 <= est <= cell.sum()+1e-10):
        raise ValueError("infeasible volume")
    err = field-truth
    slope = np.diff(err, axis=1, prepend=0., append=0.)
    return [abs(true_d-d).mean(), np.maximum(-err, 0).mean(),
            field[truth == 0].mean(), abs(ref-est), (delta[0]+delta[1:].mean())/2, abs(slope).mean()]


def main():
    start = time.monotonic()
    read_locked()
    rows = []
    with tempfile.TemporaryDirectory() as td:
        data, out = Path(td)/'raw', Path(td)/'pred'
        examples = []
        with data.open("wb") as stream:
            for j in range(12):
                rng = np.random.default_rng([SEED, j])
                for _ in range(COUNT):
                    raw, d, f = generate(rng, j)
                    examples.append((raw, d, f))
                    for x in raw.values():
                        np.save(stream, x, allow_pickle=False)
        print("generated", round(time.monotonic()-start, 2), flush=True)
        subprocess.run([sys.executable, "-IB", str(HERE/"worker.py"), str(data), str(out),
                        str(len(examples))], check=True, cwd=ROOT)
        print("estimated", round(time.monotonic()-start, 2), flush=True)
        with out.open("rb") as stream:
            for raw, true_d, truth in examples:
                d = np.load(stream, allow_pickle=False)
                field = np.load(stream, allow_pickle=False)
                rows.append(measure(raw, truth, field, true_d, d))
            if stream.read(1):
                raise ValueError("extra outputs")
    table = np.array(rows).reshape(12, COUNT, 6).mean(axis=1)
    table = np.vstack([table, table.mean(0)])
    print("errors", table.tolist())
    fail = table > LIMITS
    print("violations", fail.astype(int).tolist())
    print("elapsed", round(time.monotonic()-start, 2), "maxrss KiB (parent, worker)",
          resource.getrusage(0).ru_maxrss, resource.getrusage(-1).ru_maxrss)
    return not fail.any()


if __name__ == "__main__":
    if main():
        Path("/logs/verifier/reward.txt").write_text("1.0\n")
