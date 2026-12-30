import sys

sys.path[:0] = ["/tests", "/workspace"]
import generator as gen, numpy as np, inference as inf, evaluate


def log(f, name):
    def run(*args):
        global rec
        out = f(*args)
        rec[name] = out[0] if name == "wire" else out
        return out

    return run


for obj, attr, label in [
    (gen, "_generate_device_shadows", "truth"),
    (gen, "_generate_scatter", "scatter"),
    (inf, "devices", "wire"),
    (inf, "scatter", "smooth"),
]:
    setattr(obj, attr, log(getattr(obj, attr), label))


def rms(v):
    return np.round(np.mean(v * v, axis=(1, 2)) ** 0.5, 2)


np.set_printoptions(precision=2, linewidth=180, suppress=True)
if len(sys.argv) > 1 and sys.argv[1].isdigit():
    gen.MASTER_SEED = int(sys.argv.pop(1))
for arg in sys.argv[1:]:
    rec = {}
    i, j = map(int, arg.split(","))
    c, t, _ = gen.generate_study(i - 1, j)
    q, w, s, b, v, u = inf.predict_sequence(c)
    print(
        arg, "sigma", c["sigma"], list(np.round(list(evaluate._compute_metrics(b, v, u, t).values()), 4))
    )
    print("wire", rms(rec["truth"] - rec["wire"]))
    print("scatter", rms(rec["scatter"] + rec["smooth"]))
    print("anatomy", rms(b - t["b"]))
    print("shift", np.round(np.linalg.norm(s - t["shift"], axis=1), 2))
    print("density", rms(v - t["v"]))
    print("q", q - t["q"])
