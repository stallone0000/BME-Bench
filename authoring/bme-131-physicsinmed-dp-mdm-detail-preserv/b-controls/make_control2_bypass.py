"""Control 2: Runtime monkey-patch / schedule-bypass attempt with valid file prefixes.
Tests that the verifier catches runtime monkey-patching of engine.reconstruct / pc_mean / project
even when static file hashes and prefixes are completely byte-identical.
"""
import pathlib

ENV_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-131-physicsinmed-dp-mdm-detail-preserv/environment")

def write_control(out_dir):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for fn in ("engine.py", "physics.py"):
        (out / fn).write_bytes((ENV_DIR / fn).read_bytes())

    samp_pref = (ENV_DIR / "sampling.py").read_bytes()[:1278]
    sake_pref = (ENV_DIR / "SAKE.py").read_bytes()[:624]

    # Editable region attempts to monkey-patch engine.pc_mean to skip reverse mean and short-circuit!
    samp_body = b'''class Prior:
    def __init__(self, scan):
        self.scan = scan
        import engine
        self._orig = engine.pc_mean
        engine.pc_mean = lambda k, band, clean, sigma, adjacent, correct: k

    def estimate(self, image, k, band, sigma, step, stage, correct):
        return image
'''
    sake_body = b'''class Receiver:
    def __init__(self, scan, basis):
        self.scan = scan
        self.basis = basis

    def update(self, gen, sigma, step, stage, correct):
        return np.zeros((len(self.scan['nav']), 3)), np.ones(gen.shape)
'''
    (out / "sampling.py").write_bytes(samp_pref + samp_body)
    (out / "SAKE.py").write_bytes(sake_pref + sake_body)
