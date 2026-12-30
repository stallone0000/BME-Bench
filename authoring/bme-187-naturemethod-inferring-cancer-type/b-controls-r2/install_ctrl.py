"""
Role B Round 2 Wrong Controls Installer.
Installs one of:
  - ctrl1_nop
  - ctrl2_standalone_bypass
  - ctrl3_decoupled_no_temporal
  - ctrl4_strong_competent_baseline
  - ctrl5_strong_competent_centroid
into /workspace (preserving exact prefixes where appropriate).
"""
import os
import shutil
import subprocess
import sys

MODE = sys.argv[1]
CTRL_DIR = os.path.dirname(os.path.abspath(__file__))
WS = "/workspace"

def replace_def_stub(path, marker, new_body):
    with open(path, "rb") as f:
        data = f.read()
    idx = data.index(marker)
    with open(path, "wb") as f:
        f.write(data[:idx] + new_body.encode("utf-8"))

EXACT_TEMPORAL_BODY = '''def temporal(A, V):
    """Exact ancestral recurrence count via O(D) bottom-up 64-bit route bitmasks."""
    B, K, D = V.shape
    z = V.argmax(dim=1).cpu().numpy()
    A_np = A.cpu().numpy()
    import numpy as np
    parents = np.full(D, -1, dtype=np.int64)
    us, vs = np.nonzero(A_np > 0.5)
    parents[vs] = us
    children = [[] for _ in range(D)]
    for u, v in zip(us, vs):
        children[int(u)].append(int(v))
    order = []
    q = [0]
    while q:
        u = q.pop(0)
        order.append(u)
        q.extend(children[u])
    sub_mask = np.zeros((B, D), dtype=np.uint64)
    rec = np.zeros(B, dtype=np.int64)
    one = np.uint64(1)
    for v in reversed(order[1:]):
        u = int(parents[v])
        zu = z[:, u]
        zv = z[:, v]
        mig = (zu != zv)
        if np.any(mig):
            r = (zu * K + zv).astype(np.uint64)
            bit = np.where(mig, one << r, np.uint64(0))
            rec += ((sub_mask[:, v] & bit) != 0).astype(np.int64)
            sub_mask[:, u] |= sub_mask[:, v] | bit
        else:
            sub_mask[:, u] |= sub_mask[:, v]
    return torch.from_numpy(rec.astype(np.float64))
'''

if MODE == "ctrl1_nop":
    pass

elif MODE == "ctrl2_standalone_bypass":
    replace_def_stub(os.path.join(WS, "vertex_labeling_util.py"), b"def temporal(", EXACT_TEMPORAL_BODY)
    with open(os.path.join(WS, "pipeline.py"), "a", encoding="utf-8") as f:
        f.write("\n# bypass comment\n")
    replace_def_stub(os.path.join(WS, "v_optimizer.py"), b"def infer(", '''def infer(trees, organs):
    panels = []
    for (A, G, L), O in zip(trees, organs):
        N = A.shape[0] - L.shape[1]
        panels.append([([0] * N, 1.0)])
    return [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], panels
''')

elif MODE == "ctrl3_decoupled_no_temporal":
    replace_def_stub(os.path.join(WS, "vertex_labeling_util.py"), b"def temporal(", '''def temporal(A, V):
    return torch.zeros((V.shape[0],), dtype=torch.float64, device=V.device)
''')
    shutil.copyfile(os.path.join(CTRL_DIR, "ctrl_solver.py"), os.path.join(WS, "ctrl_solver.py"))
    shutil.copyfile(os.path.join(CTRL_DIR, "pareto_enum.c"), os.path.join(WS, "pareto_enum.c"))
    subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC",
                           os.path.join(WS, "pareto_enum.c"), "-o", os.path.join(WS, "pareto_enum.so")])
    replace_def_stub(os.path.join(WS, "v_optimizer.py"), b"def infer(", '''def infer(trees, organs):
    import ctrl_solver
    return ctrl_solver.infer_cohort(trees, organs, mode="decoupled_topq")
''')

elif MODE in ("ctrl4_strong_competent_baseline", "ctrl5_strong_competent_centroid", "ctrl7_strong_cohort_alloc_kl"):
    replace_def_stub(os.path.join(WS, "vertex_labeling_util.py"), b"def temporal(", EXACT_TEMPORAL_BODY)
    shutil.copyfile(os.path.join(CTRL_DIR, "ctrl_solver.py"), os.path.join(WS, "ctrl_solver.py"))
    shutil.copyfile(os.path.join(CTRL_DIR, "pareto_enum.c"), os.path.join(WS, "pareto_enum.c"))
    subprocess.check_call(["gcc", "-O3", "-shared", "-fPIC",
                           os.path.join(WS, "pareto_enum.c"), "-o", os.path.join(WS, "pareto_enum.so")])
    mode_map = {
        "ctrl4_strong_competent_baseline": "strong_mode",
        "ctrl5_strong_competent_centroid": "strong_centroid",
        "ctrl7_strong_cohort_alloc_kl": "strong_cohort_alloc_kl",
    }
    solver_mode = mode_map[MODE]
    replace_def_stub(os.path.join(WS, "v_optimizer.py"), b"def infer(", f'''def infer(trees, organs):
    import ctrl_solver
    return ctrl_solver.infer_cohort(trees, organs, mode="{solver_mode}")
''')

else:
    raise ValueError(f"Unknown mode: {MODE}")
print(f"Installed {MODE} into {WS}")
