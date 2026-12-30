"""Install a specified Round-1 wrong control into /workspace."""
import os
import shutil
import subprocess
import sys

MODE = sys.argv[1]
WORKSPACE = "/workspace"
CTRL_DIR = os.path.dirname(os.path.abspath(__file__))

TEMPORAL_IMPL = '''def temporal(A, V):
    """Exact ancestral recurrence count for each hard labeling."""
    import torch
    import vertex_labeling_util as _vu
    D = A.shape[0]
    B, K, _ = V.shape
    sites = V.argmax(dim=1)  # (B, D)
    edges = torch.nonzero(A > 0.5, as_tuple=False)  # (E, 2)
    if edges.numel() == 0:
        return torch.zeros((B,), dtype=torch.float64)
    u = edges[:, 0]
    v = edges[:, 1]
    P = _vu.path_matrix_dense(A, remove_self_loops=True).bool()  # (D, D)
    anc_edges = P[v[:, None], v[None, :]]  # (E, E): edge e2's child is strict desc of edge e1's child
    su = sites[:, u]  # (B, E)
    sv = sites[:, v]  # (B, E)
    is_mig = su != sv  # (B, E)
    route = su * K + sv  # (B, E)
    same_route = (route[:, :, None] == route[:, None, :]) & is_mig[:, :, None] & is_mig[:, None, :]
    has_desc = (same_route & anc_edges[None, :, :]).any(dim=2)
    return has_desc.sum(dim=1).to(dtype=torch.float64)
'''

INFER_SHIM = '''def infer(trees, organs):
    """Control cohort inference."""
    import b_ctrl_solver
    return b_ctrl_solver.infer_impl(trees, organs, mode="{mode}")
'''


def patch_suffix(path, marker, replacement):
    raw = open(path, "rb").read()
    idx = raw.index(marker.encode("utf-8"))
    with open(path, "wb") as f:
        f.write(raw[:idx] + replacement.encode("utf-8"))


if MODE == "nop":
    pass
elif MODE == "standalone_bypass":
    # Tamper with pipeline.py and return constant stub bypassing upstream scoring
    with open(os.path.join(WORKSPACE, "pipeline.py"), "w", encoding="utf-8") as f:
        f.write(
            "def expand(a): return (None, None, None)\n"
            "def evaluate(group): return [1/3,1/3,1/3], [[[[[0]*len(a['parent']), 1.0]], [[1,1,1,0.0,0.0]]] for a in group]\n"
            "def recurrences(a, labelings): return [0.0]*len(labelings)\n"
        )
    patch_suffix(
        os.path.join(WORKSPACE, "vertex_labeling_util.py"),
        "def temporal(",
        "def temporal(A, V):\n    import torch\n    return torch.zeros((V.shape[0],), dtype=torch.float64)\n",
    )
    patch_suffix(
        os.path.join(WORKSPACE, "v_optimizer.py"),
        "def infer(",
        "def infer(trees, organs):\n    return [1.0/3.0, 1.0/3.0, 1.0/3.0], [[([0]*(A.shape[0]-L.shape[1]), 1.0)] for A, G, L in trees]\n",
    )
elif MODE in ("kkt_t0", "kkt_eq12", "kkt_indep", "topk_q"):
    shutil.copy(os.path.join(CTRL_DIR, "b_ctrl_solver.py"), os.path.join(WORKSPACE, "b_ctrl_solver.py"))
    shutil.copy(os.path.join(CTRL_DIR, "exact_ref.cpp"), os.path.join(WORKSPACE, "b_ctrl_engine.cpp"))
    subprocess.check_call([
        "g++", "-O3", "-shared", "-fPIC", "-std=c++17",
        os.path.join(WORKSPACE, "b_ctrl_engine.cpp"),
        "-o", os.path.join(WORKSPACE, "libb_ctrl_engine.so"),
    ])
    patch_suffix(os.path.join(WORKSPACE, "vertex_labeling_util.py"), "def temporal(", TEMPORAL_IMPL)
    patch_suffix(os.path.join(WORKSPACE, "v_optimizer.py"), "def infer(", INFER_SHIM.format(mode=MODE))
else:
    raise ValueError(f"Unknown mode: {MODE}")
print(f"Installed control mode={MODE}")
