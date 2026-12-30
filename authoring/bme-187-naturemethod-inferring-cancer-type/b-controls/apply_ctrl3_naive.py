"""Control 3: decoupled/static/naive (passes smoke.py & eligibility, ignores temporal + calibration + uncertainty)."""
import pathlib

ws = pathlib.Path("/workspace")

vlu = (ws / "vertex_labeling_util.py").read_text()
vlu = vlu.split("def temporal(A, V):")[0] + (
    "def temporal(A, V):\n"
    "    return torch.zeros(V.shape[0], dtype=torch.float64, device=V.device)\n"
)
(ws / "vertex_labeling_util.py").write_text(vlu)

vopt = (ws / "v_optimizer.py").read_text()
vopt = vopt.split("def infer(trees, organs):")[0] + (
    "def infer(trees, organs):\n"
    "    panels = []\n"
    "    for (A, G, L), O in zip(trees, organs):\n"
    "        N = int(A.shape[0] - L.shape[1])\n"
    "        panels.append([([0] * N, 1.0)])\n"
    "    return [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], panels\n"
)
(ws / "v_optimizer.py").write_text(vopt)
print("Applied Control 3: decoupled-naive-static")
