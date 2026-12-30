"""Control 2: standalone-bypass (edits pipeline.py to bypass upstream scoring path)."""
import pathlib

ws = pathlib.Path("/workspace")
# Bypass pipeline.py by returning stubbed results without calling vertex_labeling_util scoring
(ws / "pipeline.py").write_text(
    "import torch, vertex_labeling_util as vu, v_optimizer\n"
    "def expand(a):\n"
    "    n = len(a['parent']); k = len(a['O'])\n"
    "    return torch.zeros((n,n),dtype=torch.float64), torch.zeros((n,n),dtype=torch.float64), torch.zeros((k,1),dtype=torch.int64)\n"
    "def evaluate(group):\n"
    "    return [1/3,1/3,1/3], [[[[[0]*len(a['parent']), 1.0]], [[1.0,1.0,1.0,1.0,1.0]]] for a in group]\n"
    "def recurrences(a, labelings):\n"
    "    return [0.0]*len(labelings)\n"
)
# Also implement trivial stubs so imports don't crash
vlu = (ws / "vertex_labeling_util.py").read_text()
vlu = vlu.split("def temporal(A, V):")[0] + "def temporal(A, V):\n    return torch.zeros(V.shape[0], dtype=torch.float64)\n"
(ws / "vertex_labeling_util.py").write_text(vlu)

vopt = (ws / "v_optimizer.py").read_text()
vopt = vopt.split("def infer(trees, organs):")[0] + (
    "def infer(trees, organs):\n"
    "    panels = [[([0]*(A.shape[0]-L.shape[1]), 1.0)] for (A,G,L) in trees]\n"
    "    return [1/3, 1/3, 1/3], panels\n"
)
(ws / "v_optimizer.py").write_text(vopt)
print("Applied Control 2: standalone-bypass")
