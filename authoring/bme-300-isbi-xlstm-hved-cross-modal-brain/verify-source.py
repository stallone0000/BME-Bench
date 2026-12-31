"""Check extracted executable bodies against the private read-only checkout."""

import ast
import json
import subprocess
from pathlib import Path

here = Path(__file__).resolve().parent
src = (here / "upstream-repo").resolve()
env = here.parents[1] / "tasks" / here.name / "environment"
sha = subprocess.check_output(
    ["git", "-c", f"safe.directory={src}", "rev-parse", "HEAD"], cwd=src, text=True
).strip()
assert sha == json.loads((here / "seed_spec.json").read_text())["head_sha"]
print(sha)


def body(path, name):
    node = ast.parse(path.read_text())
    for part in name.split("."):
        (node,) = [child for child in node.body if getattr(child, "name", None) == part]
    stmts = node.body[1:] if ast.get_docstring(node) else node.body
    return ast.dump(ast.Module(body=stmts, type_ignores=[]))


for source, method, target, hook in [
    (
        "buildingblocks.py",
        "ProductOfExperts.forward",
        "fusion.py",
        "GaussianBank.forward",
    ),
    (
        "UxLSTM/nnunetv2/nets/vision_lstm.py",
        "parallel_stabilized_simple",
        "memory.py",
        "retrieve",
    ),
    ("modules/DuSFE.py", "DuSEAttention.forward", "branches.py", "PairedGate.forward"),
]:
    assert body(src / source, method) == body(env / target, hook), method
    print(method, hook, "identical executable AST")
