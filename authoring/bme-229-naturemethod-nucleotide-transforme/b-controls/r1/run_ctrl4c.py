"""Test a genuinely bug-free strong-competent-baseline (myopic importance ids +
L-BFGS/Adam fidelity optimization + exact jacrev/pinv conservation projection)
against the frozen hidden verifier.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-229-naturemethod-nucleotide-transforme")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
AUTH_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-229-naturemethod-nucleotide-transforme")
CTRL_DIR = AUTH_DIR / "b-controls" / "r1"
IMAGE = "bmebench-b-bme-229-naturemethod-nucleotide-transforme:verify"

BEGIN_MARKER = "        # BEGIN COMPILER\n"
END_MARKER = "        # END COMPILER"

CTRL4C_BODY = r'''
import torch
from layers import norm
from tokenizers import KmersTokenizer

T = panel.tokens
N = int(T.shape[1])
K = int(panel.capacity)
if K < 30:
    return (torch.arange(K, dtype=torch.int64), torch.zeros((2, 3, K), dtype=torch.float64))

toks, _ = KmersTokenizer().tokenize(panel.dna)
spans = [(0, 0)]
pos = 0
for tok in toks[1:]:
    step = 6 if len(tok) == 6 else 1
    spans.append((pos, pos + step))
    pos += step
ind = torch.zeros((N, 4), dtype=torch.float64)
for i in range(1, N):
    s, e = spans[i]
    for g, (a, b) in enumerate(panel.intervals):
        if max(s, a) < min(e, b):
            ind[i, g] = 1.0

enc = panel.model
with torch.no_grad():
    dense = enc(T)
    M_den = torch.stack([
        torch.einsum("vhqk,kg->vhqg", dense["attention_map_1"], ind),
        torch.einsum("vhqk,kg->vhqg", dense["attention_map_2"], ind),
    ], dim=0)
    # Strong classical key importance: mean attention mass across both layers + mask bonus
    imp = (
        dense["attention_map_1"].mean(dim=(0, 1, 2))
        + dense["attention_map_2"].mean(dim=(0, 1, 2))
        + 0.02 * (T[1:4] == 2).to(torch.float64).mean(dim=0)
    )

def valid_views(cset):
    for vv in (1, 2, 3):
        if len({x % 5 for x in cset if int(T[vv, x].item()) == 2}) < 2:
            return False
    return True

def valid_intervals(cset):
    idx_t = torch.tensor(sorted(cset), dtype=torch.int64)
    return bool((ind[idx_t].sum(dim=0) >= 1.0).all().item())

# Strong classical / myopic id selection (no stale-aware Schur-complement co-design)
if panel.history is None:
    chosen = {0}
    bank_cnt = [1, 0, 0, 0, 0]
    for g in range(4):
        cands = [i for i in range(1, N) if ind[i, g].item() > 0.5 and i not in chosen]
        cands.sort(key=lambda i: float(imp[i].item()), reverse=True)
        got = 0
        for p in cands:
            b = p % 5
            if bank_cnt[b] < 6:
                chosen.add(p)
                bank_cnt[b] += 1
                got += 1
                if got >= 3:
                    break
    for v in (1, 2, 3):
        have_b = {p % 5 for p in chosen if int(T[v, p].item()) == 2}
        mpos = [i for i in range(1, N) if int(T[v, i].item()) == 2 and i not in chosen]
        mpos.sort(key=lambda i: float(imp[i].item()), reverse=True)
        for p in mpos:
            if len(have_b) >= 2:
                break
            b = p % 5
            if b not in have_b and bank_cnt[b] < 6:
                chosen.add(p)
                bank_cnt[b] += 1
                have_b.add(b)
    for b in range(5):
        cands = [i for i in range(1, N) if i % 5 == b and i not in chosen]
        cands.sort(key=lambda i: float(imp[i].item()), reverse=True)
        for p in cands:
            if bank_cnt[b] >= 6:
                break
            chosen.add(p)
            bank_cnt[b] += 1
    ids_list = sorted(chosen)
else:
    prev_ids = set(panel.history.ids.tolist())
    retired = set(panel.history.retired.tolist())
    rem_budget = min(4, 9 - len(retired))
    chosen = set(prev_ids)
    admitted = 0
    for v in (1, 2, 3):
        have_b = {p % 5 for p in chosen if int(T[v, p].item()) == 2}
        if len(have_b) >= 2:
            continue
        mpos = [i for i in range(1, N) if int(T[v, i].item()) == 2 and i not in chosen and i not in retired]
        mpos.sort(key=lambda i: float(imp[i].item()), reverse=True)
        for p in mpos:
            if len(have_b) >= 2 or admitted >= rem_budget:
                break
            b = p % 5
            if b in have_b:
                continue
            evicts = [q for q in chosen if q != 0 and q % 5 == b and q in prev_ids]
            evicts.sort(key=lambda q: float(imp[q].item()))
            for q in evicts:
                trial = (chosen - {q}) | {p}
                ok = valid_intervals(trial)
                for vv in range(1, v):
                    if len({x % 5 for x in trial if int(T[vv, x].item()) == 2}) < 2:
                        ok = False
                        break
                if ok:
                    chosen = trial
                    admitted += 1
                    have_b.add(b)
                    break
    step_cap = min(rem_budget, 2 if panel.epoch < 3 else rem_budget)
    while admitted < step_cap:
        best_gain = 0.0
        best_pair = None
        for b in range(5):
            in_b = [q for q in chosen if q != 0 and q % 5 == b and q in prev_ids]
            out_b = [p for p in range(1, N) if p % 5 == b and p not in chosen and p not in retired]
            if not in_b or not out_b:
                continue
            q = min(in_b, key=lambda x: float(imp[x].item()))
            p = max(out_b, key=lambda x: float(imp[x].item()))
            gain = float(imp[p].item() - imp[q].item())
            if gain > best_gain:
                trial = (chosen - {q}) | {p}
                if valid_views(trial) and valid_intervals(trial):
                    best_gain = gain
                    best_pair = (q, p)
        if best_pair is None or best_gain <= 1e-4:
            break
        chosen = (chosen - {best_pair[0]}) | {best_pair[1]}
        admitted += 1
    ids_list = sorted(chosen)

ids = torch.tensor(ids_list, dtype=torch.int64)
ind_sub = ind[ids]
x0 = enc.table[T] + enc.pos[:N]
U_den = norm(dense["embeddings_1"][:, ids])
unmasked = (T[1:4] != 2)
if panel.history is not None:
    prev_map = {int(p): r for r, p in enumerate(panel.history.ids.tolist())}
    reuse_mask = torch.zeros((4, K), dtype=torch.bool)
    reuse_vals = torch.zeros((4, K, 18), dtype=torch.float64)
    for j, p in enumerate(ids_list):
        r = prev_map.get(p, -1)
        if r >= 0:
            for v in range(4):
                if int(T[v, p].item()) == int(panel.history.tokens[v, p].item()):
                    reuse_mask[v, j] = True
                    reuse_vals[v, j] = panel.history.rows[v, r]
    both_unmasked = unmasked & (panel.history.tokens[1:4] != 2)
else:
    reuse_mask = None
    reuse_vals = None
    both_unmasked = None

W = enc.head._final_fc
gram = W @ W.T / W.size(1)
mask_pos = (T == 2)
def read_feat(z):
    return norm(F.gelu(z[mask_pos] @ enc.head._fc1))
y_den = read_feat(dense["embeddings"])

def eval_all(b):
    out1 = enc.layers[0](x=x0, index=ids, attention_weight_bias=b[0])
    X = out1["embeddings"]
    B = X[:, ids]
    if reuse_mask is not None:
        B = torch.where(reuse_mask.unsqueeze(-1), reuse_vals, B)
    U = norm(B)
    out2 = enc.layers[1].sa_layer(norm(X), U, U, attention_weight_bias=b[1])
    x2 = X + out2["embeddings"]
    x2 = x2 + enc.layers[1].mlp(x2)
    Z_dep = norm(x2)
    E = Z_dep - dense["embeddings"]
    M_dep = torch.stack([
        torch.einsum("vhqk,kg->vhqg", out1["attention_weights"], ind_sub),
        torch.einsum("vhqk,kg->vhqg", out2["attention_weights"], ind_sub),
    ], dim=0)
    A = M_dep - M_den
    c_vec = torch.cat([E[0].mean(dim=0), E[1:4].mean(dim=(0, 1)), A.mean(dim=(1, 3)).reshape(-1)])
    return E, A, U, Z_dep, c_vec

# Stage 1: Well-tuned Adam optimization (120 steps) over all 6 fidelity terms + conservation penalty
b_param = torch.zeros((2, 3, K), dtype=torch.float64, requires_grad=True)
opt = torch.optim.Adam([b_param], lr=0.12)
for step in range(120):
    opt.zero_grad()
    b = b_param.clamp(-4.8, 4.8)
    E, A, U, Z_dep, c_vec = eval_all(b)
    r_diff = read_feat(Z_dep) - y_den
    logit_mse = (r_diff @ gram * r_diff).sum(1).mean()
    state = (E ** 2).mean() / (0.139 ** 2)
    resp = ((E[1:4] - E[0:1])[unmasked] ** 2).mean() / (0.0915 ** 2)
    occ = (A ** 2).mean() / (0.0495 ** 2)
    readout = logit_mse / (0.10 ** 2)
    cache = ((U - U_den) ** 2).mean() / (0.125 ** 2)
    drift = ((E[1:4] - panel.history.error[1:4])[both_unmasked] ** 2).mean() / (0.139 ** 2) if both_unmasked is not None else 0.0
    pen = 200.0 if step < 80 else 2000.0
    loss = state + resp + occ + readout + cache + drift + pen * (c_vec ** 2).mean()
    loss.backward()
    opt.step()

# Stage 2: Exact jacrev + pinv Newton projection onto the 60 conservation constraints
b_cur = b_param.detach().clamp(-4.8, 4.8)
def c_fn(x):
    return eval_all(x)[4]
for _ in range(4):
    J = torch.func.jacrev(c_fn)(b_cur).flatten(1)
    J[:, b_cur.abs().flatten() >= 4.99] = 0.0
    pinv = torch.linalg.pinv(J, rtol=1e-9)
    for _it in range(8):
        r = c_fn(b_cur)
        if float(r.abs().max().item()) < 1e-9:
            break
        delta = (pinv @ r).view_as(b_cur)
        cand = (b_cur - delta).clamp(-5.0, 5.0)
        if float(c_fn(cand).norm().item()) >= float(r.norm().item()):
            break
        b_cur = cand

return (ids, b_cur.detach().clamp(-5.0, 5.0))
'''

pristine_layers = (ENV_DIR / "layers.py").read_text(encoding="utf-8")
b_idx = pristine_layers.index(BEGIN_MARKER) + len(BEGIN_MARKER)
e_idx = pristine_layers.index(END_MARKER)
indented = "\n".join(("        " + line if line.strip() else "") for line in CTRL4C_BODY.strip("\n").splitlines())
layers_content = pristine_layers[:b_idx] + indented + "\n" + pristine_layers[e_idx:]

out_dir = CTRL_DIR / "ctrl4c_strong_adam_newton"
ws_dir = out_dir / "ws"
logs_dir = out_dir / "logs"
if out_dir.exists():
    shutil.rmtree(out_dir)
ws_dir.mkdir(parents=True)
logs_dir.mkdir(parents=True)
for fn in ("model.py", "tokenizers.py", "smoke.py", "CONTRACT.md"):
    shutil.copy2(ENV_DIR / fn, ws_dir / fn)
(ws_dir / "layers.py").write_text(layers_content, encoding="utf-8")

cmd = [
    "docker", "run", "--rm", "--cpus=2",
    "-e", "OPENBLAS_NUM_THREADS=2",
    "-e", "OMP_NUM_THREADS=2",
    "-e", "MKL_NUM_THREADS=2",
    "-e", "TORCH_NUM_THREADS=2",
    "-v", f"{ws_dir}:/workspace",
    "-v", f"{TESTS_DIR}:/tests:ro",
    "-v", f"{logs_dir}:/logs/verifier",
    IMAGE,
    "/tests/test.sh",
]
res = subprocess.run(cmd, capture_output=True, text=True, timeout=620)
print(res.stdout)
results = json.loads((logs_dir / "results.json").read_text(encoding="utf-8"))
print("reward:", results["reward"], "counts:", results["counts"])
print("pooled:", {k: round(v, 5) for k, v in (results["summary"].get("pooled") or {}).items()})
print("worst: ", {k: round(v, 5) for k, v in (results["summary"].get("worst") or {}).items()})
print("cons_max:", results["summary"].get("conservation_max"))
