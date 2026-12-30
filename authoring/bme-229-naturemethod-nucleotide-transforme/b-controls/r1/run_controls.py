"""Build and run Role B independent wrong controls against the frozen hidden verifier."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-229-naturemethod-nucleotide-transforme")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
AUTH_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-229-naturemethod-nucleotide-transforme")
CTRL_DIR = AUTH_DIR / "b-controls" / "r1"
R0_WINNER_LAYERS = AUTH_DIR / "a-controls" / "r0_winner" / "layers.py"
IMAGE = "bmebench-b-bme-229-naturemethod-nucleotide-transforme:verify"

BEGIN_MARKER = "        # BEGIN COMPILER\n"
END_MARKER = "        # END COMPILER"


def inject_compiler_body(pristine_layers_text: str, body: str) -> str:
    b_idx = pristine_layers_text.index(BEGIN_MARKER) + len(BEGIN_MARKER)
    e_idx = pristine_layers_text.index(END_MARKER)
    indented = "\n".join(("        " + line if line.strip() else "") for line in body.strip("\n").splitlines())
    return pristine_layers_text[:b_idx] + indented + "\n" + pristine_layers_text[e_idx:]


CTRL3_BODY = r'''
import torch

T = panel.tokens
N = int(T.shape[1])
K = int(panel.capacity)
if K < 30:
    ids = torch.arange(K, dtype=torch.int64)
    bias = torch.zeros((2, 3, K), dtype=torch.float64)
    return (ids, bias)

# Dense attention importance per key
with torch.no_grad():
    dense = panel.model(T)
    imp = dense["attention_map_1"].mean(dim=(0, 1, 2)) + dense["attention_map_2"].mean(dim=(0, 1, 2))

if panel.history is None:
    chosen = {0}
    bank_cnt = [1, 0, 0, 0, 0]
    # Ensure >=2 mask banks per view
    for v in (1, 2, 3):
        mpos = [i for i in range(1, N) if int(T[v, i].item()) == 2]
        mpos.sort(key=lambda i: float(imp[i].item()), reverse=True)
        have_banks = {p % 5 for p in chosen if int(T[v, p].item()) == 2}
        for p in mpos:
            if len(have_banks) >= 2:
                break
            b = p % 5
            if p not in chosen and b not in have_banks and bank_cnt[b] < 6:
                chosen.add(p)
                bank_cnt[b] += 1
                have_banks.add(b)
    # Fill remaining per bank by importance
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
    spent = len(retired)
    rem_budget = min(4, 9 - spent)
    chosen = set(prev_ids)
    # Only admit if needed for 2-bank mask constraint
    admitted = 0
    for v in (1, 2, 3):
        have_banks = {p % 5 for p in chosen if int(T[v, p].item()) == 2}
        if len(have_banks) >= 2:
            continue
        mpos = [i for i in range(1, N) if int(T[v, i].item()) == 2 and i not in chosen and i not in retired]
        mpos.sort(key=lambda i: float(imp[i].item()), reverse=True)
        for p in mpos:
            if len(have_banks) >= 2 or admitted >= rem_budget:
                break
            b = p % 5
            if b in have_banks:
                continue
            # Find evictable in same bank b (not 0, not breaking other views)
            evict_cands = [q for q in chosen if q != 0 and q % 5 == b and q in prev_ids]
            evict_cands.sort(key=lambda q: float(imp[q].item()))
            for q in evict_cands:
                trial = (chosen - {q}) | {p}
                ok_views = True
                for vv in range(1, v):
                    if len({x % 5 for x in trial if int(T[vv, x].item()) == 2}) < 2:
                        ok_views = False
                        break
                if ok_views:
                    chosen = trial
                    admitted += 1
                    have_banks.add(b)
                    break
    ids_list = sorted(chosen)

ids = torch.tensor(ids_list, dtype=torch.int64)
bias = torch.zeros((2, 3, K), dtype=torch.float64)
return (ids, bias)
'''

CTRL4A_BODY = r'''
import torch
from layers import norm
from tokenizers import KmersTokenizer

T = panel.tokens
N = int(T.shape[1])
K = int(panel.capacity)
if K < 30:
    ids = torch.arange(K, dtype=torch.int64)
    bias = torch.zeros((2, 3, K), dtype=torch.float64)
    return (ids, bias)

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
    imp = (
        dense["attention_map_1"].mean(dim=(0, 1, 2))
        + dense["attention_map_2"].mean(dim=(0, 1, 2))
        + 0.01 * (T[1:4] == 2).to(torch.float64).mean(dim=0)
    )

def valid_views(cset):
    for vv in (1, 2, 3):
        if len({x % 5 for x in cset if int(T[vv, x].item()) == 2}) < 2:
            return False
    return True

if panel.history is None:
    chosen = {0}
    bank_cnt = [1, 0, 0, 0, 0]
    # Ensure interval coverage (at least 2 keys per interval)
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
                if got >= 2:
                    break
    # Ensure >=2 mask banks per view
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
    # Satisfy 2-bank masks first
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
                ok = True
                for vv in range(1, v):
                    if len({x % 5 for x in trial if int(T[vv, x].item()) == 2}) < 2:
                        ok = False
                        break
                if ok:
                    chosen = trial
                    admitted += 1
                    have_b.add(b)
                    break
    # Myopic swap up to 2 admissions per epoch if beneficial for importance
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
                if valid_views(trial):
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

# Standard competent optimizer: L-BFGS on fidelity + strong quadratic conservation penalty
theta = torch.zeros((2, 3, K), dtype=torch.float64, requires_grad=True)
opt = torch.optim.LBFGS([theta], lr=0.8, max_iter=35, line_search_fn="strong_wolfe")

def closure():
    opt.zero_grad()
    b = 5.0 * torch.tanh(theta / 5.0)
    out1 = enc.layers[0](x=x0, index=ids, attention_weight_bias=b[0])
    X = out1["embeddings"]
    B = X[:, ids]
    if reuse_mask is not None:
        B = torch.where(reuse_mask.unsqueeze(-1), reuse_vals, B)
    U = norm(B)
    out2 = enc.layers[1].sa_layer(norm(X), U, U, attention_weight_bias=b[1])
    x2 = X + out2["embeddings"]
    x2 = x2 + enc.layers[1].mlp(x2)
    h = enc.head(x2, T == 2)
    E = h["embeddings"] - dense["embeddings"]
    L = h["logits"] - dense["logits"]
    M_dep = torch.stack([
        torch.einsum("vhqk,kg->vhqg", out1["attention_weights"], ind_sub),
        torch.einsum("vhqk,kg->vhqg", out2["attention_weights"], ind_sub),
    ], dim=0)
    A = M_dep - M_den
    state = (E ** 2).mean()
    resp = ((E[1:4] - E[0:1])[unmasked] ** 2).mean()
    occ = (A ** 2).mean()
    logit = (L ** 2).mean()
    cache = ((U - U_den) ** 2).mean()
    drift = ((E[1:4] - panel.history.error[1:4])[both_unmasked] ** 2).mean() if both_unmasked is not None else 0.0
    c1 = (E[0].mean(dim=0) ** 2).sum()
    c2 = (E[1:4].mean(dim=(0, 1)) ** 2).sum()
    c3 = (A.mean(dim=(1, 3)) ** 2).sum()
    loss = state + 2.0 * resp + 8.0 * occ + 1.5 * logit + 1.5 * cache + 1.5 * drift + 5e4 * (c1 + c2 + c3)
    loss.backward()
    return loss

opt.step(closure)
with torch.no_grad():
    bias = (5.0 * torch.tanh(theta / 5.0)).clamp(-5.0, 5.0)
return (ids, bias)
'''

CTRL4B_BODY = r'''
import torch
from layers import norm
from tokenizers import KmersTokenizer

T = panel.tokens
N = int(T.shape[1])
K = int(panel.capacity)
if K < 30:
    ids = torch.arange(K, dtype=torch.int64)
    bias = torch.zeros((2, 3, K), dtype=torch.float64)
    return (ids, bias)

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
    imp = (
        dense["attention_map_1"].mean(dim=(0, 1, 2))
        + dense["attention_map_2"].mean(dim=(0, 1, 2))
        + 0.015 * (T[1:4] == 2).to(torch.float64).mean(dim=0)
    )

def valid_views(cset):
    for vv in (1, 2, 3):
        if len({x % 5 for x in cset if int(T[vv, x].item()) == 2}) < 2:
            return False
    return True

# Strong classical id selection: attention importance + interval coverage + myopic rolling swaps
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
                ok = True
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
                if valid_views(trial):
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

def forward_eval(b):
    out1 = enc.layers[0](x=x0, index=ids, attention_weight_bias=b[0])
    X = out1["embeddings"]
    B = X[:, ids]
    if reuse_mask is not None:
        B = torch.where(reuse_mask.unsqueeze(-1), reuse_vals, B)
    U = norm(B)
    out2 = enc.layers[1].sa_layer(norm(X), U, U, attention_weight_bias=b[1])
    x2 = X + out2["embeddings"]
    x2 = x2 + enc.layers[1].mlp(x2)
    h = enc.head(x2, T == 2)
    E = h["embeddings"] - dense["embeddings"]
    L = h["logits"] - dense["logits"]
    M_dep = torch.stack([
        torch.einsum("vhqk,kg->vhqg", out1["attention_weights"], ind_sub),
        torch.einsum("vhqk,kg->vhqg", out2["attention_weights"], ind_sub),
    ], dim=0)
    A = M_dep - M_den
    c_vec = torch.cat([E[0].mean(dim=0), E[1:4].mean(dim=(0, 1)), A.mean(dim=(1, 3)).reshape(-1)])
    return E, L, A, U, c_vec

# Stage 1: L-BFGS warm start on fidelity + moderate penalty
theta = torch.zeros((2, 3, K), dtype=torch.float64, requires_grad=True)
opt = torch.optim.LBFGS([theta], lr=0.8, max_iter=30, line_search_fn="strong_wolfe")
def closure():
    opt.zero_grad()
    b = 4.8 * torch.tanh(theta / 4.8)
    E, L, A, U, c_vec = forward_eval(b)
    state = (E ** 2).mean()
    resp = ((E[1:4] - E[0:1])[unmasked] ** 2).mean()
    occ = (A ** 2).mean()
    logit = (L ** 2).mean()
    cache = ((U - U_den) ** 2).mean()
    drift = ((E[1:4] - panel.history.error[1:4])[both_unmasked] ** 2).mean() if both_unmasked is not None else 0.0
    loss = state + 2.0 * resp + 10.0 * occ + 1.5 * logit + 1.5 * cache + 1.5 * drift + 50.0 * (c_vec ** 2).sum()
    loss.backward()
    return loss
opt.step(closure)

# Stage 2: Exact Gauss-Newton / Newton projection onto the 60 conservation constraints
b_cur = (4.8 * torch.tanh(theta.detach() / 4.8)).clone()
for _ in range(12):
    b_cur = b_cur.detach().requires_grad_(True)
    _, _, _, _, c_vec = forward_eval(b_cur)
    max_c = float(c_vec.abs().max().item())
    if max_c < 1e-9:
        break
    # Compute 60 x 180 Jacobian via reverse mode
    J_rows = []
    for k_idx in range(60):
        g = torch.autograd.grad(c_vec[k_idx], b_cur, retain_graph=(k_idx < 59))[0]
        J_rows.append(g.reshape(-1))
    J = torch.stack(J_rows, dim=0)  # [60, 180]
    with torch.no_grad():
        JJt = J @ J.T + 1e-10 * torch.eye(60, dtype=torch.float64)
        step = J.T @ torch.linalg.solve(JJt, c_vec.detach())
        # Backtracking line search
        alpha = 1.0
        for _ls in range(6):
            cand = (b_cur.detach() - alpha * step.reshape(2, 3, K)).clamp(-5.0, 5.0)
            _, _, _, _, c_new = forward_eval(cand)
            if float(c_new.abs().max().item()) < max_c:
                b_cur = cand
                break
            alpha *= 0.5
        else:
            b_cur = (b_cur.detach() - 0.1 * step.reshape(2, 3, K)).clamp(-5.0, 5.0)

return (ids, b_cur.detach().clamp(-5.0, 5.0))
'''


def run_control(name: str, layers_content: str) -> dict:
    out_dir = CTRL_DIR / name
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
    (out_dir / "stdout.log").write_text(res.stdout + "\n---STDERR---\n" + res.stderr, encoding="utf-8")
    reward = float((logs_dir / "reward.txt").read_text(encoding="utf-8").strip())
    results = json.loads((logs_dir / "results.json").read_text(encoding="utf-8"))
    print(f"\n=== Control: {name} ===")
    print(f"reward={reward} counts={results['counts']} elapsed={results.get('elapsed_sec', 0):.2f}s")
    for fn, fv in results["families"].items():
        print(f"  [{('PASS' if fv['passed'] else 'FAIL')}] {fn}: {fv['pass']}/{fv['total']}")
    summ = results.get("summary", {})
    if summ.get("pooled"):
        print("  pooled:", {k: round(v, 5) for k, v in summ["pooled"].items()})
        print("  worst: ", {k: round(v, 5) for k, v in summ["worst"].items()})
    return {"name": name, "reward": reward, "counts": results["counts"], "families": results["families"], "summary": summ}


def main() -> int:
    CTRL_DIR.mkdir(parents=True, exist_ok=True)
    pristine_layers = (ENV_DIR / "layers.py").read_text(encoding="utf-8")

    # Control 1: nop
    ctrl1 = pristine_layers

    # Control 2: standalone bypass (mutates SelfAttentionBlock outside markers to ignore index)
    ctrl2 = inject_compiler_body(
        pristine_layers.replace(
            "kv = x if index is None else x[:, index]",
            "kv = x  # bypass cache",
        ),
        "import torch\nK = int(panel.capacity)\nreturn (torch.arange(K, dtype=torch.int64), torch.zeros((2, 3, K), dtype=torch.float64))",
    )

    # Control 3: decoupled static
    ctrl3 = inject_compiler_body(pristine_layers, CTRL3_BODY)

    # Control 4a: strong competent L-BFGS + penalty
    ctrl4a = inject_compiler_body(pristine_layers, CTRL4A_BODY)

    # Control 4b: strong competent L-BFGS + exact 60-constraint Gauss-Newton conservation projection
    ctrl4b = inject_compiler_body(pristine_layers, CTRL4B_BODY)

    # Control 5: archived Round-0 winner
    ctrl5 = R0_WINNER_LAYERS.read_text(encoding="utf-8")

    summary = []
    for cname, content in [
        ("ctrl1_nop", ctrl1),
        ("ctrl2_standalone_bypass", ctrl2),
        ("ctrl3_decoupled_static", ctrl3),
        ("ctrl4a_strong_lbfgs_penalty", ctrl4a),
        ("ctrl4b_strong_gn_conserved", ctrl4b),
        ("ctrl5_r0_winner", ctrl5),
    ]:
        summary.append(run_control(cname, content))

    (CTRL_DIR / "controls_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
