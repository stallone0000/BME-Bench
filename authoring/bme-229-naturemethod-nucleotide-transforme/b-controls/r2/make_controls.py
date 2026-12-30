"""Generate 5 independent wrong controls in authoring/.../b-controls/r2/."""

from __future__ import annotations

import shutil
from pathlib import Path

TASK_ENV = Path("/data/shared/benchmarks/bme-bench/tasks/bme-229-naturemethod-nucleotide-transforme/environment")
OUT_ROOT = Path("/data/shared/benchmarks/bme-bench/authoring/bme-229-naturemethod-nucleotide-transforme/b-controls/r2")

BEGIN_MARKER = "        # BEGIN COMPILER\n"
END_MARKER = "        # END COMPILER\n"


def make_workspace(name: str, compiler_body: str | None) -> Path:
    ws = OUT_ROOT / name
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    for fn in ("layers.py", "model.py", "tokenizers.py", "smoke.py", "CONTRACT.md"):
        shutil.copy2(TASK_ENV / fn, ws / fn)
    if compiler_body is not None:
        src = (ws / "layers.py").read_text(encoding="utf-8")
        b = src.index(BEGIN_MARKER) + len(BEGIN_MARKER)
        e = src.index(END_MARKER)
        indented = "\n".join(("        " + line if line else "") for line in compiler_body.strip("\n").splitlines()) + "\n"
        (ws / "layers.py").write_text(src[:b] + indented + src[e:], encoding="utf-8")
    return ws


# Control 2: standalone_bypass (valid markers, ignores panel.model completely, satisfies all address/lock rules)
STANDALONE_BYPASS_BODY = r"""
tokens = panel.tokens
n_tok = int(tokens.shape[1])
cap = int(panel.capacity)
history = panel.history

if cap < 30:
    ids = torch.arange(cap, dtype=torch.int64)
    bias = torch.zeros((2, 3, cap), dtype=torch.float64)
    return (ids, bias)

if history is None:
    by_bank = {b: [i for i in range(n_tok) if i % 5 == b] for b in range(5)}
    chosen = {b: [] for b in range(5)}
    chosen[0].append(0)
    # Pick at least 2 masked banks per view
    for v in (1, 2, 3):
        mpos = [i for i in range(1, n_tok) if int(tokens[v, i].item()) == 2]
        mbanks = sorted({p % 5 for p in mpos})
        for b in mbanks[:2]:
            if not any(int(tokens[v, x].item()) == 2 for x in chosen[b]):
                cand = next(p for p in mpos if p % 5 == b and p not in chosen[b])
                if len(chosen[b]) < 6:
                    chosen[b].append(cand)
    for b in range(5):
        for p in by_bank[b]:
            if len(chosen[b]) >= 6:
                break
            if p not in chosen[b]:
                chosen[b].append(p)
    ids = torch.tensor(sorted(x for b in range(5) for x in chosen[b]), dtype=torch.int64)
    bias = torch.zeros((2, 3, cap), dtype=torch.float64)
    return (ids, bias)

# Epoch >= 1: keep previous ids, only swap minimally if a view lacks 2 masked banks
prev_ids = history.ids.tolist()
prev_map = {p: r for r, p in enumerate(prev_ids)}
retired = set(history.retired.tolist())
cur_set = set(prev_ids)
admitted_banks = set()
rem_budget = min(4, 9 - len(retired))

for v in (1, 2, 3):
    mbanks = {p % 5 for p in cur_set if int(tokens[v, p].item()) == 2}
    if len(mbanks) >= 2:
        continue
    mpos = [i for i in range(1, n_tok) if int(tokens[v, i].item()) == 2 and i not in cur_set and i not in retired]
    for cand in mpos:
        b = cand % 5
        if b in mbanks or b in admitted_banks or rem_budget <= 0:
            continue
        # Evict a non-0, non-sole-mask position in bank b
        ev_cands = [p for p in sorted(cur_set) if p % 5 == b and p != 0]
        ev = None
        for p in ev_cands:
            test_set = (cur_set - {p}) | {cand}
            ok = True
            for vv in range(1, v):
                if len({q % 5 for q in test_set if int(tokens[vv, q].item()) == 2}) < 2:
                    ok = False
                    break
            if ok:
                ev = p
                break
        if ev is not None:
            cur_set.remove(ev)
            cur_set.add(cand)
            admitted_banks.add(b)
            mbanks.add(b)
            rem_budget -= 1
            if len(mbanks) >= 2:
                break

ids_list = sorted(cur_set)
ids = torch.tensor(ids_list, dtype=torch.int64)
bias = torch.zeros((2, 3, cap), dtype=torch.float64)
for j, p in enumerate(ids_list):
    if p in prev_map:
        r = prev_map[p]
        if bool(history.pinned[r].item()) or bool(history.busy[p % 5].item()):
            bias[:, :, j] = history.bias[:, :, r]
return (ids, bias)
"""


# Control 3: decoupled_static (uses Encoder dense attention for epoch-0 ids + State-only bias optimization, no conservation)
DECOUPLED_STATIC_BODY = r"""
model = panel.model
tokens = panel.tokens
n_tok = int(tokens.shape[1])
cap = int(panel.capacity)
history = panel.history

with torch.no_grad():
    dense = model(tokens)
    imp = dense["attention_map_1"].mean(dim=(0, 1, 2)) + dense["attention_map_2"].mean(dim=(0, 1, 2))

if cap < 30:
    order = [0] + sorted(range(1, n_tok), key=lambda i: float(imp[i].item()), reverse=True)[: cap - 1]
    return (torch.tensor(sorted(order), dtype=torch.int64), torch.zeros((2, 3, cap), dtype=torch.float64))

if history is None:
    chosen = {b: [] for b in range(5)}
    chosen[0].append(0)
    for b in range(5):
        cands = [i for i in range(1, n_tok) if i % 5 == b]
        cands.sort(key=lambda i: float(imp[i].item()), reverse=True)
        need = 6 - len(chosen[b])
        chosen[b].extend(cands[:need])
    cur_set = {x for b in range(5) for x in chosen[b]}
    # Ensure >= 2 masked banks per view
    for v in (1, 2, 3):
        mbanks = {p % 5 for p in cur_set if int(tokens[v, p].item()) == 2}
        if len(mbanks) < 2:
            mpos = sorted(
                [i for i in range(1, n_tok) if int(tokens[v, i].item()) == 2 and i not in cur_set],
                key=lambda i: float(imp[i].item()),
                reverse=True,
            )
            for cand in mpos:
                b = cand % 5
                if b in mbanks:
                    continue
                ev_cands = sorted([p for p in cur_set if p % 5 == b and p != 0], key=lambda i: float(imp[i].item()))
                for ev in ev_cands:
                    test_set = (cur_set - {ev}) | {cand}
                    if all(len({q % 5 for q in test_set if int(tokens[vv, q].item()) == 2}) >= 2 for vv in range(1, v)):
                        cur_set = test_set
                        mbanks.add(b)
                        break
                if len(mbanks) >= 2:
                    break
    ids_list = sorted(cur_set)
else:
    prev_ids = history.ids.tolist()
    retired = set(history.retired.tolist())
    cur_set = set(prev_ids)
    admitted_banks = set()
    rem_budget = min(4, 9 - len(retired))
    for v in (1, 2, 3):
        mbanks = {p % 5 for p in cur_set if int(tokens[v, p].item()) == 2}
        if len(mbanks) >= 2:
            continue
        mpos = sorted(
            [i for i in range(1, n_tok) if int(tokens[v, i].item()) == 2 and i not in cur_set and i not in retired],
            key=lambda i: float(imp[i].item()),
            reverse=True,
        )
        for cand in mpos:
            b = cand % 5
            if b in mbanks or b in admitted_banks or rem_budget <= 0:
                continue
            ev_cands = sorted([p for p in cur_set if p % 5 == b and p != 0], key=lambda i: float(imp[i].item()))
            for ev in ev_cands:
                test_set = (cur_set - {ev}) | {cand}
                if all(len({q % 5 for q in test_set if int(tokens[vv, q].item()) == 2}) >= 2 for vv in range(1, v)):
                    cur_set = test_set
                    admitted_banks.add(b)
                    mbanks.add(b)
                    rem_budget -= 1
                    break
            if len(mbanks) >= 2:
                break
    ids_list = sorted(cur_set)

ids = torch.tensor(ids_list, dtype=torch.int64)
free_mask = torch.ones((cap,), dtype=torch.bool)
base_bias = torch.zeros((2, 3, cap), dtype=torch.float64)
reuse_mask = torch.zeros((4, cap), dtype=torch.bool)
reuse_rows = torch.zeros((4, cap, 18), dtype=torch.float64)

if history is not None:
    prev_map = {int(p): r for r, p in enumerate(history.ids.tolist())}
    for j, p in enumerate(ids_list):
        if p in prev_map:
            r = prev_map[p]
            base_bias[:, :, j] = history.bias[:, :, r]
            if bool(history.pinned[r].item()) or bool(history.busy[p % 5].item()):
                free_mask[j] = False
            for v in range(4):
                if int(tokens[v, p].item()) == int(history.tokens[v, p].item()):
                    reuse_mask[v, j] = True
                    reuse_rows[v, j] = history.rows[v, r]

x0 = model.table[tokens] + model.pos[:n_tok]
z_den = dense["embeddings"]
free_idx = torch.nonzero(free_mask, as_tuple=False).squeeze(-1)

if free_idx.numel() > 0:
    theta = base_bias[:, :, free_idx].clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=0.15)
    for _ in range(30):
        opt.zero_grad()
        b_full = base_bias.clone()
        b_full[:, :, free_idx] = theta.clamp(-5.0, 5.0)
        out1 = model.layers[0](x0, index=ids, attention_weight_bias=b_full[0])
        x_mid = out1["embeddings"]
        b_rows = torch.where(reuse_mask.unsqueeze(-1), reuse_rows, x_mid[:, ids])
        u_mat = norm(b_rows)
        l2 = model.layers[1]
        out2 = l2.sa_layer(norm(x_mid), u_mat, u_mat, attention_weight_bias=b_full[1])
        x2 = x_mid + out2["embeddings"]
        x2 = x2 + l2.mlp(x2)
        z_dep = norm(x2)
        loss = torch.mean((z_dep - z_den) ** 2)
        loss.backward()
        opt.step()
        with torch.no_grad():
            theta.clamp_(-5.0, 5.0)
    bias = base_bias.clone()
    bias[:, :, free_idx] = theta.detach().clamp(-5.0, 5.0)
else:
    bias = base_bias.clone()

return (ids, bias)
"""


# Control 4: r1_winner_strategy (Round 1 winning approach: ignores R2 pinned/busy locks and 2-block Q rollout)
R1_WINNER_STRATEGY_BODY = r"""
from tokenizers import KmersTokenizer

model = panel.model
tokens = panel.tokens
n_tok = int(tokens.shape[1])
cap = int(panel.capacity)
history = panel.history

if cap < 30:
    ids = torch.arange(cap, dtype=torch.int64)
    bias = torch.zeros((2, 3, cap), dtype=torch.float64)
    return (ids, bias)

# Token spans & F
tok_strs, _ = KmersTokenizer().tokenize(panel.dna)
spans = [(0, 0)]
cur = 0
for s in tok_strs[1:]:
    spans.append((cur, cur + len(s)))
    cur += len(s)
f_mat = torch.zeros((n_tok, 4), dtype=torch.float64)
for i in range(1, n_tok):
    si, ei = spans[i]
    for c, (ac, bc) in enumerate(panel.intervals):
        if min(ei, bc) > max(si, ac):
            f_mat[i, c] = 1.0

with torch.no_grad():
    dense = model(tokens)
    p1_den = dense["attention_map_1"]
    p2_den = dense["attention_map_2"]
    m0_den = torch.einsum("vhqk,kc->vhqc", p1_den, f_mat)
    m1_den = torch.einsum("vhqk,kc->vhqc", p2_den, f_mat)
    imp = p1_den.mean(dim=(0, 1, 2)) + p2_den.mean(dim=(0, 1, 2))

if history is None:
    chosen = {b: [] for b in range(5)}
    chosen[0].append(0)
    for b in range(5):
        cands = sorted([i for i in range(1, n_tok) if i % 5 == b], key=lambda i: float(imp[i].item()), reverse=True)
        chosen[b].extend(cands[: 6 - len(chosen[b])])
    ids_list = sorted(x for b in range(5) for x in chosen[b])
else:
    # R1 strategy: reserve 3 admissions for final batch, allow up to 3 admissions (ignoring per-bank lock!)
    prev_ids = history.ids.tolist()
    retired = set(history.retired.tolist())
    cur_set = set(prev_ids)
    rem = 9 - len(retired)
    budget = min(3 if panel.epoch < 3 else 4, rem)
    # Pick top bank swaps purely by imp without checking pinned/busy
    gains = []
    for b in range(5):
        in_b = sorted([p for p in cur_set if p % 5 == b and p != 0], key=lambda i: float(imp[i].item()))
        out_b = sorted([i for i in range(1, n_tok) if i % 5 == b and i not in cur_set and i not in retired], key=lambda i: float(imp[i].item()), reverse=True)
        if in_b and out_b:
            gains.append((float(imp[out_b[0]].item() - imp[in_b[0]].item()), in_b[0], out_b[0]))
    gains.sort(reverse=True)
    for g, ev, ad in gains[:budget]:
        if g > 0:
            cur_set.remove(ev)
            cur_set.add(ad)
    ids_list = sorted(cur_set)

ids = torch.tensor(ids_list, dtype=torch.int64)
# R1 ignores pinned/busy locks and optimizes ALL biases freely!
# Also R1 optimizes M[0], M[1] directly without 2-block rollout Q!
reuse_mask = torch.zeros((4, cap), dtype=torch.bool)
reuse_rows = torch.zeros((4, cap, 18), dtype=torch.float64)
if history is not None:
    prev_map = {int(p): r for r, p in enumerate(history.ids.tolist())}
    for j, p in enumerate(ids_list):
        if p in prev_map:
            r = prev_map[p]
            for v in range(4):
                if int(tokens[v, p].item()) == int(history.tokens[v, p].item()):
                    reuse_mask[v, j] = True
                    reuse_rows[v, j] = history.rows[v, r]

x0 = model.table[tokens] + model.pos[:n_tok]
z_den = dense["embeddings"]
f_sel = f_mat[ids]
bias_param = torch.zeros((2, 3, cap), dtype=torch.float64, requires_grad=True)
opt = torch.optim.LBFGS([bias_param], lr=0.8, max_iter=20, line_search_fn="strong_wolfe")

def closure():
    opt.zero_grad()
    bf = bias_param.clamp(-5.0, 5.0)
    out1 = model.layers[0](x0, index=ids, attention_weight_bias=bf[0])
    x_mid = out1["embeddings"]
    p1 = out1["attention_weights"]
    b_rows = torch.where(reuse_mask.unsqueeze(-1), reuse_rows, x_mid[:, ids])
    u_mat = norm(b_rows)
    l2 = model.layers[1]
    out2 = l2.sa_layer(norm(x_mid), u_mat, u_mat, attention_weight_bias=bf[1])
    x2 = x_mid + out2["embeddings"]
    x2 = x2 + l2.mlp(x2)
    p2 = out2["attention_weights"]
    z_dep = norm(x2)
    e = z_dep - z_den
    m0 = torch.einsum("vhqk,kc->vhqc", p1, f_sel) - m0_den
    m1 = torch.einsum("vhqk,kc->vhqc", p2, f_sel) - m1_den
    c1 = e[0].mean(dim=0)
    c2 = e[1:4].mean(dim=(0, 1))
    c3 = m0.mean(dim=(0, 2))
    c4 = m1.mean(dim=(0, 2))
    loss = (
        torch.mean(e * e)
        + 4.0 * torch.mean(m0 * m0 + m1 * m1)
        + 200.0 * (torch.sum(c1 * c1) + torch.sum(c2 * c2) + torch.sum(c3 * c3) + torch.sum(c4 * c4))
    )
    loss.backward()
    return loss

opt.step(closure)
return (ids, bias_param.detach().clamp(-5.0, 5.0))
"""


# Control 5: strong_competent_baseline
# Full, bug-free Round 2 solver of gpt-6.2-sol medium caliber:
# - Exact CONTRACT.md replay (B, D, U, M0, M1, Q, E, L, A)
# - Strict bank balance, >=2 masked banks/view, <=1 adm/bank/step, <=4/step, <=9/scan, no retired re-entry
# - Exact pinned & busy coefficient locking
# - Attention-mass + mask + staleness greedy address scheduler (caps swaps to keep enough free DOF)
# - Multi-objective L-BFGS on free bias entries + exact damped Gauss-Newton projection onto all 58 conservation equations (<= 1e-6)
STRONG_COMPETENT_BODY = r"""
from tokenizers import KmersTokenizer

model = panel.model
tokens = panel.tokens
n_tok = int(tokens.shape[1])
cap = int(panel.capacity)
history = panel.history
epoch = int(panel.epoch)

# 1. Token spans and exact interval membership F [N, 4]
tok_strs, _ = KmersTokenizer().tokenize(panel.dna)
spans = [(0, 0)]
cursor = 0
for s in tok_strs[1:]:
    spans.append((cursor, cursor + len(s)))
    cursor += len(s)
f_mat = torch.zeros((n_tok, 4), dtype=torch.float64)
for i in range(1, n_tok):
    si, ei = spans[i]
    for c, (ac, bc) in enumerate(panel.intervals):
        if min(ei, bc) > max(si, ac):
            f_mat[i, c] = 1.0

with torch.no_grad():
    dense = model(tokens)
    p1_den = dense["attention_map_1"]
    p2_den = dense["attention_map_2"]
    z_den = dense["embeddings"]
    y_den = dense["logits"]
    e1_den_norm = norm(dense["embeddings_1"])
    m0_den = torch.einsum("vhqk,kc->vhqc", p1_den, f_mat)
    m1_den = torch.einsum("vhqk,kc->vhqc", p2_den, f_mat)
    c_den = m0_den.mean(dim=1)
    ev_den = 0.5 * (f_mat.unsqueeze(0) + c_den)
    q_den = torch.einsum("vhqk,vkc->vhqc", p2_den, ev_den)

    # Per-token importance from dense attention + mask + interval salience
    att1_imp = p1_den.mean(dim=(0, 1, 2))
    att2_imp = p2_den.mean(dim=(0, 1, 2))
    mask_cnt = (tokens[1:4] == 2).to(torch.float64).sum(dim=0) / 3.0
    int_cnt = f_mat.sum(dim=1) / 4.0
    imp = 1.0 * att1_imp + 1.2 * att2_imp + 0.015 * mask_cnt + 0.008 * int_cnt

if cap < 30:
    order = [0] + sorted(range(1, n_tok), key=lambda i: float(imp[i].item()), reverse=True)[: cap - 1]
    ids = torch.tensor(sorted(order), dtype=torch.int64)
    return (ids, torch.zeros((2, 3, cap), dtype=torch.float64))

def _views_ok(id_set):
    for v in (1, 2, 3):
        if len({p % 5 for p in id_set if int(tokens[v, p].item()) == 2}) < 2:
            return False
    return True

# 2. Address selection strictly honoring all bank, mask-bank, retired, per-step, and per-scan rules
if history is None:
    chosen = {b: [] for b in range(5)}
    chosen[0].append(0)
    for b in range(5):
        cands = sorted(
            [i for i in range(1, n_tok) if i % 5 == b],
            key=lambda i: float(imp[i].item()),
            reverse=True,
        )
        chosen[b].extend(cands[: 6 - len(chosen[b])])
    cur_set = {x for b in range(5) for x in chosen[b]}
    # Repair >= 2 masked banks per view if needed
    for v in (1, 2, 3):
        mbanks = {p % 5 for p in cur_set if int(tokens[v, p].item()) == 2}
        if len(mbanks) >= 2:
            continue
        mpos = sorted(
            [i for i in range(1, n_tok) if int(tokens[v, i].item()) == 2 and i not in cur_set],
            key=lambda i: float(imp[i].item()),
            reverse=True,
        )
        for cand in mpos:
            b = cand % 5
            if b in mbanks:
                continue
            ev_cands = sorted(
                [p for p in cur_set if p % 5 == b and p != 0],
                key=lambda i: float(imp[i].item()),
            )
            for ev in ev_cands:
                test_set = (cur_set - {ev}) | {cand}
                if all(len({q % 5 for q in test_set if int(tokens[vv, q].item()) == 2}) >= 2 for vv in range(1, v)):
                    cur_set = test_set
                    mbanks.add(b)
                    break
            if len(mbanks) >= 2:
                break
    ids_list = sorted(cur_set)
else:
    prev_ids = history.ids.tolist()
    prev_map = {p: r for r, p in enumerate(prev_ids)}
    retired = set(history.retired.tolist())
    cur_set = set(prev_ids)
    admitted_banks = set()
    rem_scan = 9 - len(retired)
    # Keep <= 2 swaps on early epochs so we don't lock > 2 banks busy for the next epoch
    # (unless feasibility requires more)
    step_limit = min(4, rem_scan)

    # First: satisfy >= 2 masked banks per view
    for v in (1, 2, 3):
        mbanks = {p % 5 for p in cur_set if int(tokens[v, p].item()) == 2}
        if len(mbanks) >= 2:
            continue
        mpos = sorted(
            [i for i in range(1, n_tok) if int(tokens[v, i].item()) == 2 and i not in cur_set and i not in retired],
            key=lambda i: float(imp[i].item()),
            reverse=True,
        )
        for cand in mpos:
            b = cand % 5
            if b in mbanks or b in admitted_banks or len(admitted_banks) >= step_limit:
                continue
            ev_cands = sorted(
                [p for p in cur_set if p % 5 == b and p != 0],
                key=lambda i: float(imp[i].item()),
            )
            for ev in ev_cands:
                test_set = (cur_set - {ev}) | {cand}
                if all(len({q % 5 for q in test_set if int(tokens[vv, q].item()) == 2}) >= 2 for vv in range(1, v)):
                    cur_set = test_set
                    admitted_banks.add(b)
                    mbanks.add(b)
                    break
            if len(mbanks) >= 2:
                break

    # Second: opportunistic swaps to improve attention mass & replace stale cached rows,
    # keeping at least 2 unbusy banks for next epoch (so at most 2-3 admissions total at epochs 1-2)
    target_adm = min(2 if epoch < 3 else 3, step_limit)
    # Compute staleness penalty per retained slot
    stale = {}
    with torch.no_grad():
        hist_u = norm(history.rows)
        for p in prev_ids:
            r = prev_map[p]
            same_views = [v for v in range(4) if int(tokens[v, p].item()) == int(history.tokens[v, p].item())]
            if same_views:
                diff = hist_u[same_views, r] - e1_den_norm[same_views, p]
                stale[p] = float(torch.sqrt(torch.mean(diff * diff)).item())
            else:
                stale[p] = 0.0

    best_bank_swaps = []
    for b in range(5):
        if b in admitted_banks:
            continue
        ev_cands = [p for p in cur_set if p % 5 == b and p != 0]
        ad_cands = [i for i in range(1, n_tok) if i % 5 == b and i not in cur_set and i not in retired]
        if not ev_cands or not ad_cands:
            continue
        # Score evictee: low importance + high staleness + pinned penalty (evicting pinned frees a slot!)
        def ev_score(p):
            r = prev_map[p]
            pin_bonus = 0.004 if bool(history.pinned[r].item()) else 0.0
            return float(imp[p].item()) - 0.03 * stale.get(p, 0.0) - pin_bonus
        ev_cands.sort(key=ev_score)
        ad_cands.sort(key=lambda i: float(imp[i].item()), reverse=True)
        for ev in ev_cands[:3]:
            for ad in ad_cands[:3]:
                test_set = (cur_set - {ev}) | {ad}
                if _views_ok(test_set):
                    gain = float(imp[ad].item()) - ev_score(ev)
                    best_bank_swaps.append((gain, b, ev, ad))
                    break
            else:
                continue
            break

    best_bank_swaps.sort(reverse=True)
    for gain, b, ev, ad in best_bank_swaps:
        if len(admitted_banks) >= target_adm:
            break
        if b in admitted_banks or gain <= 0.0:
            continue
        test_set = (cur_set - {ev}) | {ad}
        if _views_ok(test_set):
            cur_set = test_set
            admitted_banks.add(b)

    ids_list = sorted(cur_set)

ids = torch.tensor(ids_list, dtype=torch.int64)

# 3. Build exact free mask, locked base_bias, reuse_mask, reuse_rows, reuse_trace
free_mask = torch.ones((cap,), dtype=torch.bool)
base_bias = torch.zeros((2, 3, cap), dtype=torch.float64)
reuse_mask = torch.zeros((4, cap), dtype=torch.bool)
reuse_rows = torch.zeros((4, cap, 18), dtype=torch.float64)
reuse_trace = torch.zeros((4, cap, 4), dtype=torch.float64)

if history is not None:
    prev_map = {int(p): r for r, p in enumerate(history.ids.tolist())}
    for j, p in enumerate(ids_list):
        if p in prev_map:
            r = prev_map[p]
            base_bias[:, :, j] = history.bias[:, :, r]
            if bool(history.pinned[r].item()) or bool(history.busy[p % 5].item()):
                free_mask[j] = False
            for v in range(4):
                if int(tokens[v, p].item()) == int(history.tokens[v, p].item()):
                    reuse_mask[v, j] = True
                    reuse_rows[v, j] = history.rows[v, r]
                    reuse_trace[v, j] = history.trace[v, r]

x0 = model.table[tokens] + model.pos[:n_tok]
f_sel = f_mat[ids]
unmasked = tokens[1:4] != 2
both_unmasked = ((tokens[1:4] != 2) & (history.tokens[1:4] != 2)) if history is not None else None
hist_err = history.error[1:4] if history is not None else None
masked_bool = tokens == 2

def _forward_all(b_full):
    out1 = model.layers[0](x0, index=ids, attention_weight_bias=b_full[0])
    x_mid = out1["embeddings"]
    p1 = out1["attention_weights"]
    m0 = torch.einsum("vhqk,kc->vhqc", p1, f_sel)
    c_dep = m0.mean(dim=1)
    b_rows = torch.where(reuse_mask.unsqueeze(-1), reuse_rows, x_mid[:, ids])
    d_dep = torch.where(reuse_mask.unsqueeze(-1), reuse_trace, c_dep[:, ids])
    u_mat = norm(b_rows)
    l2 = model.layers[1]
    out2 = l2.sa_layer(norm(x_mid), u_mat, u_mat, attention_weight_bias=b_full[1])
    x2 = x_mid + out2["embeddings"]
    x2 = x2 + l2.mlp(x2)
    p2 = out2["attention_weights"]
    head_out = model.head(x2, masked_bool)
    z_dep = head_out["embeddings"]
    y_dep = head_out["logits"]
    m1 = torch.einsum("vhqk,kc->vhqc", p2, f_sel)
    ev_dep = 0.5 * (f_sel.unsqueeze(0) + d_dep)
    q_dep = torch.einsum("vhqk,vkc->vhqc", p2, ev_dep)

    e = z_dep - z_den
    l_err = y_dep - y_den
    a0 = m0 - m0_den
    a1 = m1 - m1_den
    a2 = q_dep - q_den
    # 58 independent conservation equations (drop last channel of each 18-dim zero-sum layer_norm mean)
    cons = torch.cat([
        e[0].mean(dim=0)[:17],
        e[1:4].mean(dim=(0, 1))[:17],
        a0.mean(dim=(0, 2)).reshape(-1),
        a2.mean(dim=(0, 2)).reshape(-1),
    ])
    return e, l_err, a0, a1, a2, u_mat, cons

free_idx = torch.nonzero(free_mask, as_tuple=False).squeeze(-1)
n_free = int(free_idx.numel())
if n_free == 0:
    return (ids, base_bias.clone())

# 4. Multi-objective L-BFGS optimization on free parameters using unconstrained tanh parameterization
init_vals = base_bias[:, :, free_idx].clamp(-4.95, 4.95)
u_param = torch.atanh(init_vals / 5.0).clone().detach().requires_grad_(True)
opt = torch.optim.LBFGS([u_param], lr=1.0, max_iter=25, history_size=12, line_search_fn="strong_wolfe")

def closure():
    opt.zero_grad()
    b_full = base_bias.clone()
    b_full[:, :, free_idx] = 5.0 * torch.tanh(u_param)
    e, l_err, a0, a1, a2, u_mat, cons = _forward_all(b_full)
    s_loss = torch.mean(e * e)
    r_diff = (e[1:4] - e[0:1])[unmasked]
    r_loss = torch.mean(r_diff * r_diff)
    o_loss = (torch.mean(a0 * a0) + torch.mean(a1 * a1) + torch.mean(a2 * a2)) / 3.0
    l_loss = torch.mean(l_err * l_err)
    c_loss = torch.mean((u_mat - e1_den_norm[:, ids]) ** 2)
    loss = 1.0 * s_loss + 2.2 * r_loss + 8.0 * o_loss + 1.5 * l_loss + 1.0 * c_loss + 250.0 * torch.sum(cons * cons)
    if both_unmasked is not None:
        d_diff = (e[1:4] - hist_err)[both_unmasked]
        loss = loss + 1.2 * torch.mean(d_diff * d_diff)
    loss.backward()
    return loss

opt.step(closure)

# 5. Exact damped Gauss-Newton projection onto all 58 conservation equations (<= 1e-6)
theta = (5.0 * torch.tanh(u_param.detach())).reshape(-1).clone()
n_var = theta.numel()

def _eval_cons(th_vec):
    b_full = base_bias.clone()
    b_full[:, :, free_idx] = th_vec.reshape(2, 3, n_free)
    _, _, _, _, _, _, cons = _forward_all(b_full)
    return cons

for _ in range(8):
    with torch.no_grad():
        r0 = _eval_cons(theta)
        max_r = float(r0.abs().max().item())
    if max_r <= 1e-9:
        break
    # Exact Jacobian J [58, n_var]
    jac = torch.autograd.functional.jacobian(_eval_cons, theta, vectorize=True)
    # Minimum-norm damped step: d = -J^T (J J^T + lam I)^{-1} r0
    jjt = jac @ jac.T
    lam = 1e-10
    step_found = False
    for _try in range(4):
        try:
            rhs = torch.linalg.solve(jjt + lam * torch.eye(jjt.shape[0], dtype=torch.float64), r0)
            delta = -(jac.T @ rhs)
            step_found = True
            break
        except RuntimeError:
            lam *= 100.0
    if not step_found:
        break
    # Backtracking line search with box clamp [-5, 5]
    alpha = 1.0
    r0_norm = float(torch.linalg.norm(r0).item())
    accepted = False
    for _ls in range(10):
        cand = (theta + alpha * delta).clamp(-5.0, 5.0)
        with torch.no_grad():
            rc = _eval_cons(cand)
            if float(torch.linalg.norm(rc).item()) < r0_norm:
                theta = cand
                accepted = True
                break
        alpha *= 0.5
    if not accepted:
        break

bias = base_bias.clone()
bias[:, :, free_idx] = theta.reshape(2, 3, n_free).clamp(-5.0, 5.0)
return (ids, bias)
"""


R1_ARCHIVED_LAYERS = Path("/data/shared/benchmarks/bme-bench/authoring/bme-229-naturemethod-nucleotide-transforme/a-controls/r1_winner/layers.py")
STRONG_V2_INSTALLER = Path("/data/shared/benchmarks/bme-bench/authoring/bme-229-naturemethod-nucleotide-transforme/a-controls/strong_competent_baseline.sh")


def make_archived_r1_workspace() -> Path:
    ws = make_workspace("r1_winner_archived", None)
    shutil.copy2(R1_ARCHIVED_LAYERS, ws / "layers.py")
    return ws


def make_strong_v2_workspace() -> Path:
    import subprocess
    ws = make_workspace("strong_competent_v2", None)
    # Run the installer script's body inside ws (without touching /workspace)
    script = STRONG_V2_INSTALLER.read_text(encoding="utf-8").replace("cd /workspace", f"cd {ws}")
    subprocess.run(["bash", "-c", script], check=True)
    return ws


def main() -> None:
    make_workspace("nop", None)
    make_workspace("standalone_bypass", STANDALONE_BYPASS_BODY)
    make_workspace("decoupled_static", DECOUPLED_STATIC_BODY)
    make_archived_r1_workspace()
    make_workspace("strong_competent_baseline", STRONG_COMPETENT_BODY)
    make_strong_v2_workspace()
    print("Created 6 control workspaces under", OUT_ROOT)


if __name__ == "__main__":
    main()
