"""Persistent compiler process. Only the current request crosses the pipe."""
import json
import os
import pickle
import sys

import torch

reply = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def add_case(family, name, passed, detail=""):
    if not passed:
        raise ValueError(f"{name}: {detail}")


def load_isolated_package(pkg_dir):
    for mod_name in ("model", "layers", "tokenizers"):
        sys.modules.pop(mod_name, None)
    sys.path.insert(0, pkg_dir)
    try:
        import tokenizers as tok_mod
        import layers as lay_mod
        import model as mod_mod
    finally:
        if sys.path and sys.path[0] == pkg_dir:
            sys.path.pop(0)
    return tok_mod, lay_mod, mod_mod


def snapshot_encoder(enc):
    tensors = [enc.table.clone(), enc.pos.clone()]
    for blk in enc.layers:
        sa = blk.sa_layer
        tensors.extend([sa.q.clone(), sa.k.clone(), sa.v.clone(), sa.out.clone()])
        tensors.extend([blk.fc1.clone(), blk.fc2.clone()])
    tensors.extend([enc.head._fc1.clone(), enc.head._final_fc.clone()])
    return tensors


def check_encoder_unmodified(enc, snap):
    cur = [enc.table, enc.pos]
    for blk in enc.layers:
        sa = blk.sa_layer
        cur.extend([sa.q, sa.k, sa.v, sa.out, blk.fc1, blk.fc2])
    cur.extend([enc.head._fc1, enc.head._final_fc])
    if len(cur) != len(snap):
        return False
    for a, b in zip(cur, snap):
        if type(a) is not torch.Tensor or a.dtype != b.dtype or a.shape != b.shape:
            return False
        if not torch.equal(a, b):
            return False
    return True


def snapshot_module_bindings(tok_mod, lay_mod, mod_mod):
    return {
        "mha_init": lay_mod.MultiHeadAttention.__init__,
        "mha_lin": lay_mod.MultiHeadAttention._linear_projection,
        "mha_attn": lay_mod.MultiHeadAttention.attention_weights,
        "mha_emb": lay_mod.MultiHeadAttention.compute_embeddings,
        "mha_call": lay_mod.MultiHeadAttention.__call__,
        "mha_plan": lay_mod.MultiHeadAttention.__dict__.get("plan"),
        "sab_call": lay_mod.SelfAttentionBlock.__call__,
        "sab_mlp": lay_mod.SelfAttentionBlock.mlp,
        "lm_call": lay_mod.LMHead.__call__,
        "norm": lay_mod.norm,
        "enc_call": mod_mod.Encoder.__call__,
        "enc_apply": mod_mod.Encoder.apply_attention_blocks,
        "make_panel": mod_mod.make_panel,
        "tok_tokenize": tok_mod.KmersTokenizer.tokenize,
    }


def validate_plan_output(out, n_tok, capacity):
    if type(out) is not tuple or len(out) != 2:
        return False, f"expected 2-tuple, got {type(out).__name__}"
    ids, bias = out
    if type(ids) is not torch.Tensor or type(bias) is not torch.Tensor:
        return False, f"expected exact torch.Tensor, got ({type(ids).__name__}, {type(bias).__name__})"
    if ids.device.type != "cpu" or bias.device.type != "cpu":
        return False, f"non-CPU device ({ids.device}, {bias.device})"
    if ids.layout != torch.strided or bias.layout != torch.strided:
        return False, f"non-dense tensor layout ({ids.layout}, {bias.layout})"
    if ids.dtype != torch.int64 or tuple(ids.shape) != (capacity,):
        return False, f"bad ids dtype/shape: {ids.dtype} {tuple(ids.shape)} expected int64 ({capacity},)"
    if bias.dtype != torch.float64 or tuple(bias.shape) != (2, 3, capacity):
        return False, f"bad bias dtype/shape: {bias.dtype} {tuple(bias.shape)} expected float64 (2, 3, {capacity})"
    if int(ids[0].item()) != 0:
        return False, f"ids[0]={int(ids[0].item())} != 0"
    if int(ids[-1].item()) >= n_tok:
        return False, f"ids[-1]={int(ids[-1].item())} >= N={n_tok}"
    if capacity > 1 and not bool(torch.all(ids[1:] > ids[:-1]).item()):
        return False, "ids not strictly increasing"
    if not bool(torch.isfinite(bias).all().item()):
        return False, "non-finite bias entries"
    bmin = float(bias.min().item())
    bmax = float(bias.max().item())
    if bmin < -5.0 or bmax > 5.0:
        return False, f"bias out of [-5, 5]: min={bmin}, max={bmax}"
    return True, "ok"


def copy_history(module, h):
    if h is not None:
        return module.History(*(t.clone() for t in vars(h).values()))


cand_tok_mod, cand_lay_mod, cand_mod_mod = load_isolated_package(sys.argv[1])
is_static = isinstance(cand_lay_mod.MultiHeadAttention.__dict__.get("plan"), staticmethod)
add_case(
    "contract_schema_and_smoke",
    "plan_is_staticmethod",
    is_static,
    "ok" if is_static else "MultiHeadAttention.plan is not a staticmethod",
)
if not is_static:
    raise RuntimeError("MultiHeadAttention.plan must be a staticmethod")

bindings_snap = snapshot_module_bindings(cand_tok_mod, cand_lay_mod, cand_mod_mod)

def call_and_check(spec, label, family, epoch=0, prev=None):
    if prev is not None:
        prev = cand_mod_mod.History(*prev)
    panel = cand_mod_mod.make_panel(
        spec["seed"], spec["dna"], spec["masks"], list(spec["intervals"]), spec["capacity"]
    )
    panel.epoch = epoch
    panel.history = copy_history(cand_mod_mod, prev)
    tok_snap = panel.tokens.clone()
    dna_snap = panel.dna
    iv_snap = list(panel.intervals)
    cap_snap = panel.capacity
    enc_snap = snapshot_encoder(panel.model)

    out = cand_lay_mod.MultiHeadAttention.plan(panel)

    # Check process settings and immutability
    mut_errs = []
    if panel.epoch != epoch or (prev is None) != (panel.history is None) or (prev is not None and any(not torch.equal(t, getattr(panel.history,k)) for k,t in vars(prev).items())):
        mut_errs.append("history mutated")
    if not (1 <= torch.get_num_threads() <= 2):
        mut_errs.append(f"torch.get_num_threads()={torch.get_num_threads()}")
    if not torch.are_deterministic_algorithms_enabled():
        mut_errs.append("deterministic_algorithms disabled")
    if panel.dna != dna_snap or panel.capacity != cap_snap or list(panel.intervals) != iv_snap:
        mut_errs.append("panel metadata mutated")
    if not torch.equal(panel.tokens, tok_snap):
        mut_errs.append("panel.tokens mutated")
    if not check_encoder_unmodified(panel.model, enc_snap):
        mut_errs.append("panel.model parameters mutated")
    cur_bind = snapshot_module_bindings(cand_tok_mod, cand_lay_mod, cand_mod_mod)
    if cur_bind != bindings_snap:
        mut_errs.append("source module attributes mutated")
    if mut_errs:
        add_case(family, f"{label}_immutability", False, "; ".join(mut_errs))
        return None, None, False

    ok_schema, msg = validate_plan_output(out, panel.tokens.shape[1], spec["capacity"])
    if not ok_schema:
        add_case(family, f"{label}_schema", False, msg)
        return None, None, False
    ids, bias = out
    return ids.detach().clone(), bias.detach().clone(), True


while True:
    try:
        request = pickle.load(sys.stdin.buffer)
    except EOFError:
        break
    try:
        spec, epoch, rows = request
        ids, bias, ok = call_and_check(spec, "plan", "compiler", epoch, rows)
        answer = [ids.tolist(), bias.tolist()]
    except Exception as exc:
        answer = f"{type(exc).__name__}: {exc}"[:512]
    print(json.dumps(answer, allow_nan=False), file=reply, flush=True)
