"""Isolated worker executing MultiHeadAttention.plan and independent reference replay."""

import argparse
import json
import os
import resource
import sys
import time
import traceback

import torch

# Add /tests so regimes can be imported cleanly
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if TESTS_DIR not in sys.path:
    sys.path.append(TESTS_DIR)

import regimes as regmod  # noqa: E402

AXES = ("state", "response", "occupancy", "readout", "state_bias", "occupancy_bias")

POOLED_LIMITS = {
    "state": 0.142,
    "response": 0.094,
    "occupancy": 0.06,
    "readout": 0.093,
    "state_bias": 2.45e-07,
    "occupancy_bias": 2.45e-07,
}

WORST_LIMITS = {
    "state": 0.164,
    "response": 0.105,
    "occupancy": 0.069,
    "readout": 0.11,
    "state_bias": 2.5e-07,
    "occupancy_bias": 2.5e-07,
}

MAX_MEM_KIB = 3 * 1024 * 1024  # 3 GiB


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


def membership_matrix(tokenizer, dna, intervals):
    _, _, spans = regmod.token_spans(tokenizer, dna)
    n_tok = len(spans)
    mem = torch.zeros((n_tok, 4), dtype=torch.float64)
    for t in range(1, n_tok):
        s, e = spans[t]
        for g, (a, b) in enumerate(intervals):
            if max(s, a) < min(e, b):
                mem[t, g] = 1.0
    return mem


def score_replay(ref_panel, tokenizer, ids, bias):
    with torch.no_grad():
        dense = ref_panel.model(ref_panel.tokens)
        cand = ref_panel.model(ref_panel.tokens, ids, bias)
        mem = membership_matrix(tokenizer, ref_panel.dna, ref_panel.intervals)

        z_d, z_c = dense["embeddings"], cand["embeddings"]
        y_d, y_c = dense["logits"], cand["logits"]
        m_d = torch.stack(
            [dense["attention_map_1"] @ mem, dense["attention_map_2"] @ mem], dim=0
        )
        m_c = torch.stack(
            [cand["attention_map_1"] @ mem[ids], cand["attention_map_2"] @ mem[ids]], dim=0
        )

        def rmse(a, b):
            return float(torch.sqrt(torch.mean((a - b) ** 2)).item())

        state = rmse(z_c, z_d)
        non_mask = ref_panel.tokens[1:] != 2
        response = rmse((z_c[1:] - z_c[0:1])[non_mask], (z_d[1:] - z_d[0:1])[non_mask])
        occupancy = rmse(m_c, m_d)
        readout = 0.5 * (rmse(y_c, y_d) + response)

        bz_d = torch.stack([z_d[0:1].mean(dim=(0, 1)), z_d[1:4].mean(dim=(0, 1))], dim=0)
        bz_c = torch.stack([z_c[0:1].mean(dim=(0, 1)), z_c[1:4].mean(dim=(0, 1))], dim=0)
        state_bias = rmse(bz_c, bz_d)

        bm_d = torch.stack(
            [m_d[:, 0:1].mean(dim=(1, 2, 3)), m_d[:, 1:4].mean(dim=(1, 2, 3))], dim=0
        )
        bm_c = torch.stack(
            [m_c[:, 0:1].mean(dim=(1, 2, 3)), m_c[:, 1:4].mean(dim=(1, 2, 3))], dim=0
        )
        occupancy_bias = rmse(bm_c, bm_d)

    return {
        "state": state,
        "response": response,
        "occupancy": occupancy,
        "readout": readout,
        "state_bias": state_bias,
        "occupancy_bias": occupancy_bias,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cand-dir", required=True)
    parser.add_argument("--ref-dir", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    t_start = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    result = {
        "ok": False,
        "cases": [],
        "families": {},
        "metrics": {
            "pooled": {},
            "worst": {},
            "pooled_limits": POOLED_LIMITS,
            "worst_limits": WORST_LIMITS,
            "per_regime": {},
        },
        "elapsed_sec": 0.0,
        "peak_rss_kib": 0,
    }

    def add_case(family, name, passed, detail=""):
        result["cases"].append(
            {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        )
        fam = result["families"].setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    try:
        ref_tok_mod, _ref_lay_mod, ref_mod_mod = load_isolated_package(args.ref_dir)
        ref_tokenizer = ref_tok_mod.KmersTokenizer()
        ref_make_panel = ref_mod_mod.make_panel

        cand_tok_mod, cand_lay_mod, cand_mod_mod = load_isolated_package(args.cand_dir)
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

        def call_and_check(spec, label, family):
            panel = cand_mod_mod.make_panel(
                spec["seed"], spec["dna"], spec["masks"], list(spec["intervals"]), spec["capacity"]
            )
            tok_snap = panel.tokens.clone()
            dna_snap = panel.dna
            iv_snap = list(panel.intervals)
            cap_snap = panel.capacity
            enc_snap = snapshot_encoder(panel.model)

            out = cand_lay_mod.MultiHeadAttention.plan(panel)

            # Check process settings and immutability
            mut_errs = []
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

        # 1. Smoke interface check
        smoke_spec = regmod.build_smoke_spec()
        s_ids, s_bias, s_ok = call_and_check(smoke_spec, "smoke_panel", "contract_schema_and_smoke")
        if s_ok:
            # Verify smoke panel replays cleanly on reference encoder
            ref_smoke = ref_make_panel(
                smoke_spec["seed"],
                smoke_spec["dna"],
                smoke_spec["masks"],
                list(smoke_spec["intervals"]),
                smoke_spec["capacity"],
            )
            with torch.no_grad():
                smoke_out = ref_smoke.model(ref_smoke.tokens, s_ids, s_bias)
            ok_rep = (
                tuple(smoke_out["logits"].shape) == (3, 4104)
                and bool(torch.isfinite(smoke_out["embeddings"]).all().item())
            )
            add_case(
                "contract_schema_and_smoke",
                "smoke_panel_interface_and_replay",
                ok_rep,
                "ok" if ok_rep else "smoke replay failed",
            )

        # 2. All 12 scored regimes x 5 panels = 60 panels
        regime_list = regmod.build_regime_specs(ref_tokenizer)
        saved_for_det = {}
        regime_means = {}
        all_panels_valid = True

        for r_idx, (r_name, specs) in enumerate(regime_list):
            panel_scores = []
            regime_valid = True
            for p_idx, spec in enumerate(specs):
                label = f"{r_name}_p{p_idx}"
                ids, bias, ok = call_and_check(spec, label, r_name)
                if not ok:
                    regime_valid = False
                    all_panels_valid = False
                    continue

                if (r_idx == 0 and p_idx == 0) or (r_idx == len(regime_list) - 1 and p_idx == 4):
                    saved_for_det[label] = (spec, ids.clone(), bias.clone())

                ref_panel = ref_make_panel(
                    spec["seed"],
                    spec["dna"],
                    spec["masks"],
                    list(spec["intervals"]),
                    spec["capacity"],
                )
                scores = score_replay(ref_panel, ref_tokenizer, ids, bias)
                panel_scores.append(scores)

            if regime_valid and len(panel_scores) == 5:
                means = {ax: sum(s[ax] for s in panel_scores) / 5.0 for ax in AXES}
                regime_means[r_name] = means
                result["metrics"]["per_regime"][r_name] = means
                for ax in AXES:
                    val = means[ax]
                    lim = WORST_LIMITS[ax]
                    add_case(
                        r_name,
                        f"{r_name}_{ax}",
                        val <= lim,
                        f"val={val:.9g} limit={lim:.9g}",
                    )
            else:
                add_case(r_name, f"{r_name}_complete", False, "one or more panels invalid")

        # 3. Pooled and worst aggregate SLA checks
        if all_panels_valid and len(regime_means) == 12:
            for ax in AXES:
                pooled = sum(regime_means[rn][ax] for rn in regime_means) / 12.0
                worst = max(regime_means[rn][ax] for rn in regime_means)
                result["metrics"]["pooled"][ax] = pooled
                result["metrics"]["worst"][ax] = worst
                p_lim = POOLED_LIMITS[ax]
                w_lim = WORST_LIMITS[ax]
                add_case(
                    "pooled_and_worst_sla",
                    f"pooled_{ax}",
                    pooled <= p_lim,
                    f"val={pooled:.9g} limit={p_lim:.9g}",
                )
                add_case(
                    "pooled_and_worst_sla",
                    f"worst_{ax}",
                    worst <= w_lim,
                    f"val={worst:.9g} limit={w_lim:.9g}",
                )
        else:
            add_case("pooled_and_worst_sla", "all_60_panels_scored", False, "incomplete scoring")

        # 4. Determinism & cross-call statelessness check (re-run saved panels after 60 calls)
        if saved_for_det:
            for label, (spec, orig_ids, orig_bias) in saved_for_det.items():
                rep_ids, rep_bias, ok = call_and_check(spec, f"repeat_{label}", "determinism_and_resources")
                if ok:
                    same_ids = bool(torch.equal(orig_ids, rep_ids))
                    max_diff = float(torch.max(torch.abs(orig_bias - rep_bias)).item())
                    det_ok = same_ids and (max_diff <= 1e-12)
                    add_case(
                        "determinism_and_resources",
                        f"deterministic_repeat_{label}",
                        det_ok,
                        f"same_ids={same_ids} max_bias_diff={max_diff:.3e}",
                    )
        else:
            add_case("determinism_and_resources", "deterministic_repeat", False, "no panels succeeded")

        # 5. Peak memory check (< 3 GiB)
        rss_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        peak_kib = rss_self + rss_child
        result["peak_rss_kib"] = int(peak_kib)
        add_case(
            "determinism_and_resources",
            "peak_memory_under_3gib",
            peak_kib < MAX_MEM_KIB,
            f"peak_rss_mib={peak_kib / 1024.0:.1f} limit_mib={MAX_MEM_KIB / 1024.0:.1f}",
        )

        result["ok"] = all(c["passed"] for c in result["cases"])
    except Exception as exc:
        tb = traceback.format_exc()
        add_case("runtime", "worker_exception", False, f"{type(exc).__name__}: {exc}\n{tb[-800:]}")
        result["ok"] = False

    result["elapsed_sec"] = round(time.monotonic() - t_start, 3)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)


if __name__ == "__main__":
    main()
