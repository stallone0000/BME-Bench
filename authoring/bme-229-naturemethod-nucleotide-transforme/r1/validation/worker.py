"""Isolated worker executing MultiHeadAttention.plan and independent reference replay."""

import argparse
import json
import os
import resource
import sys
import time
import traceback
import pickle
import subprocess

import torch

# Add /tests so regimes can be imported cleanly
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
if TESTS_DIR not in sys.path:
    sys.path.append(TESTS_DIR)

import regimes as regmod  # noqa: E402

AXES = ("state", "response", "occupancy", "readout", "cache", "drift")
POOLED_LIMITS = dict(zip(AXES, [0.139, 0.0915, 0.0495, 0.094, 0.125, 0.139]))
WORST_LIMITS = dict(zip(AXES, [0.151, 0.1, 0.054, 0.107, 0.1335, 0.152]))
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


@torch.no_grad()
def score(panel, tokenizer, ids, bias, prev, ref):
    model, tokens = panel.model, panel.tokens
    dense = model(tokens)
    mem = membership_matrix(tokenizer, panel.dna, panel.intervals)
    x = model.table[tokens] + model.pos[:tokens.shape[1]]
    first = model.layers[0](x, ids, bias[0])
    x = first['embeddings']
    rows = x[:, ids].clone()
    retired = set()
    if prev is not None:
        retired.update(prev.retired.tolist())
        retired.update(set(prev.ids.tolist()) - set(ids.tolist()))
        for j, pos in enumerate(ids.tolist()):
            hits = (prev.ids == pos).nonzero()
            if len(hits):
                same = prev.tokens[:, pos] == tokens[:, pos]
                rows[same, j] = prev.rows[same, hits.item()]
    unit = lambda t: torch.nn.functional.layer_norm(t, (18,))
    kv = unit(rows)
    block = model.layers[1]
    second = block.sa_layer(unit(x), kv, kv, bias[1])
    x = x + second['embeddings']
    out = model.head(x + block.mlp(x), tokens == 2)
    dz = out['embeddings'] - dense['embeddings']
    dm = torch.stack([
        rec['attention_weights'] @ mem[ids] - dense[f'attention_map_{i}'] @ mem
        for i, rec in enumerate((first, second), 1)
    ])
    conservation = [
        dz[0].mean(0), dz[1:].mean((0, 1)), dm.mean((1, 3)),
    ]
    peak = max(v.abs().max().item() for v in conservation)
    def rms(t):
        return t.square().mean().sqrt().item()
    valid = tokens[1:] != 2
    scores = dict(state=rms(dz), response=rms((dz[1:] - dz[:1])[valid]),
                  occupancy=rms(dm), readout=rms(out["logits"] - dense["logits"]),
                  cache=rms(kv - unit(dense['embeddings_1'][:, ids])))
    scores["readout"] = (scores["readout"] + scores["response"]) / 2
    if prev is not None:
        scores['drift'] = rms((dz[1:] - prev.error[1:])[valid & (prev.tokens[1:] != 2)])
    history = ref.History(ids, torch.tensor(sorted(retired), dtype=torch.long), tokens, rows, dz)
    return scores, peak, history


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

        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", os.path.join(TESTS_DIR, "planner.py"), args.cand_dir],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )

        def call_and_check(spec, label, family, epoch=0, prev=None):
            # Only the replay driver serializes requests. Results are numeric JSON.
            history = None if prev is None else tuple(vars(prev).values())
            pickle.dump((spec, epoch, history), proc.stdin, protocol=5)
            proc.stdin.flush()
            answer = json.loads(proc.stdout.readline(65536))
            if isinstance(answer, str):
                raise ValueError(f"{label}: {answer}")
            ids = torch.tensor(answer[0])
            bias = torch.tensor(answer[1], dtype=torch.float64)
            ok, detail = validate_plan_output((ids, bias), len(ref_tokenizer.tokenize(spec['dna'])[1]), spec['capacity'])
            if not ok:
                raise ValueError(f"{label}: {detail}")
            return ids, bias, True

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

        regime_list = regmod.build_regime_specs(ref_tokenizer)
        saved = {}
        means = result['metrics']['per_regime']
        for r_idx, (name, streams) in enumerate(regime_list):
            errors = {ax: [] for ax in AXES}
            peaks = []
            admissions = []
            for j, stream in enumerate(streams):
                prev = None
                for epoch, spec in enumerate(stream):
                    label = f"{name}_{j}_{epoch}"
                    ids, bias, ok = call_and_check(spec, label, name, epoch, prev)
                    if not ok:
                        break
                    if (r_idx, j, epoch) in [(0, 0, 0), (5, 3, 3)]:
                        saved[label] = (spec, epoch, prev, ids, bias)
                    for v, masked in enumerate(spec["masks"], 1):
                        paths = {i % 5 for i in ids.tolist() if i in masked}
                        if len(paths) < 2:
                            add_case(name, label+f"_masked_paths_{v}", False, str(sorted(paths)))
                    banks = torch.bincount(ids % 5, minlength=5).tolist()
                    if banks != [6]*5:
                        add_case(name, label+'_banks', False, str(banks))
                    if prev is not None:
                        extra = set(ids.tolist()) - set(prev.ids.tolist())
                        admissions.append(len(extra))
                        spent = len(extra) + prev.retired.numel()
                        conflict = extra.intersection(prev.retired.tolist())
                        if len(extra) > 4 or spent > 9 or conflict:
                            add_case(name, label+'_admission', False,
                                     f'new={len(extra)} total={spent} recycled={sorted(conflict)}')
                            # An illegal transition has no valid successor state.
                            break
                    ref_panel = ref_make_panel(spec['seed'], spec['dna'], spec['masks'],
                                               list(spec['intervals']), spec['capacity'])
                    scores, peak, prev = score(ref_panel, ref_tokenizer, ids, bias, prev, ref_mod_mod)
                    peaks.append(peak)
                    for ax, value in scores.items():
                        errors[ax].append(value)
            result['metrics'].setdefault('history', {})[name] = dict(
                epochs=len(peaks), peak=max(peaks, default=None), admissions=admissions)
            add_case(name, 'moment_conservation', bool(peaks) and all(p <= 1e-6 for p in peaks),
                     f"max residual={max(peaks,default=None)}")
            complete = len(peaks) == len(streams)*4
            add_case(name, 'complete_replays', complete, f'{len(peaks)} epochs')
            if complete:
                means[name] = {ax:sum(vals)/len(vals) for ax, vals in errors.items()}
                for ax, val in means[name].items():
                    add_case(name, ax, val <= WORST_LIMITS[ax], f'{val:.9g} <= {WORST_LIMITS[ax]}')
        if len(means) == len(regime_list):
            for ax in AXES:
                vals = [m[ax] for m in means.values()]
                for key, val, limits in [('pooled',sum(vals)/len(vals),POOLED_LIMITS),
                                         ('worst',max(vals),WORST_LIMITS)]:
                    result['metrics'][key][ax] = val
                    add_case("pooled_and_worst_sla", key+'_'+ax, val <= limits[ax],
                             f'{val:.9g} <= {limits[ax]}')
        for label, (spec, epoch, prev, ids, bias) in saved.items():
            ii, bb, ok = call_and_check(spec, label, 'determinism_and_resources', epoch, prev)
            if ok:
                diff = (bb-bias).abs().max().item()
                add_case('determinism_and_resources', label, torch.equal(ii,ids) and diff<=1e-12,
                         f'max bias difference {diff}')
        proc.stdin.close()
        if proc.wait(timeout=10):
            raise RuntimeError("compiler failed during shutdown")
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
        if 'proc' in locals() and proc.poll() is None:
            proc.kill()
            proc.wait()
        tb = traceback.format_exc()
        add_case("runtime", "worker_exception", False, f"{type(exc).__name__}: {exc}\n{tb[-800:]}")
        result["ok"] = False

    result["elapsed_sec"] = round(time.monotonic() - t_start, 3)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)


if __name__ == "__main__":
    main()
