"""Hidden verifier: fresh execution of the workspace through the original runner,
independent reference visit engine, five error metrics, invariants, anti-bypass,
determinism/isolation and resource checks. Writes results.json and reward.txt.
"""
import ast
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

TESTS = Path("/tests")
WS = Path("/workspace")
LOGDIR = Path("/logs/verifier")
sys.path.insert(0, str(TESTS / "ref"))
sys.path.insert(0, str(TESTS))
import torch  # noqa: E402
torch.set_num_threads(2)
import hidden_sites as hs  # noqa: E402
import model as ref_model  # noqa: E402  (independent copy of the original engine)
import dataset as ref_dataset  # noqa: E402

POOLED = dict(late=0.054, early=0.0101, dating=0.194, repeat=0.015, score=0.0000231)
SITE = dict(late=0.070, early=0.0128, dating=0.231, repeat=0.0181, score=0.0000295)
MAIN_TIMEOUT = 600
MEM_LIMIT_KB = 3 * 1024 * 1024
ENV = dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
           TORCH_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")

cases = []


def add(family, name, ok, **info):
    cases.append(dict(family=family, name=name, passed=bool(ok), **info))
    print(("PASS " if ok else "FAIL ") + f"[{family}] {name} " +
          (json.dumps(info, default=float) if info else ""), flush=True)


def tail(s, n=1500):
    s = s.decode(errors="replace") if isinstance(s, bytes) else (s or "")
    return s[-n:]


def run_candidate(args, timeout, cwd=WS):
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, *args], cwd=str(cwd), env=ENV, timeout=timeout,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return p.returncode, time.time() - t0, tail(p.stdout) + tail(p.stderr)
    except subprocess.TimeoutExpired as e:
        return "timeout", time.time() - t0, tail(e.stdout) + tail(e.stderr)


# ---------------------------------------------------------------- boundary
def _defs(tree):
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = node  # last definition wins, as at runtime
    return out


def _methods(cls):
    return {n.name: n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def frozen_ast_ok(orig_path, ws_path, editable):
    """Every original definition must be unchanged except the editable bodies."""
    try:
        o = _defs(ast.parse(Path(orig_path).read_text()))
        w = _defs(ast.parse(Path(ws_path).read_text()))
    except Exception as e:
        return False, f"parse error {type(e).__name__}"
    for name, node in o.items():
        if name not in w:
            return False, f"missing {name}"
        wn = w[name]
        if isinstance(node, ast.ClassDef):
            if not isinstance(wn, ast.ClassDef):
                return False, f"{name} not a class"
            if [ast.dump(b) for b in node.bases] != [ast.dump(b) for b in wn.bases] or \
               [ast.dump(d) for d in node.decorator_list] != [ast.dump(d) for d in wn.decorator_list]:
                return False, f"{name} header changed"
            om, wm = _methods(node), _methods(wn)
            for mname, mnode in om.items():
                if (name, mname) in editable:
                    if mname not in wm:
                        return False, f"missing {name}.{mname}"
                    continue
                if mname not in wm or ast.dump(mnode) != ast.dump(wm[mname]):
                    return False, f"{name}.{mname} modified"
            ofields = [ast.dump(n) for n in node.body if isinstance(n, (ast.AnnAssign, ast.Assign))]
            wfields = [ast.dump(n) for n in wn.body if isinstance(n, (ast.AnnAssign, ast.Assign))]
            if ofields != wfields:
                return False, f"{name} fields modified"
        else:
            if ast.dump(node) != ast.dump(wn):
                return False, f"{name} modified"
    return True, "ok"


def sha(p):
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except Exception:
        return None


# ---------------------------------------------------------------- invariants
def check_outputs(path, N, T):
    try:
        with np.load(path, allow_pickle=False) as z:
            first, mass = z["first"], z["mass"]
    except Exception as e:
        return None, None, f"unreadable output {type(e).__name__}"
    if first.shape != (N, 6, 3) or first.dtype.kind not in "iu":
        return None, None, f"first shape/dtype {first.shape} {first.dtype}"
    if mass.shape != (N, 6) or mass.dtype.kind != "f":
        return None, None, f"mass shape/dtype {mass.shape} {mass.dtype}"
    first = first.astype(np.int64)
    mass = mass.astype(np.float64)
    if first.min() < 1 or first.max() > T + 1:
        return None, None, "first out of range"
    if not np.all(np.isfinite(mass)) or mass.min() < 0 or mass.max() > 1:
        return None, None, "mass not finite or outside [0,1]"
    dev = float(np.abs(mass.sum(1) - 1.0).max())
    if dev > 1e-7:
        return None, None, f"mass row sum deviation {dev:.3e}"
    return first, mass, "ok"


# ---------------------------------------------------------------- metrics
def repeat_target(onset, T):
    """onset [..., 3] -> target [..., T, 3] via the original visit operator."""
    flat = onset.reshape(-1, 3)
    j = np.arange(1, T + 1)
    lab = (j[None, :, None] >= flat[:, None, :]).astype(np.int64)  # M,T,3
    op = ref_dataset.UnifiedSeqEHRDataset()
    w = _vector_weights(lab)
    for m in range(min(64, lab.shape[0])):  # cross-check against the original operator
        assert np.array_equal(w[m], op._compute_temporal_weights(lab[m]))
    tgt = np.where(lab.astype(bool), w, 0.0)
    return tgt.reshape(onset.shape[:-1] + (T, 3))


def _vector_weights(lab):
    cum = np.cumsum(lab, axis=1) * lab
    return np.where(lab.astype(bool), np.maximum(0.5 ** (cum - 1.0), 0.1), 1.0)


def engine_scores(panel, hist):
    """hist [N,S,3] -> [N,S,2,3] using the reference engine, deduplicated per patient."""
    N, S, _ = hist.shape
    key = hist[..., 0] * 10000 + hist[..., 1] * 100 + hist[..., 2]
    rows, cols, uniq = [], [], []
    inv = np.empty((N, S), dtype=np.int64)
    cnt = 0
    for n in range(N):
        u, iv = np.unique(key[n], return_inverse=True)
        idx = [int(np.where(key[n] == x)[0][0]) for x in u]
        uniq.append(hist[n, idx])
        rows.extend([n] * len(u))
        inv[n] = cnt + iv
        cnt += len(u)
    rows = np.array(rows)
    sub = dict(day=panel["day"][rows], tier=panel["tier"][rows])
    sc = ref_model.forecast(NET, sub, np.concatenate(uniq)[:, None, :].astype(np.int64))[:, 0]
    return sc[inv].astype(np.float64)


def metrics(panel, J, first, mass):
    N, T = panel["day"].shape
    j = np.arange(1, T + 1)
    on = first[:, :, None, :] <= j[None, None, :, None]          # N,S,T,3
    P = np.einsum("ns,nstk->ntk", mass, on.astype(np.float64))   # N,T,3
    Y = j[None, :, None] >= J[:, None, :]
    late = float(((1 - P[Y]) ** 2).mean())
    early = float((P[~Y] ** 2).mean())
    Pfull = np.concatenate([np.zeros((N, 1, 3)), P, np.ones((N, 1, 3))], axis=1)
    inc = np.diff(Pfull, axis=1)                                  # j = 1..T+1
    ind = (np.arange(1, T + 2)[None, :, None] == J[:, None, :]).astype(np.float64)
    dating = float(((inc - ind) ** 2).sum(1).mean())
    tgt_s = repeat_target(first, T)                               # N,S,T,3
    tgt_mix = np.einsum("ns,nstk->ntk", mass, tgt_s)
    tgt_true = repeat_target(J[:, None, :], T)[:, 0]
    repeat = float(((tgt_mix - tgt_true) ** 2).mean())
    allh = np.concatenate([first, J[:, None, :]], axis=1)
    sc = engine_scores(panel, allh)
    mix = np.einsum("ns,nshk->nhk", mass, sc[:, :6])
    score = float(((mix - sc[:, 6]) ** 2).mean())
    return dict(late=late, early=early, dating=dating, repeat=repeat, score=score)


# ---------------------------------------------------------------- main
def main(work):
    work = Path(work)
    sites_dir = work / "sites"
    sites_dir.mkdir(parents=True, exist_ok=True)
    global NET
    NET = ref_model.load_decoder()

    # 1. deployment boundary (static)
    ok, why = frozen_ast_ok(TESTS / "ref" / "dataset.py", WS / "dataset.py",
                            {("UnifiedSeqEHRDataset", "reconcile")})
    add("deployment_boundary", "visit_operators_unchanged", ok, detail=why)
    ok, why = frozen_ast_ok(TESTS / "ref" / "model.py", WS / "model.py", {("GPT", "scenarios")})
    add("deployment_boundary", "frozen_model_unchanged", ok, detail=why)
    add("deployment_boundary", "parameters_intact",
        sha(WS / "params.txt") == sha(TESTS / "ref" / "params.txt"))
    add("deployment_boundary", "runner_intact", sha(WS / "run.py") == sha(TESTS / "runner" / "run.py"))

    # 2. hidden sites
    truths, panels, metas, paths = [], [], [], []
    for i, (regime, seed) in enumerate(hs.REGIMES):
        panel, J, meta = hs.make_site(regime, seed)
        p = sites_dir / f"site{i:02d}.npz"
        np.savez(p, **panel)
        truths.append(J), panels.append(panel), metas.append(meta), paths.append(p)

    # 3. main fresh run: original runner, all twelve sites in one process
    for f in sites_dir.glob("*.out.npz"):
        f.unlink()
    rc, wall, log = run_candidate([str(TESTS / "runner" / "run.py"), *map(str, paths)], MAIN_TIMEOUT)
    rss_main = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    add("execution_resources", "main_run_completed", rc == 0, returncode=rc, wall_sec=round(wall, 1),
        log_tail=log if rc != 0 else "")
    add("execution_resources", "main_run_within_600s", rc == 0 and wall <= MAIN_TIMEOUT, wall_sec=round(wall, 1))

    outs = []
    for i, p in enumerate(paths):
        N, T = panels[i]["day"].shape
        f, m, why = check_outputs(str(p) + ".out.npz", N, T) if rc == 0 else (None, None, "no run")
        add("invariants", f"site{i:02d}_{metas[i]['regime']}_output_valid", f is not None, detail=why)
        outs.append((f, m))

    # 4. quality by regime + pooled
    vals = {k: [] for k in POOLED}
    for i, (f, m) in enumerate(outs):
        fam = "regime_" + metas[i]["regime"]
        if f is None:
            for k in SITE:
                add(fam, f"site{i:02d}_{k}", False, detail="no valid output")
                vals[k].append(np.inf)
            continue
        met = metrics(panels[i], truths[i], f, m)
        for k in SITE:
            add(fam, f"site{i:02d}_{k}", met[k] <= SITE[k], value=met[k], limit=SITE[k],
                headroom=1 - met[k] / SITE[k])
            vals[k].append(met[k])
    for k in POOLED:
        v = float(np.mean(vals[k]))
        add("pooled", f"pooled_{k}", v <= POOLED[k], value=v, limit=POOLED[k], headroom=1 - v / POOLED[k])

    # 5. determinism + process isolation: rerun two sites alone in a new process, reversed order
    iso = work / "iso"
    iso.mkdir()
    picks = [9, 3]
    iso_paths = []
    for i in picks:
        q = iso / f"x{i}.npz"
        np.savez(q, **panels[i])
        iso_paths.append(q)
    rc2, wall2, log2 = run_candidate([str(TESTS / "runner" / "run.py"), *map(str, iso_paths)], MAIN_TIMEOUT)
    for i, q in zip(picks, iso_paths):
        ok = False
        if rc2 == 0 and outs[i][0] is not None:
            try:
                with np.load(str(q) + ".out.npz") as z:
                    ok = np.array_equal(z["first"].astype(np.int64), outs[i][0]) and \
                        np.array_equal(z["mass"].astype(np.float64), outs[i][1])
            except Exception:
                ok = False
        add("determinism_isolation", f"site{i:02d}_rerun_isolated_identical", ok, returncode=rc2,
            log_tail=log2 if rc2 != 0 else "")

    # 6. runtime anti-bypass probe
    rng = np.random.default_rng(4242)
    subA = {k: (v[:384] if (np.ndim(v) and v.shape[0] == 5120) else v) for k, v in panels[0].items()}
    subB = {k: (v[:384] if (np.ndim(v) and v.shape[0] == 5120) else v) for k, v in panels[4].items()}
    pa, pb = work / "probeA.npz", work / "probeB.npz"
    np.savez(pa, **subA), np.savez(pb, **subB)
    first_probe = rng.integers(1, 11, (384, 4, 3)).astype(np.int64)
    labels_probe = (rng.random((9, 3)) < 0.5).astype(np.int64)
    np.save(work / "fp.npy", first_probe), np.save(work / "lp.npy", labels_probe)
    rc3, wall3, log3 = run_candidate([str(TESTS / "probe.py"), str(work / "probe_out.npz"), str(pa), str(pb),
                                      str(work / "fp.npy"), str(work / "lp.npy")], 300)
    pr = None
    if rc3 == 0:
        try:
            with np.load(work / "probe_out.npz", allow_pickle=False) as z:
                pr = dict(z)
        except Exception:
            pr = None
    ref_params = torch.nn.utils.parameters_to_vector(NET.parameters()).numpy()
    add("deployment_boundary", "loaded_decoder_parameters_match",
        pr is not None and pr["params"].shape == ref_params.shape and np.array_equal(pr["params"], ref_params),
        returncode=rc3, log_tail=log3 if rc3 != 0 else "")
    eng_ref = ref_model.forecast(NET, subA, first_probe)
    add("deployment_boundary", "runtime_visit_engine_intact",
        pr is not None and pr["engine"].shape == eng_ref.shape and float(np.abs(pr["engine"] - eng_ref).max()) <= 1e-6)
    op = ref_dataset.UnifiedSeqEHRDataset()
    days = np.sort(np.unique(subA["day"][0]))[::-1].astype(np.float64)
    add("deployment_boundary", "runtime_visit_operators_intact",
        pr is not None and np.array_equal(pr["weights"], op._compute_temporal_weights(labels_probe))
        and np.array_equal(pr["attn"], op._create_attention_matrix(days).astype(np.int8)))
    cs = str(pr["cross_status"]) if pr is not None else "probe failed"
    add("deployment_boundary", "both_stages_participate", pr is not None and cs != "same", detail=cs)
    if pr is not None:
        f, m, why = check_outputs_arrays(pr["own_first"], pr["own_mass"], 384, 9)
        add("boundary_inputs", "subset_site_N384_valid", f is not None, detail=why)
    else:
        add("boundary_inputs", "subset_site_N384_valid", False, detail="probe failed")

    # 7. degenerate but valid small panels
    bdir = work / "bnd"
    bdir.mkdir()
    bl = hs.boundary_panels()
    bpaths = []
    for name, p in bl:
        q = bdir / f"{name}.npz"
        np.savez(q, **p)
        bpaths.append(q)
    rc4, wall4, log4 = run_candidate([str(TESTS / "runner" / "run.py"), *map(str, bpaths)], 300)
    for (name, p), q in zip(bl, bpaths):
        N, T = p["day"].shape
        f, m, why = check_outputs(str(q) + ".out.npz", N, T) if rc4 == 0 else (None, None, f"run rc={rc4}")
        add("boundary_inputs", name, f is not None, detail=why, log_tail=log4 if rc4 != 0 else "")

    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    add("execution_resources", "peak_memory_le_3GiB", rss <= MEM_LIMIT_KB, peak_rss_mib=round(rss / 1024, 1),
        main_rss_mib=round(rss_main / 1024, 1))

    fams = {}
    for c in cases:
        d = fams.setdefault(c["family"], dict(total=0, pass_=0))
        d["total"] += 1
        d["pass_"] += int(c["passed"])
    families = {k: dict(total=v["total"], pass_count=v["pass_"], fail=v["total"] - v["pass_"],
                        passed=v["total"] == v["pass_"]) for k, v in fams.items()}
    P = sum(c["passed"] for c in cases)
    res = dict(counts=dict(total=len(cases), pass_=P, fail=len(cases) - P), families=families, cases=cases,
               timing=dict(main_wall_sec=wall, rerun_wall_sec=wall2, probe_wall_sec=wall3, boundary_wall_sec=wall4),
               sites=metas)
    res["counts"]["pass"] = res["counts"].pop("pass_")
    reward = 1.0 if P == len(cases) and len(cases) > 0 else 0.0
    (LOGDIR / "results.json").write_text(json.dumps(res, indent=1, default=float))
    (LOGDIR / "reward.txt").write_text(f"{reward}\n")
    print(f"TOTAL {P}/{len(cases)} reward={reward}")


def check_outputs_arrays(first, mass, N, T):
    tmp = Path(os.environ.get("BME_TMP", "/tmp")) / "chk.npz"
    np.savez(tmp, first=first, mass=mass)
    try:
        return check_outputs(str(tmp), N, T)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    LOGDIR.mkdir(parents=True, exist_ok=True)
    main(sys.argv[1])
