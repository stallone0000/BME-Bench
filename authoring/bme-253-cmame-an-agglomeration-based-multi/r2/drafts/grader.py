from pathlib import Path
a=Path(__file__).resolve().parent.parent
root=a.parents[1]
t=root/'tasks'/a.name
prior=root/'easy-pool'/(a.name+'__round-1')
s=(prior/'tests/verify.py').read_text()
s=s.replace('Blind independent verifier for intermittent focal pacing','Verification of focal pacing under moving, time-integrating optics').replace('import json','import hashlib\nimport json',1)
s=s.replace('    "Intact":','    "Shadow":').replace('    "Charge":','    "Quiet":')
s=s.replace('rng = np.random.default_rng(cfg["seed"])','rng = np.random.default_rng([SEED, cfg["seed"]])')
s=s.replace('LIMITS_REGIME =','SEED = int(sys.argv[1]) if len(sys.argv)>1 else 6049327\n\nLIMITS_REGIME =',1)
s=s.replace('    for g in range(Q):\n        centers','''    shadow_shot = np.empty_like(failed_shot)
    trans = np.ones_like(q_true)
    lag = np.zeros(B)
    drift = np.zeros((B, 2))
    for g in range(Q):
        centers''')
s=s.replace('        failed_shot[g] = fs','''        failed_shot[g] = fs
        # Contact shadow is a local change in collection efficiency alone.
        hs = (fs + rng.integers(1, 4)) % 4
        shadow_shot[g] = hs
        hc = fc if rng.random() < cfg["same"] else (fc + rng.integers(1, sites)) % sites
        dx, dy = xc - centers[hc, 0], yc - centers[hc, 1]
        depth = rng.uniform(*cfg["depth"])
        trans[:, 4*g+hs] -= depth * np.exp(-(dx*dx+dy*dy)/8.0)
        # Two shutter settings. Exposure changes are unlabelled within bursts.
        idx = slice(4*g,4*g+4)
        slow = rng.random(4) < cfg["slow"]
        lag[idx] = rng.uniform(0.02, 0.15, 4) + 0.32 * slow
        drift[idx] = rng.uniform(-1, 1, (4,2)) * cfg["speed"]''')
s=s.replace('        kx = np.exp', '''        kx = np.exp''')
s=s[:s.index('        kx = np.exp')]+'''        blurred = np.empty((3, n*n))
        prev = u0[:, b].reshape(-1, 4).mean(axis=1)
        for f in range(3):
            tx, ty = np.array([sx,sy]) + (f-1)*drift[b]
            def kernel(shift):
                h = np.exp(-0.5 * ((grid[None,:]-grid[:,None]-shift)/cfg["blur"])**2)
                return h/h.sum(1, keepdims=True)
            now = v_steps[f, :, b]
            light = trans[:, b]*((1-lag[b])*now + lag[b]*prev)
            blurred[f] = (kernel(ty) @ light.reshape(n,n) @ kernel(tx).T).ravel()
            prev = now
'''+s[s.index('        df = rng.normal'):]
s=s.replace('        failed_shot=failed_shot,','        failed_shot=failed_shot, shadow_shot=shadow_shot,')
s=s.replace('failed_shot: np.ndarray):','failed_shot: np.ndarray, shadow_shot: np.ndarray):').replace('tr["failed_shot"])','tr["failed_shot"], tr["shadow_shot"])')
s=s[:s.index('    loss_vals =')]+'''    err = e.reshape(n2, Q, 4).transpose(1,2,0)
    cols = np.arange(4)
    quiet = err[(cols != failed_shot[:,None]) & (cols != shadow_shot[:,None])].reshape(Q,2,n2)
    m = quiet.mean(1)
    def contrast(shots):
        diff = err[np.arange(Q), shots] - m
        return float(np.sqrt(np.mean(diff**2, axis=1)).mean())

    return {
        "Core": float(np.mean(core_vals)),
        "Spill": float(np.mean(spill_vals)),
        "Loss": contrast(failed_shot),
        "Shadow": contrast(shadow_shot),
        "Late": float(np.mean(np.sqrt(np.mean((v_pred_7-v_true_7)**2, axis=0)))),
        "Quiet": float(np.sqrt(np.mean((quiet-m[:,None])**2,axis=2)).mean()),
    }


'''+s[s.index('def run_estimator_isolated'):]
for i,(prob,same,depth,speed) in enumerate([
(.5,.35,(.48,.70),(.34,.34)),(.7,.65,(.45,.63),(.48,.23)),
(.3,.45,(.56,.74),(.26,.44)),(.5,.2,(.48,.68),(.41,.38)),
(.65,.5,(.41,.64),(.4,.43)),(.38,.75,(.54,.72),(.4,.38)),
(.55,.45,(.49,.65),(.47,.45)),(.58,.58,(.47,.72),(.35,.47))]):
    seed=71001+i*1001
    s=s.replace(f'seed={seed},',f'seed={seed}, slow={prob}, same={same}, depth={depth}, speed={speed},')
s=s.replace('    peak_rss_mib = 0.0','    digest = hashlib.sha256()\n    peak_rss_mib = 0.0').replace('            if P_mat is None:', '''            digest.update(q_pred.tobytes())
            if not (np.isfinite(q_pred).all() and q_pred.min() >= 0 and q_pred.max() <= .8):
                raise ValueError("Invalid serialized dose")
            if P_mat is None or not poly_ok:''').replace('        "counts":','        "seed": SEED, "output_sha256": digest.hexdigest(),\n        "counts":')
s=s.replace('        q = recover(**case)','        shape = case["frames"].shape[1:]\n        q = recover(**case)').replace('q.shape != case["frames"].shape[1:]', 'q.shape != shape')
# Keep solver processes separate from the verifier and its files.
s=s.replace('        cwd=str(work_dir),','        cwd=str(work_dir), user=65534, group=65534, extra_groups=[],').replace('            cwd=td,','            cwd=td, user=65534, group=65534, extra_groups=[],')
s=s.replace('        res = subprocess.run(','''        td_path.chmod(0o755)
        (td_path / "poly_utils.h").chmod(0o644)
        (td_path / "out").mkdir()
        os.chown(td_path / "out",65534,65534)
        res = subprocess.run(''').replace('"probe_part"],','"out/probe_part"],').replace('str(td_path / "probe_part")','str(td_path / "out/probe_part")')
s=s.replace('        # 2. Check partition','''        for directory in (work_dir, det_dir):
            directory.chmod(0o755)
        for name in ("poly_utils.h", "estimate.py"):
            (work_dir / name).chmod(0o644)
        os.chown(work_dir / "out",65534,65534)
        # 2. Check partition''').replace('        np.savez(det_dir','        os.chown(det_dir / "out",65534,65534)\n        (det_dir / "estimate.py").chmod(0o644)\n        np.savez(det_dir')
s=s.replace('        env=env,','        env=env,').replace('    env = os.environ.copy()','    env = dict(PATH=os.environ["PATH"], HOME="/tmp")')
s=s.replace('        stray = sorted(actual_top - expected_top)','''        expected_out = {"blocks", "transfer", "runner_meta.json", *(f"{i}.bin" for i in range(len(REGIMES)))}
        stray = sorted((actual_top-expected_top) | ({p.name for p in (work_dir/"out").iterdir()}-expected_out))''')
(t/'tests/verify.py').write_text(s)
