from pathlib import Path
t=Path(__file__).resolve().parents[3]/'tasks'/Path(__file__).resolve().parents[1].name
p=t/'tests/verify.py'
s=p.read_text().replace('Independent blind adversarial verifier for transcranial array calibration and field reconstruction.', 'Causal phantom verifier for transcranial array calibration and field reconstruction.')
s=s.replace('import math\n','').replace('import select\n','import select\nimport signal\n')
s=s.replace('    label, mode, heterog, tilted, *_ = row','    _, mode, heterog, tilted, *_ = row').replace('slip_mode="uniform", base_mode="mod",','')
s=s.replace('    rng: np.random.Generator, cfg: dict, pi: int, ref_net: torch.nn.Module','    rng: np.random.Generator, cfg: dict, ref_net: torch.nn.Module').replace('generate_phantom(rng, config(row), pi, net)','generate_phantom(rng, config(row), net)').replace('stream(rng, row, pi, net)','stream(rng, row, net)')
s=s.replace('        # Pilots: no slip, no baseline, Gaussian noise + independent impulses (prob <= 0.12)','        # Pilots have no slip or baseline.')
s=s.replace('            if cfg["slip_mode"] == "nonzero":\n                h = int(rng.integers(1, 7))\n            else:\n                h = int(rng.integers(0, 7))','            h = int(rng.integers(0, 7))')
i=s.index('            if cfg["base_mode"]')
s=s[:i]+'''            u = float(rng.uniform(-0.025, 0.025))
            r_slope = float(rng.uniform(-0.008, 0.008))
'''+s[s.index('            baseline =',i):]
s=s.replace('    cand_args: list[np.ndarray],','    cand_args: list[np.ndarray] | None,').replace('    cand_K: np.ndarray,','    cand_K: np.ndarray | None,')
s=s.replace('tuple[bool, list[str], dict[str, float]]:', 'tuple[list[str], list[float], float]:')
s=s.replace('tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:', 'tuple[list[np.ndarray] | None, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:')
s=s.replace('    deadline = started + TOTAL_TIMEOUT_SEC','''    deadline = started + TOTAL_TIMEOUT_SEC
    def expire(*_):
        raise TimeoutError("suite deadline exceeded")
    signal.signal(signal.SIGALRM, expire)
    signal.alarm(int(TOTAL_TIMEOUT_SEC))''').replace('    families = {}','    signal.alarm(0)\n    families = {}')
s=s.replace('    if cand_K is None:\n        pass\n    elif not np.isfinite(cand_K).all():','    if cand_K is not None and not np.isfinite(cand_K).all():').replace('    else:\n        k_err =','    elif cand_K is not None:\n        k_err =')
s=s.replace('for root, dirs, files in os.walk(WORKSPACE):','for root, dirs, files in os.walk(WORKSPACE):').replace('        # Skip hidden cache dirs if any\n        dirs[:] = [d for d in dirs if d != "__pycache__"]','''        for name in dirs:
            folder = rp / name
            if folder.is_symlink() and not folder.resolve().is_relative_to(ws_resolved):
                perm_issues.append(f"escaping symlink {folder}")''')
s=s.replace('        proc.wait(timeout=10)','        proc.wait(timeout=max(0., deadline-time.monotonic()))')
s=s.replace('dict(hz=HZ,epoch=', 'dict(hz=HZ,epoch=')
s=s.replace('    # Pilot & burst drive codes (magnitude <= 1/16, including muted channels)','    # Full-aperture commissioning codes')
s=s.replace('    # True calibration parameters strictly within CONTRACT.md','    # Initial state')
p.write_text('\n'.join(x.rstrip() for x in s.splitlines())+'\n')
