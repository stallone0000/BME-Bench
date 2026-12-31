from pathlib import Path
p=Path("tests/verify_suite.py")
s=p.read_text().replace('regime ceiling (60 inequalities)','regime ceiling (30 inequalities)').replace('12 regimes (60','6 regimes (30')
s=s.replace('def compute_noise_gain(bank):','def compute_noise_gain(bank, cov):\n    chol = np.linalg.cholesky(cov)').replace('np.abs(b_u)','np.abs(b_u @ chol)').replace('v = compute_noise_gain(bank)','v = compute_noise_gain(bank, scan["cov"])')
s=s.replace('    and float(np.max(np.abs(calls[-1]))) > 1e-3','    and np.max(np.abs(calls[-1]-field)) <= 1e-10')
s=s.replace('and np.max(np.abs(calls[-1]-field)) <= 1e-10','and bool(np.max(np.abs(calls[-1]-field)) <= 1e-10)')
s=s.replace('stderr=subprocess.PIPE,','stderr=sys.stderr,').replace('                if worker_proc.stdin and not worker_proc.stdin.closed:\n                    worker_proc.stdin.close()\n','')
s=s.replace('mem_ok = total_peak_mib <= MAX_MEM_MIB','mem_ok = total_peak_mib <= MAX_MEM_MIB and time.monotonic()-t0 <= SUITE_TIME_BUDGET_SEC and worker_proc.returncode == 0')
p.write_text(s)
