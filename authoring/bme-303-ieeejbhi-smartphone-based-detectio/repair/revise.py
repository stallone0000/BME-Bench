from pathlib import Path
p=Path('report.py')
s=p.read_text()
i=s.index('## What runs')
s=s[:i]+'''The original Role B verifier and all eight final oracle runs passed 86/86. Four controls scored zero. The three seed sets beyond development each contribute 192 different clips. Across these sets the most restrictive margin for each of the six metrics falls in the 15%–24% band. This claim concerns the hardest observed measurement per axis across the sets. It does not hold for every metric on every draw. On the independent confirmation draw, quiet fidelity, spectral offset and modulation are in band. Pooled wheeze, crackle and interference have 38.7%, 39.9% and 32.4% headroom. All values, including the wider margins, appear below.

'''+s[i:]
s=s.replace("with a 3 GiB cgroup cap", "with a 3 GiB cgroup cap").replace("The worker and reference exchange arrays through the test harness.", "The harness supplies only the two recorded input arrays to the worker. Both starter and solved smoke tests passed. The audit verified the same nine environment hashes under /workspace and /opt/reference before editing.").replace("The entire test diff for each suite is one master seed.", "The verifier code is identical across all final suites. Only the master seed changes.")
s=s.replace("The configured 600 s timeout", "Peak cgroup usage was {max(data[n]['peak'] for n in names):.1f} MiB across the final oracle runs. The configured 600 s timeout")
s=s.replace("the cert_ directory prefix", "the `cert_` directory prefix").replace("repair/lock_*", "`repair/lock_*`")
p.write_text(s)
