from pathlib import Path
p=Path("verify.py")
s=p.read_text()
s='''"""Physical triplets, integration checks and dual limits on all five readouts."""
'''+s[s.index('import hashlib'):]
s=s[:s.index('POOLED_LIMITS =')]+'''KEYS = "EQACP"
# Each row follows KEYS. Row zero is pooled.
LIMITS = [
    (.05,.02,.04,.03,.04),
    (.06,.03,.05,.04,.05),
    (.06,.03,.05,.04,.05),
    (.06,.03,.05,.04,.05),
    (.06,.03,.05,.04,.05),
]
POOLED_LIMITS = dict(zip(KEYS, LIMITS[0]))
SEED_BASE = 127900000
'''+s[s.index('NORM_LIMIT ='):]
s=s.replace('TRIPLETS_PER_REGIME = 32','TRIPLETS_PER_REGIME = 128').replace('27900000 +','SEED_BASE +').replace('16 Hidden Regimes x 32','4 Hidden Regimes x 128')
s=s.replace('RX >= 0.13','RX >= 0.18').replace('C_vals.append(np.abs(CX - CY))','C_vals.append(np.abs(CX - CY)[~(q_mask | a_mask)])')
for c in 'xy':
 s=s.replace(f'np.sum(p{c}[:, :, fmask], axis=1)',f'p{c}[:, :, fmask]')
s=s.replace('np.linalg.norm(PX - PY, axis=1)','np.linalg.norm(PX - PY, axis=(1,2))')
s=s[:s.index('            mE =')]+'''            means = {k: float(x.mean()) for k,x in zip(KEYS, (rE,rQ,rA,rC,rP))}
            limits = dict(zip(KEYS, LIMITS[r_idx+1]))
            ok = reg_max_norm <= NORM_LIMIT and all(means[k] <= limits[k] for k in KEYS)
            detail = " ".join(f"{k}={means[k]:.6f}(<={limits[k]})" for k in KEYS)
            add_case(spec["name"], spec["family"], ok, detail,
                     dict(means, limits=limits, max_norm=reg_max_norm,
                          n_quiet=len(rQ), n_active=len(rA), n_transition=len(rC)))

'''+s[s.index('        peak_child_mib',s.index('            mE =')):]
s=s.replace('3072.0  # 3 GiB','512.0').replace('peak_memory_under_3gib','peak_memory_under_512mib')
s=s.replace('        self.proc.stdin.write(payload)','''        pending = memoryview(payload)
        while pending:
            sent = self.proc.stdin.write(pending)
            if not sent:
                raise BrokenPipeError("runner input closed")
            pending = pending[sent:]''')
p.write_text(s)
