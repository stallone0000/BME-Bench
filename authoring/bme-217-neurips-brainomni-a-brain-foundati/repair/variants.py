from pathlib import Path
import textwrap
s=Path('low.inc').read_text()
start=s.index('        # Reprice')
b=s.index('        # At fixed')
end=s.index('        # Exact')
loop=s.index('        for _ in range(2):')
reprice=s[s.index('            center = (z'):b]
beam=s[b:end]
iteration=s[:loop]+'''        for sweep in range(3):
'''+textwrap.indent(beam.replace('for parity in (0, 1, 0, 1):','for parity in (0, 1):'),'    ')+'''            if sweep == 2:
                break
'''+reprice+s[end:]
Path('sweeps.inc').write_text(iteration)
rerank='''                # Rescore the most promising paths on absolute field error.
                old = q[:, t] - z[:, t]
                offset = center - z[:, t]
                errors = paths + offset[order].T[:, None, :]
                errors = np.concatenate((errors, old[order].T[:, None, :]), axis=1)
                field = errors @ L[:, order].T
                score = np.abs(field).sum(axis=-1)
                for shift in (-1, 1):
                    valid = (t+shift >= 0) & (t+shift < T)
                    ref = (L @ (q-z))[:, t[valid]+shift]
                    score[valid] += .21*np.abs(field[valid]-ref.T[:, None, :]).sum(axis=-1)
                best = score.argmin(axis=1)
                q[order[:, None], t] = z[order[:, None], t]+errors[np.arange(len(t)),best].T
'''
r=iteration[:iteration.index('                best = costs')]+rerank+iteration[iteration.index('            if sweep'):]
Path('rerank.inc').write_text(r)
