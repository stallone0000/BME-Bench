from pathlib import Path
p=Path("candidate/recover.txt")
s=p.read_text()
s=s.replace('    raw, white =', '    raw, white =')
s=s.replace(' + 10 * count', ' + 35 * count')
s=s.replace('    gram += smooth * np.kron(np.outer(diff, diff), np.diag([600.0] + [3600.0] * (k - 1)))','''    # Empirical Bayes prior for path modulation. Use the observed echo
    # strength plus an uncertainty floor. A weak or spurious echo needs
    # stronger evidence to support fast fluctuations.
    precision = 1 / (0.012**2 + (0.30 * mean)**2)
    precision[0] = 125.
    gram += smooth * np.kron(np.outer(diff, diff), np.diag(6*precision))''')
s=s.replace('    reg = np.array([40.0] + [200.0] * (k - 1))','    reg = .4*precision')
s=s.replace('0.54 / max(rate, 0.1)', '0.52 / max(rate, 0.1)')
s=s.replace('        raw = signal.resample_poly', '''        # The local normal equations are too small for threaded BLAS.
        with blas.limit(limits=1, user_api="blas"):
            return reconstruct(self, phone)


from threadpoolctl import ThreadpoolController

blas = ThreadpoolController()


def reconstruct(self, phone):
        raw = signal.resample_poly''')
s=s[:s.index('def reconstruct')]+''.join(l[4:] if l.startswith('    ') else l for l in s[s.index('def reconstruct'):s.index('from functools')].splitlines(True))+s[s.index('from functools'):]
p.write_text(s)
