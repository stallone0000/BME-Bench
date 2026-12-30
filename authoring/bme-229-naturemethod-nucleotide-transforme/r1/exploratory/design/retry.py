from pathlib import Path
from textwrap import indent
s=Path('v3').read_text()
p=s.index('        if h is None:\n            ids')
q=s.index('        ids = ids.sort()')
r=s.index('        return ids, conserve(')
u=s[p:q].replace('            for j in range(min(3,9-len(h.retired))):','''            for j in range(min(3 + (trial % 2),9-len(h.retired))):
                if j==3 and deficit(hit[ids].sum(0))==0 and trial==0:
                    break''').replace('min(3 + (trial % 2),','min(4,').replace('and trial==0:', 'and trial%2==0:').replace('                uncovered =','                score *= jitter\n                uncovered =').replace('                ok =','                gain += (jitter-1)*gain.abs().mean()\n                ok =')
s=s[:p]+'''        rng = torch.Generator().manual_seed(615)
        def choose(trial):
            jitter = (.22*trial*torch.randn(n, dtype=torch.double, generator=rng)).exp()
            legal = eligible.clone()
'''+indent(u,'    ')+'''            return ids.sort().values

        def fit(ids):
'''+indent(s[s.index('        initial =',q):r],'    ')+'''            bias = conserve(refine(initial-initial.mean(-1,keepdim=True)))
            return bias, energy(bias,None).abs().max().item()

        seen = set()
        best = float("inf")
        for trial in range(12):
            ids = choose(trial)
            key = tuple(ids.tolist())
            if key in seen or deficit(hit[ids].sum(0)) > 0:
                continue
            seen.add(key)
            bias, error = fit(ids)
            if error < best:
                best, answer = error, (ids, bias)
            if best < 1e-7:
                break
        return answer
'''
s=s.replace('        legal = idx != 0','        eligible = idx != 0').replace('            legal[h.retired]', '            eligible[h.retired]')
Path('body').write_text(s)
