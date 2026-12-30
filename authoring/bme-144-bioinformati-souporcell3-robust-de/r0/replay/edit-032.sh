python3 - <<'PY'
p='cluster.py'
s=open(p).read()
s=s.replace('for _ in range(7):','for attempt in range(14):')
s=s.replace('        size = min(220, len(eligible))','        size = min(256, len(eligible))')
s=s.replace('        accepted = []\n        for j in order:', '''        accepted = []
        target = max(7., value.max() * .22)
        limit = 7 if attempt < 3 else 5
        for j in order:''')
s=s.replace('            if strength[j] >= 5 and value[j] >= 10 or not accepted:\n                accepted.append(j)\n            if len(accepted) + members.shape[1] == k:', '''            if (strength[j] >= 5 and value[j] >= target) or not accepted:
                accepted.append(j)
            if len(accepted) == min(limit, k - members.shape[1]):''')
s=s.replace('        explained = singlet > floor','        explained = singlet > floor - .6')
s=s.replace('            explained |= doublet > floor + 3','            explained |= doublet > floor + 2.')
open(p,'w').write(s)
PY
