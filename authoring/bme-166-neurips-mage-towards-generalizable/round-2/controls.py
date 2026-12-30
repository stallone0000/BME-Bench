from pathlib import Path
p = Path('../a-controls')
s = Path('early_solver.py').read_text()
a=s.index('        if coupled:\n            C =')
b=s.index('            u =',s.index('        else:\n            u =',a))
c=s.index('        step = .78',b)
s=s[:a]+''.join(l[4:]+'\n' for l in s[b:c].splitlines())+s[c:]
s=s.replace('        coupled = cutoff <= .0004\n        width = 98 if coupled else 82','        width = 82')
s=s[:s.index('        # Map local')]+s[s.index('        projection[:,:,81]'):]
s=s[:s.index('        if coupled:')]+s[s.index('        projection /='):]
s=s[:s.index('        # Local normal')]+'''        # Lag the cap average for one iteration while updating every lead in parallel.
'''+s[s.index('        L = T.transpose'):]
(p/'lagged.py').write_text(s)
