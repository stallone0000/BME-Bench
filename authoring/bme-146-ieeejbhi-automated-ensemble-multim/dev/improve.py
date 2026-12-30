import sys
from pathlib import Path
p=Path(sys.argv[1])
s=Path(sys.argv[2]).read_text().replace('    eye = np.eye(k)','    pool = []\n    visited = set()')
s=s.replace('        # Greedy', '''        # Greedy''')
s=s.replace('        for it in range(steps+1):','''        if rep >= 3 and rep%3:
            ids = pool[rng.integers(min(5,len(pool)))][1].copy()
        record = np.inf
        for it in range(steps+1):''')
s=s.replace('            if loss < best:', '''            visited.add(tuple(sorted(ids)))
            if loss < record:
                record = loss
                saved = ids.copy()
            if loss < best:''')
s=s.replace('''            z = np.argmin(value)
            if value[z] >= -1e-14:
                break
            ids[i[z]] = j[z]''','''            order = np.argsort(value)
            for z in order:
                if not np.isfinite(value[z]): break
                trial = ids.copy()
                trial[i[z]] = j[z]
                if tuple(sorted(trial)) not in visited:
                    ids = trial
                    break
            else:
                break
            if not np.isfinite(value[z]): break
        pool.append((record,saved))
        pool.sort(key=lambda pair:pair[0])''')
p.write_text(s)
