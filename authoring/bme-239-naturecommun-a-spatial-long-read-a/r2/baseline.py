from pathlib import Path
import shutil
dst=Path('../a-controls/strong_competent_baseline')
for p in Path('../../../tasks',Path.cwd().parent.name,'solution').glob('*'):
    shutil.copy2(p,dst)
p=dst/'umi_filtering.py'
s=p.read_text().replace('        self.assigned = {}','        self.assigned = {}\n        self.committed = defaultdict(lambda: defaultdict(list))')
s=s[:s.index('        return {k:sorted')] + '''
        # Guard against recombination. Prefer a family with multiple
        # compatible observations over a competing singleton at another site.
        history = self.committed[self.gene]
        result = {}
        for key, reads in bins.items():
            calls = history[key] + reads
            kept = []
            start = self.fragment_starts.get(key)
            for m in reads:
                blocks = m.corrected_exons
                end = blocks[-1][1]
                def agrees(other):
                    ob = other.corrected_exons
                    return (abs(ob[-1][1]-end)<=8 and
                            ob[-2][1]==blocks[-2][1] and ob[-1][0]==blocks[-1][0])
                peers = sum(map(agrees, calls))
                if peers == 1:
                    if start is not None and not (21 <= end-start <= 214):
                        continue
                    if len(calls)>=3 or history[key]:
                        continue
                kept.append(m)
            if kept:
                result[key] = sorted(kept, key=lambda m:m.read_id)
                history[key].extend(kept)
        return result
'''
p.write_text(s)
