from metrics import rows
import sys,json
from pathlib import Path
def audit(run):
    doc=json.loads((Path(run)/'results.json').read_text())
    cases=doc['cases']
    regimes=[c['metrics']['limits'] for c in cases if c['name'].startswith('R')]
    pooled={c['name'][-1]:c['metrics']['limit'] for c in cases if c['name'].startswith('pooled_')}
    locks = [[100*(1-u/lim[k]) for u,k in zip(r,'EQACP')] for r,lim in zip(rows(run),[pooled]+regimes)]
    return locks
if __name__=='__main__':
    for run in sys.argv[1:]:
        print(run)
        for r in audit(run):print(' '.join(f'{v:.3f}' for v in r))
