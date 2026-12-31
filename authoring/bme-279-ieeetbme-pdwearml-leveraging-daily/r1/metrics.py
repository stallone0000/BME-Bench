import sys, json
from pathlib import Path
def rows(run):
    cases=json.loads((Path(run)/'results.json').read_text())['cases']
    regimes=[c['metrics'] for c in cases if c['name'].startswith('R')]
    pooled={c['name'][-1]:c['metrics']['value'] for c in cases if c['name'].startswith('pooled_')}
    return [[row[k] for k in 'EQACP'] for row in [pooled]+regimes]
if __name__=='__main__':
    for run in sys.argv[1:]:
        print(run)
        for r in rows(run):print(' '.join(f'{v:.6f}' for v in r))
