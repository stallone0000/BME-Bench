from pathlib import Path
import json
root=Path('runs-r1')
limits={r.split('|')[1].strip():list(map(float,r.split('|')[2:-1])) for r in Path('table').read_text().splitlines()}
metrics=['Field','Secondary','Wall','Continuity','Momentum','Blind']
def load(folder):
    return json.loads((root/folder/'results.json').read_text())
def margins(r):
    return {(k,m):100*(1-v/t) for k,values in r['regime_means'].items() for m,v,t in zip(metrics,values,limits[k],strict=True)}
if __name__=='__main__':
    import sys
    for folder in sys.argv[1:]:
        if not (root/folder/'results.json').exists():
            print('pending',folder)
            continue
        r=load(folder)
        h=margins(r)
        print(folder,r['reward'],r['elapsed_sec'])
        for k in limits:print(k,*(f'{h[k,m]:.2f}' for m in metrics))
        print('outside:',[(k,v) for k,v in h.items() if not 15<=v<=24])
