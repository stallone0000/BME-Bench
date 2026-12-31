from pathlib import Path
import sys,json
d=Path(__file__).parent
names=['view_err','thin_err','diff_err','width_err','shift_err','quiet_err']
def load(name):
    return json.loads((d/'logs'/(name+'.json')).read_text())
def values(j):
    rows=[[j['pooled'][k]['value'] for k in names]]
    for r in ['persistence','readout','collateral','short_arc']:
        rows.append([j['regimes'][r]['means'][k] for k in names])
    return rows
def margins(v,lim):
    return [[100*(1-a/b) for a,b in zip(x,y)] for x,y in zip(v,lim)]
if __name__=='__main__':
    caps=json.loads((d/'limits.json').read_text())
    for run in sys.argv[1:]:
        j=load(run)
        print(run,j['reward'],j['runtime_sec'])
        for x,y in zip(values(j),margins(values(j),caps)):
            print(' '.join('%.6f'%a for a in x),'  ',' '.join('%5.2f'%a for a in y))
