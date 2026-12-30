import numpy as np,json,sys
from pathlib import Path
root=Path(__file__).resolve().parent/'runs/r2'
def stats(run):
    data=json.loads((root/run/'results.json').read_text())
    cases = data['cases'][-25:]
    values=np.array([r['detail']['value'] for r in cases]).reshape(5,5)
    raw=np.array([r['detail']['per_seq_raw'] for r in cases[:20]]).reshape(4,5,6).transpose(0,2,1)
    return values,raw,data
if __name__=='__main__':
    for name in sys.argv[1:]:
        if not (root/name/'results.json').exists():
            print(name,'in progress')
            continue
        scores,raw,data=stats(name)
        print(name,data['counts'],data['summary']['verifier_sec'])
        print(np.round(scores*[1000,10000,100000,10000,1000],3))
        print('cv',np.round(raw.std(1)/raw.mean(1),2))
        print(np.round(raw[:,:,0]*1000,1))
