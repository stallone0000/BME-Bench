import json,hashlib,sys,re
from pathlib import Path
root=Path(__file__).resolve().parent
def load(name):
    return json.loads((root/name/'results.json').read_bytes())['cases']
def summarize(names):
    allrows=[load(n) for n in names]
    hard=dict(command=1.78,realized=1.78,speed=3.83,accel=13.95,position=1.96,rotation=1.59,obstacle=.54,selfgap=3.8)
    local=dict(zip("PRVAJ",[1.12,.88,1.42,4.84,25.3]))
    pool=dict(zip("PRVAJ",[.795,.67,1.13,2.95,12.85]))
    print('|Axis|Limit|'+''.join(n+'|Margin|' for n in names))
    print('|---|---|'+'---:|---:|'*len(names))
    for label,limits in [('peak',hard),('scan',local),('pooled',pool)]:
        for k,v in limits.items():
            floor=k in ['obstacle','selfgap']
            print('|',label,k,'|','≥' if floor else '≤',v,end='|')
            for rows in allrows:
                val=rows[-1]['metrics'][k] if label=='pooled' else (min if floor else max)(r['metrics'][k] for r in rows[:-1])
                print(f'{val:.6f}|{(val/v-1)*(100 if floor else -100):.2f}%',end='|')
            print()
if __name__=='__main__': summarize(sys.argv[1:])
