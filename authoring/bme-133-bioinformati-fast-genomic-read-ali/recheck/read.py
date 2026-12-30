from pathlib import Path
import json
base=Path(__file__).resolve().parent
def load(n):
    return json.loads((base/n/'results.json').read_text())
def split(n):
    cs=load(n)['cases']
    return [c for c in cs if 'means' in c], [c for c in cs if 'limit' in c]
def failed(n):
    regs,sc=split(n)
    return {r['name']:''.join(k for (k,v),c in zip(r['means'].items(),sc[4:]) if v>c['limit']+1e-10) for r in regs}
controls='nop standalone_bypass decoupled_or_static strong_competent_baseline mass93 adaptive replay-adaptive retuned'.split()
if __name__=='__main__':
 for n in ['dev1','dev2','fresh1','fresh2']+controls:
    if not (base/n/'results.json').exists():continue
    r,s=split(n)
    print(n,load(n)['counts'],[round(c['value'],6) for c in s if c['value']!=None])
    if n.startswith(('dev','fresh')): print([round((1-c['value']/c['limit'])*100,2) for c in s if c['value']!=None])
    elif r:print(list(failed(n).values()))
