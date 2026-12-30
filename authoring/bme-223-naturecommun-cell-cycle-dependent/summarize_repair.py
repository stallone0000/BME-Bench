import json
from pathlib import Path
root=Path(__file__).resolve().parent/'repair'
axes=['bridge','linear','circle','phase_pair','dosage']
def read(label):
    return json.loads((root/label/'results.json').read_text())
def margins(d):
    return {(name,k):100*(1-x[k]/x[k+'_ceiling']) for name,x in d['metrics'].items() for k in axes}
def failed(d):
    return {name:[k for k in axes if x[k]>x[k+'_ceiling']] for name,x in d['metrics'].items()}
if __name__=='__main__':
    for name in ['dev1','fresh1','dev2','fresh2','strong_competent_baseline','map_order','r1_winner','decoupled_or_static','standalone_bypass','nop']:
        if not (root/name/'results.json').exists():continue
        d=read(name)
        print(name,d['counts'])
        print([c['detail'] for c in d['cases'] if not c['pass'] and c['id'].endswith('exec_format')][:2])
        if name.startswith(('dev','fresh')):
            m=margins(d)
            print(min(m.values()),max(m.values()),{k:v for k,v in m.items() if not 15<=v<=24})
        elif name in ['strong_competent_baseline','map_order']:
            print(failed(d))
