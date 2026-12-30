"""Fail closed on incomplete evidence, protocol-only failures, or loose limits."""
import json, sys
from pathlib import Path
import math
from statistics import mean
here = Path(__file__).resolve().parent
logs = here/'logs'/'round1'
modes = ['dilution','retention','replacement','slow']
controls = ['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
oracles = ['oracle_dev','oracle_fresh']
def result(label):
    obj=json.loads((logs/label/'results.json').read_text())
    assert obj['reward']==float((logs/label/'reward.txt').read_text())
    assert obj['counts']['total']==(26 if label=='original' else 39)
    return obj

def headroom(obj):
    out={}
    for key,r in obj['axes'].items():
        fields=['influx','burden'] if 'influx' in r else ['pooled','extreme']
        for field,lim in zip(fields,r['limits']):
            val=r[field]
            out[f'{key} {field}']=(lim,val,100*(1-(lim/val if key=='advantage' else val/lim)))
    return out

def resource(obj):
    wall=obj['total_verify_sec']
    row=next(r for r in obj['cases'] if r['id']=='resources')
    return wall,1200/wall,row['engine_wall_sec'],200/row['engine_wall_sec'],row['peak_child_rss_gib']

def crosscheck(obj):
    cases=obj['cases']
    atlas=[r for r in cases if r.get('serial_mse')]
    engines=[r for r in cases if 'delta_ll' in r]
    assert len(atlas)==18 and len(engines)==10
    for field in ['tree','order','calls','mixtures','engine_tree','advantage']:
        if field in ('engine_tree','advantage'):
            v=[x['engine_tree_err' if field=='engine_tree' else 'delta_ll'] for x in engines]
        else:
            v=[x['loss'][field] for x in atlas if x['loss'][field] is not None]
        r=obj['axes'][field]
        assert math.isclose(mean(v),r['pooled'])
        assert (min if field=='advantage' else max)(v)==r['extreme']
    for j,field in enumerate(['influx','burden']):
        for mode in modes+['pooled']:
            cells=[x['serial_mse'][k][j] for x in atlas for k in (modes if mode=='pooled' else [mode])]
            assert math.isclose(math.sqrt(mean(cells)),obj['axes'][mode][field])

def signature(obj):
    return (obj['axes'],obj['invariants'],
            [{k:v for k,v in row.items() if not k.endswith(('_sec','_gib'))} for row in obj['cases']])

if __name__=='__main__':
    orig=result('original')
    saved=json.loads((here/'r0_winner/original.json').read_text())
    assert orig['reward']==saved['reward']==1
    for key,r in orig['axes'].items():
        for field,value in r.items():
            if field!='total_runtime_sec':
                assert value==saved['axes'][key][field]
    print('Historical replay matches archived quality scores.')
    for name in controls:
        out=result(name)
        crosscheck(out)
        assert out['reward']==0 and out['invariants']['serial_protocol']
        assert not any(out['axes'][k]['passed'] for k in modes)
        if name in controls[:3]:
            assert all(out['invariants'].values())
            assert all(out['axes'][k]['passed'] for k in ['engine_tree','advantage','tree','order','calls','mixtures'])
        if name=='standalone_bypass':
            assert not out['invariants']['native']
        print(name,'reward',out['reward'],'all four regime failures confirmed')
    for name in oracles:
        first=result(name)
        repeat=result(name+'_repeat')
        for obj in (first,repeat):
            crosscheck(obj)
            print(name,obj['reward'],resource(obj))
            assert obj['reward']==1 and obj['counts']['pass']==39
            assert all(15<=v[2]<=24 for v in headroom(obj).values())
            assert resource(obj)[1]>=4 and resource(obj)[3]>=4
        assert signature(first)==signature(repeat)
        print(name,'identical quality scores, cases and response digests')
