"""Fail closed on incomplete evidence, protocol-only failures, or loose limits."""
import json, sys
from pathlib import Path
import math
from statistics import mean
here = Path(__file__).resolve().parent
logs = here/'logs'/'round2'
modes = ['dilution','retention','replacement','slow']
controls = ['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
oracles = ['dev','fresh']
def result(label):
    obj=json.loads((logs/label/'results.json').read_text())
    assert obj['reward']==float((logs/label/'reward.txt').read_text())
    assert obj['counts']['total']==39
    return obj

def headroom(obj):
    out={}
    for key,r in obj['axes'].items():
        fields=['influx','burden','late'] if 'influx' in r else ['pooled','extreme']
        for field,lim in zip(fields,r['limits']):
            val=r[field]
            out[f'{key} {field}']=(lim,val,100*(1-(lim/val if key=='advantage' else val/lim)))
    return out

def resource(obj):
    wall=obj['total_verify_sec']
    row=next(r for r in obj['cases'] if r['id']=='resources')
    return wall,1500/wall,row['engine_wall_sec'],240/row['engine_wall_sec'],row['peak_child_rss_gib']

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
    for j,field in enumerate(['influx','burden','late']):
        for mode in modes+['pooled']:
            cells=[x['serial_mse'][k][j] for x in atlas for k in (modes if mode=='pooled' else [mode])]
            assert math.isclose(math.sqrt(mean(cells)),obj['axes'][mode][field])

def signature(obj):
    return (obj['axes'],obj['invariants'],
            [{k:v for k,v in row.items() if not k.endswith(('_sec','_gib'))} for row in obj['cases']])

if __name__=='__main__':
    orig=result('archived')
    saved=json.loads((here/'r1_winner/original.json').read_text())
    assert orig['reward']==saved['reward']==1
    for key,r in orig['axes'].items():
        for field,value in r.items():
            if field!='total_runtime_sec':
                assert value==saved['axes'][key][field]
    assert [r.get('transcript_sha256') for r in orig['cases']]==[r.get('transcript_sha256') for r in saved['cases']]
    assert 'PASS' in (logs/'protocol.log').read_text()
    print('Historical replay matches archived quality scores.')
    for name in controls:
        out=result(name)
        crosscheck(out)
        assert out['reward']==0 and out['invariants']['serial_protocol']
        assert not any(out['axes'][k]['passed'] for k in modes)
        assert not out['axes']['pooled']['passed']
        if name=='r1_winner':
            for k in ['engine_tree','advantage','tree','order','calls','mixtures']:
                for key in ['pooled','extreme']:
                    assert out['axes'][k][key]==orig['axes'][k][key]
        if name in controls[:3]:
            assert all(out['invariants'].values())
            assert all(out['axes'][k]['passed'] for k in ['engine_tree','advantage','tree','order','calls','mixtures'])
        if name=='standalone_bypass':
            assert not out['invariants']['native']
        print(name,'reward',out['reward'],'all four regime failures confirmed')
    old=json.loads((here/'calibration/r2a/logs/fresh/results.json').read_text())
    reg=result('regression')
    crosscheck(reg)
    assert reg['reward']==1 and old['reward']==0
    assert min(resource(reg)[1],resource(reg)[3])>=4
    assert all(15<=v[2]<=24 for v in headroom(reg).values())
    prev,current=[next(x for x in res['cases'] if x['id'].startswith('R18')) for res in (old,reg)]
    assert prev['n_dbl_pred']<prev['n_dbl'] and current['dbl_err']==0
    print('Retained calibration failure now passes',prev['loss']['mixtures'],current['loss']['mixtures'])
    for name in oracles:
        first=result(name)
        repeat=result(name+'_repeat')
        for obj in (first,repeat):
            crosscheck(obj)
            print(name,obj['reward'],resource(obj))
            assert obj['reward']==1 and obj['counts']['pass']==39
            assert len(headroom(obj))==27
            assert all(15<=v[2]<=24 for v in headroom(obj).values())
            assert resource(obj)[1]>=4 and resource(obj)[3]>=4
            for row in obj['cases']:
                if 'loss' in row:
                    assert row['runtime_sec']<=(45 if row['n']>=200 else 22.5)
                    assert row['monitor_sec']<=30
                elif 'delta_ll' in row: assert row['runtime_sec']<=22.5
                elif row['id']=='I1_clean_build': assert row['runtime_sec']<=80
        assert signature(first)==signature(repeat)
        print(name,'identical quality scores, cases and response digests')
