#!/usr/bin/python3
"""Recompute both locks from per-epoch numerators, independently of grade.py."""
from fractions import Fraction as R
from pathlib import Path
import json,sys,hashlib
r=Path(__file__).resolve().parent
a=r.parent
t=a.parents[1]/'tasks'/a.name
costs=['storage','build_writes','read_traffic','false_dispatches','quarantine_peak','transfer']
table=[line.split('|') for line in (t/'environment/CONTRACT.md').read_text().splitlines() if 'arithmetic mean' in line and line.startswith('|') or '| maximum |' in line]
assert len(table)==6
limits=[[R(line[i].strip()) for line in table] for i in (4,5)]
def audit(name):
    result=json.loads((r/name/'results.json').read_text())
    reward=(r/name/'reward.txt').read_text().strip()
    assert not any(c['family']=='verifier_internal' for c in result['cases'])
    scored=[c for c in result['cases'] if 'metrics' in c]
    report=dict(counts=result['counts'],reward=reward,elapsed=result['elapsed_sec'])
    if name=='nop':
        assert reward=='0.0' and result['counts']['fail']>0
        return report
    raw=[c for c in result['cases'] if c['name']=='full_stream']
    assert len(raw)==6
    assert len(scored)==6
    traces=[]
    for c in scored:
        assert len(c['epochs'])==5
        inputs=json.loads((r/'inputs.json').read_text())
        assert [ep['input_digest'] for ep in c['epochs']]==inputs['fresh' if name.startswith('fresh') else 'dev'][c['family']]
        active=0
        values=[]
        for e,h in enumerate(c['epochs']):
            assert h['ok'] and h['E']<=35000000 and h['storage_bits']==h['sum_meta']+64*h['sum_n']
            active+=sum(h['uploaded'])-sum(h['retired'])
            assert active==h['storage_bits']
            pins=[sum(k['retired'][d] for k in c['epochs'][max(0,e-2):e+1]) for d in range(3)]
            assert h['pinned']==pins and h['quarantine']==3*max(pins)
            assert e or h['quarantine']==0
            assert h['transfer']==3*max(h['uploaded'])
            assert h['traffic']==192*max(h['channel_reads']) and sum(h['channel_reads'])==h['sum_h']
            E,B=h['E'],h['B']
            values.append([R(h['storage_bits'],E),R(h['sum_hm'],E),R(h['traffic'],B),R(h['F'],B*h['W']),R(h['quarantine'],E),R(h['transfer'],E)])
        assert sum(row["E"] for row in c["epochs"])<=88000000
        assert sum(x['out_bytes'] for x in c['epochs'])<=384*1024*1024
        trace=[sum(v)/5 if j<4 else max(v) if j==4 else sum(v[1:])/4 for j,v in enumerate(zip(*values))]
        traces.append(trace)
        assert [float(v) for v in trace]==[c['metrics'][k] for k in costs]
        assert c['passed']==all(v<=u for v,u in zip(trace,limits[1]))
    report['failed_regimes']=[c['family'] for c in scored if not c['passed']]
    report['max_stream_sec']=max(c['runtime_sec'] for c in scored)
    report['costs']={c['family']:list(map(float,m)) for c,m in zip(scored,traces)}
    for idx,lock in enumerate(['metrics_mean','metrics_max']):
        if len(scored)!=6: continue
        vals=[sum(v)/6 if idx==0 else max(v) for v in zip(*traces)]
        assert [float(v) for v in vals]==[result[lock][k]['value'] for k in costs]
        if idx==0:
            assert [c['passed'] for c in result['cases'] if c['family']=='pooled']==[v<=u for v,u in zip(vals,limits[idx])]
        assert list(map(float,limits[idx]))==[result[lock][k]['limit'] for k in costs]
        report[lock]=[float(v) for v in vals]
        report[lock+'_margin']=[float(100*(1-v/u)) for v,u in zip(vals,limits[idx])]
    all_margins=[float(100*(1-v/u)) for row in traces for v,u in zip(row,limits[1])]
    report['individual_margin_range']=[min(all_margins),max(all_margins)]
    if name in ('r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass'):
        assert reward=='0.0'
        if name=='standalone_bypass':
            failed=[c['name'] for c in result['cases'] if not c['passed']]
            assert failed==['unit_and_buildSingleIBF_antibypass']
        else:
            assert len(report['failed_regimes']) >= (1 if name=='r1_winner' else 4)
            assert all(c['passed'] for c in result['cases'] if c['family'] in ('integrity_antibypass_determinism','exact_semantics_boundary'))
    else:
        assert reward=='1.0' and result['counts']['fail']==0
        assert report['elapsed']<=180 and report['max_stream_sec']<=25
        report['outputs']=[c['digests'] for c in scored]
    return report
if __name__=='__main__':
    names=sys.argv[1:] or ['dev','fresh','dev-repeat','fresh-repeat','r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
    proof={}
    for name in names:
        print(name,flush=True)
        q=proof[name]=audit(name)
        for k in ('reward','elapsed','max_stream_sec','failed_regimes','metrics_mean_margin','metrics_max_margin','individual_margin_range'):
            if k in q: print(' ',k,q[k])
    if len(sys.argv)==1:
        for n in ('dev','fresh'):
            assert proof[n]['outputs']==proof[n+'-repeat']['outputs']
            assert all(15<=x<=24 for k in ('metrics_mean_margin','metrics_max_margin') for x in proof[n][k])
            assert 15<=proof[n]['individual_margin_range'][0]<=proof[n]['individual_margin_range'][1]<=24
        assert proof['dev']['outputs']!=proof['fresh']['outputs']
        assert proof['standalone_bypass']['costs']==proof['dev']['costs']
        assert proof['strong_competent_baseline']['failed_regimes']==list(proof['dev']['costs'])
        (r/'proof.json').write_text(json.dumps(proof,indent=2)+'\n')
