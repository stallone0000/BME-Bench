"""Private post-run assertions. Uses the actual Docker verifier reports."""
from pathlib import Path
import json, re
here = Path(__file__).resolve().parent
data = here/'final'
seed = int((here/'validation_seed').read_text())
cases = ['oracle','repeat',f'val-{seed}','r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','point']
rows = {}
for case in cases:
    d=json.loads((data/(case+'.json')).read_text())
    log=(data/(case+'.log')).read_text()
    m=re.search(r'real\s+(\d+)m([\d.]+)s',log)
    wall=60*int(m.group(1))+float(m.group(2))
    assert d['counts']['total']==80
    assert d['reward']==float(case in cases[:3])
    fails=[r for r,x in d['regimes'].items() if not x['passed']]
    metrics={k:v['value'] for k,v in d['pooled'].items()}
    info=dict(reward=d['reward'],checks=d['counts'],wall=wall,receiver=d['resource'],pooled=metrics,failed_regimes=fails)
    rows[case]=info
    if case in cases[:3]:
        assert wall<=150 and d['resource']['receive_elapsed_sec']<=120
        losses = {'pooled': {k:v['headroom_pct'] for k,v in d['pooled'].items()}}
        for name,row in d['regimes'].items():
            losses[name]={k:100*(1-x/row['caps'][k]) for k,x in row['losses'].items()}
        worst = {k:min(row[k] for name,row in losses.items() if name!='pooled') for k in metrics}
        info['margins']=losses
        info['worst']=worst
        print(case,'binding',losses['pooled'],worst)
        print('all margins', min(map(min,(row.values() for row in losses.values()))),max(map(max,(row.values() for row in losses.values()))))
    if case=='oracle': ref=d
    if case=='repeat':
        assert d['pooled']==ref['pooled'] and d['regimes']==ref['regimes']
    if case=='standalone_bypass':
        assert d['families']['F7_integrity_antibypass']['fail']==1 and d['pooled']==ref['pooled']
    if case in ('r0_winner','strong_competent_baseline'):
        assert len(fails)>=4 and d['resource']['returncode']==0 and len(metrics)==6
        assert all(d['families'][k]['fail']==0 for k in ['F7_integrity_antibypass','F8_contract_boundary_resource'])
    print(case, d['reward'],d['counts'],wall,len(fails))
(here/'evidence.json').write_text(json.dumps(rows,indent=2)+'\n')
for case in cases[:3]:
    row=rows[case]
    assert all(15<=x<=24 for x in [*row['margins']['pooled'].values(),*row['worst'].values()])
    assert all(15<=x<=28 for v in row['margins'].values() for x in v.values())
