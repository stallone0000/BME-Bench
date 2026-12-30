"""Offline cross-check of the exact frozen run receipts, including contract ceilings."""
from pathlib import Path
import hashlib,json,re,statistics
base=Path(__file__).resolve().parent
task=base.parents[1]/'tasks'/base.name
root=base/'runs/r1/locked'
oracles=['dev1','dev2','fresh1','fresh2']
negative=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
def read(name):
    return json.loads((root/name/'results.json').read_text())

def check():
    for row in (base/'PUBLIC-HANDOFF.md').read_text().splitlines():
        if re.match('[0-9a-f]{64}  ', row):
            h,p=row.split('  ')
            assert hashlib.sha256((task/p).read_bytes()).hexdigest()==h
    s=(task/'environment/CONTRACT.md').read_text().split('| Scope |')[1]
    table={}
    for line in s.splitlines()[2:]:
        name,*vs=[x.strip() for x in line.strip('|').split('|')]
        table[name.lower().replace(' ','_')]=list(map(float,vs))
    for n in oracles+negative:
        d=read(n)
        f=root/n
        elapsed=int(re.search('elapsed_ns (\\d+)',(f/'run.log').read_text())[1])/1e9
        print(n,d['reward'],elapsed)
        assert float((f/'reward.txt').read_text())==d['reward']==float(n in oracles)
        assert len(d['streams'])==192 and all(z['error'] is None for z in d['streams'])
        assert len(d['cases'])==17
        assert d['combined_peak_rss_mib']<=3072
        assert table['pooled']==list(d['pooled_limits'].values())
        for key,lim in d['regime_limits'].items():
            assert table[key]==list(lim.values())
        assert all(c['passed'] for c in d['cases'] if c['family']=='workspace_integrity')
        if n in oracles:
            assert elapsed<150
            assert all(c['passed'] for c in d['cases'])
            for k,row in dict(pooled=d['pooled_metrics'],**d['regime_metrics']).items():
                margins=[100*(1-v/lim) for v,lim in zip(row.values(),table[k])]
                print(k,' '.join('%.2f'%v for v in margins))
                assert all(15<=m<=24 for m in margins)
        if n in negative[:3]:
            assert all(s['train_ok'] and s['phys_ok'] for s in d['streams'])
            assert sum(not c['passed'] and c['id'].endswith('_quantitative_sla') for c in d['cases'])==4
            assert not next(c['passed'] for c in d['cases'] if c['id']=='pooled_regime_sla')
        if n in negative[3:]:
            assert all(s['phys_ok'] and not s['train_ok'] for s in d['streams'])
        for i,(k,means) in enumerate(d['regime_metrics'].items()):
            streams=[s for s in d['streams'] if s['regime_idx']==i]
            assert len(streams)==48
            for key,val in means.items():
                assert abs(val-statistics.mean(s['metrics'][key] for s in streams))<1e-10
        for key,val in d['pooled_metrics'].items():
            assert abs(val-statistics.mean(row[key] for row in d['regime_metrics'].values()))<1e-10
    for label in ('dev','fresh'):
        a,b=[read(label+i) for i in '12']
        for k in ('counts','reward','cases','streams','regime_metrics','pooled_metrics'):
            if k=='cases':
                assert a[k][:-1]==b[k][:-1]
            else:
                assert a[k]==b[k]
    for i in '12':
        fresh=(root/('fresh'+i)/'workloads.py').read_text()
        assert fresh==(task/'tests/workloads.py').read_text().replace('BASE_SEED = 8429137','BASE_SEED = 308161')
    assert 'reproduced exactly' in (root/'recovery.log').read_text()
    assert read('archived_task')['reward']==1.0
    print('All checks passed.')
if __name__=='__main__':
    check()
