from pathlib import Path
import sys,re,json,hashlib
r=Path(__file__).resolve().parent
a=r.parent
t=a.parents[1]/'tasks'/a.name
read=lambda label:json.loads((r/(label+'.json')).read_text())
def wall(label):
    s=(r/(label+'.log')).read_text()
    m=re.search(r'real\s+(\d+)m([\d.]+)s',s)
    return round(60*int(m.group(1))+float(m.group(2)),3)
def reward(label):
    return float((r/(label+'.log')).read_text().strip().splitlines()[-2])
def memory(label):
    return int((r/(label+'.log')).read_text().strip().splitlines()[-1])/(1024**2)
def margins(label):
    return [(x['id'],100*(1-x['value']/x['ceiling'])) for x in read(label)['cases'] if 'value' in x and x['value'] is not None]
def brief(label):
    info=read(label)
    hr=margins(label)
    print(label,reward(label),info['counts'],wall(label),info['summary']['completed_sessions'])
    if hr:
        print('range',min(x for _,x in hr),max(x for _,x in hr))
        print('outside',[(k,round(x,3)) for k,x in hr if not (15<=x<=24)])
def failure_count(label):
    z=read(label)
    return sum(1 for name,row in z['families'].items() if name.startswith('regime_') and row['fail']>0)
def archive_check():
    src=next((a.parents[1]/'synth/harbor-jobs/bme-sol-bme-168-miccai-tfusopera-r1-a1-1798603443').glob('bme-168*/verifier/results.json'))
    orig=json.loads(src.read_text())
    got=read('archived')
    assert orig['counts']==got['counts']==dict(total=72,**{'pass':72},fail=0)
    for k in ('regime_means','pooled_means','max_peak_rel_err','completed_sessions'):
        assert orig['summary'][k]==got['summary'][k],k
    for path in (a/'a-controls/r1_winner/models').glob('*.py'):
        assert hashlib.sha256(path.read_bytes()).hexdigest()+' '+path.name in (r/'recovery.log').read_text()
    assert reward('archived')==1
    print('Archived trial matched on 42 metrics, maximum peak error and case counts. All four recovered files match their digests.')
def verify(manifest):
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert {str(p.relative_to(t)):sha(p) for p in t.rglob('*') if p.is_file()}==read(manifest+'-manifest')
    assert 'Interface OK' in (r/'smoke.log').read_text()
    archive_check()
    for lab in oracles:
        result=read(lab)
        assert reward(lab)==1 and result['counts']['fail']==0
        assert result['summary']['completed_sessions']==304
        assert len(margins(lab))==30
        assert all(15<=x<=24 for _,x in margins(lab)),lab
        assert 4*wall(lab)<=540 and 4*result['summary']['elapsed_sec']<=540
    for pair in ('dev','fresh'):
        first,second=map(read,(pair+'1',pair+'2'))
        for k in ('regime_means','pooled_means','max_peak_rel_err','response_sha256'):
            assert first['summary'][k]==second['summary'][k]
    for lab in controls:
        result=read(lab)
        assert reward(lab)==0 and result['counts']['fail']>0
        if lab in controls[:4]:
            if 'early_stop' in result['summary']:
                assert lab in ('r1_winner','decoupled_or_static')
                assert result['summary']['completed_sessions']==64
                assert len([x for x in result['cases'] if 'lower_bound' in x and x['lower_bound']>x['ceiling']])==4
            else:
                assert result['summary']['completed_sessions']==304
                assert all(x['passed'] for x in result['cases'] if x['id'].endswith('.commission'))
            assert failure_count(lab)==4
            assert all(x['passed'] for x in result['cases'] if 'value' not in x and 'lower_bound' not in x)
    print('PASS. Frozen task, all Docker returns, headroom, full output digests, resource budgets, regime discrimination and archive identity.')
oracles=['dev1','dev2','fresh1','fresh2']
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','local_unwrap','standalone_bypass','nop']
if __name__=='__main__':
    for label in sys.argv[1:] or oracles:
        brief(label)
