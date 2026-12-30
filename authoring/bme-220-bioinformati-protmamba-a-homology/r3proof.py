from pathlib import Path
import ast,hashlib,json,statistics,subprocess
A=Path(__file__).resolve().parent
T=A.parents[1]/'tasks'/A.name
D=A/'r3'
def load(path):return json.loads(path.read_text())
def result(name):return load(D/name/'results.json')
def rows(d):return [c['metrics'] for c in d['cases'] if c['family'].startswith('regime_') and 'metrics' in c]
def case(d,name):return next(c for c in d['cases'] if c['name']==name)
def summary(d):
    x=rows(d)
    if not x:return {}
    assert len(x)==12
    s=case(d,'suite_mean_ceilings')['metrics']
    m={k:max(r[k] for r in x) for k in s}
    return dict(suite=s,maximum=m,peak=max(r['max_abs'] for r in x))
def thresholds():
    limits={}
    for n in ast.parse((T/'tests/verify_hidden.py').read_text()).body:
        if isinstance(n,ast.Assign) and n.targets[0].id in ('SUITE_CEILINGS','FAMILY_CEILINGS','MAX_EXCURSION'):
            limits[n.targets[0].id]=ast.literal_eval(n.value)
    return dict(suite=limits['SUITE_CEILINGS'],maximum=limits['FAMILY_CEILINGS'],peak=limits['MAX_EXCURSION'])
L=thresholds()
def margins(s):
    r={level:{k:100*(1-v/L[level][k]) for k,v in s[level].items()} for level in ['suite','maximum']}
    r['peak']=100*(1-s['peak']/L['peak'])
    return r
def failures(d):
    return {k:[c['name'] for c in d['cases'] if c['family'].startswith('regime_') and c.get('metrics',{}).get(k,0)>lim] for k,lim in L['maximum'].items()}
runs=['dev-1','dev-2','stress-1','stress-2']
controls=['nop','r3_bypass','r3_static','ctrl6e','ctrl6g','r3_alternating','plain_join']
def check():
    subprocess.run(['sha256sum','--quiet','-c',D/'frozen.sha256'],cwd=T,check=True)
    assert (D/'stress.seed').read_text()!=(D/'calibration.seed').read_text()
    assert (D/'stress.seed').stat().st_mtime_ns>(D/'frozen.sha256').stat().st_mtime_ns
    assert (D/'scalar.log').read_text().count(' pass')==16
    for i in (0,2):
        x,y=[result(k) for k in runs[i:i+2]]
        assert rows(x)==rows(y) and len({r['archive_sha256'] for r in rows(x)})==12
    assert not {r['archive_sha256'] for r in rows(result('dev-1'))}&{r['archive_sha256'] for r in rows(result('stress-1'))}
    for c in runs+controls:
        d=result(c)
        assert float((D/c/'reward.txt').read_text())==d['reward']==float(c in runs)
        if c in runs:
            assert d['counts']['pass']==d['counts']['total']==34
            assert d['elapsed_sec']<=120
            assert case(d,'peak_rss_limit')['metrics']['peak_rss_kib']<=3145728
            r=margins(summary(d))
            assert all(15<=v<=24 for v in [*r['suite'].values(),*r['maximum'].values(),r['peak']]),r
        if c=='plain_join':
            # Extra ablation. Check both suite losses and count actual joint misses.
            f=failures(d)
            assert len(set(f['switch']) & set(f['handoff']))>=4
            assert all(summary(d)['suite'][k]>L['suite'][k] for k in ('switch','handoff'))
        if c in ('ctrl6e','ctrl6g','r3_alternating'):
            f=failures(d)
            assert sum(len(ids)==12 for ids in f.values())>=2,f
    for c in ['ctrl6e','ctrl6g']:
        orig=load(next((A/'b-controls/r2').glob(c+'*results.json')))
        assert all(len(failures(orig)[k])==12 for k in ('switch','shared'))
        if c=='ctrl6e':
            for k in ('switch','shared','moved','handoff'):
                assert [r[k] for r in rows(orig)]==[r[k] for r in rows(result(c))]
    assert rows(result('r3_bypass'))==rows(result('dev-1'))
if __name__=='__main__':
    for c in runs+controls:
        if not (D/c/'results.json').exists():continue
        d=result(c)
        print(c,d['reward'],d['counts'],round(d['elapsed_sec'],2))
        if rows(d):print(margins(summary(d)) if c in runs else {k:len(v) for k,v in failures(d).items()})
    if all((D/c/'results.json').exists() for c in runs+controls):check()
