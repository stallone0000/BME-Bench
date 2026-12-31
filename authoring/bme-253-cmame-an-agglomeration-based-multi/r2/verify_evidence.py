"""Validate all submitted task bytes, results, contrast gates and repeat runs."""
from pathlib import Path
import ast,hashlib,json,sys,math,statistics
from analyze import read,both,rows
here=Path(__file__).resolve().parent
a=here.parent
t=Path('/task') if Path('/task/tests/verify.py').is_file() else a.parents[1]/'tasks'/a.name
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for line in (here/'freeze.sha256').read_text().splitlines():
    digest,f=line.split()
    assert sha(t/f)==digest,f
limits={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse((t/'tests/verify.py').read_text()).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id.startswith("LIMITS_")}
pooled,regime=limits['LIMITS_POOLED'],limits['LIMITS_REGIME']
# Preserve identity with the predictions made before scoring calibration.
assert sha(t/'solution/solve.sh')==dict(line.split()[::-1] for line in (here/'prequiet/freeze.sha256').read_text().splitlines())['solution/solve.sh']
diffusion=[(.26,.20),(.72,.11),(.12,.64),(.16,.22),(.40,.36),(.52,.44),(.08,.14),(.18,.56)]
axes=list(pooled)
assert (here/'release.sha256').read_bytes()==(here/'freeze.sha256').read_bytes()
extra,locked=['tune-'+(here/f).read_text().strip() for f in ['independent.seed','postlock.seed']]
independent='tune-'+(here/'release.seed').read_text().strip()
trials=['dev1','dev2','freshA','freshB','blindA',extra,locked,independent,'devConfirm','freshConfirm','finalConfirm']
assert (here/'intake/verify.py').read_text().replace('"Intact": 0.00234,','"Intact": 0.00238,')==(t/'tests/verify.py').read_text()
assert (here/'intake/CONTRACT.md').read_text().replace('0.00234','0.00238')==(t/'environment/CONTRACT.md').read_text()
for line in (here/'intake/release.sha256').read_text().splitlines():
    digest,f=line.split()
    path=here/'intake'/Path(f).name if f in ('environment/CONTRACT.md','tests/verify.py') else t/f
    assert sha(path)==digest
controls=['r1_winner','strong_competent_baseline','shared_geometry','decoupled_or_static','standalone_bypass','nop']
def review(name):
    base={'devConfirm':'dev1','freshConfirm':'freshA','finalConfirm':independent}.get(name,name)
    log=(here/(name+'.log')).read_text().splitlines()
    r=read(name)
    reward=int(name in trials)
    assert r['reward']==float(next(l.split()[1] for l in log if l.startswith('reward ')))==reward
    assert r['counts']['total']==len(r['cases'])==71 and r['counts']['pass']==sum(x['passed'] for x in r['cases'])
    assert r['seed']==(int((here/'held.seed').read_text()) if name.startswith('fresh') else int((here/'blind.seed').read_text()) if name.startswith('blind') else int(base[5:]) if base.startswith('tune-') else 6049327)
    info=dict(seed=r['seed'],reward=r['reward'],seconds=r['timings']['total_sec'],estimator_sec=r['timings']['estimator_total_sec'],passed=r['counts']['pass'],peak_mib=int(next(l.split()[1] for l in log if l.startswith("peak ")))/2**20,estimate=log[0].split()[0],transfer=log[1].split()[0],output=r['output_sha256'])
    path='intake' if base==independent else 'beforejoint' if base==locked else 'shadow' if base==extra else 'raw'
    raw=read(path+"/"+base)
    assert raw['output_sha256']==info['output'] and raw['seed']==r['seed']
    assert (here/path/(base+'.log')).read_text().splitlines()[:2]==log[:2]
    for i,(row,old) in enumerate(zip(rows(r),rows(raw),strict=True)):
        rx,ry=diffusion[i]
        for k in axes:
            if path=='intake':
                expected=old[k]
            elif k=='Intact' and path!='beforejoint':
                expected=(old["Shadow"]+2*old["Quiet"])/3
            elif k=='Loss' or (k=='Late' and path=='raw'):
                expected=old[k]*math.sqrt(1+rx+ry)
            else:
                expected=old[k]
            assert abs(row[k]-expected)<1e-14,(name,i,k,row[k],expected)
    assert info['seconds']<=600 and info['peak_mib']<=3072
    cases={x['name']:x for x in r['cases'] if x['family']=='transfer_and_interface'}
    if name in ('nop','standalone_bypass'):
        assert not cases['transfer_q1_reproduction']['passed'] and not rows(r)
        assert cases['estimator_execution_and_bounds']['passed']==(name=='standalone_bypass')
        return info
    assert all(c['passed'] for c in cases.values())
    assert len(rows(r))==8 and len(axes)==6
    assert set(axes)==set(r['metrics']['pooled'])
    mean={k:statistics.mean(row[k] for row in rows(r)) for k in axes}
    worst={k:max(row[k] for row in rows(r)) for k in axes}
    assert all(abs(mean[k]-r['metrics']['pooled'][k])<1e-15 for k in axes)
    fails=[[k for k in axes if row[k]>regime[k]] for row in rows(r)]
    bad=sum(bool(row) for row in fails)
    info.update(pooled=mean,worst=worst,failures=fails,failed_regimes=bad,failed_pool=[k for k in axes if mean[k]>pooled[k]])
    assert reward==int(not bad and not info['failed_pool'])
    actual=next(c['limit'] for c in r['cases'] if c['name']=='metric_Intact')
    assert actual in (.00234,.00238)
    if name.endswith("Confirm"):assert actual==regime['Intact']
    info['executed_intact_cap']=actual
    final_pass=0
    for c in r['cases']:
        final_pass+=int(c['passed'])
        if c['family']=='transfer_and_interface':continue
        if c['name']=='replay_and_stability':
            assert c['passed']
        else:
            k=c['name'].split('_')[-1]
            isp=c['family']=='pooled_accuracy'
            cap=(pooled if isp else regime)[k]
            assert c['limit']==(actual if k=='Intact' and not isp else cap)
            final_pass+=int(c['value']<=cap)-int(c['passed'])
            assert c['value']==(r['metrics']['pooled'] if isp else r['metrics']['regimes'][c['family']])[k]
            assert c['passed']==(c['value']<=c['limit'])
    assert int(final_pass==71)==reward
    info['final_passes']=final_pass
    if name in controls:assert bad>=4
    info['margins']=[{k:100*(1-x[k]/cap[k]) for k in axes} for x,cap in [(mean,pooled),(worst,regime)]]
    print(name,r['reward'],bad,info['seconds'],[[round(v,3) for v in row.values()] for row in info['margins']])
    if reward:
        assert info['seconds']<=150
        assert all(15<=v<=24 for row in info['margins'] for v in row.values())
    return info
if __name__=='__main__':
    selected=[x for x in sys.argv[1:] if x!='--check']
    runs={name:review(name) for name in selected or trials+controls}
    if selected:sys.exit()
    for n1,n2 in (('dev1','dev2'),('freshA','freshB'),('dev1','devConfirm'),('freshA','freshConfirm'),(independent,'finalConfirm')):
        for k in ['seed','output','estimate','transfer','pooled','worst']:assert runs[n1][k]==runs[n2][k]
    assert len({r['output'] for n,r in runs.items() if n in trials})==6
    assert len({r['seed'] for n,r in runs.items() if n in trials})==6
    for key in ['estimate','transfer']:
        assert len({runs[n][key] for n in trials})==1
    assert runs['dev1']['output']==runs['standalone_bypass']['output']
    for k,source in [('estimate','estimate.py'),('transfer','poly_utils.h')]:
        assert runs['nop'][k]==sha(t/'environment'/source)
        assert runs['r1_winner'][k]==sha(a/'a-controls/r1_winner'/source)
    assert (here/'r1_winner.log').read_text().splitlines()[:2]==(here/'archive.log').read_text().splitlines()[:2]
    assert read('prequiet/freshA')['output_sha256']==runs['freshA']['output']
    if '--check' in sys.argv:
        print('All final gates verified')
        sys.exit()
    for name in controls:
        (a/'a-controls'/name/'docker.log').write_bytes((here/(name+'.log')).read_bytes())
    (here/'evidence.json').write_text(json.dumps(dict(limits=limits,runs=runs),indent=2)+'\n')
