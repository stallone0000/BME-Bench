"""Fail closed unless both full oracle repeats and all five controls satisfy Round 1."""
from stats import results
from pathlib import Path
import subprocess, json, re
a=Path(__file__).resolve().parent
task=a.parents[1]/'tasks'/a.name
checks=['dev1','dev2','fresh1','fresh2']
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
def check_limits(m, rec):
    # Parse the public table, independently of verifier constants.
    text=(task/'environment/CONTRACT.md').read_text()
    table=[[float(x) for x in row.split('|')[2:-1]] for row in text.splitlines()
           if row.startswith('| ') and '0.0' in row]
    assert len(table)==4 and all(len(row)==4 for row in table)
    limits=[[row[k] for row in table] for k in (0,1,1,1,2,1,3)]
    scores=[m['pooled']]+m['safety']
    headroom=[m['pooled_headroom']]+m['safety_headroom']
    assert len(scores)==len(headroom)==len(limits)
    gates=[q for q in rec['cases'] if q['family'] in ('pooled','safety')]
    assert len(gates)==28
    for ix,(x,y,z) in enumerate(zip(scores,limits,headroom)):
        for j,(score,limit,margin) in enumerate(zip(x,y,z)):
            assert (score<=limit)==gates[4*ix+j]['passed']
            assert abs(100*(1-score/limit)-margin)<1e-10
    for j,pooled in enumerate(m['pooled']):
        assert abs(sum(row[j]**2 for row in m['regime_rms'])/6-pooled)<1e-12

def check():
    subprocess.run(['sha256sum','-c',a/'r1-logs/frozen.sha256'],cwd=task,check=True,stdout=subprocess.DEVNULL)
    subprocess.run(['python3',a/'verify_recovery.py'],check=True)
    rpt={}
    for job in checks+controls:
        rec,r=results(job)
        m=rec['metrics']
        assert 'runtime_error' not in rec['families'] and r == float(job in checks)
        assert m['peak_rss_gib'] < 3
        wall=re.search(r'real\s+(\d+)m([.\d]+)s',(a/'r1-logs'/(job+'.log')).read_text())
        seconds=60*int(wall[1])+float(wall[2])
        regimes={q['name'].split('/')[0] for q in rec['cases'] if q['family']=='safety' and not q['passed']}
        rpt[job]=dict(reward=r,passed=rec['counts']['pass'],total=rec['counts']['total'],
                      wall=seconds,failed_regimes=sorted(regimes),metrics=m)
        if 'pooled' in m:
            check_limits(m,rec)
        if job in checks:
            h=m['pooled_headroom']+sum(m['safety_headroom'],[])
            assert len(h)==28 and min(h)>=15 and max(h)<=24,(job,min(h),max(h))
            assert seconds<=140 and m['releases']==288,(job,seconds)
        if job=='r0_winner':
            assert m['audit_errors']==m['missing_hooks']==m['invalid_final_masks']==0
            assert m['invalid_trajectories']==72
        if job in controls[1:3]:
            assert m['invalid_trajectories']==m['audit_errors']==m['missing_hooks']==0
            assert len(regimes)>=4
        if job=='standalone_bypass':
            assert m['missing_hooks']==576 and m['audit_errors']==m['invalid_trajectories']==0
            assert not regimes and not rec['families']['pooled']['fail']
    for left,right in zip(checks[::2],checks[1::2]):
        for k in ['digest','pooled','safety']:
            assert rpt[left]['metrics'][k]==rpt[right]['metrics'][k]
    assert rpt['fresh1']['metrics']['digest']!=rpt['dev1']['metrics']['digest']
    (a/'r1-logs/evidence.json').write_text(json.dumps(rpt,indent=2)+'\n')
    return rpt
if __name__=='__main__':
    print({k:v['reward'] for k,v in check().items()})
