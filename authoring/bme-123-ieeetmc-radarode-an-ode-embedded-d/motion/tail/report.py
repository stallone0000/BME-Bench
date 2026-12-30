from pathlib import Path
import json, numpy as np
from inspect_runs import rows
from groups import regimes
root=Path('../..')
seed=json.loads((root/'seed_spec.json').read_text())
task=root/'../../tasks'/seed['task_id']
def receipt(name):
    return json.loads(Path(name,'results.json').read_text())
def stats(name):
    log=Path(name,'log').read_text().splitlines()
    return float(next(line.split()[1] for line in log if line.startswith("verifier_s"))),int(next(line for line in log if line.isdigit())),float(Path(name,"reward.txt").read_text())
def table(header,entries):
    return '\n| '+' | '.join(header)+' |\n|'+'---|'*len(header)+'\n'+''.join('| '+' | '.join(map(str,line))+' |\n' for line in entries)+'\n'
axes='R RR T Wave Cycle Peak'.split()
def means(name):
    v=receipt(name)
    assert v['counts']==dict(total=239,**{'pass':239},fail=0)
    a=np.array([c['value'] for c in v['cases'][161:]]).reshape(-1,6)
    assert np.array_equal(a,rows(name))
    return a
def limits(name):
    return np.array([c['limit'] for c in receipt(name)['cases'][161:]]).reshape(-1,6)
if __name__=='__main__':
    first_runs=['dev','stressa','stressb','stressc']
    runs=first_runs+[n+'2' for n in first_runs]
    caps=limits('dev')
    assert all(np.array_equal(limits(n),caps) for n in runs)
    text=(task/'environment/CONTRACT.md').read_text()
    for name,values in zip(regimes(),caps):
        assert '| '+name+' | '+' | '.join(map(str,values))+' |' in text
    x=means("dev")
    y=np.mean([means(n) for n in first_runs[1:]],axis=0)
    for first,second in zip(runs[:4],runs[4:]):
        assert [c['errors'] for c in receipt(first)['cases'][1:161]]==[c['errors'] for c in receipt(second)['cases'][1:161]]
    margin=100*(1-np.stack([x,y])/caps)
    print(margin.min(),margin.max())
    assert margin.min()>=15 and margin.max()<=24
    report=Path('intro.md').read_text()+'\n## All 78 limits\n'
    report+=table(['Regime','Axis','Cap','Development','Margin %','Stress','Margin %'],
        ([name,axis,caps[i,j],f'{x[i,j]:.10g}',f'{margin[0,i,j]:.3f}',f'{y[i,j]:.10g}',f'{margin[1,i,j]:.3f}'] for i,name in enumerate(regimes()) for j,axis in enumerate(axes)))
    report+='## Docker execution and controls\n\nOffline ARM64, two CPUs, 3 GiB memory and swap combined, zero VRAM. Every run used the development image and automatic container removal. Times include test.sh and exclude the installation of the two source suffixes. Peak is the whole cgroup high water mark. Each pair produced identical session errors, with independent comparisons of all 78 means from the rows.\n'
    report+=f'Development headroom ranged from {margin[0].min():.3f}% to {margin[0].max():.3f}%. Independent stress headroom ranged from {margin[1].min():.3f}% to {margin[1].max():.3f}%.\n'
    report+=table(['Panel','Minimum %','Maximum %','Pooled minimum %','Pooled maximum %'],
        ([n,f'{m.min():.3f}',f'{m.max():.3f}',f'{m[-1].min():.3f}',f'{m[-1].max():.3f}'] for n in first_runs+['mixed'] for m in [100*(1-means(n)/caps)]))
    report+='The separate mixed probe uses the same scoring equations and final caps.\n'
    report+='Three 160-session panels passed separately. The validation estimate uses all 480 sessions specified before the runs. Individual subset margins can exceed 24%, with no panel below 15% or above 28%. These measurements give empirical reserves on the tested distributions. They cannot guarantee the same values on every possible bounded trajectory.\n'
    controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','b_strong','r0_winner']
    lines=[]
    for n in runs+['mixed']+controls:
        r=receipt(n)
        sec,peak,reward=stats(n)
        assert reward==float(n not in controls)
        assert np.array_equal(limits(n),caps)
        assert r['counts']['total']==239
        ok=[c['pass'] for c in r['cases']]
        failed=np.logical_not(ok[161:]).reshape(-1,6)
        multi=int((failed[:-1].sum(1)>=2).sum())
        if n=='strong_competent_baseline':
            strong=multi
            assert strong>=4 and all(ok[:161])
        lines.append([n,reward,int(ok[0]),sum(ok[1:161]),sum(ok[161:]),r['counts']['fail'],multi,sec,round(peak/2**20,1)])
    report+=table(['Run','Reward','Integrity /1','Valid sessions /160','Accuracy /78','Total failures','Regimes missing ≥2 axes','Seconds','Peak MiB'],lines)
    report+='Every session must meet the interface, finite values, local coordinates, control range, 450 ms spacing and memory requirements. These are binary gates. Missing outputs invalidate dependent means. The regime column includes suppressed means.\n\nThe untouched starter and standalone artifact leave both heads unimplemented. The decoupled control omits mechanical memory. The strong control performs pilot estimation, whitening, ordered tracking, fractional packet fits, alternating echo cancellation, orientation smoothing and state inversion. The separate b_strong control uses Role B’s exact two suffixes with robust pilot regression and a shared per-beat orientation fit. r0_winner uses the archived winning modules unchanged.\n'
    report+=table(['Control pooled errors']+axes,([n]+[f'{v:.9g}' for v in rows(n)[-1]] for n in controls[2:]))
    report+='## Strong control by regime\n'
    report+=table(['Group']+axes,([name]+[f'{v:.8g}' for v in vals] for name,vals in zip(regimes(),rows('strong_competent_baseline'))))
    seconds=max(stats(n)[0] for n in runs+['mixed'])
    assert max(stats(n)[1] for n in runs+['mixed']+controls) <= 3*1024**3
    for panel in first_runs+['mixed']:
        reserves = 100*(1-means(panel)/caps)
        assert reserves.min() >= 15 and reserves.max() < 28
    assert margin[1].min() >= 18
    report+=f'Worst oracle verification took {seconds} seconds, giving {600/seconds:.2f}× timeout coverage. See motion/tail/run.sh, motion/audit.sh, the named receipt directories and motion/freeze.sha256.\n'
    assert seconds<=120
    (root/'A-REPORT.md').write_text(report)
    status={k:seed[k] for k in ('task_id','subdomain','stack','repo_url')}
    status.update(status='ready_for_b',gpu_required=False,commit_sha=seed['head_sha'],real_system_mechanisms=['Switched multi-bank pilot calibration and spatial motion suppression','Irregular orientation and reflected chest vibration inversion','Streaming load and filling dynamics','Upstream PQRST oscillator and interval-dependent voltage assembly'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=strong,regimes=12,sessions=160,accuracy_limits=78,oracle_runs=8,development_seed=805173,validation_seeds=[56017143,27196374,41956278],oracle_headroom_percent=[margin.min(),margin.max()],max_verifier_seconds=seconds,runtime_headroom=600/seconds,manifest='motion/freeze.sha256',evidence='motion/tail/',controls={n:stats(n)[2] for n in controls},peak_container_bytes=max(stats(n)[1] for n in runs+['mixed']+controls),validation_headroom_percent=[margin[1].min(),margin[1].max()],development_headroom_percent=[margin[0].min(),margin[0].max()])
    (root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
