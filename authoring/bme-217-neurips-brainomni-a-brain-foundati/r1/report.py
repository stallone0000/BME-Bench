import json,ast,sys,shutil
from pathlib import Path
here=Path(__file__).resolve().parent
a=here.parent
t=a.parents[1]/'tasks'/a.name
def load(name):
    return json.loads((here/(name+'.json')).read_text())
limits=[ast.literal_eval(l.value) for l in ast.parse((t/'tests/grade.py').read_text()).body if isinstance(l,ast.Assign) and l.targets[0].id in ('THRESH_POOLED','THRESH_REGIME')]
def table(d):
    rows=[]
    reg=d['summary']['regimes']
    for k,cap in limits[0].items():
        pooled=d['summary']['pooled'][k]
        worst,id_=max((v[k],n) for n,v in reg.items())
        local=limits[1][k]
        rows.append((k,pooled,cap,100*(1-pooled/cap),id_[:3],worst,local,100*(1-worst/local)))
    return rows

def failures(d):
    return [k[:3] for k,v in d['families'].items() if k.startswith('R') and v['fail']]
def report_row(n,d):
    meta=d.get('summary',{})
    vals=meta.get('pooled',meta.get('pooled_lower_bound',{}))
    sign='≥' if 'pooled_lower_bound' in meta else ''
    scores=' | '.join(sign+format(vals[k],'.6f') if k in vals else '—' for k in limits[0])
    return f'| {n} | {d["reward"]:.1f} | {d["counts"]["pass"]}/{d["counts"]["total"]} | {len(failures(d))} | {d["elapsed_sec"]:.2f} | {scores} |'
runs=['final_dev','final_dev_repeat','final_fresh','final_fresh_repeat']
controls={'r0_winner':'r0_winner','strong_competent_baseline':'strong','decoupled_or_static':'decoupled_or_static','standalone_bypass':'standalone_bypass','nop':'nop','event_agnostic':'event_agnostic'}
if __name__=='__main__':
    for n in runs+list(controls.values()):
        try: d=load(n)
        except (ValueError,FileNotFoundError):continue
        print(report_row(n,d))
        if d['reward']==1:
            print('margins pooled / worst',[(k,round(pm,2),round(wm,2)) for k,_,_,pm,_,_,_,wm in table(d)])
    if '--write' not in sys.argv:sys.exit()
    docs=[(n,load(n)) for n in runs]+[(n,load(f)) for n,f in controls.items()]
    for n,d in docs[:4]:
        assert d['reward']==1 and d['elapsed_sec']<=150, n
        # Both locks must have at least 15% headroom. The tighter lock
        # determines headroom for that axis. Expose both, including outliers.
        for row in table(d):
            assert 15<=min(row[3],row[7])<=24 and max(row[3],row[7])<=28, row
    for n,d in docs[4:]:
        assert d['reward']==0 and not d['families'].get('verifier_error')
        if n!='standalone_bypass':
            meta=d['summary']
            if 'pooled_lower_bound' in meta:
                assert meta['aborted']=='irreversible_pooled_error' and not meta['mutated'] and not meta['printed']
                assert any(meta['pooled_lower_bound'][k]>v for k,v in limits[0].items())
                assert len(meta['regimes'])+meta['unscored_regimes']==8
                for k,w in meta['pooled_lower_bound'].items():
                    assert abs(sum(r[k] for r in meta['regimes'].values())/8-w)<1e-14
            else:
                assert meta['pooled'] and not d['families']['interface_hard_limits_and_purity']['fail']
    for target in runs[::2]:
        first,second=load(target),load(target+'_repeat')
        for k in ('pooled','regimes'):
            assert first['summary'][k]==second['summary'][k]
    assert len(failures(load('strong')))>=4
    for f in ['strong','decoupled_or_static']:
        reference=load('prebound/'+f)['summary']['regimes']
        assert all(row == reference[k] for k,row in load(f)['summary']['regimes'].items())
    for f in runs:
        assert (here/(f+'.log')).read_text().splitlines()[1:3]==(here/'faster.log').read_text().splitlines()[1:3]
    for k in ('regimes','pooled'):
        assert load('faster')['summary'][k]==load('final_dev')['summary'][k]
    assert 'ModuleNotFoundError' in str(load('standalone_bypass'))
    assert 'five scores verified' in (here/'checks.log').read_text()
    for name,f in controls.items():
        for ext in ['json','log']:
            shutil.copyfile(here/f'{f}.{ext}',a/'a-controls'/name/('result.'+ext))
    s=(here/'narrative.md').read_text()
    s+='\n## Release results\n\nThe controls used the development grader. Columns after time are pooled errors in contract order. A ≥ sign marks a pooled lower bound after early rejection. Failed regimes count only completed groups. Checks include only executed comparisons.\n\n'
    s+='| Candidate | Reward | Checks | Failed regimes | Seconds | Sources | Missing | Field | Spectrum | Differential |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    s+='\n'.join(report_row(n,d) for n,d in docs)+'\n\n'
    for n,f in controls.items():
        if failures(load(f)):
            s+=f'* {n} missed '+', '.join(failures(load(f)))+'.\n'
    s+='\n## Headroom\n\nEach percentage is 100 × (1 − error / ceiling) before rounding. The local column takes the largest regime mean separately for each error. The smaller margin is binding. Both individual percentages are shown. Both complete run pairs agree exactly on all 45 scores.\n\n'
    s+='| Suite | Axis | Pooled | Ceiling | Margin | Worst | Error | Ceiling | Margin |\n|---|---|---:|---:|---:|---|---:|---:|---:|\n'
    for target in runs[::2]:
        for k,p,cap,pm,reg,w,local,wm in table(load(target)):
            s+=f'| {target} | {k} | {p:.7f} | {cap} | {pm:.2f}% | {reg} | {w:.7f} | {local} | {wm:.2f}% |\n'
    rss=max(d['summary']['worker_peak_rss_mib'] for n,d in docs[:4])
    ratio=600/max(d['elapsed_sec'] for n,d in docs[:4])
    s+=f'\nThe slowest oracle verification leaves {ratio:.2f}× runtime headroom. Peak worker RSS was {rss:.2f} MiB across all four oracle runs.\n'
    s+='\nFor the independent validation draw the source RMS regime cap has 24.78% headroom. Its tighter pooled cap has 21.01%. This is the only one of the twenty entries outside 15–24%. I retained the locked thresholds. No entry exceeds 28%.\n'
    s+='\nThe first-regime witness and the final winner run agree on the five first-regime errors. Even perfect results in the remaining regimes could not bring the replay under the pooled source, missing-field and differential limits. The event-agnostic control passed the other four local axes in all four completed regimes. Its differential errors alone exceeded the pooled budget.\n'
    winner=load("r0_winner")["summary"]
    assert winner['regimes']['R01_nominal_balanced']==load("witness")["summary"]['regimes']['R01_nominal_balanced']
    for k in ("rms_z","rms_h","mae_event"):
        assert winner["pooled_lower_bound"][k]>limits[0][k]
    extra=load("robustness")
    s+='\n### Additional independent stress draw\n\nBase 60160039 was drawn after the main validation run with unchanged grader and solution. Its raw results are in r1/robustness.json.\n\n'
    s+=f'Reward {extra["reward"]:.1f} in {extra["elapsed_sec"]:.2f} s.\n\n'
    s+='| Error | Pooled | Pooled margin | Worst | Worst margin |\n|---|---:|---:|---:|---:|\n'
    for k,p,cap,pm,reg,w,local,wm in table(extra):
        s+=f'| {k} | {p:.7f} | {pm:.2f}% | {reg} {w:.7f} | {wm:.2f}% |\n'
    assert extra['reward']==1 and extra['elapsed_sec']<=150
    all_rows=[row for suite in [load('final_dev'),load('final_fresh'),extra] for row in table(suite)]
    binding=[min(row[3],row[7]) for row in all_rows]
    slack=max(max(r[3],r[7]) for r in all_rows)
    assert min(binding)>=15 and max(binding)<=24 and slack<=28
    s+=f'\nAcross all three seed sets the binding margins range from {min(binding):.2f}% to {max(binding):.2f}%. The largest nonbinding margin was {slack:.2f}% on the extra draw. The timing ratios are measurements on a shared machine and vary with contention.\n'
    (a/'A-REPORT.md').write_text(s)
    status=load('r0/A-STATUS')
    status.update(round=1,status='ready_for_b',real_system_mechanisms=['Calibrated mixed EEG/MEG forward attention','Joint source, reference, unlogged range changes and contact inference','Rate-limited four-stage residual codebooks','Event-specific differential playback and full-field spectral reconstruction'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(failures(load('strong'))),oracle_min_runtime_ratio=round(ratio,3),rewards={n:d['reward'] for n,d in docs},oracle_runs=5,scored_recordings_per_run=80,binding_headroom_pct=[round(min(binding),3),round(max(binding),3)],largest_nonbinding_pct=round(slack,3),extra_stress_reward=extra['reward'])
    (a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
