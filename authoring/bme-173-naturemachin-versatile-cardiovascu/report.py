from stats import result,scores
from pathlib import Path
import json,ast,hashlib

t=Path('../../tasks')/Path.cwd().name
r1=json.loads(next(Path('../../synth/harbor-jobs').glob('bme-sol-bme-173-*-r1-a1-1798611032/*/verifier/results.json')).read_text())
archive=result('archive')
assert archive['reward']==1 and archive['counts']['pass']==163
assert all(archive[key]==r1[key] for key in ['route_scores','pooled_scores'])
for line in Path('a-controls/r1_winner/recovery.txt').read_text().splitlines():
    digest,filename=line.split()
    assert hashlib.sha256(Path(filename).read_bytes()).hexdigest()==digest
assert 'crosscheck OK' in Path('logs/crosscheck.log').read_text()
oracle=['dev1','dev2','fresh1','fresh2']
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','two_step','no_reserve','standalone_bypass','nop']
axes=list(scores('dev1')['Pooled'])
rows=list(scores('dev1'))
limits=dict(zip(rows,ast.literal_eval((t/'tests/limits.py').read_text().split('=',1)[1])))
def margins(name):
    return {k:[100*(1-x/c) for x,c in zip(vals.values(),limits[k])] for k,vals in scores(name).items()}
def fails(name):
    return {k:[ax for ax,v in zip(axes,values) if v<0] for k,values in margins(name).items()}
def affected(name):
    return [k for k,miss in fails(name).items() if miss and k!='Pooled']
def numbers(name):
    return [c['metrics'] for c in result(name)['cases'] if 'metrics' in c and c['name'] not in ('inference_time_budget','peak_memory_budget')]
for seed in ('dev','fresh'):
    a,b=seed+'1',seed+'2'
    assert scores(a)==scores(b) and numbers(a)==numbers(b)
assert scores('pre')==scores('dev1')
assert result('dev1')['draw']==175359 and result('fresh1')['draw']==890250031
allm=[]
times=[]
messages=[]
def say(s=''):
    messages.append(s)
def row(*s):
    say('| '+' | '.join(map(str,s))+' |')
def table(*s):
    say()
    row(*s)
    row(*['---']*len(s))
say('''# Round 2 verification for the cardiac telemetry receiver

## Scope

The same CPU four-slot cardiovascular diffusion network runs all six transitions for each candidate and noise probe. Its borrowed decoder supports interrupted channels. The locked final waveform drives the event encoder. An unmasked phantom beat supplies the separate Target label. See PROVENANCE.md for the upstream mapping, fitted parameters and distinctions between the paper and synthetic instrument. The publication, implementation, weight and license checks were repeated. No patient data or clinical performance claim is involved.

The receiver tracks a shunt that diverts charge for one gate after each pulse, including the boundary between beats. Gate 3 status arrives a beat late. All current pulses generate records immediately. If radio service falls behind, backlog changes the next sampled waveform and burst probability. The same burst controls covariance, status reliability and actual service. Lost records and shunted charge cannot be recovered. The ten-beat forecast evaluates a single-use reserve on the first future calm beat entering full. Ordinary acquisition never consumes this hypothetical slot.

## Independent checks

The development grader retains the archived process harness, phantom construction and independent path replay. A worker gets one request at a time over a blocking pipe. It has no future frames in its input. The controller checks frozen weights, model hook, bank replay, pressure, read-only arrays, prefix causality, episode permutations, exact small traces and reset. The simulator checks charge and record conservation. Six translation and six restoration routes each contribute 1,024 independent 16-beat episodes, giving 196,608 scored beat windows per run. Scores use only the committed observations and outputs, private bank and latent labels.

The solution uses a compiled C accumulation loop with NumPy likelihoods and a survival recursion. The grader enumerates calibration transitions and uses first-hit probabilities by individual future delay. An additional Docker check compared 131,328 state-conditioned forecast laws across three instruments including maximum dimensions and a single preset and age. The largest difference was below 9e−16. On the two smaller instruments it checked both online outputs for eleven beats, with maximum error below 3.3e−15. See logs/crosscheck.log. The public smoke exercises only shapes, dtypes and finiteness.

## Limits and repetitions

The development draws were 175359 and 661713. Pre-calibration logs pre.log and pilot.log used provisional unit limits solely to collect measurements. setlimits.py took each pair's arithmetic mean divided by 0.805 for routes or 0.821 for pooled scores, rounded to six decimals. Each pooled limit is strictly smaller than the mean of the corresponding route limits. The final public table and private limits were frozen before testing draw 890250031. It redraws all episode states, bursts, symbols and Gaussian noise on the fixed calibrated instruments. It does not measure transfer to new instrument families. The six small calibration streams remain fixed.

All four installations ran solution/solve.sh in fresh ARM64 Docker containers. The two runs for each draw matched exactly on all recorded numerical accuracy metrics, including full-precision route and pooled scores. The inference clock covers process launch and pipe round trips. Each time factor uses the smallest of 420 divided by inference time and 550 or 600 divided by total verifier time.''')
table('Run','Checks','Reward','Inference s','Verifier s','Worker MiB','Cgroup MiB','Time factor')
for n in oracle:
    r=result(n)
    assert r['reward']==1 and r['counts']['pass']==163
    x=[v for a in margins(n).values() for v in a]
    assert len(x)==78 and min(x)>=15 and max(x)<=24
    allm+=x
    j,k=r['infer_sec'],r['total_verifier_sec']
    factor=min(420/j,550/k,600/k)
    assert factor>=4
    times.append(factor)
    peak=int(Path('logs/'+n+'.log').read_text().split('}')[-1])/2**20
    row(n,'163/163',r['reward'],j,k,r['peak_rss_mib'],f'{peak:.2f}',f'{factor:.2f}×')
diag=numbers('dev1')
maxpath=max(x.get('max_abs_err',0) for x in diag)
maxerr=max(max(x.get('max_dm',0),x.get('max_dr',0)) for x in diag)
say(f'\nMaximum path error was {maxpath:.3g}. Maximum small-stream posterior or forecast error was {maxerr:.3g}.')
table('Pooled axis','Cap','Dev','Holdout')
for ax,c in zip(axes,limits['Pooled']):
    row(ax,f'{c:.6f}',*(f'{scores(n)["Pooled"][ax]:.9f}' for n in ('dev1','fresh1')))
say(f'\nEach cell below gives development / holdout headroom in percent, computed as 100 × (1 − score / cap). The observed range over all 78 mandatory ceilings was {min(allm):.3f}% to {max(allm):.3f}%.')
table('Route',*axes)
for k in rows:
    row(k.replace('->','→'),*(f'{a:.2f} / {b:.2f}' for a,b in zip(margins('dev1')[k],margins('fresh1')[k])))
say('''
## Discrimination

recover_winner.py extracted step 12 and applied trajectory patches 11, 22 and 23 to the archived starter and telemetry source. The patches, source files and hashes are in a-controls/r1_winner. No adapter or edits were applied. The recovered engine passed the archived verifier with 163/163 and matched all 78 scores in the original Harbor results exactly. See logs/archive.log. With the same interface on Round 2 it passed 43/43 integrity, 25/25 waveform and 8/8 causal checks, then missed six exact probability checks, 60 route caps and five pooled caps. Target passed across routes. The remaining five losses failed on every route.

The strong baseline keeps the upgraded physical model, exact within-frame update and full forecast. It compresses the carried state to the product of two marginals, one over preset, contact, age and morphology, the other over backlog, probe, charge and latch. The decoupled receiver assumes a quiet supply with no pickup or retry effect. The two-step control extrapolates the exact probability of loss within two beats over five equal intervals. The no-reserve control uses ordinary service throughout its ten-beat forecast. Both preserve the full live filter. The standalone bypass uses linear interpolation or a condition mean and the upgraded receiver. Nop leaves the stub untouched.''')
table('Control','Reward','Passed','Routes missed','Route caps missed','Pooled misses')
for n in controls+['strong_fresh']:
    r=result(n)
    assert r['reward']==0 and not any(c['name']=='grader_exception' for c in r['cases'])
    assert r['draw']==(890250031 if n=='strong_fresh' else 175359)
    e=r['counts']
    if n!='nop':
        assert e['total']==163 and len(scores(n))==13
        f=fails(n)
        row(n,r['reward'],f"{e['pass']}/{e['total']}",len(affected(n)),sum(len(f[k]) for k in rows[:-1]),', '.join(f['Pooled']) or 'none')
    else:
        assert 'NotImplementedError' in r['cases'][-1]['detail']
        row(n,0.0,'3/4','–','–','starter exception')
assert len(affected('strong_competent_baseline'))>=4
assert len(affected('r1_winner'))==12
for n in ('strong_competent_baseline','strong_fresh'):
    say('\n'+n+' missed '+', '.join(k.replace('->','→')+' ('+', '.join(fails(n)[k])+')' for k in affected(n))+'.')
say('''
The last row repeats the strong control on the held-out draw. All other controls use the final development draw. For per-case results see logs/NAME.log. The earlier winner_pre.log is a preliminary run with the same unit placeholders used in initial score collection.

## Handoff

PUBLIC-HANDOFF.md lists the nine public file digests. audit.py verifies the original license, disallowed provenance markers, file types, syntax, 78 matching limits and six strictly tighter pools. Prior Role A files are under r1. Prior B and C reports are historical. The current result is Role A development verification only.

From this private authoring directory, use `bash check.sh build`, then `bash check.sh oracle dev`, `bash check.sh oracle fresh`, `bash check.sh oracle check` or `bash check.sh NAME` for a control. Use `bash check.sh r1_winner archive` for the positive replay. Tests use the fixed two-CPU launch flags, one numerical thread inside the verifier and automatic container cleanup. The temporary image tag is listed in A-STATUS.json.''')
Path('A-REPORT.md').write_text('\n'.join(messages)+'\n')
status=json.loads(Path('r1/A-STATUS.json').read_text())
status.pop('r0_winner_failed_regimes')
status.update(status='ready_for_b',round=2,
    docker_tag='bmebench-a-'+t.name+':r2',platform='linux/arm64',
    real_system_mechanisms=['Four-slot waveform translation and gap restoration','Delayed pulse status and recovery shunt','Backlog-dependent sampling and burst feedback','Ten-beat first loss with single-use reserve'],
    wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(affected('strong_competent_baseline')),
    r1_winner_failed_regimes=len(affected('r1_winner')),archived_winner_replay=archive['reward'],
    control_rewards={n:result(n)['reward'] for n in controls},
    oracle_rewards={n:result(n)['reward'] for n in oracle},
    continuous_caps=78,headroom_percent=[min(allm),max(allm)],min_runtime_factor=min(times),
    peak_mib=max(result(n)['peak_rss_mib'] for n in oracle),holdout_seed=890250031,dev_seed=175359,
    strong_holdout_failed_regimes=len(affected('strong_fresh')))
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(status)
