from pathlib import Path
import json,re,datetime
def log(name):
    return Path(name+'.log').read_text()
def data(name):
    return json.loads(next(l for l in log(name).splitlines() if l.startswith('{')))
o=data('oracle1')
a=data('oraclecal1')
trial=next(Path('harbor/repair').glob('*/verifier/results.json'))
native=json.loads(trial.read_text())
assert native['cases']==o['cases']==data('oracle2')['cases']
assert a==data('oraclecal2') and a['passed'] and o['counts']['pass']==13
v=json.loads((trial.parents[1]/'result.json').read_text())['verifier']
seconds=(datetime.datetime.fromisoformat(v['finished_at'].replace('Z','+00:00'))-datetime.datetime.fromisoformat(v['started_at'].replace('Z','+00:00'))).total_seconds()
pooled=[.13,.0595,.0165,.093,.54,.0745]
single=[.17,.124,.04,.188,.65,.133]
names=list(o['cases'][-1]['metrics'])
print("""# Role A repair verification

Native Harbor 0.28.0 awarded 1.0 with zero exceptions. Two clean offline ARM64 Docker runs and Harbor agreed on every frozen case, sum and metric. Only solution/readout changed inside the task. All five verifier hashes and all ten public hashes remain unchanged.

## System and repair

The fixed upstream temporal and spatial network scans 60-sample windows at 32 kHz. The triangular filter and adjacent comparisons select clips for six target neurons on 16 contacts. The submitted calibration uses robust averages and a regularized spatial and temporal source fit. The fitted waveforms are both scored and used for noise whitening, local drift inference and iterative subtraction of overlapping spikes. The fixed decoder merges repeated slots and applies triangular peak detection again. The scorer checks immutable prefixes, source weights and utilities, runs two unprivileged workers and scores only integrated outputs. See PROVENANCE.md for the source mapping. The offline training replay reproduced source.json byte for byte.

The old gate required both signs. It also fitted only the largest pulse per clip. The repair checks local extrema of absolute array median and compares each excursion with background noise and across-contact spread. A nearby opposite lobe remains additional evidence in noise. Local regression fits contact gains per pulse before whitening and drift estimation. This avoids treating a large localized spike as a shared transient solely on amplitude. The private pulse regression covers both signs, two separate pulses, a biphasic waveform and spatially localized signals. It and the public smoke passed.

Frozen sessions cover sparse calibration, common and differential motion, collisions, electrical transients and changing noise, with two independent sessions per family. Before repair 1,547 false positives caused all 13 locks to fail. After repair there were 49 false positives, 4,421 matches out of 4,440 true events, 1,196 matches among 1,211 overlap members and 574 samples of absolute timing error. All 12 sessions and the pooled lock passed. Schema, finiteness, module integrity and same-unit gaps of at least 32 samples are binary requirements with zero violations allowed and zero observed.

## Quantitative checks

Margins use 100 × (1 − error / cap). Worst means the highest individual session error. The two suites are reported independently. Only the frozen suite determines the Harbor reward.
""")
for heading,values,rows in [('Frozen independent suite',list(o['cases'][-1]['metrics'].values()),[c['metrics'].values() for c in o['cases'][:-1]]),('Original private calibration suite',a['pooled'],a['regimes'])]:
    print('### '+heading+'\n\n| Axis | Pooled | Cap | Margin | Worst | Cap | Margin |\n|---|---:|---:|---:|---:|---:|---:|')
    for name,x,y,p,s in zip(names,values,map(max,zip(*rows)),pooled,single):
        assert x<=.85*p and y<=.85*s
        print(f'| {name} | {x:.8f} | {p} | {100*(1-x/p):.2f}% | {y:.8f} | {s} | {100*(1-y/s):.2f}% |')
    print()
print("""Five pooled axes and all six worst-session axes are within 15–24% on the original calibration suite. On the frozen suite only worst-session false discovery is in that band. The other margins exceed 28%. Preserving the frozen verifier and published limits precludes recalibrating them here. No intentional performance reduction was applied.

## Docker controls and resource use

Run ./run.sh build nop standalone_bypass decoupled_or_static strong_competent_baseline oracle1 oracle2 from this directory. For the original calibration replay use suite="$PWD/pre-blind-tests" ./run.sh oraclecal1 oraclecal2. Each invocation copies the mounted test files into a disposable container directory so the judge can restrict access. Containers use two CPUs, no network, no GPU, 3 GiB and automatic removal.

| Run | Reward | Passed / total | Failed sessions | Sessions failing ≥2 axes | Seconds | Cgroup peak bytes |
|---|---:|---:|---:|---:|---:|---:|""")
for n in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','oracle1','oracle2','oraclecal1','oraclecal2']:
    d=data(n)
    reward,peak=re.search(r'reward=(\S+) peak=(\d+)',log(n)).groups()
    sec=re.search(r'real\s+0m([.0-9]+)s',log(n))[1]
    assert float(reward)==int(n.startswith('oracle'))
    cases=d.get('cases',[])[:-1]
    passed=d['counts']['pass'] if cases else 13
    multi=sum(len(c.get('failed',[]))>=2 for c in cases) if passed or 'failed' in cases[0] else 'pre-score'
    failed=sum(not c['ok'] for c in cases)
    print(f'| {n} | {reward} | {passed}/13 | {failed} | {multi} | {sec} | {peak} |')
print(f"""
Native verifier time was {seconds:.3f} s with {native['peak_kib']:,} KiB sampled peak. The 600 s outer timeout gives {600/seconds:.1f}× native headroom. Full case data are in the named logs and harbor/repair.

The starter and independently exercised standalone sorter leave calibration unimplemented. The static control uses smoothed averages and one matched event per clip. The strong control uses robust low-rank calibration, polarity-independent common median subtraction, channel repair, whitening, interpolated motion estimates, regularized residual pursuit and refractory suppression. It fails false discovery in all sessions and event set error in seven, spanning five physical families. Session IDs are zero based.

| Axis | Static pooled | Strong pooled | Strong failed session IDs |
|---|---:|---:|---|""")
s=data('strong_competent_baseline')['cases']
for key in names:
    ids=[str(c['id']) for c in s[:-1] if key in c['failed']]
    print('|',key,'|',round(data('decoupled_or_static')['cases'][-1]['metrics'][key],8),'|',round(s[-1]['metrics'][key],8),'|',', '.join(ids) or 'none','|')
count=sum(len(c['failed'])>=2 for c in s[:-1])
assert count>=4
status=json.loads(Path('A-STATUS.json').read_text())
status.update(status='ready_for_b',strong_baseline_failed_regimes=count)
status['real_system_mechanisms'][2]='polarity-independent common transient suppression and drift-aware overlapping spike sorting'
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
