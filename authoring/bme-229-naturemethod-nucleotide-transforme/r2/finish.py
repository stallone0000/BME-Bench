from header import *
import hashlib, statistics, collections
oracle=['dev_a','dev_b','val_a','val_b']
ctrl=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
full=oracle+['regression']
runs={n:json.loads(Path(n+'/results.json').read_text()) for n in full+ctrl}
limits={d.targets[0].id.split('_')[0].lower():ast.literal_eval(d.value) for d in ast.parse((t/'tests/replay_worker.py').read_text()).body if isinstance(d,ast.Assign) and d.targets[0].id.endswith('LIMITS')}
def failures(n):
 ds=runs[n]['summary']['diagnostics']
 return collections.Counter(d['regime'][:2] for d in ds if d['address_errors'] or max(d['conservation'].values())>1.e-6)
def samples(n):
 return runs[n]['summary']['diagnostics']
margins=[]
for n,d in runs.items():
 assert d['reward']==float(n in full)==float(Path(n+'/reward.txt').read_text())
 assert not d['cases'][-1]['detail']['worker_timed_out']
 if n in full+ctrl[:3]:
    s=d['summary']
    assert len(samples(n))==96 and s['resource']['child_exit_ok']
    for key,ls in limits.items():
        for ax,v in ls.items():
            actual=s[key][ax]
            values=[]
            for regime,r in s['regimes'].items():
                ds=[x['axes'][ax] for x in samples(n) if x['regime']==regime and x['axes'][ax] is not None]
                assert len(ds)==(12 if ax=='Drift' else 16)
                assert sum(ds)/len(ds)==r['means'][ax]
                values.append(r['means'][ax])
            assert actual==(max(values) if key=='worst' else sum(values)/6)
            if n in full:margins.append(100*(1-actual/v))
 if n in full:
    assert not failures(n) and d['elapsed_sec']<140 and d['counts']['pass']==21
    assert all(x['detail']['probes'][0]['ok'] for x in d['cases'] if x['family']=='repeatability_and_statelessness')
for a,b in zip(oracle[::2],oracle[1::2]):
 for k in ['pooled','worst','regimes','conservation_max','diagnostics']:
    assert runs[a]['summary'][k]==runs[b]['summary'][k],k
print('margins',min(margins),max(margins))
assert min(margins)>=15 and max(margins)<=24
assert len(failures(ctrl[1]))>=4
assert Path('manifest.sha256').read_bytes()==Path('freeze.sha256').read_bytes()
assert '192 independent replays OK' in Path('probe.log').read_text()
assert 'Exact match conservation_max' in Path('comparison.log').read_text()
assert 'tokenizer AST verified' in Path('audit.log').read_text()
slow=max(runs[n]['elapsed_sec'] for n in full)
report=Path('report_intro.md').read_text()+Path('calibration.md').read_text()+'''
## Final Docker matrix

Each run directory under r2/ holds results.json, reward.txt and run.log. Address and moment columns count passing calls out of 96. Time includes the driver. RSS is the sum of worker and compiler peaks.

| Run | Reward | Checks | Address | Moments | Seconds | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
'''
for n,d in runs.items():
 c=d['counts']
 pairs=[x['detail']['passed'] for x in d['cases'] if x['family'] in ['address_commitments','per_epoch_conservation']]
 report+=f"| {n} | {d['reward']} | {c['pass']}/{c['total']} | {pairs[0]} | {pairs[1]} | {d['elapsed_sec']:.3f} | {d['summary']['resource']['sum_max_rss_kib']/1024:.1f} |\n"
report+='''
The following counts use actual per-call failures of conservation, write commitments or coverage. They exclude any failure attributed only to pooled scores.

| Control | R1 | R2 | R3 | R4 | R5 | R6 |
|---|---:|---:|---:|---:|---:|---:|
'''
for n in ctrl[:3]:
 report+=f'| {n} | '+' | '.join(str(failures(n)[f'R{i}']) for i in range(1,7))+' |\n'
report+='''
The archived winner still passes all twelve fidelity checks on this workload. It fails the new rollout conservation check at all 96 calls and violates write commitments on 55. The strong control passes every write commitment and all twelve fidelity checks. Its 46 conservation failures come entirely after the first two calls of each scan. It fails 22 of 24 penultimate calls and all 24 terminal calls, with 15 to 23 positions locked. This separates delayed feasibility from ordinary numerical quality.

The strong control uses the same history-aware replay, frozen variables, six losses, one-write port handling, constrained BFGS fit and rank-aware moment projection. It spreads nine admissions across the three transitions, attempts beneficial exchanges and retries up to six candidate supports per call. It lacks the oracle's reserve policy. The static control retains the initial bank support and independently re-estimates the two layers' offsets by a quadratic fit. The standalone control successfully exercises the optimizer as a separate library but leaves the required entry point untouched. The nop control leaves the entire starter untouched.

## Numerical margins

Headroom is 100 times (limit minus error) divided by limit, before rounding. Worst is the largest regime mean for that axis. R1 through R6 denote sliding, jump, skew, fragmented, oscillating and narrow-interval regimes in order.

| Scope | Axis | Limit | Dev | Margin | Validation | Margin |
|---|---|---:|---:|---:|---:|---:|
'''
for key,ls in limits.items():
 for ax,v in ls.items():
    report+=f'| {key} | {ax} | {v} |'
    for n in oracle[::2]:
        a=runs[n]['summary'][key][ax]
        report+=f' {a:.7f} | {100*(1-a/v):.2f}% |'
    report+='\n'
report+=f'''
The slowest full verification took {slow:.3f} seconds, giving {560/slow:.2f}× against the inner 560-second cap and {600/slow:.2f}× against the outer 600-second cap. The largest oracle moment residual was {max(max(runs[n]['summary']['conservation_max'].values()) for n in full):.3g}. The tolerance, RSS and process lifecycle checks are hard validity rules. Headroom calibration applies to all twelve continuous fidelity limits. Both pairs of repeated runs matched exactly on all per-call measurements, regime means, maxima and pooled scores.
'''
for n in oracle[::2]:
 ds=samples(n)
 report+=f"\n{n} used {sum(x['admissions'] for x in ds)} writes and enforced {sum(x['locked'] for x in ds)} retained position locks, including {sum(x['permanent_only'] for x in ds)} where only the permanent pin was active.\n"
report+='''
## Reproduction

Run build.sh in r2/ to build the named image. Run matrix.sh with dev_a dev_b val_a val_b r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop as its arguments. Each name invokes run.sh in a fresh offline container with two CPU equivalents, all four thread limits set to two, a four GiB cap, automatic removal and cleanup traps. Run ./run.sh regression /solution/solve.sh initial/validation for the repaired workload. Run probe.sh separately. Run r2/audit.py from the authoring directory using the Harbor environment, then manifest.sh and finish.py from r2/. Remove the Round 2 tag after use. The old B and C reports refer only to Round 1.
'''
Path('../A-REPORT.md').write_text(report)
status=json.loads(Path('../r1/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=2,oracle={n:runs[n]['reward'] for n in full},controls={n:runs[n]['reward'] for n in ctrl},
 wrong_controls_failed=len(ctrl),strong_baseline_failed_regimes=len(failures(ctrl[1])),manifest='r2/manifest.sha256',headroom_percent=[min(margins),max(margins)],
 slowest_sec=slow,worker_runtime_factor=560/slow,seed_offsets={n:int(re.search(r'OFFSET = (\d+)',p.read_text())[1]) for n,p in [('dev',t/'tests/hidden_regimes.py'),('validation',Path('validation/hidden_regimes.py')),('regression',Path('initial/validation/hidden_regimes.py'))]})
status['real_system_mechanisms']+=['permanent coefficient pinning and delayed bank locks on both layers','residual attention rollout through historical interval traces']
Path('../A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
