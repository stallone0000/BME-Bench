from read import *
import re,datetime
a=base.parent
runs=['dev1','dev2','fresh1','fresh2']
for n in ['dev','fresh']:
    assert load(n+'1')==load(n+'2')
    assert (base/(n+"1")/"results.json").read_bytes()==(base/(n+"2")/"results.json").read_bytes()
for n in runs+controls:
    assert load(n)['counts']['total']==21
    assert float((base/n/'reward.txt').read_text())==int(n in runs),n
assert load('adaptive')==load('replay-adaptive')
job=sorted((base/'jobs').glob('oracle-*/*/result.json'))[-1]
assert json.load(open(job.parent/'verifier/results.json'))==load('dev1')
j=json.load(open(job))
print(j['verifier_result'])
def seconds(n):
    m,s=re.search(r'real\s+(\d+)m([\d.]+)s',(base/n/'log').read_text()).groups()
    return int(m)*60+float(s)
peak=max(int(re.findall(r'^\d{6,}$',(base/n/'log').read_text(),re.M)[-1]) for n in runs+controls)
def table(*args):
    print('|',' | '.join(map(str,args)),'|',file=f)
def say(s=''):
    print(s,file=f)
with (a/'A-REPORT.md').open('w') as f:
    say("""# Role A repair and verification

The two extension points run in the static CPU mapper. The original packed BWT, bidirectional batched search, nested interval pass and sampled suffix recovery supply eligible oriented capture windows. The upstream orientation and insert functions set their priors. The fixed driver calls the submitted extension on both ends at each such locus and resolves its paired indices. The independent verifier reconstructs candidates with the frozen source and sums forward over all legal gap runs. It validates every selected path and recomputes joint and marginal probabilities. See PROVENANCE.md for extraction boundaries.

The reference runs backward sum and maximum recurrences for each chemistry, traces competitive paths, merges identical strings and rescores them in both states. It normalizes after pairing. The old price correction saturated at 12% even for long runs of equiprobable gaps. The new controller separately charges for pairs and previously unused rows. It integrates work deviations with measured joint and marginal loss using all paths in the denominator. Only completed pairs update the prices. The solution uses no family ID, input seed, future panel or calibration file.

## Calibration

The original B input generator, path scorer and validity rules are unchanged. Restoring the eight previous thresholds reproduces every hash in b-controls/frozen.sha256. Each of 12 processes scores 20 panels of 48 pairs. The families cover short windows, conversion, insert tails, missing calls, low quality, paralogs, long gaps, changing state, long windows, strand, repeats and mixed panels. The suite keeps seed 933827 in conversion. The independent suite changes the base seed from 931840 to 4579811 with the same stride of 1987. Exploratory seeds 98531207 and 27316549 informed development. Before the reserve was added, seed 27316549 had only 13.83% worst J headroom. With the final controller that same development stream has worst J of 0.24811048, or 17.02% headroom at the final bound. The bounded reserve responds to cumulative excess joint loss and releases at most two additional work units per pair into the price controller.

The new operating point uses fewer evaluations and rows and accepts more omitted probability. The former pooled J/M/A/U bounds were 0.170/0.0445/11.5/12.5 and the worst bounds were 0.186/0.0535/13.2/14.8. The repaired reference exceeds the old loss bounds. Headroom is 100 × (1 − cost / bound) from unrounded means. Each worst column uses its own maximum.

| Axis | Bound | B suite | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|""")
    for c,d in zip(split('dev1')[1],split('fresh1')[1]):
        def cells(x):
            h=100*(1-x['value']/x['limit'])
            assert 15<=h<=24,(x,h)
            return [format(x['value'],'.9f'),f'{h:.3f}%']
        table(c['name'],c['limit'],*cells(c),*cells(d))
    say("""
The build and all 12 regime checks are binary. All four oracle runs passed 21/21 with reward 1.0. The regime columns below show oracle J/M/A/U and the B adaptive control's violated worst bounds.

| Family | J | M | A | U | Adaptive misses |
|---|---:|---:|---:|---:|---|""")
    for r in split('dev1')[0]:
        table(r['name'],*(format(v,'.7f') for v in r['means'].values()),failed('adaptive')[r['name']] or 'none')
    say("""
## Mechanical checks

| Control | Passed | Failed | Reward | Regimes failed | Two or more axes | Pooled J/M/A/U |
|---|---:|---:|---:|---:|---:|---|""")
    for n in controls:
        counts=load(n)['counts']
        ff=failed(n)
        table(n,counts['pass'],counts['fail'],'0.0',12 if not ff else sum(bool(x) for x in ff.values()),sum(len(x)>=2 for x in ff.values()) if ff else 'invalid', ' / '.join(format(c['value'],'.8f') for c in split(n)[1][:4]) if ff else 'invalid')
    say("""
The starter and the independent edit-distance binary both fail because the grader rebuilds the upstream driver and extensions from source. The static control scores individual mate paths using independent mixtures. The strong full-partition control traces up to 24 paths per state and reports high posterior pairs above 0.0024. The mass control stops at 93% coverage or 18 slots. The adaptive control rewards newly covered marginals and updates a pair price from cumulative work. The private A copy and the instrumented B replay have identical results. The retuned version lowers its work target from 11.2 to 9.35. The replay is counted once for the status.

## Runtime evidence
""")
    v=j['verifier']
    def timestamp(x):return datetime.datetime.fromisoformat(v[x].replace('Z','+00:00'))
    elapsed=(timestamp('finished_at')-timestamp('started_at')).total_seconds()
    assert j['verifier_result']['rewards']['reward']==1 and not j['exception_info']
    slow=max([elapsed]+[seconds(n) for n in runs])
    assert slow<120 and peak<3*1024**3
    say(f"Harbor 0.28.0 in shared Docker mode returned 1.0 in {elapsed:.3f} verifier seconds ({job.parent.parent.name}). The direct Docker verifier times in seconds were "+', '.join(f"{n} {seconds(n):.3f}" for n in runs)+f". The 600 s timeout gives {600/slow:.2f}× the longest measured verification. Peak direct cgroup memory was {peak:,} bytes. Direct runs used two CPUs, 3 GiB, no network and automatic removal. Each mapper is limited to 1 GiB address space and 32 MiB output. No GPU is used.")
    say("""
For reproduction, build the environment under the authorized A dev tag. From this private directory run `bash recheck/run.sh dev1 oracle` and `bash recheck/run.sh fresh1 oracle "$PWD/recheck/fresh.py"`. Repeat with suffix 2. For each control except replay-adaptive, pass its name twice to run.sh. Run `bash recheck/replay.sh` for B's control and `bash recheck/harbor.sh` for native verification. The replay wrapper redirects the image tag and logs while keeping B's original source and records intact. All raw cases and timing logs are under recheck/. See PUBLIC-HANDOFF.md for the public scan and checksums.
""")
status=json.loads((base/'prior.json').read_text())
status['wrong_controls_failed']=len(controls)-1
ff=failed('strong_competent_baseline')
status['strong_baseline_failed_regimes']=sum(bool(v) for v in ff.values())
status['strong_baseline_two_axis_regimes']=sum(len(v)>=2 for v in ff.values())
status['adaptive_two_axis_regimes']=sum(len(v)>=2 for v in failed('adaptive').values())
assert min(status['adaptive_two_axis_regimes'],status['strong_baseline_two_axis_regimes'])>=4
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
