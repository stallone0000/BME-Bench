from results import *
from contextlib import redirect_stdout
from io import StringIO
from hashlib import sha256
from caps import t

seed=json.loads(Path('seed_spec.json').read_text())
suite_seed=int(Path('repair/holdout-seed').read_text())
assert suite_seed==int(sha256((t/'environment/utils_feature.py').read_bytes().split(b'def review(')[0]).hexdigest()[:8],16)
for line in Path('repair/final.sha256').read_text().splitlines():
    digest,path=line.split('  ')
    assert sha256((t/path).read_bytes()).hexdigest()==digest

oracle,checksum,result=receipt('oracle')
nop,checksum2,nop_result=receipt('nop')
assert checksum==checksum2
assert result['counts']['pass']==19 and nop_result['counts']['pass']==4
assert result['total_elapsed_sec']<=120
for run in ('final-dev','final-unseen'):
    a,b=[load('repair/'+run+str(i)) for i in (1,2)]
    assert all(a[k]==b[k] for k in ('pool','local','reward'))
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
strong=list(failed(controls[-1]))
nfail=sum(len(row)>=2 for row in strong)
assert nfail>=4
buf=StringIO()
with redirect_stdout(buf):
    print("""# Role A repair and verification

## Finding and changes

The extracted NumPy spectrum helper used math.floor without importing math. The import now lives in the locked module prefix. The one public smoke fixture calls the helper on its existing clip and checks shape and finiteness. Both the starter and installed reference gave elementwise identical spectra to the pinned upstream NumPy branch for 511, 512 and 513 samples, including the default 512 bins. A modified prefix failed the integration check. See `repair/check_spectrum.py` and `repair/final-spectrum.log`.

The verifier change is limited to the starter SHA-256, prefix length (1686 bytes) and prefix SHA-256 for utils_feature.py. The acquisition, test logic, independently generated Role B fixtures, contract, scoring and ceilings are unchanged. PUBLIC-HANDOFF.md covers all ten public files. The complete 17-file task tree passed the anonymity scan. The earlier independent B and C receipts refer to the prior task. The new Harbor runs below are author-side verification for Role B review.

## Signal processing

The paper and commit mapping are in PROVENANCE.md. The 2 kHz depth-contact front end applies the upstream two-pass Chebyshev II filter along time after 128-sample reflection. The original detector's robust RMS, merging, duration and peak checks determine admission and alignment. The longest eligible interval wins, then midpoint proximity and then earliest rounded-up midpoint. Contact 0 sample 256 marks this midpoint. The offline solver receives synchronized 512-sample raw and filtered clips. All genuine packets contribute to conditional metrics, even on a negative call. Recovery includes signed tails beyond the half-open two-standard-deviation interval. This research phantom supports no patient-care inference.

The detector extension fits a chirped Gaussian in a multichannel analytic signal after flank interference subtraction. It estimates complex spatial gains, compares causal ringing, removes the focal waveform and matches whitened spike templates. The review extension combines these observations and returns probabilities, bounds and the reconstructed signal. The untouched and standalone controls cannot satisfy the required in-place extensions.

## Calibration and repeatability

Both original oracle runs passed the development suite and seed 1120930608. That first challenge exposed margins below 15% for stress artifacts, standard boundary and source errors, and balanced calls. It became a calibration case. To stabilize uncertain durations the reference now shrinks width toward 26 samples before projecting the waveform and uses the original fit for the short-event penalty. It also scores joint deviations from a reversed adjacent contact and weak distant pickup. The solver never receives a regime or seed. We froze the reference before running the next holdout, using the first 32 bits of the locked prefix hash for its seed.

The private Role A suite uses 12 regimes of 1920 attempted clips each. The generators and scoring match the archived suite, with updated byte locks. Run `./run NAME oracle SEED` from the authoring directory after building the specified development image. All direct runs used Linux ARM64, two CPU cores, two threads per numerical library, no network, no GPU, and a 3 GiB cgroup limit. Both pairs matched exactly on every full-precision pooled and local value. The peak below is cgroup memory.

| Log under repair | Seed | Retained | Seconds | Timeout factor | Peak MiB | Reward |
|---|---:|---:|---:|---:|---:|---:|""")
    for run,number in [('final-dev1',317405),('final-dev2',317405),('replay',1120930608),('final-unseen1',suite_seed),('final-unseen2',suite_seed)]:
        d=load('repair/'+run)
        scored(run)
        count=sum(int(s.split()[1]) for s in Path('repair/'+run+'.log').read_text().splitlines() if ' [' in s and s[0].isdigit())
        print(f"| {run} | {number} | {count} | {d['seconds']:.3f} | {600/d['seconds']:.1f}× | {d['peak']/2**20:.1f} | {d['reward']} |")
    print("""
## Margins

Each cell gives error and 100 × (1 − error / ceiling). Local entries show the largest error under each distinct ceiling. Miss and balanced error rate (BER) share one limit each across all regimes. For each axis, the smallest margin across its applicable limits is binding. The independent Harbor generator differs from the Role A phantoms and has easier reconstruction cases. All comparisons use unrounded values.
""")
    table({'Dev':scored('final-dev1'),'Calibration replay':scored('replay'),'Unseen':scored('final-unseen1'),'Harbor':harbor_metrics(result)})
    print("""
## Controls

All four scripts in a-controls passed the interface smoke. The strong baseline uses differential analytic traces, two windows, a seven-slope chirp search, sub-bin interpolation, coherent envelope moments, complex spatial regression and multiscale residual spike detection. The static variant uses one channel and fixed support. Pooled errors follow contract order.

| Control | Reward | Pooled errors or rejection | Regimes failing | Failing ≥2 axes |
|---|---:|---|---:|---:|""")
    for i,name in enumerate(controls):
        log=Path('repair/'+name+'.log').read_text().splitlines()
        assert log[0]=='interface OK' and log[-2]=='0.0'
        if i<2:
            assert 'Starter unchanged: utils_detector' in log[-3]
            print(f'| {name} | 0.0 | Unchanged detector, rejected before scoring | — | — |')
        else:
            failures=list(failed(name))
            vals=' / '.join(f'{v:.6f}' for v in load('repair/'+name)['pool'])
            print(f'| {name} | 0.0 | {vals} | {sum(bool(x) for x in failures)} | {sum(len(x)>=2 for x in failures)} |')
    print('\n| Regime index | Strong baseline failed axes |\n|---:|---|')
    for i,r in enumerate(strong):
        print(f"| {i} | {', '.join(r)} |")
    print(f"""
## Harbor 0.28.0

Both trials have valid rewards, no exceptions and task checksum `{checksum}`. Receipts are under `repair/harbor-final/`.

| Trial | Checks passed | Reward | Verifier seconds |
|---|---:|---:|---:|
| {oracle} | 19/19 | 1.0 | {result['total_elapsed_sec']:.3f} |
| {nop} | 4/19 | 0.0 | {nop_result['total_elapsed_sec']:.3f} |

The oracle passed all integration checks, including read-only edge inputs, sensitivity, immutability and cross-process determinism. Across {sum(x['n_rows'] for x in result['regimes'].values())} clips, peak pipeline RSS was {max(x['peak_rss_mib'] for x in result['regimes'].values()):.1f} MiB and the slowest batch took {max(x['runtime_sec'] for x in result['regimes'].values()):.3f} s. The 600 s verifier limit allows {600/result['total_elapsed_sec']:.1f}× the measured duration. These mechanical controls do not establish a frontier agent solve rate.""")
Path('A-REPORT.md').write_text(buf.getvalue())
status=json.loads(Path('A-STATUS.json').read_text())
status.update(status='ready_for_b',task_id=t.name,commit_sha=seed['head_sha'],repo_url=seed['repo_url'],gpu_required=False,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=nfail)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
