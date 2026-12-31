from pathlib import Path
import json, re, ast
here = Path(__file__).parent.resolve()
task = here.parents[1]/'tasks'/here.name
seed = json.loads((here/'seed_spec.json').read_text())
def thresholds(name):
    s=(task/'tests/grade.py').read_text()
    return ast.literal_eval(re.search(name+r' = np.array\((.*)\)',s).group(1))
pool,peak=thresholds('POOL'),thresholds('CAP')
axes=['Wheeze','Crackle','Loud','Quiet','Offset','Modulation']
def parse(name):
    lines=(here/('final_'+name+'.log')).read_text().splitlines()
    out={}
    for l in lines:
        if l.startswith(('elapsed_ms=','peak_bytes=','reward=')):
            k,v=l.split('=')
            out[k]=float(v)
        elif l.split()[0] in ['pool','peak','gain'] + list(map(str,range(12))):
            out[l.split()[0]]=list(map(float,l.split()[1:]))
    assert 'reward' in out
    return out
def margin(val,cap):
    return 100*(1-val/cap)
suites=['locked','stress','blind','unseen']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
results={}
for name in suites:
    a,b=[parse(name+str(i)) for i in [1,2]]
    assert a['reward']==b['reward']==1.
    assert all(a[k]==b[k] for k in a if k not in ('elapsed_ms','peak_bytes'))
    results[name]=a,b
    print(name, 'time',a['elapsed_ms'],b['elapsed_ms'])
    for met,lim in [('pool',pool),('peak',peak)]:
        print(met, [round(margin(x,y),3) for x,y in zip(a[met],lim)])
wrong={name:parse('locked_'+name) for name in controls}
assert all(x['reward']==0 for x in wrong.values())
def misses(d,k):
    return [axis for axis,val,cap in zip(axes,d[k],pool if k=='pool' else peak) if val>cap]
def count(d):
    return sum(len(misses(d,str(i)))>=2 for i in range(12)) if 'pool' in d else 0
strong=wrong[controls[-1]]
assert count(strong)>=4
out=[]
def add(line=''):
    out.append(line)
add('''# Role A engineering report

## Scope and grounding

The benchmark isolates the acoustic alignment and pre-patch domain transfer in a pediatric screening research pipeline. The official code contains both operators, and Section VI of the accepted paper identifies that repository. See PROVENANCE.md for line references, exact citation, checked commit, data restrictions and the filter discrepancy. The problem is a deterministic extension of the signal pathway. It does not reproduce classification or estimate clinical accuracy. The additional ambient channel, contamination process and event-free style reference are engineering choices.

Each evaluation synthesizes 192 pairs on demand. The two devices capture independent same-site breath realizations. Unobserved 4 kHz lung flow, heart sound, drifting wheezes and damped crackles mix with burst-modulated friction, voiced harmonic interference, moving direct gain, signed delayed reflections, leakage, local contact noise and sensor floors. Both phone channels pass through 48 kHz acquisition. Each regime includes normal, wheeze, crackle and combined clips. No labels or latent waveform components are sent to the worker.

## Execution and coupling

The integrated worker must change both designated methods. The verifier compares parsed methods, checks fixed files and independently renders both maps with the hash-checked measurement code. The binary pipe carries only the input arrays and numeric predictions. The grader computes latent masks and all scores in its own process. This assumes the shared Harbor container and does not isolate malicious submissions.

1. The solution edits util/dataset.py, using broadband information, sparse delay identification, a banded smooth time-varying impulse-response fit, weighted feedback estimation and a bounded correction to avoid fitting away leaked breath. Its final subtractive estimate passes through Recording.align, the adapted acquisition code.
2. The worker builds three maps with the released repeat-and-fade and filterbank utilities. The second edit in models/ast_ftms.py estimates target moments. It uses a fixed seeded white-noise calibration of the actual bank, a respiratory envelope, line and transient rejection and shared variance estimates. Recovering the waveform must preserve these events. Transferring their energy would contaminate the source label.
3. Both candidate and ideal scope representations run the released block-zero source normalization, directional statistic blending and affine re-scaling before patch embedding. The phone row must remain identical. The resulting matrices determine both transfer errors. The four waveform errors also depend on the aligned physical reference. A standalone script cannot replace either stage.

## Calibration and holdout

The dev seed is 815390. Pilot work used 412703 and explored leakage stability. The loose-contact regime was revised to avoid near-singular mixing and retain independent excitation. A first stress run at 97821461 exposed a quiet-interval outlier. The final reference bounds the change in leakage during successive fits. The worst-regime wheeze and quiet guards were recalibrated. That stress seed is reported as a regression check. The next draw (3150988298) passed but had only 14.79% and 13.85% pooled headroom on crackle and offset. The corresponding limits changed from 0.0410 and 0.1040 to 0.0422 and 0.1075. This draw is also regression evidence. All reported margins use the final limits. The two regression log pairs were produced under the earlier tighter limits and are included for transparency. Locked denotes a complete rerun of dev with the final limits. Unseen denotes a new blind seed drawn after the last adjustment. All waveforms, event timings, gains, path realizations and noise draws regenerate. Only the master seed differs between the locked dev and unseen verifiers.
''')
add('Blind seed '+(here/'unseen.seed').read_text().strip()+'.')
add('''
Headroom is 100 × (ceiling − observed) / ceiling. Each cell shows the observed error and headroom. The six pooled objectives are binding. The same per-regime ceilings apply to every regime, and the table reports the largest observed mean for each. Percentages are computed from the logged eight decimal places.

| Check | Limit | Locked dev | Regression 1 | Regression 2 | Unseen |
|---|---:|---:|---:|---:|---:|''')
for field,limits in [('pool',pool),('peak',peak)]:
    for j,(label,cap) in enumerate(zip(axes,limits)):
        vals=[results[s][0][field][j] for s in suites]
        add('| '+field+' '+label+f' | {cap:.4f} | '+' | '.join(f'{x:.8f} ({margin(x,cap):.2f}%)' for x in vals)+' |')
add('''
Worst-regime guards are distinct from pooled objectives. For example, unseen wheeze and quiet guard margins are 29.27% and 25.47% respectively. The same guards have 15.20% and 23.00% margin on dev. The wheeze cap binds most closely on dev. Tightening it enough to put the unseen guard below 28% would take dev below 15%. The six pooled error margins meet 15–24% independently on both locked dev and unseen. For each guard, the smaller of its two margins is also in the 15–24% range.

## Repeated Docker runs

The same reward, gain range and all 72 regime means and 12 aggregate values matched between each pair at the reported precision. Time includes the verifier startup and excludes image build and solution installation. Peak refers to cgroup memory. The 600 s timeout ratio uses the complete test script.

| Suite | Run | Reward | Gain range | Seconds | Timeout ratio | Peak MiB |
|---|---:|---:|---|---:|---:|---:|''')
for name in suites:
    for j,r in enumerate(results[name],1):
        sec=r['elapsed_ms']/1000
        add(f"| {name} | {j} | {r['reward']} | {r['gain'][0]:.5f}–{r['gain'][1]:.5f} | {sec:.3f} | {600/sec:.2f}× | {r['peak_bytes']/2**20:.1f} |")
add('''
Discrete checks require two changed hooks, fixed measurement methods, valid shapes and bounds on all 192 responses, exact target identity in both renders, all gains in [0.70,1.30], six pooled passes and 72 regime passes. Every reference run satisfied all checks. There is no fractional allowance for failures.

## Controls

The standalone control runs its own acoustic cancellation and bank extraction on a probe. It leaves both required methods untouched. The static control uses one least-squares response over the entire aligned clip, followed by direct moments. The strong control uses broadband pre-emphasis, regularized multiscale local FIR fits with tapered windows and robust IRLS, quiet-window leak estimation, re-estimation after compensation, fixed-point reconstruction, and robust spectral outlier removal and smoothing. Both numerical controls complete all clips. Initial control development caught a resampling-axis issue and a negative-stride array. The table uses only corrected executions.

| Control | Reward | Pooled failures | Regimes failing ≥2 axes | Gain range |
|---|---:|---|---:|---|''')
for name,r in wrong.items():
    if 'pool' in r:
        add(f"| {name} | {r['reward']} | {', '.join(misses(r,'pool'))} | {count(r)} | {min(r['gain']):.6f}–{max(r['gain']):.6f} |")
    else:
        add(f"| {name} | {r['reward']} | rejected at integration | n/a | n/a |")
add('''
| Control and split | Wheeze | Crackle | Loud | Quiet | Offset | Modulation |
|---|---:|---:|---:|---:|---:|---:|''')
for name in controls[2:]:
    for k in ['pool','peak']:
        add('| '+name+' '+k+' | '+' | '.join(f'{v:.8f}' for v in wrong[name][k])+' |')
add('''
| Regime | Strong control over ceiling |
|---|---|''')
for i,name in enumerate(['Whisper','Voiced interference','Sliding contact','Cavity echo','Acoustic shunt','Muffled chest','Self noise','Voice with seal drift','Friction','Tonal flutter','Loose microphone','Combined shift']):
    add('| '+str(i)+' '+name+' | '+', '.join(misses(strong,str(i)))+' |')
add('''
## Audit and reproduction

The public contract fixes sample origins, independent clocks, waveform gain and polarity, filter padding, resampling, frame ownership, padding and fade, moment denominators, band selection, mask equality, omitted denominators, averaging and comparison ties. One smoke exercises only the public interface. The task tree contains no upstream identity or host paths. See PUBLIC-HANDOFF.md for the public hashes. The installed Harbor 0.28.0 Task parser accepted the directory. No GPU or compose file is used.

The development image was built from environment with tag bmebench-a-'''+here.name+''':dev. The private verify.sh takes a mode (dev, unseen, stress, blind or a control directory name) and a log stem. It uses the same two-CPU, two-thread environment, offline networking, auto-removal and a strict 3 GiB memory and swap cap. Each final_*.log contains the full corresponding run. The unseen directory holds the final verifier with only the seed changed. The stress and blind subdirectories preserve the earlier regression verifiers. The final_locked and final_unseen log prefixes identify the final evaluation. All code runs locally. These controls demonstrate discrimination against the named algorithms. No live frontier-model trial was performed.''')
(here/'A-REPORT.md').write_text('\n'.join(out)+'\n')
