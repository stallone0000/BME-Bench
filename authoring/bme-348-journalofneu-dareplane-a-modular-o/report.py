from pathlib import Path
import json,re
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
v=(t/'tests/verify.py').read_text()
cap,local=[json.loads(re.search(k+r' = np.array\((\[.*?\])\)',v)[1]) for k in ['limits','worst']]
labels=['Exposure','Early Brier','Selection log','Waveform','Strength','Wrong key']
def data(name):
    x=(a/'final'/name).read_text()
    rows=[list(map(float,L.split()[1:])) for L in x.splitlines() if re.match(r'^(\d+|pool) ',L)]
    reward=int(re.search('reward=(\\d)',x)[1])
    m,s=re.search(r'real\s+(\d+)m([\d.]+)s',x).groups()
    mem=int(re.search(r'reward=\d\n(\d+)',x)[1])
    return rows,reward,60*int(m)+float(s),mem
def percent(x,b):
    return f'{(1-x/b)*100:.2f}%'
def fail(x,ceiling):
    return [j for j,(z,c) in enumerate(zip(x,ceiling)) if z>c]
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
names=['dev1','dev2','heldout1','heldout2']+controls
d={n:data(n) for n in names}
for n in names:
    assert d[n][1]==int(n not in controls)
for a1,a2 in [('dev1','dev2'),('heldout1','heldout2')]:
    assert d[a1][0]==d[a2][0] and len(d[a1][0])==13
s='''# Role A verification record

## Experimental path

The task extends a headless upstream visual spelling instrument. The public image has the real 63 × 126 binary table, phase/layout code, repeated frame presentation, marker stream selection and text/backspace handling. The private parent verifies the immutable source prefix and table by SHA-256, executes that prefix independently to drive the EEG phantom and applies every selection through the original marker logic. The child instantiates the edited Speller. Its only incoming trial observations are the next six measured flips and twelve eight-channel samples. No future samples are sent after commitment. Moving a decoder beside the unchanged instrument never connects it to the loop.

The simulator generates overlapping scalp responses to brightness and state transitions. It changes gain, delay and mixing across trials, includes a competing key source, and simulates partial loss of attention, correlated noise and electrode faults. It retains the isolated target signal in the parent. Calibration provides only ten labelled trials. The reference uses robust polyphase response estimation, a temporal covariance prior, spatial reduction in the residual noise metric, incremental alignment over latent delay and gain, marginal key probabilities and sequential stopping. Its prefix reconstruction and strength estimate use conditional response statistics. The decoder is a benchmark addition. See PROVENANCE.md for the scope of the supplied upstream module.

The virtual clock, half-open sampling intervals, trial reset, absence of prehistory, target indexing, argmax tie, earliest and latest commit, probability carry, waveform normalization, log floor and inclusive unrounded thresholds are fixed in CONTRACT.md. A malformed sample, illegal marker, early commit, missing deadline or invalid reconstruction fails the entire run. The checks isolate normal decoder data flow. As in other same-container evaluations, they assume submissions follow the stated ban on inspecting evaluator internals.

## Oracle

Each suite has 96 independently generated sessions and 2,304 online trials. Development uses 132947. The held-out seed is 2001947552, the unsigned first eight hexadecimal digits of the pinned commit. The private heldout directory differs from tests only in that seed. All six losses are lower-is-better. Headroom is 100 × (ceiling − observed) / ceiling. Maxima take the worst regime independently for each metric. Scores in these tables use logged precision.

| Pooled loss | Ceiling | Dev | Margin | Held out | Margin |
|---|---:|---:|---:|---:|---:|
'''
for k,caps in enumerate([cap,local]):
    if k: s+='\n| Maximum regime mean | Ceiling | Dev | Margin | Held out | Margin |\n|---|---:|---:|---:|---:|---:|\n'
    for j,label in enumerate(labels):
        x,y=[max(row[j] for row in d[n][0][:-1]) if k else d[n][0][-1][j] for n in ['dev1','heldout1']]
        c=caps[j]
        s+=f'| {label} | {c} | {x} | {percent(x,c)} | {y} | {percent(y,c)} |\n'
s+='''
Five continuous pooled losses have 16.94–21.53% headroom across the two suites. Their worst-regime headroom is 16.90–22.14%. Wrong-key outcomes are binary. The development and held-out counts are 334 and 293 of 2,304. The corresponding held-out pooled margin of 26.49% is above the continuous target band and below 28%. A tighter pooled cap to force 24% on 293 would leave under 15% for 334. The per-regime wrong-key cap permits at most 45 mistakes in 192 decisions.

Both pairs reproduce every logged regime and pooled metric. A separate exploratory draw (78315629) showed relatively few mistakes and prompted tighter pooled log and error ceilings before the commit-derived test. The exploratory output is in evidence/. After the first held-out evaluation the regime amplitude cap was tightened from 0.34 to 0.33. No decoder, phantom or seed change was made in that step. The final run logs below are in final/.

| Isolated Docker run | Reward | Seconds | Cgroup peak MiB |
|---|---:|---:|---:|
'''
for n in names:
    _,r,sec,mem=d[n]
    s+=f'| {n} | {r}.0 | {sec:.3f} | {mem/2**20:.2f} |\n'
longest=max(d[n][2] for n in names[:4])
s+=f'''
The 600 s verifier allowance is {600/longest:.2f} times the longest reference verify. All runs used the prescribed ARM64 development image, two CPUs, two threads per configured library, a 3 GiB memory limit, no network and automatic container removal. Timing excludes the build and solution installation. No GPU or compose service is required. An independent in-container check also exercised layout permutation, cyclic frame presentation, marker ordering and backspace on both empty and nonempty fields. Rebuild the tag with the task environment as context, then use the private run script with oracle, oracle heldout or a control name. Run audit.py to reproduce the public hash manifest.

## Mechanical discrimination

The untouched and standalone controls stop at the unimplemented Speller.calibrate method. The latter installs a working decoder class outside the execution path. The static model fits a cued multichannel response and uses nominal flashes with fixed-duration matched scores. The strong implementation fits both brightness and change responses with robust iterated regression, SVD rank reduction, residual covariance whitening, temporal differencing, seven delays, seven gains, likelihood marginalization, dynamic stopping and confidence-weighted reconstruction. It uses the measured flashes. Its subspace estimation precedes whitening and it lacks the reference temporal covariance model. Both numerical controls complete every trial and are graded by the same metrics.
 
| Control | Time | Brier | Log | Wave | Strength | Wrong | Pooled failures | Regimes failing ≥2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
'''
for n in controls:
    z=d[n][0]
    if not z:
        s+=f'| {n} | — | — | — | — | — | — | interface | — |\n'
        continue
    bad=sum(len(fail(row,local))>=2 for row in z[:-1])
    s+=f'| {n} | '+' | '.join(map(str,z[-1]))+f' | {len(fail(z[-1],cap))} | {bad} |\n'
profiles=['Mixed nuisance','Latency excursion','Alpha interference','Blink clusters','Electrode pops','Frame holds','Distractor fixation','Gain modulation','Scalp drift','Timing and rhythm','Fatigue and artifacts','Mixed drift and distraction']
s+='\n| Regime | Dominant challenge | Strong control ceiling violations |\n|---:|---|---|\n'
for i,row in enumerate(d[controls[-1]][0][:-1]):
    s+=f'| {i} | {profiles[i]} | '+(', '.join(labels[j] for j in fail(row,local)) or 'none')+' |\n'
assert bad>=4 and len(fail(z[-1],cap))>=2 and longest<=120
s+='\nThese are measured engineering controls. No live frontier-agent trial or clinical validation was performed.\n'
(a/'A-REPORT.md').write_text(s)
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Frame-coded visual stimulation and marker-driven spelling','Causal eight-channel evoked response decoding','Sequential key selection and target-source reconstruction'],wrong_controls_failed=4,strong_baseline_failed_regimes=bad)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
