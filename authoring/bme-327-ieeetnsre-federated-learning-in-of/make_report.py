from pathlib import Path
import json,ast
base=Path(__file__).resolve().parent
seed=json.loads((base/'seed_spec.json').read_text())
task=base.parents[1]/'tasks'/seed['task_id']
src=(task/'tests/verify.py').read_text()
pooled,worst=[ast.literal_eval(l.split('np.array(')[1][:-1]) for l in src.splitlines() if l.startswith(('LIMITS =','WORST ='))]
def get(name):
    lines=(base/'logs'/(name+'.log')).read_text().strip().splitlines()
    def pick(key):
        return list(map(float,next(l for l in lines if l.startswith(key+' '))[len(key):].split()))
    rows=[l for l in lines if ' miss' in l]
    assert len(rows)==12
    return dict(pooled=pick('pooled'),worst=pick('worst'),safety=pick('safety'),seconds=pick('seconds')[0],mem=pick('peak bytes')[0],rows=rows,reward=float(lines[-1]))
names=['Cold','Personal','Tracking','Roughness','Tail','Spread']
suites=['dev','blind']
pair={k:[get(k+str(i)) for i in [1,2]] for k in suites}
for k,(a,b) in pair.items():
    assert a['reward']==b['reward']==1 and all(a[j]==b[j] for j in ['pooled','worst','rows','safety'])
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
bad={k:get(k) for k in controls}
assert all(v['reward']==0 for v in bad.values())
assert bad['nop']['rows']==bad['standalone_bypass']['rows']
miss=[l.split('miss')[-1].strip() for l in bad[controls[-1]]['rows']]
double=sum(',' in m for m in miss)
assert double>=4
out=['''# Role A engineering and validation record

## What is executed

The CPU task extends the supplied offline simulation to counterfactual closed-loop control. Each suite has 12 regimes × 4 independent cohorts × (8 donors + 8 recipients). Across 768 unique synthetic users it runs 768 client updates, 48 server updates and 384 paired comparisons (768 trajectories) in total, each with 1200 commands. Inputs are envelope-domain EMG at 60 Hz. No recordings, network, hardware acquisition, pretrained weights or GPU are needed.

The immutable client prefix calls the upstream gap operator and aligns the next-frame label. The original server aggregation is live in the starter. The two editable class methods produce the only decoders that can reach the actuator. The solution replaces both methods. The verifier pins the data path and invokes the original cost_l2 on the hidden feedback-dependent features for both velocity scores. The independent script control gets exactly the same regime results as the untouched starter. See PROVENANCE.md and the companion source notice.

The numerical check in a-controls/check_math.py passed in the clean image. It compares the gradient against a central directional difference, checks the starter aggregation and label shift, verifies the full integration and loss on returned signals, and tests that two decoders under identical disturbances see the same initial inputs until the feedback delay elapses and then receive different signals.

Eight donor workers, eight recipient workers and a server worker exchange only fixed-size numeric arrays with the driver. No deployment inputs enter their API. Each participant is a fresh instance. Process separation limits normal data flow, with the no-side-channel rules also part of the contract. This is not an adversarial operating-system sandbox.

## Inference and trade-offs

Guided practice partly suppresses an unknown motion axis. Accessory muscle activity can make unstable contacts look informative. During deployment, affected contacts instead convey correlated movement disturbances. Intended movement modulates the next envelope through delayed feedback, 15-frame integration and fatigue. Changing the model changes its future input. Replaying a fixed test recording would omit this effect.

The reference estimates electrode reliability from temporal differences and fits a robust forward recruitment map conditional on common activation. Donors transmit decoders from smoothed circumferential modes to limit individual signatures. Aggregation operates in the corresponding forward coordinates with conservative free-tracking gain. On new devices the observed excitation matrix determines the pull toward that template. The inverse suppresses tonic and common-mode components on retained electrodes. A constant, uninformative public fixture falls back to a conservative differential or the supplied prior.

Increasing gain improves pursuit but amplifies noisy motion. Electrode rejection reduces bursts at the expense of directional coverage. Personalization helps assisted users but individual donor detail increases upload variation. Spread is a geometric specificity proxy. The benchmark does not establish biometric anonymity, clinical safety or equivalence to human results.

## Validation

The ARM64 image `bmebench-a-bme-327-ieeetnsre-federated-learning-in-of:dev` was built from the authorized base. The private `run` and `validate` scripts launch disposable, offline, 2-CPU containers with a 3 GiB cgroup limit and all four requested thread variables at two. Client BLAS pools are further limited to one thread each. The development suite uses the production reward script. After validation the temporary image was removed and no task containers remained. The blind suite runs the identical verifier with a different root seed. Every run starts with a fresh workspace. For each suite the two verification passes agree on every printed numeric regime, pooled and safety value, excluding resource telemetry.

Pilot seeds 371, 806317 and 690638510 informed development. The first reference used channel scale alone and gave only 7.86% worst-tail headroom on 690638510. The revision uses clipped inter-electrode correlation of common-mode corrected second differences to reject unstable groups, even at sites with relatively small amplitude. The worst tail on that pilot dropped from 10.9464 to 8.6050 cm/s. The final root seed 412588382 was generated after fixing the algorithm and ceilings. The blind suite draws new subjects, placements, trajectory phases, guidance directions and disturbance histories across the same regime families. Each seed is expanded with the regime and cohort indices. Peak bytes come from the container memory controller. Runtime ratios use the Harbor 600 s timeout.

| Suite and seed | Rewards | Seconds | Peak MiB | Timeout factor at slowest |
|---|---|---|---|---|''']
for k,label in zip(suites,['Development 371','Blind 412588382']):
    a,b=pair[k]
    t=max(a['seconds'],b['seconds'])
    assert t<=120 and max(a['mem'],b['mem'])<=3*2**30
    out.append(f"| {label} | 1.0 / 1.0 | {a['seconds']} / {b['seconds']} | {a['mem']/2**20:.1f} / {b['mem']/2**20:.1f} | {600/t:.2f}× |")
out.append('''
### Continuous and safety gates

Headroom is 100 × (ceiling − observed) / ceiling. Each cell gives the loss and its percentage below the ceiling. Worst uses the largest of the 12 regime means, independently for each column. Speed and the normalized screen extent are per-frame maxima across both deployments. The screen dimensions are fixed physical bounds.

| Gate | Ceiling | Development | Blind |
|---|---:|---:|---:|''')
for key,limits,labels in [('pooled',pooled,names),('worst',worst,names),('safety',[26,1],['Speed','Screen extent'])]:
    for i,(label,limit) in enumerate(zip(labels,limits)):
        row=[key+' '+label,str(limit)]
        for k in suites:
            x=pair[k][0][key][i]
            if key!='safety' or i==0:
                assert 0.15<=1-x/limit<=0.24, (k,key,label,x,limit)
            row.append(f'{x:.6f} ({100*(1-x/limit):.2f}%)')
        out.append('| '+' | '.join(row)+' |')
out.append('''
Each successful suite has 816/816 finite float64 decoder outputs of shape (2,64) in the allowed norm range, zero speed or boundary violations, 72/72 regime and 6/6 pooled comparisons passing. All use the fixed source prefixes and cost module. The binary gates have no continuous margin.

### Controls on the development suite

All four controls ran the complete verifier. The nop setup leaves the workspace unchanged after running the public smoke check. The standalone implementation provides an independent ridge decoder and a weight mean outside the class path. The static control fits conventional regularized least squares independently. The strong implementation uses robust channel glitch handling, fourth-power noise weighting, circumferential second differences, a shared prior, vector Huber reweighting, blocked three-way validation of five regularization levels with tail and effort penalties, and a robust iterative server center. It runs to completion. Scripts and unrounded-comparison outcomes are in a-controls/ and logs/.

| Control | Reward | Cold | Personal | Tracking | Roughness | Tail | Spread | Regimes missed | Regimes missing ≥2 | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|''')
for k,v in bad.items():
    m=[l.split('miss')[-1].strip() for l in v['rows']]
    out.append('| '+' | '.join([k,str(v['reward'])]+[f'{x:.6f}' for x in v['pooled']]+[str(sum(bool(x) for x in m)),str(sum(',' in x for x in m)),str(v['seconds'])])+' |')
out.append('''
The strong baseline misses these regime ceilings. Labels denote the dominant perturbation alongside shared placement, accessory recruitment and delayed feedback variability.

| Index | Stress | Missed axes |
|---:|---|---|''')
for i,(profile,m) in enumerate(zip(['Mixed placement','Rotation','Subject gain','Contact gain','Coactivation','Impulse bursts','Contact lift','Feedback delay','Fatigue','Directional support','Combined gain and faults','Combined delay and support'],miss)):
    out.append(f'| {i} | {profile} | {m.replace(",",", ") or "None"} |')
out.append('''
### Contract and scope audit

The contract pins the array order and wrap, origin, units, sampling instants, calibration endpoints, Vplus convention, pre-command error, feedback history, final screen check, percentile interpolation, equality, per-cohort weighting and communication access. It publishes the disturbance families while withholding generation parameters. One public shape check is present. The simulator limits are benchmark choices. These controls measure discrimination against the specified approaches. No independent frontier-agent attempt was conducted.
''')
(base/'A-REPORT.md').write_text('\n'.join(out))
print('multiple misses',double)
