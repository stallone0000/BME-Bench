import json,re
from pathlib import Path
r=Path(__file__).resolve().parent/'final'
a=r.parent.parent
seed=json.loads((a/'seed_spec.json').read_text())
t=a.parents[1]/'tasks'/a.name
def result(name):
 replay=r.parent/'regraded'/(name+'.json')
 if replay.exists(): return json.loads(replay.read_text())
 return json.loads((r/name/'results.json').read_text())['cases']
def reward(name):
 return float((r/name/'reward.txt').read_text())
def stat(name,field):
 return int(re.search(field+r' (\d+)',(r/name/'log').read_text())[1])
out=['''# Motion and polarity repair

Role B’s solver reproduced 1.0 on its frozen pre-repair tests (revision/reproduce). At a maximum error ratio of 1.07223, tightening limits alone could not give 15% margin. The revised acquisition combines irregular censoring and scalar losses with motion that briefly dominates the neural covariance. A separate spatial mode now rises from a quiet floor and falls again. A fixed power during orientation inference can therefore reverse the preferred polarity of a link. Changing signs affects the states on both sides of each frame and the next spatial scale. The solver still receives the calibration, never the motion history or clean correlations.

The verifier draws Gaussian component traces with temporal and network structure, computes direct within-window sample correlations, mixes standardized signals, adds background and residual motion covariance, applies local signs and runs both encoder stages. The twelve settings cover reference, long gaps, fast oscillation with lost rows, slow oscillation, high leakage, sparse observations, transient retention loss, high activation noise, high background, weaker motion gain, short coherence and wide windows with lost rows. Power is still reported and used in the scanner. Its square root measures normalized artifact amplitude and keeps the score sensitive to quiet intervals. Missing entries are tested in canonical orientation. Short and Change use the original 6W/(5L) scaling for individual ceilings. The other ceilings are absolute.

## Implementation and checks

The CPU path uses the vendored convolutional patch layers, component roll, partition and reversal, and rotary transforms in acquisition and canonical scoring. Both scales use bidirectional propagation with a component-specific row scan. See PROVENANCE.md for the distinction between the original architecture and the frozen specialization. In revision/operations.log the scalar scan agrees with the upstream reference to 1.35e-7, both rotary round trips to 9e-16 and the directional derivative to 1.35e-10. The partition round trip and both smoke modes passed. These deterministic small tensors fit the CPU budget without a GPU slot.

The oracle conditions latent traces on packet means and pilot samples. It estimates the local encoder response using small perturbations, scores 128 relative sign patterns at eight motion levels, and updates interleaved windows using the chronological encoder. At the five adjacent pairs with largest combined residual, it considers joint changes in sign and motion and checks the full nonlinear residual. A relaxed conditional fit and two normalized contrast fits recover the clean rank-limited blocks and bounded motion. The patch module pools second moments around each sliding window’s own mean.

The verifier checks fixed files and source prefixes against a private copy. Submitted entry points execute in a separate process with a fresh fork per record. Fixed-size numerical outputs are checked against the physical contract and independently recomputed Pearson scatter. A shared container still relies on the contractual ban on grader access. The verifier polls memory every 100 ms and the replay also records the cgroup high-water mark.

## Oracle measurements

Each suite has 12 individual decisions and one pooled decision. A numerical margin is 100 × (1 − error / limit). Local rows use the largest ratio to the applicable limit on each axis. All 78 comparisons per suite are checked at full precision. Individual easier cases can have more slack. Hard interface, source, finite-value, PSD, rank, symmetry, diagonal, range, power and consistency checks are binary and have no percentage margin.

| Suite | Replays | Seconds | Peak bytes | Timeout factor |
|---|---|---|---:|---:|''']
suites=['dev','unseen','blind','holdout']
for s in suites:
 names=['check'+s+'1','check'+s+'2']
 assert all(reward(n)==1 for n in names)
 assert result(names[0])==result(names[1])
 times=[stat(n,'elapsed_ms')/1000 for n in names]
 peak=max(stat(n,'memory_peak') for n in names)
 assert peak<3*1024**3 and max(times)<120
 assert (r/names[0]/'results.json').read_bytes()==(r/names[1]/'results.json').read_bytes()
 assert result(names[0])==result(s+'1')==result(s+'2')
 out.append(f'| {s} | 1.0 twice | {times[0]}, {times[1]} | {peak} | {600/max(times):.2f}× |')
out.append("\nThe table uses final full runs on the host performance cores (5–9 and 15–19) with a two-CPU quota and one numerical thread. During calibration under concurrent load, unpinned wall times exceeded the 120 s target on some repeats. The corresponding times in seconds were "+", ".join(s+" "+"/".join(str(stat(s+i,'elapsed_ms')/1000) for i in ('1','2')) for s in suites)+". No affinity is required for correctness. Harbor runtime may vary with host contention.")
out+=['','| Suite | Axis | Pooled | Limit | Margin | Worst run | Local | Limit | Margin |','|---|---|---:|---:|---:|---|---:|---:|---:|']
for s in suites:
 rows=result('check'+s+'1')
 for key,p in rows[-1]['scores'].items():
  worst=max(rows[:-1],key=lambda row:row['scores'][key]/row['ceilings'][key])
  v=worst['scores'][key]
  x,y=rows[-1]['ceilings'][key],worst['ceilings'][key]
  pm,lm=100*(1-p/x),100*(1-v/y)
  out.append(f"| {s} | {key} | {p:.9f} | {x} | {pm:.3f}% | {worst['family']} | {v:.9f} | {y:.8g} | {lm:.3f}% |")
  print(s,key,round(pm,3),round(lm,3))
out+=['''

## Controls

The mandatory strong implementation and its window function compare byte for byte with b-controls/strong and b-controls/windows. It conditions Gaussian traces on pilots and means, scores 128 orientations by parity, performs two greedy whole-run sign sweeps at half power and fits QR contrasts and power with bounded optimization for up to 200 + 350 iterations. The additional quiet_start variant uses 0.03 for both initial powers. The static control uses conditional means with constant power. The standalone spline reconstruction runs outside the entry points. A dash indicates rejection before numerical evaluation.

| Control | Reward | Passed cases /13 | Failed regimes /12 | Individual limits passed /72 | Pooled limits passed /6 |
|---|---:|---:|---:|---:|---:|''']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','quiet_start','blindstrong']
for name in controls:
 rows=result(name)
 assert reward(name)==0
 success=sum(x['passed'] for x in rows)
 failed=sum(not x['passed'] for x in rows[:-1])
 numeric='scores' in rows[-1]
 local=sum(6-len(x['failed']) for x in rows[:-1]) if numeric else '–'
 pooled=6-len(rows[-1]['failed']) if numeric else '–'
 out.append(f'| {name} | 0.0 | {success} | {failed} | {local} | {pooled} |')
 if name in controls[3:]:
  assert sum(len(x['failed'])>=2 for x in rows[:-1])>=4
  if name==controls[3]: count=failed
out+=['','| Regime | Strong failures | Quiet start failures | Blind strong failures |','|---|---|---|---|']
for group in zip(*(result(n) for n in controls[3:])):
 out.append('| '+group[0]['family']+' | '+' | '.join(', '.join(x['failed']) or 'pass' for x in group)+' |')
out+=['''
## Reproduction and scope

The original B tests are preserved in revision/original. The generator now uses 348125 + 167i for development, 614923 + 419i for the independent redraw labeled unseen and 2359061 + 809i for the subsequent blind draw. The zero-based index i selects a site. Each draw regenerates the entire trace, scanner, motion, pilots, orientation, masks and noise. The joint solver was fixed before testing either independent stream. After the first blind run, the local Short and Change scaling was restored because absolute limits had excessive slack. The System pooled limit and Missing local limit were also recalibrated. The fourth draw, holdout, used 7924187 + 307i. It scored 1.0 but revealed insufficient local headroom on Short, Change and System and excessive Motion slack. The final calibration accounts for all four draws. No oracle update or site change followed the redraws. The four streams are unseen to the solver, and all contributed to calibration of the limits. A future independent draw has no guaranteed numerical margin. No cases were removed. The repeat tests show determinism. These are independent seed tests of the solver with shared site definitions, not an independently authored verifier. A new B generator should use the current transient motion model and score amplitude while retaining power in the scanner.

After the last ceiling adjustment, revision/regrade used the final grader’s record and RMS functions in Docker to recompute decisions from the unrounded measurements. It asserts identical numerical scores and case decisions. The original results files retain the ceilings in force at execution time. All four suites also ran twice end to end with the final ceilings (check-prefixed directories). Their JSON files must be byte-identical within each pair, and their scores must match the recalculated results. The tables use the final ceilings. From the authoring directory run revision/verify and then revision/regrade, python3 revision/report.py and python3 handoff.py. The script builds the prescribed ARM64 dev tag and uses disposable containers with no network, two CPUs and a 3 GiB cap. Remove that dev tag after verification. Raw logs, rewards and JSON scores are in revision/final. The blindstrong row is the exact B control on the blind draw. The other controls use the development suite.
''']
assert reward('strong_competent_baseline')==0
assert (r.parent/'reproduce/reward.txt').read_text().strip()=='1.0'
for suite in suites:
 for row in result('check'+suite+'1'):
  for key,error in row['scores'].items():
   assert error<=.85*row['ceilings'][key],(suite,row['family'],key)
(a/'A-REPORT.md').write_text('\n'.join(out))
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=[
 'Sliding Pearson connectivity from irregularly retained BOLD samples',
 'Component scans and bidirectional temporal propagation at two spatial scales',
 'Symmetric spatial and invertible temporal position transforms',
 'Window-dependent motion covariance, leakage and paired component polarity',
 'Joint recovery of rank-limited packet correlations and motion power'
],wrong_controls_failed=len(controls)-1,strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
