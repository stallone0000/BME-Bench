import json, pathlib, re, statistics
r=pathlib.Path(__file__).resolve().parent
a=r.parent
t=a.parents[1]/'tasks'/a.name
def get(trial):
    return json.loads((r/(trial+'.json')).read_text())
def wrong(d,k):
    return sum(x is not None and x>d['ceilings'][k][m] for m,x in d['metrics'][k].items())
def head(d,k,m):
    return (1-d['metrics'][k][m]/d['ceilings'][k][m])*100
def dispatch(d):
    return [int(re.search(r'disp=(\d+)',c['detail'])[1]) for c in d['cases'] if c['name'].endswith('_invariants_dispatch') and 'disp=' in c['detail']]
controls='r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop horizon_1 horizon_2'.split()
oracles='dev1 dev2 fresh1 fresh2'.split()
replicates = ['replicate'+str(i) for i in range(1,8)]
oracles += replicates+['paired1']
runs={k:get(k) for k in oracles+controls}
dev,fresh=runs['dev1'],runs['fresh1']
assert get('replay')['reward']==1 and get('replay')['counts']['pass']==125
assert all(runs[k]['reward']==0 and runs[k]['resources'] for k in controls)
assert all(runs[k]['reward']==1 and runs[k]['counts']['pass']==155 for k in oracles)
assert all(runs[k+'1']['metrics']==runs[k+'2']['metrics'] for k in ['dev','fresh'])
assert all(d['ceilings']==dev['ceilings'] for d in runs.values())
assert all(wrong(runs['strong_competent_baseline'],k)>0 for k in 'ABCD')
assert all(wrong(runs['r1_winner'],k)==5 for k in dev['metrics'])
assert all(len(dispatch(runs[k]))==4 for k in ['horizon_1','horizon_2'])
seeds = [int((r/'validation.seed').read_text())]+list(map(int,(r/'replicates.seed').read_text().split()))
draws = ['fresh1']+replicates
spread = {k:[head(runs[k],c,m) for c,row in dev['metrics'].items() for m in row] for k in draws}
fresh = dict(fresh, metrics={c:{m:statistics.mean(runs[k]['metrics'][c][m] for k in draws)
                               for m in row} for c,row in dev['metrics'].items()})
bounds=[head(d,k,m) for d in [dev,fresh] for k,row in d['metrics'].items() for m in row]
runtime=min(min(480/runs[k]['resources']['combined_driver_sec'],600/runs[k]['wall_s']) for k in oracles)
assert runtime>=4
header='''# Role A • Round 2 family reanalysis

## What changed

The upstream filters still determine reviewable sites. The partner index and parental check still determine admissible pairs. All eleven normalized function comparisons with commit `1b002ed54cd0659e7c86a58f0fbaf33a8a0e7a29` passed again. See `PROVENANCE.md` for the paper and source map and `r2/source.log` for the comparison. The pedigree uncertainty, sample demultiplexing, synthetic assays, queue policy and losses are engineering extensions. No participant data, model download, clinical inference service or GPU was used.

The previous solver tracked every open molecule but had fixed sample labels. It kept pairwise marginals and selected a maximum-weight matching for one release. Those marginals alone cannot predict how testing one pair will change the phase risks of other pairs.

In the added panel, M/F/S assignments form a correlated sequence of six permutations. Barcode likelihoods and genotype evidence from other targets can both resolve ambiguous channel labels. The solution carries the permutation jointly with the active molecules and phase sets, separately for each sibling sharing state. Backward likelihoods normalize transitions and forward probabilities yield the joint law over up to six focus origins. Independent audits enumerate compatible genotypes and integrate the rack sequence and molecules separately. The joint law is checked against exact small cases and submitted marginals and scored with a multiclass Brier loss on every family-wave.

The assay queue evaluates three stages of noisy phase tests. Loss includes every open focus pair, even after its remaining material is gone. The first choice minimizes expected cumulative phase decision loss with contingent later actions. The solution sums probabilities along a tree. The verifier instead groups equivalent histories by unordered assay outcomes and computes conditional risks in batches. No projected observation is exposed. The real first action consumes both aliquots, a phase observation returns after one wave and read counts after two. Withdrawn libraries are absent from the next request. Each batch ends before the next wave is released. The original routine matching, classification and ticket rules remain under test.

Each of A through D contains 1,650 families observed four times. A has relatively stable labels and lower de novo rates. B stresses low depths, artifacts and new mutations. C puts more long molecules in the sibling channel. D combines higher reset and template-switch rates with classification churn. The four regimes and the pool each have six binding ceilings. Tests also check a 480 s combined driver deadline, a 600 s verifier budget, 180 s per batch, 3 GiB peak RSS, responses under 32 MB and a separate 30 s core spy. The smoke case is unchanged.

## Replay and negative controls

The original Harbor session is `bme-sol-bme-225-naturemedici-aut-r1-a1-1798637553`, suffix `BWibewz`. The recovery script in `a-controls/r1_winner` replays the six recorded edits on pristine archived files. The original implementation scored 125/125 and 1.0 on the archive. Check `r2/trajectory.sha256`, `r2/recovered.sha256` and `r2/replay.json`. It runs through the unchanged calling convention for routine cases in the new driver. It omits the joint law. Even the five losses it does return fail in all four regimes and pooled. Invalid orders receive no follow-up. Missing losses do not count as measured overruns in the table.

The stronger baseline smooths the entire barcode trajectory in both directions, uses these uncertain assignments as site priors and does full molecule inference and three-stage planning. It misses feedback from genotypes to assignments at other targets. The static control infers a single shared rack assignment. The standalone implementation independently rebuilds events and partner eligibility and keeps the full numerical and policy solution. The untouched starter is nop. Two further controls change only the planning depth.
'''
out=[header,'| Trial | Reward | Passed | Driver s | Wall s | Peak RSS MiB | Measured overruns A / B / C / D / pool |','|---|---:|---:|---:|---:|---:|---|']
for trial,d in runs.items():
    lost=' / '.join(str(wrong(d,k)) for k in d['metrics']) if trial!='nop' else 'no scores'
    out.append(f"| {trial} | {d['reward']} | {d['counts']['pass']}/{d['counts']['total']} | {d['resources']['combined_driver_sec']:.2f} | {d['wall_s']:.2f} | {d['resources']['max_rss_mib']:.1f} | {lost} |")
for k in ['horizon_1','horizon_2']:
    out.append(f"\n{k} gave {sum(dispatch(runs[k]))} wrong dispatches over the four cohorts, split {dispatch(runs[k])}.")
out.append((r/'calibration.md').read_text())
paired=runs['paired1']
paired_margins=[head(paired,k,m) for k,row in paired['metrics'].items() for m in row]
out.append(f"\nAs an additional paired check we held starting families and library histories fixed and redrew all hidden phase reports and follow-up reads using seed {int((r/'assays.seed').read_text())} plus the cohort stride. The observed range was {min(paired_margins):.3f}% to {max(paired_margins):.3f}%. This isolates assay randomness from case mix and is excluded from independent-family validation.")
out += ['', '| Holdout | Base seed | Minimum % | Maximum % | In band / 30 |', '|---|---:|---:|---:|---:|']
for k,seed in zip(draws,seeds):
    z=spread[k]
    out.append(f"| {k} | {seed} | {min(z):.3f} | {max(z):.3f} | {sum(15<=v<=24 for v in z)} |")
review=[runs[k]['metrics']['A']['review'] for k in draws]
assert max(review)/.85>min(review)/.76
out.append(f"\nA single ceiling cannot satisfy the requested band on all of these independent draws. For A Review, the largest loss requires a ceiling of at least {max(review)/.85:.6f} for 15% headroom. The smallest requires at most {min(review)/.76:.6f} for 24%. A Joint on replicate4 also reached {head(runs['replicate4'],'A','joint'):.3f}%, above 28%. These exceptions are recorded for blind review.")
out.append(f"\nAll repeated oracle metrics agree exactly within each suite. The minimum runtime factor across both budgets is {runtime:.3f}×. Headroom is 100 × (1 − loss / ceiling). The range over development and the eight-draw validation means is {min(bounds):.3f}% to {max(bounds):.3f}%.")
out.extend(['','| Population | Loss | Ceiling | Dev | Margin | Validation mean | Margin | Previous winner | Strong |','|---|---|---:|---:|---:|---:|---:|---:|---:|'])
for k,row in dev['metrics'].items():
    for m,x in row.items():
        old=runs['r1_winner']['metrics'][k][m]
        previous=f"{old:.6f}" if old is not None else 'missing'
        out.append(f"| {k} | {m} | {dev['ceilings'][k][m]:.6f} | {x:.6f} | {head(dev,k,m):.3f}% | {fresh['metrics'][k][m]:.6f} | {head(fresh,k,m):.3f}% | {previous} | {runs['strong_competent_baseline']['metrics'][k][m]:.6f} |")
out.append('''
## Reproduction

Build `tasks/bme-225-naturemedici-automated-reanalysis/environment` as `bmebench-a-bme-225-naturemedici-automated-reanalysis:r2`. From this authoring directory run `bash check2.sh replay dev1 dev2 fresh1 fresh2 r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop horizon_1 horizon_2 replicate1 replicate2 replicate3 replicate4 replicate5 replicate6 replicate7 paired1`. The harness uses fresh offline ARM64 Docker containers, two CPUs, all four thread caps, a 4 GiB memory limit, automatic removal and signal cleanup. The input and result directories are separate from the public build context. Records in `r2/` include full precision metrics, process budgets, failures, build log and frozen digests. The public handoff lists only public files. These checks extend the previous verifier and do not constitute a new blind Role B review.
''')
print(min(bounds),max(bounds),runtime)
(a/'A-REPORT.md').write_text('\n'.join(out))
status=json.loads((a/'r1/A-STATUS.json').read_text())
status.pop('r0_winner_reward',None)
status['validation_seeds']=[b+i*65537 for b in seeds for i in range(4)]
status['real_system_mechanisms']+=['joint assignment of multiplexed family counts with correlated barcode uncertainty','three-stage adaptive validation under irreversible aliquot use and two return times']
status.update(round=2,wrong_controls_failed=len(controls),r1_winner_reward=0.,oracle_passes=len(oracles),
              min_headroom_pct=min(bounds),max_headroom_pct=max(bounds),min_runtime_factor=runtime,
              paired_assays_seed=int((r/'assays.seed').read_text()),validation_base_seeds=seeds, validation_stride=65537,
              headroom_scope='development and mean per metric over eight independent holdouts',
              individual_draws_all_in_band=False,
              individual_holdout_min_pct=min(map(min,spread.values())),individual_holdout_max_pct=max(map(max,spread.values())),
              dev_seeds=[b+65537*i for i,b in enumerate([91352480,91352480,620264177,91352480])],
              control_rewards={k:runs[k]['reward'] for k in controls},ceilings=30)
assert min(bounds)>=15 and max(bounds)<=24
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
