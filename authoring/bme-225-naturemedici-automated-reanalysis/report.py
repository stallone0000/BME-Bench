"""Generate the private handoff only after verifying the Docker receipts."""
import json
from datetime import datetime
from pathlib import Path

a = Path(__file__).resolve().parent
spec = json.loads((a / 'seed_spec.json').read_text())
task = a.parents[1] / 'tasks' / a.name
receipts = a / 'repair'
oracle = ['dev1','dev2','fresh1','fresh2']
controls = ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
runs = {k: json.loads((receipts / f'{k}.json').read_text()) for k in oracle + controls + ['frozen']}
dev = runs['dev1']['summary']
stress = runs['fresh1']['summary']
strong = runs[controls[-1]]['summary']
pool = dev['ceilings_pooled']
worst = dev['ceilings_cohort']
contract = (task / 'environment/CONTRACT.md').read_text()
rows = [line.split('|') for line in contract.splitlines() if line.startswith('| ') and ' | 0.' in line]
assert [(float(r[-3]),float(r[-2])) for r in rows] == list(zip(pool.values(),worst.values()))
for name in oracle + controls:
    r = runs[name]
    s = r['summary']
    assert r['reward'] == float(name in oracle)
    assert s['ceilings_pooled'] == pool and s['ceilings_cohort'] == worst
    assert r['peak_bytes'] < 3 * 2**30
    if name in oracle:
        assert r['counts']['pass'] == r['counts']['total'] == 82 and r['wall_s'] <= 120
        assert len(s['cohorts']) == 10

def metrics(s):
    return {k: (c['sites'],c['cis_pairs'],c['trans_pairs'],c['means']) for k,c in s['cohorts'].items()}

for one, two in [('dev1','dev2'), ('fresh1','fresh2')]:
    x,y = [runs[k]['summary'] for k in (one,two)]
    for key in ('pooled_means','max_cohort_means','max_out_bytes'):
        assert x[key] == y[key]
    assert metrics(x) == metrics(y)
assert metrics(dev) != metrics(stress)
cal = json.loads((receipts/'calstress.json').read_text())['summary']
cal_margins = [100*(1-cal[metric][k]/v) for metric,limits in
               [('pooled_means',pool), ('max_cohort_means',worst)] for k,v in limits.items()]
assert min(cal_margins)>=15 and max(cal_margins)<=24
assert metrics(dev) == metrics(runs['standalone_bypass']['summary'])
assert runs['standalone_bypass']['counts']['fail'] == 2
ref = json.loads((a/'b-controls/logs/0_independent_exact_ref/results.json').read_text())['summary']
frozen = runs['frozen']
assert frozen['counts']['pass'] == 82 and frozen['reward'] == 1
delta = max(abs(c['means'][k] - ref['cohorts'][i]['means'][k])
            for i,c in frozen['summary']['cohorts'].items() for k in pool)
assert delta < 1e-12
failed = {i: [k for k,v in c['means'].items() if v > worst[k]] for i,c in strong['cohorts'].items()}
bad = sum(len(v)>=2 for v in failed.values())
assert bad>=4 and all(strong['pooled_means'][k]>pool[k] for k in pool)
for name in controls[2:]:
    assert all(c['passed'] for c in runs[name]['cases'] if '_sla_' not in c['id'])
harbor = json.loads((receipts/'harbor.json').read_text())
assert harbor['ok'] and harbor['oracle_reward']==1 and harbor['nop_reward']==0
trial = Path(harbor['oracle_trial']['trial_dir'])
hs = json.loads((trial/'verifier/results.json').read_text())
times = json.loads((trial/'result.json').read_text())['verifier']
seconds = (datetime.fromisoformat(times['finished_at'])-datetime.fromisoformat(times['started_at'])).total_seconds()
assert 0 < seconds <= 120
assert hs['counts']['pass']==82 and metrics(hs['summary']) == metrics(dev)
assert hs['summary']['ceilings_pooled']==pool and hs['summary']['ceilings_cohort']==worst
assert 'Confirmation, depth' in (receipts/'regression.log').read_text()
table = []
for group,metric,limits in [('Pooled','pooled_means',pool),('Worst','max_cohort_means',worst)]:
    for key,limit in limits.items():
        x,y = dev[metric][key],stress[metric][key]
        u,v = (100*(1-value/limit) for value in (x,y))
        print(group,key,u,v)
        assert min(u,v)>=15 and max(u,v)<=24
        table.append(f'| {group} | {key} | {limit} | {x:.8f} | {u:.2f}% | {y:.8f} | {v:.2f}% |')

lines = [f"""# Role A repair and validation

## Scope and evidence

The benchmark starts with synthetic, preannotated heterozygous variants in an autosomal gene. Its outputs support repeated research review of recessive pairs. PROVENANCE.md maps the supplied preprint, journal citation and pinned code. The sequencing, phasing and sibling model extends the paper's decision rules. No participant records, online annotation services, learned weights or GPU are needed.

The driver calls the extracted rarity, transcript and category functions on each snapshot. It invokes find_comp_hets and the parental check before collecting pair-specific review events. The oracle retains evidence bits and star maxima independently for each endpoint over prior qualifying rounds. The sorted union of reviewed pairs determines which joint scores to return, while all sites inform family inference. The driver and both protected prefixes retain their original hashes.

compare.py matched eleven function bodies against the pinned checkout after docstring removal and one anonymized field rename. The ten-block Docker profile in repair/regression.log observed all eleven, including 849 transcript reductions, 10 partner enumerations and 3,595 parental checks. The contract now explicitly describes direct partner exclusions, reviewed benign classifications, observation consistency, and the existing absolute tolerance on elementary probabilities. No algorithm, seed or numerical stress fixture enters the single public smoke example.

## Numerical repair

* Mother, father and sibling read counts contribute log likelihood ratios against an all-reference observation. A max-shifted mixture gives both site evidence and conditional sibling carriage without dividing tiny products. One offset per site preserves sharing-state weights.
* Direct M/F confirmation fixes the origin and assigns all prior weight to inheritance. A relative phase link can fix another site's origin without excluding a new mutation there.
* The compiled kernel marginalizes the shared molecular template and junk event for each fragment. It accumulates fragment factors and backward likelihoods in log space across a six-bit boundary for each of four sharing states. It excludes unreachable transitions, skips nonfinite scales and roots, and checks that a finite state exists before blending. A best state contributes exactly one to the denominator. Contradictory zero-probability observations yield an explicit error.
* Smoothed transitions propagate earlier endpoint indicators. Their joint origin distributions, together with conditional sibling carriage, give the trans and concordance probabilities. The final mixture uses each sharing state's full block evidence.

The first Docker run used the original frozen verifier and public environment, passing 82/82 in {frozen['wall_s']:.2f} s. Maximum absolute difference across all 50 cohort losses against Role B's independently recorded exact reference was {delta:.3g}. This comparison applies to the original 8,800 families. Private regression tests include both confirmations at dn=0.2, zero depth, depths 160 through 10,000, conflicting observations across sharing states, opposing hard phase, 1,200 overlapping fragments and zero-error reads. Direct enumeration over all origins, mutations and sibling transmissions in ten seven-site subblocks gave maximum absolute error 5.40e-14.

## Calibration and independent repeatability

The original ceilings gave up to 31.7% worst-cohort slack. At 880 blocks the first recalibration gave a 10.5% worst-origin margin on the additional stream starting at 20261230. Both trials passed but the two worst-origin losses (0.04173 and 0.04741) could not both fit the target interval using one ceiling. The original results and pilot logs remain in repair/frozen.json and repair/pilot880/.

We doubled each cohort to 1,760 blocks, retaining the original 880 as a prefix, all ten distributions and all 82 checks. The verifier changes are limited to batch size, corresponding descriptions and tighter loss ceilings. The development streams start at 91042101 through 91042110. The second calibration stream starts at 20261230 with stride 104729. On that calibration stream the final limits give {min(cal_margins):.2f}% to {max(cal_margins):.2f}% headroom. The final independent stress suite uses 20261231 with the same stride, changing only the seeds in a temporary copy. No thresholds were fitted to the final stress results. All ten ceilings are at most their original values. Role B should verify the enlarged cohorts independently against the refreshed public hash manifest. Metrics use hidden outcomes and unchanged denominators.

Each final run used a clean offline ARM64 Docker container with two CPUs, two threads per library and a 3 GiB cgroup limit. Peak memory covers the full container lifetime. Elapsed time covers the verifier. Each repeated suite reproduced the full precision cohort and pooled means, denominators, maximum output size and reward. Native Harbor 0.28.0 also returned 1.0 for oracle (82/82 in {seconds:.2f} verifier seconds, {600/seconds:.2f}× timeout margin) and 0.0 for nop without exceptions. See repair/harbor.json and repair/*.json.

| Run | Checks | Reward | Seconds | 600 s / elapsed | Peak MiB | Sites | Distinct pairs |
|---|---:|---:|---:|---:|---:|---:|---:|"""]
for name in oracle:
    r = runs[name]
    cs = list(r['summary']['cohorts'].values())
    sites = sum(c['sites'] for c in cs)
    pairs = sum(c['cis_pairs']+c['trans_pairs'] for c in cs)
    lines.append(f"| {name} | 82/82 | 1.0 | {r['wall_s']:.2f} | {600/r['wall_s']:.2f}× | {r['peak_bytes']/2**20:.2f} | {sites} | {pairs} |")
lines.append("""
All integrity, causality, exact event, probability consistency and resource checks are mandatory. Margin is 100 × (1 − loss / ceiling) using unrounded means. Worst denotes the largest cohort mean on each axis.

| Scope | Metric | Ceiling | Dev | Margin | Stress | Margin |
|---|---|---:|---:|---:|---:|---:|""")
lines.extend(table)
lines.append(f"""
## Controls

The untouched starter raises at the missing extensions. The standalone pipeline independently implements history, eligibility and pairing and uses the exact numerical engine. It matches all cohort means and fails both integration checks. The static and strong controls use the complete history and repaired local emission model. They pass every non-loss check. The static model omits molecule links. The strong model pools error- and junk-adjusted log odds from all fragment contrasts, preserves hard phase links and builds a maximum reliability spanning forest. It runs exact conditional tree inference with endpoint covariances and mixes over all four sibling sharing states. It discards cycles and higher-order molecule dependence.

| Control | Checks passed | Reward | Origin | Spurious | Missed | Segregation | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|""")
def values(row):
    return ' | '.join(f'{row[k]:.8f}' if k in row else '—' for k in pool)

for name in controls:
    r = runs[name]
    counts = r['counts']
    lines.append(f"| {name} | {counts['pass']}/{counts['total']} | {r['reward']:.1f} | {values(r['summary']['pooled_means'])} |")
lines.append(f"""
The strong control exceeds every pooled limit and at least two cohort limits in {bad} regimes. Full precision results for all controls are retained in repair/.

| Cohort | Origin | Spurious | Missed | Segregation | Cost | Failed axes |
|---|---:|---:|---:|---:|---:|---|""")
for i,cs in strong['cohorts'].items():
    lines.append(f"| {i} | {values(cs['means'])} | {', '.join(failed[i]) or 'None'} |")
lines.append(f"""
## Reproduction

From the private authoring directory, use the following commands on the benchmark host. The native preflight stores its own Harbor job receipts. The development image is disposable.

```bash
docker build --network=none -t bmebench-a-{a.name}:dev ../../tasks/{a.name}/environment
python3 compare.py
python3 audit.py
bash regression.sh
bash check.sh dev1 dev2 fresh1 fresh2 nop standalone_bypass decoupled_or_static strong_competent_baseline
python3 -B harbor_check.py
python3 report.py
docker rmi -f bmebench-a-{a.name}:dev
```

The results establish deterministic performance on the tested seed streams. No frontier-agent or clinical validation was performed in this repair.
""")
(a/'A-REPORT.md').write_text('\n'.join(lines))
status = dict(status='ready_for_b',task_id=a.name,subdomain=spec['subdomain'],stack=spec['stack'],
              gpu_required=spec['needs_gpu'],repo_url=spec['repo_url'],commit_sha=spec['head_sha'],
              real_system_mechanisms=['transcript and allele-frequency filtering',
                  'phase-aware compound heterozygous partner indexing',
                  'joint read-backed phasing and sibling segregation',
                  'longitudinal pair evidence review'],
              wrong_controls_failed=len(controls),strong_baseline_failed_regimes=bad)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
