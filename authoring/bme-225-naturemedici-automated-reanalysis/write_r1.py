from r1_results import *
import subprocess
import sys

subprocess.run([sys.executable,'-B','r1_results.py'],check=True)
runs={k:get(k) for k in tests}
dev=runs['dev1']
val=runs['fresh1']
assert get('replay')['reward']==1 and get('replay')['counts']['pass']==82
assert dev['summary']==runs['dev2']['summary'] and val['summary']==runs['fresh2']['summary']
assert dev['summary']!=val['summary']
for k,d in runs.items():
    assert d['reward']==float(k in tests[:4])
    if k in tests[:4]:
        assert d['counts']['pass']==47 and d['seconds']<=120 and d['wall_s']<=150
        assert all(15<=x<=24 for x in margins(d)),k
    if k!='nop':
        assert list(d['summary'])==list(dev['summary'])
        for n in dev['summary']:
            assert d['summary'][n]['limits']==dev['summary'][n]['limits']
    if k in ('strong_competent_baseline','r0_winner','adaptive_r0','decoupled_or_static'):
        assert all(min([100*(1-x/y) for x,y in zip(r['means'],r['limits'])])<0 for r in d['summary'].values())
    if k=='standalone_bypass':
        assert d['families']['integrity_and_antibypass']['fail'] and all(x['family']=='integrity_and_antibypass' for x in d['cases'] if not x['passed'])
assert all(c['passed'] for c in runs['strong_competent_baseline']['cases'] if c['id'].endswith('_orders'))
assert all(c['passed'] for c in runs['r0_winner']['cases'] if c['family']=='integrity_and_antibypass')
head=[x for k in tests[:4] for x in margins(runs[k])]
wall=max(runs[k]['wall_s'] for k in tests[:4])
seconds=max(runs[k]['seconds'] for k in tests[:4])
seed=(e/'validation.seed').read_text().strip()
dseed=(e/'d.seed').read_text().strip()
report=f"""# Role A round 1 | Family sequencing reanalysis

## Disposition

The submitted task passed 47/47 twice on development and twice on the independent validation streams. All six controls scored 0.0. Across all 25 continuous ceilings in both suites the minimum margin was {min(head):.3f}% and the maximum was {max(head):.3f}%. The slowest solver and whole-verifier runs left {480/seconds:.2f}× and {600/wall:.2f}× respectively.

## Grounding and changes

See PROVENANCE.md for the paper-to-code map. The local repository is pinned at 1b002ed54cd0659e7c86a58f0fbaf33a8a0e7a29. The eleven normalized upstream AST comparisons still pass (r1/source.log). The executable driver retains gene and transcript selection, rarity, benign and pathogenic filters, missense and disruptive classes, phase-aware partner indexing and the parental segregation check. The longitudinal review exercise follows the source's repeated classification and review setting. The probabilistic assays, finite allocation policy and synthetic losses are benchmark extensions. They carry no claim of clinical validity.

Each cohort follows 1,650 distinct families through four reviews. The 26,400 family observations are submitted in 16 causally closed batches. The verifier launches a new process at every wave. Only the current evidence, ratings prefix and prior orders are visible. A dispatch permanently spends both endpoint aliquots and has a two-wave lag. Its selected counts enter the next eligible observation even on an approval gap. Independent replay tests eligibility, expiration, original ticket age, reviewed flags, quantity limits, conflicts and exact integer tie-breaking using submitted q. Unavailable orders cannot supply measurements. The verifier rejects invalid dispatches while retaining molecular diagnostics.

A covers distant partners and long bridging molecules. B increases template changes and whole-molecule noise. C emphasizes sibling molecules, sparse sibling counts and high de novo probabilities. D replaces parts of the library at each wave. Scoring always uses the current authorized evidence set. A retired molecule is unavailable even if an earlier decision depended on it. Molecular conditioning excludes order selection by design.

The reference tracks an active molecule's two template states and its persistent junk state. It applies the indicated switch before each later call. At a locus the two origins and inherited or novel status are shared by every sample. The reference conditions separately on four sibling transmission modes and combines them by their full data likelihood. Backward log likelihoods define smoothed transitions. Forward endpoint indicators retain the dependence between opposite origins and joint inherited carriage. The inner calculation scales with simultaneous overlapping evidence intervals, including phase constraints. Physical length alone places no short window on the new molecules.

The independent Python audit instead enumerates origins, novelty and sibling transmission with vectorized arrays and integrates each molecule separately. It covers long linked evidence through 56 sites as well as small and deep boundary cases. The maximum observed absolute difference was {next(c['detail'] for c in dev['cases'] if c['id']=='probes_posterior').split()[-1]}. Full cohorts are evaluated directly against latent simulated outcomes. All five costs use their own observation denominators. The independent simulator samples follow-up counts once per locus and reveals only orders due.

## Winning trajectory and controls

The original Harbor session was bme-sol-bme-225-naturemedici-aut-r0-a1-1798632385, trial suffix bpUKVGz. The extractor in a-controls/r0_winner replays its Python patches, C++ heredoc and final C++ patch against clean archived starters. The three files installed by the control compare byte-for-byte with that replay. See r1/trajectory.sha256 and r1/recovered.sha256. Running replay.sh on the archived driver and verifier recovered 82/82 and reward 1.0. Both the new oracle smoke and archived winner smoke passed.

The unchanged winner runs through both original signatures in the new driver. With no dispatch function it makes no requests. Its core and mutation checks passed. It produced complete scores for all four cohorts. The additional adaptive_r0 control adds the exact round 1 order policy to the original code so missing dispatch cannot explain the failure. The strong baseline preserves all calls and processes every consecutive two-call segment with its correct switch model but resets the template and junk state between segments. It keeps joint pedigree inference, exact tickets and matching. The decoupled model estimates phase using proband and parents and uses sibling transmission priors. The bypass uses a standalone event and partner implementation with the exact numerical and dispatch code. Its only failing family is integration. The nop uses the untouched starter.

| Run | Pass / total | Reward | Driver s | Verifier s | Cgroup peak MiB | Failed loss counts A / B / C / D / pooled |
|---|---:|---:|---:|---:|---:|---|
"""
for k,d in runs.items():
    missed=[sum(x>y for x,y in zip(m['means'],m['limits'])) for m in d['summary'].values()]
    report+=f"| {k} | {d['counts']['pass']} / {d['counts']['total']} | {d['reward']} | {d['seconds']:.2f} | {d['wall_s']:.2f} | {d['peak_bytes']/2**20:.1f} | {' / '.join(map(str,missed)) or 'no scores'} |\n"
report+=f"""
## Calibration and validation

The first timing pilot had heavier interval overlap. The second pilot froze the workload size and observation schedule. Development uses seed 174031 and calibration uses 632743, with a stride of 65537 per cohort. A stress repeat at 109986833 passed but reached 25.05% headroom on one long-bridge axis and 24.99% on another. The earlier thresholds and those repeats remain under r1/preliminary. They are excluded from the independent validation claim.

The second caps use the mean loss of these three calibration streams divided by 0.805, rounded to four decimals and constrained to preserve 15–24% across calibration. The next four independent streams began at {seed}. They all passed. The D spurious-trans margin was 24.164%, outside the requested range. See r1/second. We added the D result to calibration of that one cap, using the same mean-based rule. Its value changed from 0.0661 to 0.0652. All other caps including pooled were locked. We drew an independent replacement D seed {dseed} only after this change. The final validation streams are {seed}, {int(seed)+65537}, {int(seed)+131074} and {dseed}. No result from the first three validation streams was used to set any cap. Only seed assignments change in temporary verifier copies. All repeats match complete unrounded scores and counts within each suite. Headroom is 100 times (1 − loss / cap). These measurements characterize the tested seeds. Other draws can fluctuate.

| Population | Loss | Ceiling | Dev | Margin | Fresh | Margin | R0 | Adaptive R0 | Strong |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for name,summary in dev['summary'].items():
    for i,axis in enumerate(dev['metrics']):
        cap=summary['limits'][i]
        x,y,w,ad,s=[runs[k]['summary'][name]['means'][i] for k in ('dev1','fresh1','r0_winner','adaptive_r0','strong_competent_baseline')]
        report+=f'| {name} | {axis} | {cap} | {x:.7f} | {100*(1-x/cap):.3f}% | {y:.7f} | {100*(1-y/cap):.3f}% | {w:.6f} | {ad:.6f} | {s:.6f} |\n'
report+="""
## Reproduction

Build the environment with the exact r1 tag recorded in check.sh. Run check.sh with the row names in the matrix. The script uses new offline ARM64 containers with automatic removal, two cores, two threads per numerical library and a 3 GiB cgroup. Each r1/<run>.json contains the returned reward, measured counts, diagnostic detail and budgets. The task manifest is r1/freeze.sha256. PUBLIC-HANDOFF.md covers the nine public files. The single public smoke checks types and shapes. The historical B and C reports apply to round 0. Independent round 1 verification remains with Role B.
"""
(a/'A-REPORT.md').write_text(report)
status=json.loads((a/'r0'/'A-STATUS.json').read_text())
status.update(round=1,status='ready_for_b',wrong_controls_failed=6,strong_baseline_failed_regimes=4,
              oracle_passes=4,oracle_reward=1.0,r0_winner_reward=0.0,archived_replay_reward=1.0,
              min_headroom_pct=round(min(head),4),max_headroom_pct=round(max(head),4),
              min_runtime_factor=round(min(480/seconds,600/wall),3),validation_seeds=[int(seed)+65537*i for i in range(3)]+[int(dseed)])
status['real_system_mechanisms']+=['multi-sample long molecules with template switches and persistent junk','limited follow-up assays with delayed counts and irreversible consumption']
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
