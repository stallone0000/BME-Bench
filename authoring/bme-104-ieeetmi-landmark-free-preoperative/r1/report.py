from margins import *
from pathlib import Path
import hashlib,subprocess,statistics
a = here.parent
validation_seed=int((here/'unseen.seed').read_text())
oracle=['release-dev','release-repeat','release-validation','release-validation-repeat']
controls=['release-winner','release-strong_competent_baseline','release-decoupled_or_static','release-standalone_bypass','release-nop','release-no_transfer']
records={name:read(name) for name in oracle+controls}
dev,repeat,val,second=(records[name] for name in oracle)
assert dev['cases']==repeat['cases'] and val['cases']==second['cases']
assert dev['cases']!=val['cases']
for name in oracle:
    j=records[name]
    assert j['counts']=={'pass':123,'total':123,'fail':0} and j['reward']==1 and j['committed']==90
    assert f"SEED = {validation_seed if 'validation' in name else 582916}\n" in (here/f'{name}.log').read_text()
for name in controls:
    j=records[name]
    assert j['reward']==0
    if name not in controls[3:5]:
        assert j['committed']==90 and j['counts']['total']==123
def failures(j):
    return sum(not c['pass'] for c in j['cases'] if c['name'].endswith('/mean'))
winner,strong,static,bypass,nop,transfer=(records[name] for name in controls)
assert failures(strong)>=4 and failures(winner)==6
assert all(c['pass'] for c in winner['cases'] if c['name'].count('/')==2)
assert all(j['cases']==read("history/"+k)['cases'] for j,k in [(dev,'dev'),(winner,'r0_winner'),(strong,'strong_competent_baseline')])
assert (here/'release-audit.log').read_text().count('passed 90 frames')==2
margins=[value for j in (dev,val) for row in headroom(j) for value in row]
wall=max(records[name]['elapsed'] for name in oracle)
worker=max(records[name]['worker_sec'] for name in oracle)
speed=min(480/worker,600/wall)
assert speed>=4 and min(margins)>=15 and max(margins)<=24,(speed,min(margins),max(margins))
subprocess.run(['sha256sum','--check',here/'freeze.sha256'],check=True,cwd=task)
buf=[]
def add(s=''):
    buf.append(s)
add(f"""# Role A · Round 1 registration verification

**Ready for Role B.** The recovered winner went from 1.0 to 0.0. The upgraded baseline failed {failures(strong)} of six regime means. Four complete reference runs scored 1.0 with identical per-seed case records. All 36 measured margins were between {min(margins):.2f}% and {max(margins):.2f}%. The slowest run retained {speed:.2f}× runtime headroom.

## Change in clinical task

Each patient undergoes two observed force probes, two retraction views and a partial unloading view. Six compact modes respond to a two-axis measured force through one patient-specific compliance matrix. The first two loads span both directions. The retractor hides all responsive triangles for the remaining epochs. At those times a single image cannot determine the bed response. Earlier submitted coefficients drive the fixed per-mode relaxation state, including at unloading. Sensor bias varies across each image and changes from view to view. Each answer remains 1,630 float64 numbers. The original winner needs no compatibility wrapper.

The verifier sends one acquisition at a time through a socket to a worker running as UID 65534. It receives a complete immutable packet before sending the next one. No future files are staged. A separate trusted replay recomputes both stages and the history from the packets. Fixed-file integrity, support, pose conditioning, finite values, rotation and motion bounds, edge ratios, normals, depth, rendered occupancy and the signed volume ratio of every centroid tetrahedron are mandatory. Geometry violations fail immediately at the affected epoch. Every accuracy metric must pass the 90-epoch pooled mean, all six 15-epoch regime means and all 18 five-epoch patient means. A single epoch can exceed an accuracy mean ceiling. The hard geometry barriers always apply.

Repeating the documented CPU and float64 adaptations of the pinned upstream camera, matching, SVD, rotation, attention and warp code reproduced the shipped operator module byte for byte. See PROVENANCE.md and r1/integrity.log. The two-probe phantom and electronics model extend the scale and invisible-tissue problems identified in Section VI. The reference fits descriptor blends, estimates a rigid placement of the deformed organ, reweights vertex nominations, then refines pose, range calibration, tissue modes and residual phases at projected first hits. It carries the inferred load response through occlusion and compensates committed relaxation. The 0.055 mm per-axis wave is present in actual rendered geometry and descriptors. The decoder can only emit the supplied physical modes. No constant penalty is added to a score.

## Recovery and tests

The original Harbor trial stored edit history without a source snapshot. r1/extract.py and replay-edits.sh recover the persistent edits on the archived stubs. r1/winner.py verifies all three recovered files and compares the 57 Round 0 case records with the native archive, including every floating metric. All matched. The preserved solver is under a-controls/r0_winner. The private final runs below use r1/trial.sh, the ARM64 imaging image, two CPUs, 4 GiB, offline networking and disposable containers. Times include solution installation and verification inside the container. A dash indicates a check that was never reached. Logs and JSON files share the run names below.

| Run | Reward | Checks passed | Commits | Regime means failed | Worker s | Total s | Sampled peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for name,j in records.items():
    fail=failures(j) if j.get('committed')==90 else '—'
    seconds = f"{j['worker_sec']:.3f}" if 'worker_sec' in j else '—'
    peak = f"{j['peak_bytes']/2**20:.1f}" if 'peak_bytes' in j else '—'
    add(f"| {name} | {j['reward']:.1f} | {j['counts']['pass']}/{j['counts']['total']} | {j.get('committed',0)} | {fail} | {seconds} | {j['elapsed']:.3f} | {peak} |")
add("""
The winner passed all 90 per-epoch geometry checks. Its pooled material error rose to 1.480 mm, and all six regime means failed. The strong control uses robust initial correspondences, triangle interpolation, entropy reweighting, joint dense range and descriptor refinement, four sensor coefficients, committed memory and the two-load transfer model. It treats the unresolved displacement as measurement noise and estimates only the physical response basis. The static control estimates a robust similarity with zero instantaneous coefficients. The standalone IRLS program replaces the adapter and fails the digest check. The starter fails on the missing matching method. The additional ablation keeps the full reference fit and uses a minimum-norm unobserved command with no probe transfer. Its failure isolates the need for history. It matches both probe errors exactly, then at first occlusion the mean bed error changes from 0.0703 mm with transfer to 1.2171 mm without it. Independent aggregation of the epoch logs is in r1/release-rescore.log.

| Pooled error | Reference | Winner | Strong | Static | No transfer |
|---|---:|---:|---:|---:|---:|""")
for axis in axes:
    def show(j):
        v=next(c['value'] for c in j['cases'] if c['name']=='pooled/'+axis)
        return 'invalid' if v is None else f'{v:.7f}'
    add('| '+axis+' | '+' | '.join(show(j) for j in (dev,winner,strong,static,transfer))+' |')
add(f"""
## Calibration and validation

Development seed 582916 and additional calibration suites were used during authoring. Seed 254623392 passed the preliminary verifier but had 14.61% pooled increment headroom. It is classified as calibration. The pooled increment limit changed from 0.108 to 0.110 mm. A writable copy of each received packet also removed a tensor warning in trusted replay. On the next batch, seed 4016128510 passed with margins of 24.80% on worst-regime initial placement, 14.56% on worst-regime increment and 14.63% on worst-patient material. It is also calibration. Their ceilings moved from 2.135 to 2.090 mm, 0.115 to 0.116 mm and 0.126 to 0.127 mm respectively. These adjustments left the reference implementation, patient generator, metric formulas and calibration rewards unchanged. Seed 2212635639 passed but had 25.93% headroom on worst-patient initial placement, so that limit was reduced from 2.400 to 2.335 mm. It is retained as calibration as well. All 18 ceilings were frozen before drawing the new random validation seed {validation_seed}. The validation launcher changes only the seed constant in an ephemeral copy of tests. Each batch independently generates 18 anatomies, 90 frames and 123 checks. Repeat comparisons exclude timings and memory.

Headroom is 100 × (1 − error / ceiling). Regime and patient rows report the largest mean on each axis independently. Strain is percent and the other errors are mm.

| Scope | Error | Ceiling | Dev | Dev margin | Validation | Validation margin |
|---|---|---:|---:|---:|---:|---:|""")
for i,scope in enumerate(('Pooled','Regime','Patient')):
    for k,axis in enumerate(axes):
        add(f'| {scope} | {axis} | {limits[i][k]:.3f} | {maxima(dev)[i][k]:.8f} | {headroom(dev)[i][k]:.2f}% | {maxima(val)[i][k]:.8f} | {headroom(val)[i][k]:.2f}% |')
add(f"""
The slowest worker took {worker:.3f} s of 480 s and the longest end-to-end check took {wall:.3f} s of 600 s. r1/release-audit.log covers all 180 frames, probe invertibility, coefficient recovery, retracted support, signal bounds, camera interpolation, residual phases, signed volumes, exact-geometry metric checks and rejection of invalid replay states. Across the two release batches, the minimum number of jointly clean samples was 345, the minimum metric anchor was 6.927 mm and the minimum normalized singular value was 0.01192. Reference volume ratios ranged from 0.612 to 1.474. Sampling memory at 40 ms intervals can miss brief spikes. This benchmark uses phantoms, with no clinical safety or generalization claim. The socket protocol enforces acquisition order. Arbitrary hostile Python and reproducibility across other library versions are outside this empirical verification.

## Reproduction

From the benchmark root build the environment with the tag `bmebench-a-{a.name}:r1`. Use `bash authoring/{a.name}/r1/trial.sh oracle check` for development, append `{validation_seed}` for validation, or replace oracle with a directory name from a-controls. Run labels determine output filenames. The private r1/reproduce.sh wrapper repeats the build, audits, controls, margin checks and cleanup in a fresh output directory. Preliminary evidence is under r1/history. One redundant Docker launch on a superseded build was stopped before scoring and is excluded from the results. The private manifest r1/freeze.sha256 covers the task. PUBLIC-HANDOFF.md lists all ten public digests. The earlier B and C reports describe Round 0. Independent Round 1 review is pending.
""")
(a/'A-REPORT.md').write_text('\n'.join(buf))
status=dict(status='ready_for_b',round=1,task_id=a.name,subdomain='T03_MIC',stack='imaging-gpu',gpu_required=False,
    repo_url='https://github.com/junzastar/self-p2ir',commit_sha='60d6c1b30d57148e6bc0c97fd1fab0f68cc0f079',
    real_system_mechanisms=['dual-softmax and weighted rigid registration','calibrated first-hit geometry','causal viscoelastic gated flow','load-dependent occluded tissue','signed tetrahedral volume barriers'],
    oracle_reward=1.0,oracle_runs=4,oracle_verify_sec=wall,oracle_worker_sec=worker,runtime_headroom=speed,
    development_seed=582916,validation_seed=validation_seed,deterministic_repeats=True,
    headroom_percent=[min(margins),max(margins)],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=failures(strong),
    r0_winner_reward=0.0,r0_recovery_exact_cases=57,hidden_regimes=6,total_hidden_cases=123,
    observability_frames_verified=180,independent_oracle_verified=False,manifest='r1/freeze.sha256')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
