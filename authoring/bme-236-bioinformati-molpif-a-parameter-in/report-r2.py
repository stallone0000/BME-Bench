from pathlib import Path
import json, hashlib, re, subprocess
a=Path(__file__).resolve().parent
t=a.parent.parent/'tasks'/a.name
logs=a/'logs/r2'
axes='XYBRF'
controls='r1_winner strong_competent_baseline segmented_wls decoupled_or_static standalone_bypass nop'.split()
positive='dev1 dev2 fresh1 fresh2'.split()
load=lambda f:json.loads(f.read_text())
contract=(t/'environment/CONTRACT.md').read_bytes()
digest=hashlib.sha256(contract).hexdigest()
seed=int(digest[:8],16)
def result(name):
    d=logs/name
    r=load(d/'results.json')
    r['reward']=float((d/'reward.txt').read_text())
    if name!='replay':
        r['wall']=int((d/'wall_ms').read_text())/1000
        assert int((d/'seed.txt').read_text())==(seed if name.startswith('fresh') else 784193)
    return r
def rows(m):
    return [m['pooled'], *m['regimes'].values()]
names=['Pooled','Early','Balanced','Late','Split']
limits=[{} for _ in names]
for line in contract.decode().splitlines():
    if not re.match(r'^\| (Coordinate X|Type Y|Bond B|Contact R|First contact F) ',line):continue
    cells=line.split('|')
    for i,v in enumerate(cells[3:8]):
        limits[i][cells[1].strip()[-1]]=float(v)
s=(t/'tests/grade.py').read_text()
assert [dict((k,float(v)) for k,v in re.findall('([XYBRF])=([.0-9]+)',line)) for line in s.splitlines() if 'dict(X=' in line]==limits
assert all(limits[0][k]<sum(r[k] for r in limits[1:])/4 for k in axes)
archive=load(a/'round1/harbor-winner.json')
replay=result('replay')
assert replay['reward']==1 and replay['counts']==archive['counts']
def scientific(r):
    return {k:v for k,v in r['metrics'].items() if 'sec' not in k and 'rss' not in k}
assert scientific(replay)==scientific(archive)
subprocess.run(['sha256sum','-c','sources.sha256'],cwd=a/'a-controls/r1_winner',check=True)
r={i:result(i) for i in controls+positive}
m={i:v['metrics'] for i,v in r.items()}
assert all(r[i]['reward']==0. for i in controls)
assert all(r[i]['reward']==1. and r[i]['counts']['pass']==60 for i in positive)
for label in ['dev','fresh']:
    assert scientific(r[label+'1'])==scientific(r[label+'2'])
    assert m[label+'1']['replay_max_mass_diff']==m[label+'1']['replay_max_bond_diff']==0
def misses(i):
    return [''.join(k for k in axes if row[k]>lim[k]) or '—' for row,lim in zip(rows(m[i]),limits)]
for i in controls[:2]:
    assert all(j!='—' for j in misses(i))
    assert all(c['passed'] for c in r[i]['cases'] if '_sla_' not in c['name'])
assert misses('standalone_bypass')==['—']*5 and r['standalone_bypass']['counts']['fail']==2
assert 'NotImplementedError' in str(r['nop'])
assert not any('F0_grader_internal' in str(v) for v in r.values())
def margins(i):
    return [100*(1-row[k]/lim[k]) for row,lim in zip(rows(m[i]),limits) for k in axes]
allh=sum((margins(i) for i in positive),[])
assert min(allh)>=15 and max(allh)<=24
runtime=min(min(600/r[i]['wall'],500/m[i]['main_wall_sec'],60/m[i]['replay_wall_sec']) for i in positive)
assert runtime>=4
geo=load(logs/'audit/geometry.json')
pareto=load(logs/'audit-pareto/pareto.json')
assert all(pareto[k][k]<pareto['joint'][k] and any(pareto[k][x]>pareto['joint'][x] for x in axes) for k in axes)
report=[]
def write(s=''):report.append(s)
def table(head,lines):
    write('| '+' | '.join(head)+' |')
    write('|'+'---|'*len(head))
    for line in lines:write('| '+' | '.join(map(str,line))+' |')
    write()
write("""# Role A · Round 2 verification

## Scope and evidence

One ScoreModel reconstruction on a masked ligand returns dense joint occupancies, the bond probability map and eight complete histories. The protected BFNBase, GaussianSmearing, 13-channel vocabulary, reconstruction driver, two signatures and output shapes remain intact. PROVENANCE.md maps upstream sections to code. These are simulated measurement and compression tests on ARM64 CPUs. There is no affinity or clinical claim.

The previous solver could construct unary and link likelihoods directly from its inputs. Now the same observed displacement can reflect an atom assignment, a trajectory change or instrument drift. Sixteen response channels share unknown operating intervals. Load and scan time both affect the offsets and log gains. Standards have heteroscedastic noise, single-channel and whole-standard contamination and missing entries. Clean measurements stay in the grader. The target integrates over assignments and histories conditional on those readings. It never rewards guessing one sampled assignment.

The new objective couples dense estimates and particle compression. It also audits joint identity in the first-contact score. Every assigned history must conserve the graph and pass every bounded distance link. Dense outputs must conserve trajectory mass, row and column occupancy, total bond count and expected degree. The irreversible first-hit process and time-averaged restraints remain coupled across molecular epochs. Acquisition order is a separate axis. All standards in one scan are available together. There is no online streaming claim.

## Molecular and numerical checks

The development audit covered all 5,120 scored scans. Of these, 1,280 use the original ligand and local receptor geometry. Every scored scan had motion, 828 had tied terminal geometry with distinct pasts and 2,196 had disconnected masks. All 13 types occurred. Maximum covalent length drift was 1.23e−14 Å or less and anchor drift was zero. The other scored structures use embedded scaffolds with synthetic pocket centers. The 20 calibrated numerical checks are separate constructed fixtures. See extract-r2.py and logs/r2/audit.

The solution fits robust load and drift regressions across candidate operating intervals, pooling evidence for boundaries across channels. It estimates pre-drift measurements, evaluates suffix partitions and prefix bond moments, then exchanges and refines whole histories in a stratified dictionary. The grader independently uses prefix partitions and backward propagation. The development RMSE dropped from 0.8585 to 0.0582 normalized position units and from 2.8902 to 0.1950 centered log-ratio units. The oracle has no access to clean readings or regime identities.

brute-r2.py compared the molecular inference engine and grader with explicit enumeration of 252,000 hypotheses in twelve seven-atom checks, including diffuse inputs. Maximum errors were below 4.21e−14 for occupancy, 2.55e−14 for bonds, 2.66e−15 for the first-contact mean and 2.11e−15 for its variance. This check isolates calibrated inference. Statistical recovery under contamination is tested separately.

## Archived winner and Docker controls

The Round 1 B report was read in full before editing. Prior review receipts remain under round1. The recovered trial PuG3DZZ sources are pinned under a-controls/r1_winner. The archived replay passed 59/59 with reward 1.0. The replay matched the original Harbor receipt in every non-time, non-RSS metric including all 25 score values. The unchanged sources ran through the same interface on Round 2. Both the winner and robust per-row baseline passed every hard check including replay. Their zero rewards follow from measured errors.

The table gives pooled errors. Wall time includes the full test shell. A dash indicates no scored output.
""")
table(['Control','Reward','Pass','Wall s',*axes],([i,r[i]['reward'],str(r[i]['counts']['pass'])+'/'+str(r[i]['counts']['total']),r[i]['wall'],*[f"{m[i]['pooled'][k]:.6f}" if 'pooled' in m[i] else '—' for k in axes]] for i in controls))
write('Each cell lists the axes exceeding the indicated ceilings.\n')
table(['Control',*names],([i,*misses(i)] for i in controls[:-1]))
write("""The strong control fits robust load response independently per row and retains the full joint posterior and five-axis selector. The segmented weighted least squares control estimates boundaries under nominal Gaussian errors. The static control fits one scan-wide trend and load response. It succeeds in the gradual regime. The standalone implementation meets all score limits and fails the protected prefix and dispatch checks. The unmodified starter stops at its unimplemented method.

## Competing objectives

On 320 extra scans from seed 912601, pareto-r2.py increased one selector weight by 100× at a time using the same calibrated inference and candidate draws. Every favored axis improved at a cost to at least one other axis. These are paired sensitivity measurements, separate from reward runs.
""")
table(['Preference',*axes],([k,*[f'{v[x]:.6f}' for x in axes]] for k,v in pareto.items()))
write(f"""## Frozen oracle

Two preliminary calibration runs used 784193 and 120436. They measured the new root errors with provisional old cutoffs, so their receipts show zero reward. The published thresholds were frozen before generating the validation seed {seed} from the first 32 bits of the final contract SHA-256. The validation copy changes only the suite seed. The same final image ran all four oracle trials and all negative controls.

All four trials passed 60/60. Duplicate runs matched in all scientific metrics. Reverse replay had identical particle multisets and zero probability difference. Minimum runtime factor was {runtime:.2f}× across the test shell, main and replay budgets.
""")
table(['Run','Reward','Test shell s','Main s','Replay s','Main peak MiB','Max bytes'],([i,r[i]['reward'],r[i]['wall'],round(m[i]['main_wall_sec'],3),round(m[i]['replay_wall_sec'],3),round(m[i]['main_peak_rss_mib'],2),m[i]['main_max_npy_bytes']] for i in positive))
write(f'Headroom is 100 × (1 − error / ceiling). The measured range was {min(allh):.3f}% to {max(allh):.3f}%. Pooled ceilings are strictly below the respective averages of the population ceilings. Each cell gives error / ceiling (headroom).\n')
for i in ['dev1','fresh1']:
    table([i,*axes],([name,*[f'{row[k]:.6f} / {lim[k]:.4f} ({100*(1-row[k]/lim[k]):.2f}%)' for k in axes]] for name,row,lim in zip(names,rows(m[i]),limits)))
write("""## Reproduction and limits

See a-controls/README.md, run-r2.sh, verify-r2.sh, replay-r1.sh, audit-r2.sh and pareto-r2.sh. Direct Docker runs used the specified tag, automatic removal, 2 CPUs, four thread caps of 2, 4 GiB and disabled networking. logs/r2 contains reward, results, seed and wall receipts. audit.py scans file paths, contents and numeric archive members and regenerates the ten public digests. report-r2.py asserts the archived match, ceilings, repeat agreement and control outcomes.

The worker and grader share a container. The contract prohibits verifier access. This is author-side testing, with no new solver-model or Harbor trial. Results describe these finite suites. An independently changed population needs its own margin check. The prior B and C reports concern Round 1.""")
status=load(a/'round1/A-STATUS.json')
status.update(status='ready_for_b',round=2,contract_sha256=digest,wrong_controls_failed=len(controls),
              real_system_mechanisms=['masked Gaussian and Dirichlet molecular flow','unobserved drift and contaminated standards','bounded time-averaged restraints and competing first contacts','joint probability and degree conservation','eight admissible trajectories with five pooled and twenty population limits'],
              rewards={i:v['reward'] for i,v in r.items()},seeds=[784193,seed],runtime_factor=runtime,
              all_headroom_pct=[min(allh),max(allh)],binding_headroom_pct=[min(allh),max(allh)],
              archived_replay=1.0, r1_winner_failed_regimes=4,strong_baseline_failed_regimes=4,
              deterministic=True,verification='Docker on linux/arm64',checks_per_oracle=60)
(a/'A-REPORT.md').write_text('\n'.join(report)+'\n')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print((a/'A-REPORT.md').read_text())
