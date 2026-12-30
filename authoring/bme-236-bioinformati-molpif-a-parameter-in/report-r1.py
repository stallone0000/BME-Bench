"""Assemble the private Round 1 evidence from Docker receipts."""
from pathlib import Path
import json,hashlib,re
a=Path(__file__).resolve().parent
logs=a/'logs/r1'
task=a.parent.parent/'tasks'/a.name
contract=(task/'environment/CONTRACT.md').read_bytes()
digest=hashlib.sha256(contract).hexdigest()
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
runs=['dev2','dev3','fresh1','fresh2']
axes='XYBRF'
def read(run,name='results'):
    return json.loads((logs/run/(name+'.json')).read_text())
def wall(run):
    return int((logs/run/'wall_ms').read_text())/1000
def seed(run):
    return int((logs/run/'seed.txt').read_text())
def table_header(names):
    return '| '+' | '.join(names)+' |\n|'+'---|'*len(names)+'\n'
def row(*values):
    return '| '+' | '.join(str(x) for x in values)+' |\n'
def check(run,tag):
    return next(d for d in read(run)['cases'] if tag in d['id'])
caps={k:tuple(map(float,(p,g))) for k,p,g in re.findall(r'\| [A-Za-z ]+ ([XYBRF]) \| ([0-9.]+) \| ([0-9.]+) \|',contract.decode())}
assert set(caps)==set(axes)
for run in runs+controls:
    r=read(run)
    assert r['reward']==float(run in runs)==float((logs/run/'reward.txt').read_text())
    if run!='nop':
        s=r['summary']
        assert s['worker_ok']
        assert all(caps[k]==(s['pooled_limits'][k],s['group_limits'][k]) for k in axes),run
        assert check(run,'reversed_order')['passed']
        if run!='r0_winner':assert check(run,'valid_and_exact')['passed']
        if run!='standalone_bypass':assert check(run,'upstream_bfn')['passed']
assert all(read(controls[1])['families'][g]['fail_count']>0 for g in ['front','back','split','uniform'])
assert [(z['id']) for z in read(controls[3])['cases'] if not z['passed']]==['model_py_prefix_digest','upstream_bfn_and_reconstruct_path']
assert read('nop','audit_main')['error'].startswith('NotImplementedError')
assert read('replay')['reward']==1.
record=json.loads((a/'round0/harbor-winner.json').read_text())
for k in ['pooled','group_means','max_mass_abs_err','max_bonds_abs_err']:
    assert read('replay')['summary'][k]==record['summary'][k]
margins=[]
binding=[]
for x,y in zip(runs[::2],runs[1::2]):
    assert seed(x)==seed(y)==(632019 if x.startswith('dev') else int(digest[:8],16))
    for name in ['audit_main','audit_rev']:
        assert read(x,name)['output_sha256']==read(y,name)['output_sha256']
    for field in ['group_means','pooled','max_mass_abs_err','max_bonds_abs_err']:
        assert read(x)['summary'][field]==read(y)['summary'][field]
    s=read(x)['summary']
    for j,values in enumerate([s['pooled']]+list(s['group_means'].values())):
        for k in axes:
            margins.append(100*(1-values[k]/caps[k][int(j>0)]))
    for k in axes:
        # The two acceptance statistics for an axis are its pooled value
        # and the largest of the four group values.
        worst=max(v[k] for v in s['group_means'].values())
        binding.extend([100*(1-s['pooled'][k]/caps[k][0]),100*(1-worst/caps[k][1])])
assert len(margins)==50 and len(binding)==20
assert 15<=min(binding)<=max(binding)<=24,(min(binding),max(binding))
assert 15<=min(margins)<=max(margins)<=28,(min(margins),max(margins))
runtime=min(600/max(map(wall,runs)),500/max(read(r,'audit_main')['elapsed_sec'] for r in runs),60/max(read(r,'audit_rev')['elapsed_sec'] for r in runs))
assert runtime>=4
text=(a/'r1-notes.md').read_text()
text+='\n## Archived control and discrimination\n\n'
text+='The archived replay returned 1.0 with 63/63 checks. All 48 group values, four pooled values and both maximum posterior errors matched the original Harbor receipt exactly. The same three source files produced the following results on the hardened task. The other rows are separate Round 1 controls.\n\n'
text+=table_header(['Control','Reward','Passed','Wall s',*axes])
for run in controls:
    r=read(run)
    c=r['counts']
    text+=row(run,r['reward'],f"{c['pass']}/{c['total']}",wall(run),*[f"{r['summary']['pooled'][k]:.7g}" if 'pooled' in r['summary'] else '—' for k in axes])
d=check('r0_winner','valid_and_exact')['detail']
text+=f"""
The winner completed the main and reverse workers. It missed the probability tolerance on {d['posterior_failures']} of 3,072 cases and violated the bounded distance likelihood in {d['support_failures']}. Its maximum occupancy error was {d['max_mass_abs_err']:.6f} and maximum bond error was {d['max_bonds_abs_err']:.6f}. Its numerical loss values are diagnostic even where support failed.

The strong baseline passed the exact posterior, trajectory support, integration and replay gates. Failed axes by regime follow.

"""
text+=table_header(['Timing','Failed axes',*axes])
s=read(controls[1])['summary']
for name,vals in s['group_means'].items():
    text+=row(name,', '.join(k for k in axes if vals[k]>caps[k][1]),*[f'{vals[k]:.7f}' for k in axes])
text+="""
The structural baseline trades type and first-event accuracy for endpoint and graph accuracy. The standalone control passes all numerical checks and fails precisely the prefix and live dispatch gates. The unchanged starter raises NotImplementedError. See a-controls/README.md for installers and replay details.

## Determinism and resource checks

"""
text+=table_header(['Run','Seed','Reward','Wall s','Main s','Replay s','Main peak MiB','Main array SHA-256'])
for run in runs:
    main=read(run,'audit_main')
    rev=read(run,'audit_rev')
    text+=row(run,seed(run),read(run)['reward'],wall(run),round(main['elapsed_sec'],3),round(rev['elapsed_sec'],3),round(main['peak_rss_mib'],2),main['output_sha256'])
text+=f"""
All four runs passed 36/36 checks. The two main output digests match within each seed, as do the two replay digests. Every reversed-order audit had zero mismatches. Minimum runtime margin was {runtime:.2f}× across the 600 s total, 500 s main and 60 s replay clocks. Maximum occupancy and bond discrepancies were {max(read(x)['summary']['max_mass_abs_err'] for x in runs):.3g} and {max(read(x)['summary']['max_bonds_abs_err'] for x in runs):.3g}. Each case took at most {max(read(x,'audit_main')['max_case_bytes'] for x in runs)} serialized bytes.

## All 25 continuous ceilings

Each cell gives loss and percentage headroom, computed before display rounding as 100 × (1 − loss / limit). For each axis the two binding statistics are the pooled mean and the maximum of the four regime means. Their 20 margins across both suites range from {min(binding):.3f}% to {max(binding):.3f}%. Across both suites all 50 comparisons lie between {min(margins):.3f}% and {max(margins):.3f}%. Two individual margins exceed 24%, both for the fresh front-loaded group. They are 24.26% for coordinates and 26.23% for types. The back-loaded group sets those two worst-case checks at 18.47% and 20.75% respectively. No individual margin exceeds 28%. Probability, support, replay and integration checks are hard feasibility requirements.

"""
text+=table_header(['Run','Scope',*axes])
for j,label in enumerate(['Pooled limits','Regime limits']):text+=row('Both',label,*[f'{caps[k][j]:.5f}' for k in axes])
for run in runs[::2]:
    s=read(run)['summary']
    for j,(scope,vals) in enumerate([('pooled',s['pooled'])]+list(s['group_means'].items())):
        text+=row(run,scope,*[f'{vals[k]:.7f} ({100*(1-vals[k]/caps[k][int(j>0)]):.2f}%)' for k in axes])
text+=f"""
## Reproduction

Contract SHA-256 is `{digest}`. Run `bash run-r1.sh build`, `bash replay-r0.sh`, `bash verify-r1.sh {' '.join(controls+runs)}`, `python3 audit.py` and `python3 report-r1.py` here. The receipts live in logs/r1. The fresh run copies the test directory inside its container and changes only SEED. Use `docker rmi -f bmebench-a-{a.name}:r1 || true` after verification.
"""
(a/'A-REPORT.md').write_text(text)
status=json.loads((a/'round0/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,contract_sha256=digest,wrong_controls_failed=5,strong_baseline_failed_regimes=4,
              real_system_mechanisms=['masked endpoint interpolation','time-averaged distance restraints','irreversible competing contacts and noisy first-hit readout','fixed-scaffold trajectory compression under hard support and five dual ceilings'],
              rewards={x:read(x)['reward'] for x in controls+runs},seeds=[seed(x) for x in runs[::2]],
              all_headroom_pct=[min(margins),max(margins)],binding_headroom_pct=[min(binding),max(binding)],runtime_factor=runtime,deterministic=True,archived_replay=1.0)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
