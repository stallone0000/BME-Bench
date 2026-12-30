from readlog import *
def room(g): return 100*(1-g['value']/g['limit'])
oracle=['dev1','dev2','unseen1','unseen2']
controls=['nop','standalone_bypass','decoupled_or_static','strong','winner','strongFresh','winnerFresh','b_strong']
runs={k:read(k if k in oracle else 'proof_'+k) for k in oracle+controls}
for k,d in runs.items():
    assert d['reward']==int(k in oracle) and d['counts']['total']==1988
    assert d['peak']<3*2**30
    if k not in controls[:2]:
        assert d['families']['panel']['pass']==1920 and d['families']['integration']['pass']==2
    if k.startswith(('strong','winner')):
        assert all(not x['pass'] for x in d['gates'] if x['name'] in ('Inheritance','Change'))
for k in oracle:
    assert runs[k]["cases"]==read("../concurrent/"+k)["cases"]
for prefix in ('dev','unseen'):
    assert runs[prefix+'1']['cases']==runs[prefix+'2']['cases']
head=[room(x) for k in oracle for x in runs[k]['gates']]
print(min(head),max(head))
assert 15<=min(head)<=max(head)<=24
wall=max(runs[k]['wall'] for k in oracle)
peak=max(runs[k]['peak'] for k in oracle)
rss=max(runs[k]['peak_kib'] for k in oracle)
assert wall<=120
import ast
seed=list(ast.literal_eval(Path("fresh.seed").read_text()))
txt=Path('intro.md').read_text()+f'''Fresh seeds {seed}. Across both suites headroom ranges from {min(head):.4f}% to {max(head):.4f}%. The slowest affinity-limited verification took {wall:.3f} s, giving {600/wall:.2f}× outer and {580/wall:.2f}× internal budget. The maximum container peak was {peak} bytes and the maximum worker peak was {rss} KiB.

## Runs

| Run (control logs use proof_ prefix) | Checks passed | Failed | Reward | Wall seconds | Container bytes |
|---|---:|---:|---:|---:|---:|
'''
for k,d in runs.items():
    c=d['counts']
    txt+=f"| {k} | {c['pass']} | {c['fail']} | {d['reward']} | {d['wall']:.3f} | {d['peak']} |\n"
txt+='''
The untouched starter stops at measure. The standalone estimator passes smoke but replaces the protected driver. The decoupled control smooths markers independently and scores repeats locally. Strong is a-controls/strong_competent_baseline. It retains joint sibling and phase inference, contrast, clone and offspring likelihoods and exact prior tract occupancy at each row. It drops temporal dependence between those occupancies. Winner is the digest-verified a-controls/r1_winner. Both complete the full interface and fail inheritance and change in all ten levels plus the pooled scope on both draws. The additional b_strong control uses the independent B modules unchanged. It models flanking comparisons and offspring linkage while approximating tract boundaries and shared repeat variables.

## Gate comparisons

| Level | Loss | Ceiling | Dev | Room | Fresh | Room | Strong dev | Strong fresh | Winner dev | Winner fresh | B strong dev |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
'''
for a,b,*ctl in zip(*(runs[k]['gates'] for k in ['dev1','unseen1','strong','strongFresh','winner','winnerFresh','b_strong'])):
    txt+=f"| {a['family']} | {a['name']} | {a['limit']:.5f} | {a['value']:.8f} | {room(a):.3f}% | {b['value']:.8f} | {room(b):.3f}% | "+' | '.join("%.8f"%x['value'] for x in ctl)+' |\n'
txt+='''
## Reproduction

From the authoring directory run `bash r3/reproduce.sh`. Raw receipts in r3/logs include loss values and individual check outcomes. The final public file manifest is PUBLIC-HANDOFF.md.
'''
Path('../A-REPORT.md').write_text(txt)
d=json.loads(Path('original/A-STATUS.json').read_text())
d.pop('r1_archive_reward')
default_wall=max(read("../concurrent/"+k)["wall"] for k in oracle)
d.update(default_placement_wall_seconds=[read("../concurrent/"+k)["wall"] for k in oracle],timing_cpu_set="5-9,15-19",status="ready_for_b",round=3,docker_oracle_runs=8,dev_seed=[834685,3142436251,871241],fresh_seed=seed,panels_per_suite=1920,gates_per_suite=66,
         strong_baseline_failed_regimes=10,minimum_margin_percent=min(head),maximum_margin_percent=max(head),
         affinity_slowest_wall_seconds=wall,slowest_wall_seconds=max(wall,default_wall),runtime_headroom_factor=580/max(wall,default_wall),oracle_peak_kib=rss,container_peak_bytes=peak,
         receipts='r3/logs',manifest='r3/freeze.sha256',wrong_controls_failed=6,r1_winner_fresh_reward=runs["winnerFresh"]["reward"],r1_before_repair_reward=read('before')['reward'])
Path('../A-STATUS.json').write_text(json.dumps(d,indent=2)+'\n')
