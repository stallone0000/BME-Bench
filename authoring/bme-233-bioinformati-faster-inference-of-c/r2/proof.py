from pathlib import Path
import json,sys,hashlib
trial=Path(sys.argv[1])
p=Path('r2')
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    return json.loads(path.read_bytes())
def numeric(q):
    for c in q['cases']:
        if c['name']=='resource_memory_and_threads':
            for k in ['elapsed_sec','peak_rss_mib']:
                del c['details'][k]
    return q
original=read(trial/'verifier/results.json')
archived=read(p/'archive.json')
assert numeric(archived)==numeric(original)
assert float((trial/'verifier/reward.txt').read_text())==1.
assert 'reward=1.0' in (p/'archive.log').read_text()
assert archived['counts']=={'total':27,'pass':27,'fail':0}
r2=read(p/'r1_winner.json')
assert 'reward=0.0' in (p/'r1_winner.log').read_text()
w=[c['details'] for c in r2['cases'] if c['family'].startswith('panel')]
assert len(w)==12
proof=dict(trial_dir=str(trial),rewards=[1.,1.,0.],matching_all_nonresource_results=True,
    archived_counts=archived['counts'],hardened_counts=r2['counts'],
    sha256={str(f):digest(f) for f in [trial/'agent/codex.txt',*list((trial/'agent/sessions').rglob("*.jsonl")),trial/'verifier/results.json',*sorted(Path('a-controls/r1_winner').glob('*.py')),p/'archive.json',p/'r1_winner.json']},
    max_exact_response_error=max(d[k] for d in w for k in ['err_T','err_F','err_P','err_Q']),
    max_survival_error=max(d['cons_max'] for d in w),
    min_split_error=min(d['split_max'] for d in w),max_split_error=max(d['split_max'] for d in w),
    split_failures=sum(d['split_max']>2e-8 for d in w),
    replay_failures=sum(any(a>b for a,b in zip(d['axis_scores'],d['ceiling'])) for d in w))
assert proof['split_failures']==12 and proof['replay_failures']>0
(p/'winner-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
