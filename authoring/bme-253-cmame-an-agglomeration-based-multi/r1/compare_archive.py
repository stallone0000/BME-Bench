import json
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[2]
original=next(root.glob('synth/harbor-jobs/bme-sol-bme-253-cmame-an-agglome-r0-a1-1798699917/*/verifier/results.json'))
old=json.loads(original.read_text())
hashes=(here/'archive.log').read_text().splitlines()[:2]
assert hashes==(here/'r0_winner.log').read_text().splitlines()[:2]
replay=json.loads((here/'archive.log').read_text().split('\n',2)[-1])
assert replay['counts']==old['counts'] and replay['reward']==old['reward']==1
def losses(d):
    return {c['id']:c['metrics'] for c in d['cases'] if c['id'].startswith('F8_') or c['id'].startswith('R')}
a,b=map(losses,[old,replay])
assert len(a)==len(b)==17 and a.keys()==b.keys(),list(a)
diff=max(abs(v-b[key][axis]) for key,d in a.items() for axis,v in d.items())
assert diff<1e-12,diff
msg=f"""
The archived grader accepted the reconstructed winner on {replay['counts']['pass']}/{replay['counts']['total']} checks with reward 1.0. Across the twelve archived regime metric records and five pooled records, the largest absolute numerical discrepancy from the original trial was {diff:.3g}. See `r1/compare_archive.py` for the comparison. The new task returned 0.0 on those same source files.
"""
print(msg)
(here/'archive_summary.md').write_text(msg)
