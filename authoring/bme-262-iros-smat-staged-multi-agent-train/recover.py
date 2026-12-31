"""Recover the exact final source from two read-only terminal listings."""
import sys,json,re
from pathlib import Path
a=Path(__file__).resolve().parent
root=a.parents[1]
base=root/'easy-pool'/(a.name+'__round-0')
trial=root/'synth/harbor-jobs/bme-sol-bme-262-iros-smat-staged-r0-a1-1798697801/bme-262-iros-smat-staged-multi-a__tvafRh3'
assert float((trial/'verifier/reward.txt').read_text())==1.
items={i['id']:i['aggregated_output'] for line in (trial/'agent/codex.txt').open()
       if (i:=json.loads(line).get('item',{})).get('status')=='completed' and 'aggregated_output' in i}
prefix=(base/'environment/exo_policy.py').read_bytes().split(b'# Compensation extension')[0]
listing=items['item_48']
source=prefix+listing[listing.index('# Compensation extension'):].encode()
tail=items['item_54'].split('  hips.txt\n')[1].encode()
overlap=b''.join(tail.splitlines(True)[:-4])
assert source.endswith(overlap)
source+=tail[len(overlap):]
assert len(source)==int(re.search(r'([0-9]+) Dec .* exo_policy.py',listing)[1])==19836
(a/'a-controls/r0_winner/exo_policy.py').write_bytes(source)
