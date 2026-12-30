from pathlib import Path
import json, re

print('| Additional draw | Starting seed | Reward | Seconds | Pooled errors | Worst errors |')
print('|---|---:|---:|---:|---|---|')
for name,seed in [('blind',441930),('holdout2',628410),('unseen',580710)]:
    data=json.loads(Path(name,'results.json').read_text())
    rows=data['cases']
    reward=Path(name,'reward.txt').read_text().strip()
    seconds=re.search(r'total_seconds ([\d.]+)',Path(name,'run.log').read_text())[1]
    items=[]
    for kind in ['mean','worst']:
        items.append(', '.join('%.5f'%max(row['metrics'][axis] for row in rows if row['name']==kind)
                         for axis in ['conduction','recovery','timing','deflections']))
    print(f'| {name} | {seed} | {reward} | {seconds} | {items[0]} | {items[1]} |')
    assert data['counts']['pass']==46 and reward=='1.0'
    assert float(seconds)<150
