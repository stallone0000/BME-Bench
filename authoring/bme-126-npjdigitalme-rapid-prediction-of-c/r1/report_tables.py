import json,re
from pathlib import Path

def load(name):
    root = Path(name)
    data = json.loads((root/'results.json').read_text())
    log = (root/'run.log').read_text()
    seconds = float(re.search('total_seconds ([0-9.]+)',log)[1])
    peak = int(re.search('peak_bytes ([0-9]+)',log)[1])
    return data['counts'],data['cases'],seconds,peak,(root/'reward.txt').read_text().strip()

labels=['devFinal','dev2','freshFinal','fresh2']
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
print('| Docker run | Reward | Pass / total | Verifier s | Peak bytes |')
print('|---|---:|---:|---:|---:|')
for name in labels+controls:
    c,rows,seconds,peak,reward = load(name)
    print(f"| {name} | {reward} | {c['pass']} / {c['total']} | {seconds:.3f} | {peak} |")
print()
print('The slowest of the four oracle verifications had %.2f× time headroom. The slowest worker had %.2f×.'%(600/max(load(label)[2] for label in labels),540/max(load(label)[1][0]['seconds'] for label in labels)))
print()
print('| Error | Scope | Limit | Dev | Fresh |')
print('|---|---|---:|---:|---:|')
for kind,caps in [('mean',[.98,.132,.48,3.4]),('worst',[2.4,.245,.61,4.9]),('gain',[1.43])]:
    for axis,cap in zip(['gain'] if kind=='gain' else ['conduction','recovery','timing','deflections'],caps):
        vals=[]
        for name in ['devFinal','freshFinal']:
            rows = load(name)[1]
            x = rows[-1]['gain'] if kind=='gain' else max(r['metrics'][axis] for r in rows if r['name']==kind)
            vals.append(f'{x:.6f} ({100*(1-x/cap):.2f}%)')
        print('|',axis,'|','mean' if kind=='gain' else kind,'|',cap,'|',vals[0],'|',vals[1],'|')
