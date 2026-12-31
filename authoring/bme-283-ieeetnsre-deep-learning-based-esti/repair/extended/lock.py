from pathlib import Path
import os,re
root=Path(os.environ["t"])
pooled=[.33,1.38,1.60,4.05,.52]
caps=[.55,1.80,2.40,5.25,.60]
names=['clock','bilateral','total','transfer','loading_rate']
v=Path('release/verify_bme283.py')
s=Path('calibration/verify_bme283.py').read_text()
for title,vals in [('POOLED_LIMITS',pooled),('REGIME_LIMITS',caps)]:
    s=re.sub(title+r' = \{[^}]*\}', title+' = {\n'+''.join(f'    "{n}": {x:.2f},\n' for n,x in zip(names,vals))+'}', s)
s=s.replace('TRIALS_PER_REGIME = 36','''# Oversample combined exposure for a stable worst-regime estimate.
def trial_count(regime):
    return 96 if regime == "R12_combined_adversarial" else 36

''').replace('96 if regime == sim_gait.REGIMES[-1] else TRIALS_PER_REGIME','trial_count(regime)').replace('2 * ((len(sim_gait.REGIMES)-1) * TRIALS_PER_REGIME + 96)','2 * sum(map(trial_count, sim_gait.REGIMES))').replace('    t_walk_start =','    digest = hashlib.sha256()\n    t_walk_start =').replace('            trial_scores.append','            digest.update(times.astype("<f8").tobytes())\n            digest.update(P.astype("<f8").tobytes())\n            trial_scores.append').replace('        "pooled": pooled,','        "output_sha256": digest.hexdigest(),\n        "pooled": pooled,')
v.write_text(s)
contract=root/'environment/CONTRACT.md'
s=contract.read_text().splitlines()
i=0
for k,row in enumerate(s):
    if row.startswith('| ') and row.split('|')[1].strip().split()[0] in ['Clock','Bilateral','Total','Transfer','Loading']:
        s[k]=row.rsplit('|',3)[0]+f'| {pooled[i]:.2f} | {caps[i]:.2f} |'
        i+=1
assert i==5
text='\n'.join(s)+'\n'
text=text.replace('Each of 12 regimes averages its twelve independent trial values per column. Pooled values average the 12 regime means.', 'Each regime averages independent trial values per column. Eleven regimes use 36 walks each and one mixed-exposure regime uses 96, for 492 accuracy walks in total. Pooled values give each of the 12 regime means equal weight regardless of walk count. The every-regime test uses the maximum of those 12 means separately for each error. Ties have no effect.')
Path('locked-contract.md').write_text(text)
