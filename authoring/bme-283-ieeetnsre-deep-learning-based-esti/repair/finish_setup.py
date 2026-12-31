from pathlib import Path
import os,json,re,shutil,hashlib,secrets
r=Path(os.environ['t'])
data=json.load(open('results/balanced.json'))
d2=json.load(open('results/stress.json'))
names=list(data['pooled'])
pools,limits=json.load(open('limits.json'))
for key,vals in [('pooled',pools),('regime',limits)]:
    for d in [data,d2]:
        errors=[d['pooled'][m] if key=='pooled' else max(row[m] for row in d['regimes'].values()) for m in names]
        print(key,[round((1-x/y)*100,2) for x,y in zip(errors,vals)])
src=Path('balance/verify_bme283.py').read_text().replace('344 independent walks','288 independent walks').replace('return 72 if regime','return 44 if regime').replace('else 20\n','else 20\n')
for title,values in [('POOLED_LIMITS',pools),('REGIME_LIMITS',limits)]:
    src=re.sub(title+r' = \{[^}]*\}',title+' = {\n'+''.join(f'    "{m}": {x:.2f},\n' for m,x in zip(names,values))+'}',src)
Path('release/verify_bme283.py').write_text(src)
(r/'tests/verify_bme283.py').write_text(src)
c=Path('prebalance/locked-contract.md').read_text().splitlines()
i=0
for j,row in enumerate(c):
    if row.startswith('| ') and 'Trial value' not in row:
        c[j]=row.rsplit('|',3)[0]+f'| {pools[i]:.2f} | {limits[i]:.2f} |'
        i+=1
assert i==5
text=('\n'.join(c)+'\n').replace('Eleven regimes use 24 walks each and one mixed-exposure regime uses 72, for 336 accuracy walks in total.', 'Ten regimes use 20 walks each. Two populations with prolonged timing disturbances each use 44, for 288 accuracy walks in total.')
Path('locked-contract.md').write_text(text)
(r/'environment/CONTRACT.md').write_text(text)
with open('freeze.sha256','w') as out:
    for f in [r/'solution/repair.py',Path('locked-contract.md'),*sorted(Path('release').iterdir())]:
        print(hashlib.sha256(f.read_bytes()).hexdigest(),f,sep='  ',file=out)
for target,label in [('independent','fresh')]:
    seed=secrets.randbelow(900000000)+100000000
    Path(label+'.seed').write_text(str(seed)+'\n')
    print(seed)
    shutil.copytree('release',target,dirs_exist_ok=True)
    p=Path(target)/'sim_gait.py'
    p.write_text(p.read_text().replace('seed_base: int = 283000',f'seed_base: int = {seed}'))
