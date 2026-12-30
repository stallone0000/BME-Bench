from pathlib import Path
from hashlib import sha256
import secrets
root=Path(__file__).resolve().parents[1]
task=root.parents[1]/'tasks'/root.name
s=(root/'dev/first_gate/tests/verify.py').read_text()
c=(root/'dev/first_gate/CONTRACT.md').read_text()
a=s.index('LIMITS = {')
b=s.index('CEIL_POOLED',a)
limits={
    'pooled': (.690,.485,.478,.389,.308,.349),
    'standard': (.701,.497,.498,.410,.314,.358),
    'dropout': (.749,.535,.510,.428,.336,.381),
    'restricted': (.695,.476,.483,.392,.298,.329),
    'low_scatter': (.697,.492,.476,.381,.312,.346)
}
s=s[:a]+'LIMITS = {\n'+''.join(f'    "{key}": dict(zip(METRICS, {values})),\n' for key,values in limits.items())+'}\n'+s[b:]
s=s.replace('        else:\n            limits = LIMITS["standard"]','        elif data["scatter"] <= .33:\n            limits = LIMITS["low_scatter"]\n        else:\n            limits = LIMITS["standard"]')
rows=c[c.index('|Error|'):c.index('Every regime')].strip().splitlines()[2:]
c=c[:c.index('|Error|')]+'''|Error|Definition within a regime|Pooled maximum|Standard|Dropout|Restricted|Low scatter|
|---|---|---:|---:|---:|---:|---:|
'''+''.join('|'.join(row.split('|')[:3])+'|'+''.join(f'{values[i]:.3f}|' for values in limits.values())+'\n' for i,row in enumerate(rows))+'\n'+c[c.index('Every regime'):]
c=c.replace('Use **Standard** in all other cases.', 'Among the remaining regimes use **Low scatter** if `scatter` ≤ 0.33 and **Standard** otherwise.')
(task/'environment/CONTRACT.md').write_text(c)
(task/'tests/verify.py').write_text(s)
print(sha256(s.encode()).hexdigest())
seed=secrets.randbits(48)
print(seed)
(root/'fresh/verify.py').write_text(s.replace('DRAW_SEED = 818231',f'DRAW_SEED = {seed}'))
