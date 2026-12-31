from compare import *
import hashlib
d=result('final-dev1')
v=result('validation1')
assert values(v)==values(result('validation2'))
assert values(d)==values(result('final-dev2'))
old=(here/'sequential-tests/verify.py').read_text()
new=(here.parents[2]/'tasks'/here.parent.name/'tests/verify.py').read_text()
def normalize(s):
    return (s[:s.index("            r_hard_fails = 0")] + s[s.index("                n_pred_bytes ="):]).replace('+0.35','+0.40')
assert normalize(old)==normalize(new)
print('Only batch preparation schedule and one comment differ.')
for name in ['bench-dev1','bench-val1','bench-dev2','bench-dev3','bench-val3','bench-dev4','bench-val4']:
    if not (here / name / 'results.json').exists():continue
    z=result(name)
    assert values(z)==values(v if 'val' in name else d)
    assert caps(z)==caps(d)
    print(name,hashlib.sha256(json.dumps(values(z),sort_keys=True).encode()).hexdigest())
