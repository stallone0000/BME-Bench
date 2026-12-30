import grade, json, sys
from pathlib import Path
# Exercise aggregation in isolation using exactly representable boundary comparisons.
grade.generate=lambda i:dict(floor=1., i=i)
grade.invoke=lambda *args:None
sys.argv=['grade.py','/tmp']
for x,y,expected in [(.90,1.,0),(.875,1.,1),(.75,1.001,0)]:
    grade.replay=lambda c,o:dict(minimum=1.,ratios=[x if c['i']<6 else y]+[.5]*3)
    grade.main()
    actual=float(Path('/logs/verifier/reward.txt').read_text())
    assert actual==expected
    print("PASS",x,y,expected)
