from pathlib import Path
a=Path(__file__).parent
e=a/'evidence'
def data(f):
    return [list(map(float,l.split()[1:])) for l in f.read_text().splitlines()[:13]]
for nm,seed in [('dev',826143),('unseen',39157817),('holdout',17021951)]:
    z=data(e/'six'/(nm+'1.txt'))
    more=data(e/('extra%d.txt'%seed))
    if len(more)<13:print(len(more));continue
    whole=[[.6*r+.4*q for r,q in zip(p,s)] for p,s in zip(z,more)]
    print(nm,'mean',whole[-1],'worst',list(map(max,zip(*whole))))
