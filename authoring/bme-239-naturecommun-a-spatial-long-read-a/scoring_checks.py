from pathlib import Path
import sys,math
p=Path(__file__).resolve().parents[2]/'tasks'/Path(__file__).resolve().parent.name
sys.path.insert(0,str(p/'tests'))
from verify import assess
# Family with a tie, singleton in same gene and one in a separate gene.
x=[(0,[(0,10),(15,20)]),(0,[(0,10),(15,20)]),(0,[(0,9)]),(1,[(0,9)])]
b='A'*14
a='A'*9
c='C'*9
d='G'*9
y=[(0,b,a),(0,b,a),(0,b,c),(1,b,a)]
def score(pred):
    return assess(x,y,[b],pred)
right=[[0,(b,a),[0,1]],[2,(b,c),[2]],[3,(b,a),[3]]]
assert score(right)==[0]*5
assert score([])==[1,1,1,0,1]
split=[[0,(b,a),[0]],[1,(b,d),[1]]]+right[1:]
assert score(split)==[0,.25,.25,1/3,0]
merge=[[0,(b,a),[0,1,2]],right[-1]]
assert all(math.isclose(x,y) for x,y in zip(score(merge),[0,.25,1/3,0,1/3]))
for bad in [[1,(b,a),[0,1]],[0,(b,c),[0,3]],[0,(b,a),[0,0]],[0,(b,'T'*9),[0]],[0,('C'*14,a),[0]],[-1,(b,a),[-1]],[0,(b,a),[]]]:
    try: score([bad])
    except AssertionError: continue
    raise ValueError(bad)
print('analytic scoring and malformed output checks passed')
