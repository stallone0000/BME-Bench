"""One small interface example. No quality evaluation."""
from relation import RelationExtractor
from reader import materialize
from rewards import compute_reward

s = dict(text='left atrial size and right atrial size.',
         reference='left atrial size and right atrial size.',
         roots=[[2,2,'MEAS'], [6,6,'MEAS']],
         gold=[[0,1,'ANAT','Modify',0],[4,5,'ANAT','Modify',1]],
         ports=['site','site'], optional=[False,False])
s['groups'] = [[[a,b,tag,kind,target,[.2,.4,0.],[.3,.2,.1]]]
               for a,b,tag,kind,target in s['gold']]
case = dict(sentences=[s,s],initial=[0.,0.,0.],links=[[[0.]*3 for _ in range(3)]])
case.update(history=[],ledger=[[0,0,0,0] for _ in range(16)],service=[2,2],
            bridge=[[0.]*3 for _ in range(3)],pressure=[0.]*3,escalation=[0.]*3)
case.update(callbacks=[[0,0] for _ in range(16)],quota=1,recheck=[0.]*3,
            excess=[0.]*3,penalty=[0.]*3)
rows = RelationExtractor().decode(case)
assert isinstance(rows,list) and len(rows)==16
for row in rows:
    assert len(row)==2
    for choices in row:
        assert isinstance(choices,list) and len(choices)==2
        counts = compute_reward(materialize(s,choices),materialize(s),'audit')
        assert isinstance(counts,list) and len(counts)==3 and all(type(c)==int for c in counts)
print('Interface OK')
