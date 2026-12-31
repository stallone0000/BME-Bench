from phantom import *
from frontend import detector
from utils_feature import review
for j in [0,9,11]:
    rng=np.random.default_rng(943+j)
    x,y,r,s,e,target=map(np.concatenate,zip(*(block(rng,PROFILES[j]) for _ in range(4))))
    h=detector().resolve(x,y)
    p=review(h)[:,0]
    a,b,c=h['contacts']
    adj=(b*a.conj()).real/(abs(a)**2+4)
    print(j,'ratio width amp adj far impulse p')
    for mask in [r, ~r, ~r&(p>.4),r&(p<.6)]:
        print(mask.sum(),np.round(np.percentile(np.column_stack((h['ratio'],h['width'],abs(a),adj,(c*a.conj()).real/(abs(a)**2+4),h['impulse'],p))[mask],[10,50,90],axis=0),3))
