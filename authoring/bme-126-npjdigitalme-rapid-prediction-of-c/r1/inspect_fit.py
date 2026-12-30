import numpy as np
from phantom import heart,REGIMES
from predict import Field,fit
from integral_transform import project
np.set_printoptions(precision=4)
for start,n in [(441930,18),(441930,21),(176150,27),(860320,8),(628410,22)]:
 c,(f,d,y,B,g,*_)=heart(list(REGIMES)[n//10],start+n,project)
 w=Field(c,B)
 _,a,b,*_=fit(w)
 print(start,n,'\nd',d,'\ng',g,'\nerr',b-g,'\nd err',a-d)
 for slow,gain in [(d,g),(a,b)]:
    t,J=w.observations(np.r_[slow**-.5,gain],f)
    J-=J.mean(1,keepdims=True)
    J=J.reshape(-1,12)
    print('uncertainty',np.sqrt(np.diag(np.linalg.inv(J.T@J)))[6:])
