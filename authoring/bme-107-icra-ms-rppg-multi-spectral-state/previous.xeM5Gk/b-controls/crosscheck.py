import json,sys,numpy as np
import reader,loader
sys.path.append('/tests')
from phantom import generate
model=reader.calibrated()
ref=json.load(open('/reference.json'))['cases']
for j,label in [(5,'specular'),(9,'visible_fade')]:
    for i in range(3):
        sample,q,g=generate(j,i)
        assert np.allclose(sample['shutter'].sum(2),1)
        assert np.array_equal(sample['video']==0,sample['sigma']==0)
        p=loader.restore(sample)
        h=reader.response_of(model,sample,p)
        v=reader.response_of(model,sample,q)
        rate=model.rate(p,h)
        def ratio(x,y):
            return np.sqrt(np.sum((x-y)**2)/np.sum(y**2))
        projection=np.eye(4)-.25
        err=rate-g
        score=[ratio(p,q),ratio(p[1:]-p[:-1],q[1:]-q[:-1]),ratio(p@projection,q@projection),1-np.corrcoef(h,v)[0,1],np.mean(abs(err)),np.mean(abs(err[15:]-err[:-15]))]
        actual=next(c['errors'] for c in ref if c['family']==label and c['name']=='clip'+str(i))
        np.testing.assert_allclose(score,actual,atol=1e-10,rtol=0)
        print(label,i,*score)
