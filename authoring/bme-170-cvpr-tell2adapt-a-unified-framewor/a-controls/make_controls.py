from pathlib import Path
root=Path(__file__).resolve().parents[3]
task=Path(__file__).resolve().parents[1].name
arch=root/'easy-pool'/(task+'__round-0')
old=(arch/'solution/extension.inc').read_text()
solution=(root/'tasks'/task/'solution/extension.inc').read_text()
balance='\n\ndef _balance'+solution.split('def _balance')[1]
winner=Path('r0_winner/component.py').read_text().split('    # === CINE EXTENSION ===\n')[1]
prefix,fn=winner.split('    def delineate',1)
adapt='''    def delineate(self, image, labels, confidence, centers, spacing, dt):
        # Remove calibrated slice interference, fit each periodic cine and
        # suppress the high spatial frequency across the three planes.
        t=len(self.depth)
        stack=image.reshape(3,t,*image.shape[1:])
        clean=np.einsum('tij,jthw->ithw',np.linalg.inv(self.mixing),stack)
        clean=np.clip(clean,0,255)
        fit=np.stack([self._single(im,labels[q],confidence[q],centers[q],spacing,dt)
                      for im,q in zip(clean,[slice(k*t,(k+1)*t) for k in range(3)])])
        # Preserve first-harmonic translations and static taper. Pool the
        # bending residual more heavily in low-contrast sectors.
        a=np.arange(72)*np.pi/36
        uv=np.stack([np.sin(a),np.cos(a)],1)
        bend=fit[1]-.5*(fit[0]+fit[2])
        origin=((bend.mean(1)@uv)@uv.T/36)[:,None]
        dc=(bend-origin).mean((0,2),keepdims=True)
        noise=bend-origin-dc
        def signal(s):
            r=fit[s]
            def sample(radius):
                pts=centers[s*t:(s+1)*t,:,None]+uv.T*radius[:,None]
                return np.stack([ndimage.map_coordinates(im,p,order=1) for im,p in zip(clean[s],pts)])
            wall=sample(r.mean(1))
            contrast=np.stack([sample(r[:,0]-4)-wall,sample(r[:,1]+4)-wall],1)
            return np.clip(ndimage.gaussian_filter(contrast,(.8,0,2),mode='wrap')/60,.1,1.)
        uncertainty=np.stack([1/signal(s)**2 for s in range(3)])
        coeff=np.array([-.5,1.,-.5])[:,None,None,None]
        den=(coeff**2*uncertainty).sum(0)
        fit-=.83*coeff*uncertainty*noise/den
        return _balance(fit.reshape(-1,2,72),self.depth)

'''
Path('strong_competent_baseline.inc').write_text(prefix+adapt+'    def _single'+fn+balance)
Path('decoupled_or_static.inc').write_text(prefix+adapt.split('        # Preserve')[0]+'''        return _balance(fit.reshape(-1,2,72),self.depth)

    def _single'''+old.split('    def delineate')[1]+balance)
Path('standalone_bypass.py').write_text('''import numpy as np
from scipy import ndimage

def reconstruct(image, labels, confidence, spacing, dt, mixing, depth):
    centers=[]
    for lab, prob in zip(labels,confidence):
        ids,n=ndimage.label(lab==1,np.ones((3,3)))
        cost=[abs(prob[0][ids==j].mean()-.982) for j in range(1,n+1)]
        centers.append(ndimage.center_of_mass(ids==1+np.argmin(cost)))
    centers=np.asarray(centers)
    model=Estimator()
    model.depth,model.mixing=depth,mixing
    return centers,model.delineate(image, labels, confidence, centers, spacing, dt)

class Estimator:
    def delineate'''+solution.split('    def delineate')[1]+'''
if __name__=="__main__":
    from smoke import image, labels, confidence
    c,r=reconstruct(*(np.concatenate([v]*3) for v in (image,labels,confidence)),
                    1.5,.08,np.repeat(np.eye(3)[None],10,axis=0),np.full(10,8.))
    print("standalone",c.shape,r.shape,np.isfinite(r).all())
''')
