from pathlib import Path
a=Path(__file__).resolve().parents[1]
p=a.parents[1]/'tasks'/a.name/'solution/refine.py'
s=(a/'r2/interim/solution/refine.py').read_text()
s=s.replace('    spectrum = None','''    # A large surgical void removes central constraints. Increase spatial
    # regularity there and use the preoperative core to localize the bed.
    radius = (len(cavity)*h.prod()*.75/np.pi)**(1/3)
    extent = np.clip((radius-11)/5, 0.,1.)
    spectrum = None''').replace('5.95,57','5.95+extent,57')
s=s.replace('    g = np.moveaxis','''            # Suppress positive, displaced ghost replicas in the same
            # coordinates as the readout dropout correction.
            residual = y-pred
            for plane in np.unique(planes):
                rows = planes==plane
                if rows.sum()<40 or np.median(residual[rows])<.033:
                    continue
                samples=indices[rows]
                best=None
                for shift in (-4,-3,3,4):
                    near=samples.copy()
                    near[:,1]=np.clip(near[:,1]+shift,0,shape[1]-1)
                    ref=post[(slice(None),*near.T)].T
                    factor=np.clip(np.sum(ref*residual[rows])/(np.sum(ref*ref)+1e-9),0,.18)
                    err=np.median(abs(residual[rows]-factor*ref))
                    if best is None or err<best[0]:
                        best=err,ref*factor
                if best[0]<.8*np.median(abs(residual[rows])):
                    y[rows]-=best[1]
            if extent>0:
                core = idx[(baseline==1)|(baseline==3)].mean(0)
                residual_map=transform(spectrum[:3],basis)
                bed = cavity.mean(0)
                shift = (initial+residual_map)[(slice(None),*np.rint(bed).astype(int))]
                updated = .6*bed + .4*(core-shift/h)
                centred = (idx-updated)*h
                new = .18*centred*np.exp(-np.sum(centred**2,-1,keepdims=True)/(2*18.5**2))
                old = .17*r*np.exp(-np.sum(r**2,-1,keepdims=True)/(2*18.**2))
                initial = initial + extent*np.moveaxis(new-old,-1,0)
    g = np.moveaxis''')
p.write_text(s)
