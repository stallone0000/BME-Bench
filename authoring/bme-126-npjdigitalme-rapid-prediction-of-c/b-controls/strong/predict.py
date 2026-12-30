"""Single-subject inference on a ventricular point cloud."""
import torch
import numpy as np
from integral_transform import edge_features


class Sample(dict):
    def clone(self):
        return Sample({key: value.clone() for key, value in self.items()})


class ModelInference:
    def __init__(self, case):
        self.case = case
        self.coeff = edge_features(case["xyz"], case["edges"], case["moment"],
                                   case["fractions"])
        self.sample = Sample(input_geom=torch.from_numpy(case["xyz"]),
                             a=torch.zeros((len(case["xyz"]), 2), dtype=torch.float64))

    def set_Diso(self, sample, Diso):
        sample = sample.clone()
        sample['regions'] = torch.as_tensor(Diso, dtype=torch.float64)
        sample['a'][..., 1] = torch.from_numpy(self.case['fractions']) @ sample['regions']
        return sample

    def set_pacingsite(self, sample, plocs):
        sample = sample.clone()
        locs = torch.as_tensor(
            plocs,
            dtype=sample['input_geom'].dtype,
            device=sample['input_geom'].device)

        num_plocs = locs.shape[0]

        dists = torch.cdist(sample['input_geom'], locs)
        closest_indices = []
        for i in range(num_plocs):
            closest_idx = torch.argmin(dists[:, i])
            closest_indices.append(closest_idx)

        sample['a'][..., 0] = 0.
        for idx in closest_indices:
            sample['a'][idx, ..., 0] = 1.
        self.ploc_bool_exact = sample['a'][..., 0].clone()

        return sample

    def predict(self, Diso, plocs):
        sample = self.set_Diso(self.sample, Diso)
        sample = self.set_pacingsite(sample, plocs)
        self.output = self.propagate(sample)
        return self.output

    def run(self):
        focus, d, picks = self.estimate()
        d = np.asarray(d, dtype=np.float64)
        ids = np.r_[focus, self.case["leads"]]
        maps = self.predict(d, self.case["xyz"][ids])
        lead = self.select(maps)
        return dict(focus=focus, d=d, maps=maps, lead=lead, picks=picks, coeff=self.coeff)

    # EDIT BELOW
    def travel(self,d,ids):
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
        n=len(self.case['xyz'])
        g=csr_matrix((self.coeff@(d**-.5),self.case['edges'].T),shape=(n,n))
        return 6+dijkstra(g+g.T,indices=ids)

    def propagate(self,sample):
        c=self.case
        m=self.travel(sample['regions'].numpy(),np.r_[self.focus,c['leads']])
        m[1:]=np.minimum(m[0],m[1:]+c['delay'][:,None])
        return m

    def select(self,maps):
        return self.case['leads'][maps[1:].max(1).argmin()]
    def estimate(self):
        import itertools
        from scipy.optimize import least_squares
        c=self.case
        p=c['picks']
        obs=p.mean(2)
        def times(d,ids):
            return self.travel(d,ids)[:,c['contacts']].T
        def fit(fun,d,scale,steps):
            return least_squares(fun,d,loss='soft_l1',f_scale=scale,bounds=(.1,2.),max_nfev=steps).x
        def initial(d):
            delta=obs[:,1:]-times(d,c['probes'])
            return np.r_[(delta-delta.mean()).ravel(),delta[:,1]-delta[:,0]]
        d=fit(initial,np.ones(6),6,20)
        # Robust paired calibration by annealing the closest rank difference.
        def paired(d):
            e=p[:,1:]-times(d,c['probes'])[:,:,None]
            return np.min(abs(e[:,0,:,None]-e[:,1,None,:]),axis=(1,2))
        for scale in (2,.8):
            d=fit(paired,d,scale,14)
        combos=np.array(list(itertools.product(range(-1,3),repeat=3)))
        mask=combos>=0
        size=mask.sum(1)
        def assign(t):
            e=p-t[:,:,None]
            v=e[:,np.arange(3),combos]*mask
            shift=v.sum(2)/(size+.008)
            loss=(((v-shift[:,:,None])*mask)**2).sum(2)+.008*shift**2+2.8*(3-size)
            return combos[loss.argmin(1)],loss.min(1)
        for stage in range(2):
            probe=times(d,c['probes'])
            focus_times=times(d,c['foci'])
            delta=obs[:,0,None]-focus_times-((obs[:,1:]-probe).mean(1))[:,None]
            best=np.argsort(abs(delta).sum(0))[:12]
            j=min(best,key=lambda k:assign(np.column_stack((focus_times[:,k],probe)))[1].sum())
            self.focus=c['foci'][j]
            sites=np.r_[self.focus,c['probes']]
            for _ in range(4):
                z,_=assign(times(d,sites))
                keep=z>=0
                values=np.take_along_axis(p,z[:,:,None],axis=2)[:,:,0]
                def residual(q):
                    diff=(values-times(q,sites))*keep
                    common=diff.sum(1)/(keep.sum(1)+.008)
                    return np.r_[(diff-common[:,None])[keep],.09*common]
                d=fit(residual,d,.65,8)
        return self.focus,d,assign(times(d,sites))[0]
