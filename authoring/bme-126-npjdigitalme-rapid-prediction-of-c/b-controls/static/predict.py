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
        c=self.case
        d=np.ones(6)
        t=self.travel(d,c['foci'])[:,c['contacts']]
        residual=t-c['picks'][:,0,1]
        self.focus=c['foci'][np.abs(residual).sum(1).argmin()]
        return self.focus,d,np.ones(c['picks'].shape[:2],int)
