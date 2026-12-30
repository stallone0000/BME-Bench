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
    def estimate(self):
        """Set self.recovery, self.skew and self.offset. Return focus, d and pick indices."""
        raise NotImplementedError

    def propagate(self, sample):
        """Set self.program. Return the baseline and train means in lead order."""
        raise NotImplementedError

    def select(self, maps):
        """Return an accessible node ID."""
        raise NotImplementedError
