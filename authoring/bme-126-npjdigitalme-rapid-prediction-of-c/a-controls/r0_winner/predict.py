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
        """Return a focus ID, regional conductivities and pick indices."""
        from activation_fit import infer

        focus, conductivity, picks = infer(self.case, self.coeff)
        self.focus = focus
        return focus, conductivity, picks

    def propagate(self, sample):
        """Return baseline and all lead-specific maps in request order."""
        from activation_fit import Wall

        leads = self.case["leads"]
        if hasattr(self, "focus"):
            focus = self.focus
        else:
            active = sample["a"][:, 0].numpy().astype(bool)
            focus = self.case["foci"][active[self.case["foci"]]][0]
        sources = np.r_[focus, leads]
        slowness = 1 / np.sqrt(sample["regions"].numpy())
        arrivals = 6 + Wall(self.case, self.coeff).distances(slowness, sources)
        arrivals[1:] += self.case["delay"][:, None]
        arrivals[1:] = np.minimum(arrivals[0], arrivals[1:])
        return arrivals

    def select(self, maps):
        """Return an accessible node ID."""
        return int(self.case["leads"][np.argmin(maps[1:].max(axis=1))])
