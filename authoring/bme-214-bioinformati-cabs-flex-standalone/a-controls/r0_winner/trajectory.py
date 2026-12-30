from typing import List, Optional
import numpy as np
import numpy.typing as npt
import utils


class Atom:
    chid = 'A'

    def __init__(self, index):
        self.index = index

    def fmt(self):
        return str(self.index)


class Atoms:
    def __init__(self, xyz):
        self.xyz = xyz
        self.atoms = [Atom(i) for i in range(len(xyz))]

    def __len__(self):
        return len(self.atoms)

    def to_numpy(self):
        return self.xyz


Header = int

class Trajectory:
    """
    Class holding compressed trajectory.
    """

    GRID: float = 0.61

    def __init__(
        self,
        template: Atoms,
        coordinates: npt.NDArray[np.float64],
        headers: List[Header],
        number_of_peptides: Optional[int] = None,
        weights: Optional[npt.NDArray[np.float64]] = None,
    ) -> None:
        self.template: Atoms = template
        self.coordinates: npt.NDArray[np.float64] = coordinates
        self.headers: List[Header] = headers
        self.rmsd_native: Optional[float] = None
        self.number_of_peptides: Optional[int] = number_of_peptides
        self.weights: Optional[npt.NDArray[np.float64]] = (
            np.array(weights) if weights is not None else None
        )

    def superimpose_to(self, reference, substructure=None):
        """Superimposes trajectory substructure from self.template on given reference.

        Arguments:
        reference -- structure template is to be superimposed on.
        substructure -- selection of atoms from self.template aligned with given reference.

        This method modifies trajectory in place.
        """

        if substructure:
            pieces = utils.ranges([self.template.atoms.index(a) for a in substructure])
        else:
            pieces = [(0, len(self.template))]

        target = reference.to_numpy()

        if self.weights is not None:
            query_weights = np.concatenate(
                [self.weights[slice(*piece)] for piece in pieces]
            )
            t_com = np.average(target, axis=0, weights=query_weights)

            for model in self.coordinates.reshape(-1, len(self.template), 3):
                query = np.concatenate([model[slice(*piece)] for piece in pieces])
                q_com = np.average(query, axis=0, weights=query_weights)
                rot = utils.kabsch(
                    target - t_com,
                    query - q_com,
                    weights=query_weights,
                    concentric=True,
                )
                np.copyto(model, np.dot(model - q_com, rot) + t_com)

    # EDIT BELOW
    def profiles(self, probabilities):
        """Return state means, mean excursions and displacement correlations."""
        n = len(self.template)
        frames = self.coordinates.reshape(-1, n, 3)
        means = (probabilities @ frames.reshape(len(frames), -1)).reshape(-1, n, 3)
        excursions = np.empty(means.shape[:2])
        correlations = np.empty((len(means), n, n))
        for state, (mean, weights) in enumerate(zip(means, probabilities)):
            displacement = frames - mean
            excursions[state] = weights @ np.linalg.norm(displacement, axis=2)
            scaled = displacement * np.sqrt(weights)[:, None, None]
            by_residue = scaled.transpose(1, 0, 2).reshape(n, -1)
            correlations[state] = by_residue @ by_residue.T
        return means, excursions, correlations
