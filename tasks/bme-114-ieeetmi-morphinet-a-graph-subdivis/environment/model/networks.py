"""Local deformation on the first refined mesh."""
import numpy as np
from model.geometry import LocalMeshWarper


class CineWarper(LocalMeshWarper):
    def forward(self, xyz, faces, labels, phase, quality, basis, period):
        # Starter interprets only the principal branch of each component.
        return (phase * period * (quality > 0)) @ basis
