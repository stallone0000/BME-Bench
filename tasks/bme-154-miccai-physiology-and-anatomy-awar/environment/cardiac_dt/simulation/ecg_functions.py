"""Volumetric tetrahedral pseudo-ECG forward operator and signal preprocessing utilities."""

import numpy as np


def zero_align_ecg(original_ecg):
    """Subtract the midpoint of the start (t=0) and end (t=T-1) isoelectric samples per lead."""
    return original_ecg - 0.5 * (original_ecg[:, 0:1] + original_ecg[:, -1:])


class PseudoEcgTetFromVM:
    """
    Tetrahedral volumetric dipole pseudo-ECG forward operator for 8 independent leads (I, II, V1-V6).

    NOTE: This starter preserves the legacy per-timestep tetrahedral loop and omits physical mV
    scaling and precordial electrode shift handling. Refer to CONTRACT.md (Part A) for exact
    specifications.
    """

    def __init__(
        self,
        electrode_positions,
        nodes_xyz,
        tetra,
        tetra_centre,
        mv_gain_scale=1.0,
        zero_align=True,
        verbose=False,
    ):
        self.electrode_positions = np.asarray(electrode_positions, dtype=np.float64)
        self.nodes_xyz = np.asarray(nodes_xyz, dtype=np.float64)
        self.tetra = np.asarray(tetra, dtype=np.int32)
        self.tetra_centre = np.asarray(tetra_centre, dtype=np.float64)
        self.mv_gain_scale = float(mv_gain_scale)
        self.zero_align = bool(zero_align)
        self.verbose = verbose
        self.nb_bsp = self.electrode_positions.shape[0]
        self.nb_leads = 8
        self._precompute_tetra_operators(self.nodes_xyz, self.tetra_centre, self.electrode_positions)

    def _precompute_tetra_operators(self, nodes_xyz, tetra_centre, electrode_positions):
        d = nodes_xyz[self.tetra[:, 3], :]
        a = nodes_xyz[self.tetra[:, 0], :] - d
        b = nodes_xyz[self.tetra[:, 1], :] - d
        c = nodes_xyz[self.tetra[:, 2], :] - d

        t_volumes = np.abs(np.einsum("ij,ij->i", a, np.cross(b, c)))
        t_volumes = t_volumes / np.sum(t_volumes)

        mg = np.stack((a, b, c), axis=-1)
        g_pseudo = np.zeros_like(mg)
        for i in range(mg.shape[0]):
            g_pseudo[i, :, :] = np.linalg.inv(mg[i, :, :])
        g_pseudo = np.moveaxis(g_pseudo, 1, 2)

        r = tetra_centre[None, :, :] - electrode_positions[:, None, :]
        r_inv3 = np.sum(r ** 2, axis=2) ** (-1.5)
        d_r = r * (r_inv3 * t_volumes[None, :])[:, :, None]

        self.dxyz = g_pseudo
        self.dr = d_r

    def calculate_ecg(self, lat, vm, elec_dz_cm=0.0, global_gain=1.0):
        """Compute 8-lead pseudo-ECG (I, II, V1-V6) from nodal transmembrane potential vm (N, T)."""
        nb_time_steps = vm.shape[1]
        bsp = np.zeros((self.nb_bsp, nb_time_steps), dtype=np.float64)
        ele_contrib = np.zeros((self.nb_bsp, self.tetra.shape[0]), dtype=np.float64)

        # Legacy per-timestep tetrahedral loop (starts at t=1 and ignores elec_dz_cm / mv_gain_scale)
        for time_step_i in range(1, nb_time_steps):
            b_m_vm = vm[self.tetra[:, 0:3], time_step_i] - vm[self.tetra[:, 3], time_step_i][:, np.newaxis]
            bd_vm = np.squeeze(np.matmul(self.dxyz, b_m_vm[:, :, np.newaxis]), axis=2)
            ele_contrib[:, :] = np.sum(self.dr * bd_vm[None, :, :], axis=2)
            bsp[:, time_step_i] = np.sum(ele_contrib, axis=1)

        simulated_ecg = np.zeros((self.nb_leads, nb_time_steps), dtype=np.float64)
        simulated_ecg[0, :] = bsp[0, :] - bsp[1, :]
        simulated_ecg[1, :] = bsp[2, :] - bsp[1, :]
        wct = np.mean(bsp[0:3, :], axis=0)
        simulated_ecg[2:8, :] = bsp[4:10, :] - wct[None, :]

        if self.zero_align:
            simulated_ecg = zero_align_ecg(simulated_ecg)
        return simulated_ecg
