"""High-level cardiac digital twin forward simulation wrappers."""

import numpy as np

from cardiac_dt.simulation.cellular_models import get_shared_ms_dictionary
from cardiac_dt.simulation.ecg_functions import PseudoEcgTetFromVM
from cardiac_dt.simulation.electrophysiology_functions import ElectrophysiologyAPDmap
from cardiac_dt.simulation.geometry_functions import EikonalGeometry_withScar
from cardiac_dt.simulation.propagation_models import EikonalDjikstraTet_withScar
from cardiac_dt.simulation.utils import NOMINAL_EP_PARAMS


class SimulateEP:
    def __init__(self, electrophysiology_model, verbose=False):
        self.electrophysiology_model = electrophysiology_model
        self.verbose = verbose

    def simulate_particle(self, param_dict):
        return self.electrophysiology_model.simulate_electrophysiology(param_dict)


class SimulateECG(SimulateEP):
    def __init__(self, ecg_model, electrophysiology_model, verbose=False):
        super().__init__(electrophysiology_model=electrophysiology_model, verbose=verbose)
        self.ecg_model = ecg_model

    def simulate_particle(self, param_dict):
        lat, apd, vm = self.electrophysiology_model.simulate_electrophysiology(param_dict)
        elec_dz_cm = float(param_dict.get("elec_dz_cm", 0.0))
        global_gain = float(param_dict.get("global_gain", 1.0))
        ecg = self.ecg_model.calculate_ecg(lat=lat, vm=vm, elec_dz_cm=elec_dz_cm, global_gain=global_gain)
        return lat, apd, vm, ecg


def resolve_forward_params(params_dict=None):
    """Expand compact EP parameters (cv_scale, apd_max, ...) into full physical speed/APD dictionary."""
    p = dict(NOMINAL_EP_PARAMS)
    if params_dict:
        p.update(params_dict)
    cv_scale = float(p.get("cv_scale", 1.0))
    if "cv_scale" in (params_dict or {}):
        p["fibre_speed"] = NOMINAL_EP_PARAMS["fibre_speed"] * cv_scale
        p["sheet_speed"] = NOMINAL_EP_PARAMS["sheet_speed"] * cv_scale
        p["normal_speed"] = NOMINAL_EP_PARAMS["normal_speed"] * cv_scale
        p["endo_dense_speed"] = NOMINAL_EP_PARAMS["endo_dense_speed"] * cv_scale
        p["endo_sparse_speed"] = NOMINAL_EP_PARAMS["endo_sparse_speed"] * cv_scale
        p["purkinje_speed"] = NOMINAL_EP_PARAMS["purkinje_speed"] * cv_scale
    return p


def forward_simulate(mesh_dict, scar_mask, params_dict=None, mv_gain_scale=1.0, cycle_length=480):
    """
    Execute the complete forward cardiac digital twin pipeline:
      EikonalGeometry_withScar -> EikonalDjikstraTet_withScar -> ElectrophysiologyAPDmap -> PseudoEcgTetFromVM
    """
    p = resolve_forward_params(params_dict)
    ms_dict = get_shared_ms_dictionary(apd_min=100, apd_max=450, cycle_length=cycle_length)
    geom = EikonalGeometry_withScar(mesh_dict)
    geom.set_scar_mask(scar_mask)

    prop = EikonalDjikstraTet_withScar(
        geometry=geom,
        scar_scale=float(p["scar_cv_scale"]),
        border_zone_scale=float(p["bz_cv_scale"]),
    )
    ep = ElectrophysiologyAPDmap(
        cellular_model=ms_dict,
        propagation_model=prop,
        apd_bz_nz_ratio=float(p["apd_bz_ratio"]),
        scar_vm_scale=float(p["scar_vm_scale"]),
        cycle_length=cycle_length,
    )
    ecg_model = PseudoEcgTetFromVM(
        electrode_positions=geom.get_electrode_xyz(),
        nodes_xyz=geom.get_node_xyz(),
        tetra=geom.get_tetra(),
        tetra_centre=geom.get_tetra_centre(),
        mv_gain_scale=float(mv_gain_scale),
        zero_align=True,
    )
    sim = SimulateECG(ecg_model=ecg_model, electrophysiology_model=ep)
    return sim.simulate_particle(p)
