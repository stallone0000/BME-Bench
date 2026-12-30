"""Ventricular coordinate constants, lead definitions, and numerical utilities."""

import numpy as np

NAN_VALUE = -2147483648

# Anatomical ventricular coordinate names and bounds
VC_AB_CUT_NAME = "ab_cut"
VC_APRT_NAME = "aprt"
VC_RT_NAME = "rt"
VC_RVLV_NAME = "rvlv"
VC_TM_NAME = "tm"
VC_TV_NAME = "tv"

LV_DENSE_AB_CUT_THRESHOLD = 0.40
ENDO_FAST_MAX_AB_CUT_THRESHOLD = 0.88

# Standard 8 non-redundant clinical ECG leads and 10 body-surface electrode order
ELECTRODE_NAMES = ["LA", "RA", "LL", "RL", "V1", "V2", "V3", "V4", "V5", "V6"]
UNIQUE_LEAD_NAMES = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
PRECORDIAL_LEAD_NAMES = ["V1", "V2", "V3", "V4", "V5", "V6"]

# Nominal physiological conduction velocities (cm/ms) and cellular APD parameters (ms)
NOMINAL_EP_PARAMS = {
    "fibre_speed": 0.065,
    "sheet_speed": 0.051,
    "normal_speed": 0.048,
    "endo_dense_speed": 0.180,
    "endo_sparse_speed": 0.120,
    "purkinje_speed": 0.300,
    "apd_max": 330.7,
    "apd_min": 189.4,
    "g_ab": 0.40,
    "g_aprt": -0.83,
    "g_rvlv": 0.66,
    "g_tm": 0.25,
    "apd_bz_ratio": 1.30,
    "scar_cv_scale": 0.10,
    "bz_cv_scale": 0.50,
    "scar_vm_scale": 0.15,
}


def get_nan_value():
    return NAN_VALUE


def get_unique_lead_name_list():
    return list(UNIQUE_LEAD_NAMES)


def get_nb_unique_lead():
    return len(UNIQUE_LEAD_NAMES)


def get_nb_precordial_lead():
    return len(PRECORDIAL_LEAD_NAMES)


def change_resolution(data, resolution):
    return resolution * np.round(np.asarray(data, dtype=np.float64) / resolution)


def normalise_field_to_zero_one(field):
    arr = np.asarray(field, dtype=np.float64)
    lo = float(np.amin(arr))
    hi = float(np.amax(arr))
    return (arr - lo) / (hi - lo + 1e-8)


def insert_sorted(a_list, new_v):
    """Binary insertion into a descending-sorted priority list (legacy Dijkstra helper)."""
    ini_index = 0
    end_index = len(a_list)
    if end_index == 0:
        a_list.append(new_v)
        return
    index = (end_index - ini_index) // 2
    for _ in range(end_index):
        if new_v[1] < a_list[index][1]:
            if end_index - ini_index <= 1 or index + 1 == end_index:
                index = index + 1
                break
            ini_index = index + 1
            index = int(index + (end_index - ini_index) / 2 + 1)
        elif new_v[1] > a_list[index][1]:
            if end_index - ini_index <= 1 or index == ini_index:
                break
            end_index = index
            index = int(index - (end_index - ini_index) / 2)
        else:
            index = ini_index
            break
    a_list.insert(index, new_v)


def load_mesh_npz(mesh_path):
    """Load a biventricular tetrahedral mesh .npz archive into a clean dictionary."""
    raw = np.load(mesh_path, allow_pickle=False)
    return {k: raw[k] for k in raw.files}
