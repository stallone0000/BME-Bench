"""Spatial duration template and inverse model."""
from warnings import warn
import numpy as np


class ElectrophysiologyAPDmap:
    def __init__(self, geometry):
        self.propagation_model = geometry
        self.apd_min_name, self.apd_max_name = "lo", "hi"
        self.parameter_name_list_in_order = ["lo", "hi", "ab", "tm", "tv", "pa"]

    def __repack_particle_params(self, parameter_particle):
        if len(parameter_particle) != len(self.parameter_name_list_in_order):
            warn('Parameter length definition not matching input!')
        param_dict = {}
        for param_i in range(len(self.parameter_name_list_in_order)):
            param_name = self.parameter_name_list_in_order[param_i]
            param_dict[param_name] = parameter_particle[param_i]
        return param_dict
    def generate_node_apd(self, parameter_particle):
        param_dict = self.__repack_particle_params(parameter_particle)
        apd_max = param_dict[self.apd_max_name]
        apd_min = param_dict[self.apd_min_name]
        node_vc = self.propagation_model.get_node_vc()
        vc_name_list = list(node_vc.keys())
        gradient_map_list = []
        for vc_name in vc_name_list:
            if vc_name in param_dict:
                gradient_map_list.append(node_vc[vc_name] * param_dict[vc_name])
        gradient_map = sum(gradient_map_list)
        normalised_gradient_map = (gradient_map - np.amin(gradient_map))/(np.amax(gradient_map) - np.amin(gradient_map) + 1e-8)
        return normalised_gradient_map * (apd_max - apd_min) + apd_min

    def fit(self, case, nominal, ecg):
        D = np.clip(np.asarray(nominal, dtype=np.float64), 150.0, 400.0)
        R = np.clip(np.asarray(case["reserve"], dtype=np.float64), 0.0, np.minimum(100.0, 450.0 - D))
        return D.astype(np.float64), R.astype(np.float64)
