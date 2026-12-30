"""Cellular cardiac action potential models (Mitchell-Schaeffer ionic ODE and APD lookup dictionary)."""

import numpy as np
from scipy.integrate import odeint

from cardiac_dt.simulation.utils import change_resolution


class CellularModelEP:
    """Abstract base class for cardiac cellular electrophysiology models."""

    def __init__(self, verbose=False):
        self.verbose = verbose

    def generate_action_potential(self, action_potential_duration, celltype_id=0):
        raise NotImplementedError

    def get_max_action_potential_len(self):
        raise NotImplementedError


class MitchellSchaefferEPCelltypeDictionary(CellularModelEP):
    """Two-variable phenomenological cardiac action potential model parameterized by APD90."""

    def __init__(self, cycle_length=480, list_celltype_name=("endo",), verbose=False, vm_max=1.0, vm_min=0.0):
        super().__init__(verbose=verbose)
        self.cycle_length = int(cycle_length)
        self.list_celltype_name = list(list_celltype_name)
        self.vm_max = float(vm_max)
        self.vm_min = float(vm_min)
        self.celltype_id_from_name = {name: i for i, name in enumerate(self.list_celltype_name)}

    def get_celltype_id(self, celltype_name):
        return self.celltype_id_from_name[celltype_name]

    def get_max_action_potential_len(self):
        return self.cycle_length

    def get_upstroke_index_for_ap(self, ap):
        return 0

    def mitchell_schaeffer(self, vm_h, t, apd, dummy_arg=1):
        """Mitchell-Schaeffer ionic current and inactivation gate derivatives (time in ms)."""
        stim_amp = 0.05
        stim_dur = 5.0
        vm = vm_h[0]
        h = vm_h[1]
        tau_out = 5.4
        tau_in = 0.3
        tau_open = 80.0
        tau_close = apd / np.log(tau_out / (2.9 * tau_in))
        vm_gate = 0.1
        if vm < vm_gate:
            dhdt = (1.0 - h) / tau_open
        else:
            dhdt = -h / tau_close
        j_in = h * (vm ** 2) * (1.0 - vm) / tau_in
        j_out = -vm / tau_out
        i_stim = stim_amp if t <= stim_dur else 0.0
        dvmdt = (j_in + j_out) + i_stim
        return [dvmdt, dhdt]

    def generate_action_potential_from_scratch(self, action_potential_duration):
        """Integrate the Mitchell-Schaeffer ODE over [0, cycle_length - 1] ms at 1000 Hz."""
        t = np.linspace(0.0, float(self.cycle_length - 1), self.cycle_length)
        y0 = [0.0, 1.0]
        sol = odeint(self.mitchell_schaeffer, y0, t, args=(float(action_potential_duration), 1))
        vm = sol[:, 0] * (self.vm_max - self.vm_min) + self.vm_min
        return vm

    def generate_action_potential(self, action_potential_duration, celltype_id=0):
        vm = self.generate_action_potential_from_scratch(action_potential_duration)
        return vm, self.get_upstroke_index_for_ap(vm)


class MitchellSchaefferAPDdictionary(MitchellSchaefferEPCelltypeDictionary):
    """Precomputed lookup dictionary of Mitchell-Schaeffer action potential waveforms indexed by integer APD (ms)."""

    def __init__(
        self,
        apd_max=450,
        apd_min=100,
        apd_resolution=1,
        cycle_length=480,
        list_celltype_name=("endo",),
        verbose=False,
        vm_max=1.0,
        vm_min=0.0,
    ):
        super().__init__(
            cycle_length=cycle_length,
            list_celltype_name=list_celltype_name,
            verbose=verbose,
            vm_max=vm_max,
            vm_min=vm_min,
        )
        self.apd_min = int(apd_min)
        self.apd_max = int(apd_max)
        self.apd_resolution = int(apd_resolution)
        self.apd_dictionary, self.apd_table = self._generate_apd_dictionary()

    def _generate_apd_dictionary(self):
        apd_values = list(range(self.apd_min, self.apd_max + 1, self.apd_resolution))
        apd_dictionary = {}
        table = np.zeros((len(apd_values), self.cycle_length), dtype=np.float64)
        for idx, apd_i in enumerate(apd_values):
            vm = self.generate_action_potential_from_scratch(apd_i)
            apd_dictionary[apd_i] = vm
            table[idx, :] = vm
        return apd_dictionary, table

    def generate_action_potential(self, action_potential_duration, celltype_id=0):
        apd_q = int(np.clip(change_resolution(action_potential_duration, self.apd_resolution), self.apd_min, self.apd_max))
        vm = self.apd_dictionary[apd_q]
        return vm, 0

    def get_table(self):
        """Return dense (n_apd, cycle_length) float64 array and integer apd_min offset."""
        return self.apd_table, self.apd_min


_CACHED_MS_DICT = {}


def get_shared_ms_dictionary(apd_min=100, apd_max=450, cycle_length=480):
    """Return a cached MitchellSchaefferAPDdictionary instance for repeated simulations."""
    key = (int(apd_min), int(apd_max), int(cycle_length))
    if key not in _CACHED_MS_DICT:
        _CACHED_MS_DICT[key] = MitchellSchaefferAPDdictionary(
            apd_max=apd_max, apd_min=apd_min, apd_resolution=1, cycle_length=cycle_length
        )
    return _CACHED_MS_DICT[key]
