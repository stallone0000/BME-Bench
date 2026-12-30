"""Variable bounds and scaling for direct-collocation tracking problems."""

import numpy as np
import pandas as pd
import scipy.interpolate as interpolate


class bounds_tracking:
    def __init__(self, Qs: pd.DataFrame, joints, muscles=None):
        self.Qs = Qs
        self.joints = list(joints)
        self.muscles = list(muscles) if muscles is not None else []
        self._splined = False

    def splineQs(self):
        if self._splined:
            return
        self.Qs_spline = self.Qs.copy()
        self.Qdots_spline = self.Qs.copy()
        self.Qdotdots_spline = self.Qs.copy()
        t = self.Qs["time"].to_numpy(dtype=float)
        for joint in self.joints:
            spl = interpolate.InterpolatedUnivariateSpline(t, self.Qs[joint].to_numpy(dtype=float), k=3)
            self.Qs_spline[joint] = spl(t)
            self.Qdots_spline[joint] = spl.derivative(n=1)(t)
            self.Qdotdots_spline[joint] = spl.derivative(n=2)(t)
        self._splined = True

    def getBoundsPosition(self, rom_bounds=None):
        self.splineQs()
        rom_bounds = rom_bounds or {}
        ub_df, lb_df, sc_df = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        for count, joint in enumerate(self.joints):
            ub = float(np.max(self.Qs_spline[joint]))
            lb = float(np.min(self.Qs_spline[joint]))
            r = max(abs(ub - lb), 0.25)
            ub = ub + r
            lb = lb - r
            if joint in rom_bounds:
                ub = min(ub, np.deg2rad(rom_bounds[joint]["max"]))
                lb = max(lb, np.deg2rad(rom_bounds[joint]["min"]))
            if joint in ("mtp_angle_l", "mtp_angle_r"):
                ub = np.deg2rad(15.0)
                lb = np.deg2rad(-45.0)
            s = max(abs(ub), abs(lb), 0.25)
            ub_df.insert(count, joint, [ub / s])
            lb_df.insert(count, joint, [lb / s])
            sc_df.insert(count, joint, [s])
        return ub_df, lb_df, sc_df

    def getBoundsVelocity(self):
        self.splineQs()
        ub_df, lb_df, sc_df = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        for count, joint in enumerate(self.joints):
            ub = float(np.max(self.Qdots_spline[joint]))
            lb = float(np.min(self.Qdots_spline[joint]))
            r = max(abs(ub - lb), 2.0)
            ub = ub + r
            lb = lb - r
            if joint in ("mtp_angle_l", "mtp_angle_r"):
                ub, lb = 30.0, -30.0
            s = max(abs(ub), abs(lb), 1.0)
            ub_df.insert(count, joint, [ub / s])
            lb_df.insert(count, joint, [lb / s])
            sc_df.insert(count, joint, [s])
        return ub_df, lb_df, sc_df

    def getBoundsAcceleration(self):
        self.splineQs()
        ub_df, lb_df, sc_df = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        for count, joint in enumerate(self.joints):
            ub = float(np.max(self.Qdotdots_spline[joint]))
            lb = float(np.min(self.Qdotdots_spline[joint]))
            r = max(abs(ub - lb), 20.0)
            ub = ub + r
            lb = lb - r
            if joint in ("mtp_angle_l", "mtp_angle_r"):
                ub, lb = 500.0, -500.0
            s = max(abs(ub), abs(lb), 10.0)
            ub_df.insert(count, joint, [ub / s])
            lb_df.insert(count, joint, [lb / s])
            sc_df.insert(count, joint, [s])
        return ub_df, lb_df, sc_df

    def getBoundsCoordinateDynamics(self, coordinates, optimal_forces=None, default_optimal_force=500.0):
        optimal_forces = optimal_forces or {}
        n = len(coordinates)
        ub_df = pd.DataFrame([[1.0] * n], columns=coordinates)
        lb_df = pd.DataFrame([[-1.0] * n], columns=coordinates)
        sc_vec = [float(optimal_forces.get(c, default_optimal_force)) for c in coordinates]
        sc_df = pd.DataFrame([sc_vec], columns=coordinates)
        return ub_df, lb_df, sc_df

    def getBoundsOffset(self, scaling=1.0):
        ub = pd.DataFrame([[0.25 / scaling]], columns=["offset"])
        lb = pd.DataFrame([[-0.25 / scaling]], columns=["offset"])
        return ub, lb
