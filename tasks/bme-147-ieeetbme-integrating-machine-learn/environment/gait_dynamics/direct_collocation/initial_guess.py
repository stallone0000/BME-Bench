"""Data-driven initial guess generator for direct-collocation gait tracking."""

import pandas as pd
import scipy.interpolate as interpolate


class dataDrivenGuess_tracking:
    def __init__(self, Qs: pd.DataFrame, N: int, d: int, joints, muscles=None):
        self.Qs = Qs
        self.N = N
        self.d = d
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

    def getGuessPosition(self, scaling):
        self.splineQs()
        df = pd.DataFrame()
        for count, joint in enumerate(self.joints):
            df.insert(count, joint, self.Qs_spline[joint] / scaling.iloc[0][joint])
        self.guessPosition = df
        return df

    def getGuessVelocity(self, scaling):
        self.splineQs()
        df = pd.DataFrame()
        for count, joint in enumerate(self.joints):
            df.insert(count, joint, self.Qdots_spline[joint] / scaling.iloc[0][joint])
        self.guessVelocity = df
        return df

    def getGuessAcceleration(self, scaling, zeroAcceleration=False):
        self.splineQs()
        df = pd.DataFrame()
        for count, joint in enumerate(self.joints):
            if zeroAcceleration:
                df.insert(count, joint, [0.0] * len(self.Qs_spline))
            else:
                df.insert(count, joint, self.Qdotdots_spline[joint] / scaling.iloc[0][joint])
        self.guessAcceleration = df
        return df

    def getGuessTorqueActuatorActivation(self, coords):
        return pd.DataFrame({c: [0.0] * (self.N + 1) for c in coords})

    def getGuessTorqueActuatorExcitation(self, coords):
        return pd.DataFrame({c: [0.0] * self.N for c in coords})

    def getGuessOffset(self, scaling=1.0):
        return 0.0 / scaling
