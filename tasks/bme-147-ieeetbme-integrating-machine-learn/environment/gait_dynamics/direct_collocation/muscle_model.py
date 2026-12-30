"""Hill-type muscle-tendon force-length-velocity mechanics."""

import numpy as np


class DeGrooteFregly2016MuscleModel:
    """Differentiable Hill-type muscle-tendon model."""

    def __init__(
        self,
        mtParameters,
        activation,
        mtLength,
        mtVelocity,
        normTendonForce,
        normTendonForceDT,
        tendonCompliance,
        tendonShift,
        specificTension,
        ignorePassiveFiberForce=False,
    ):
        self.mtParameters = mtParameters

        self.maximalIsometricForce = mtParameters[0]
        self.optimalFiberLength = mtParameters[1]
        self.tendonSlackLength = mtParameters[2]
        self.optimalPennationAngle = mtParameters[3]
        self.maximalFiberVelocity = mtParameters[4]

        self.activation = activation
        self.mtLength = mtLength
        self.mtVelocity = mtVelocity
        self.normTendonForce = normTendonForce
        self.normTendonForceDT = normTendonForceDT
        self.tendonCompliance = tendonCompliance
        self.tendonShift = tendonShift
        self.specificTension = specificTension
        self.paramFLa = np.array(
            [
                0.814483478343008,
                1.05503342897057,
                0.162384573599574,
                0.0633034484654646,
                0.433004984392647,
                0.716775413397760,
                -0.0299471169706956,
                0.200356847296188,
            ]
        )
        self.paramFLp = np.array([-0.995172050006169, 53.5981500331442])
        self.paramFV = np.array(
            [
                -0.318323436899127,
                -8.14915604347525,
                -0.374121508647863,
                0.885644059915004,
            ]
        )

        self.ignorePassiveFiberForce = ignorePassiveFiberForce

    def getMuscleVolume(self):
        self.muscleVolume = np.multiply(
            self.maximalIsometricForce, self.optimalFiberLength
        )
        return self.muscleVolume

    def getMuscleMass(self):
        muscleMass = np.divide(
            np.multiply(self.muscleVolume, 1059.7),
            np.multiply(self.specificTension, 1e6),
        )
        return muscleMass

    def getTendonForce(self):
        tendonForce = np.multiply(
            self.normTendonForce, self.maximalIsometricForce
        )
        return tendonForce

    def getTendonLength(self):
        self.normTendonLength = (
            np.divide(
                np.log(5 * (self.normTendonForce + 0.25 - self.tendonShift)),
                self.tendonCompliance,
            )
            + 0.995
        )
        self.tendonLength = np.multiply(
            self.tendonSlackLength, self.normTendonLength
        )
        return self.tendonLength, self.normTendonLength

    def getFiberLength(self):
        self.getTendonLength()
        w = np.multiply(
            self.optimalFiberLength, np.sin(self.optimalPennationAngle)
        )
        self.fiberLength = np.sqrt(
            (self.mtLength - self.tendonLength) ** 2 + w**2
        )
        self.normFiberLength = np.divide(
            self.fiberLength, self.optimalFiberLength
        )
        return self.fiberLength, self.normFiberLength

    def getFiberVelocity(self):
        self.getFiberLength()
        tendonVelocity = np.divide(
            np.multiply(self.tendonSlackLength, self.normTendonForceDT),
            0.2
            * self.tendonCompliance
            * np.exp(self.tendonCompliance * (self.normTendonLength - 0.995)),
        )
        self.cosPennationAngle = np.divide(
            (self.mtLength - self.tendonLength), self.fiberLength
        )
        self.fiberVelocity = np.multiply(
            (self.mtVelocity - tendonVelocity), self.cosPennationAngle
        )
        self.normFiberVelocity = np.divide(
            self.fiberVelocity, self.maximalFiberVelocity
        )
        return self.fiberVelocity, self.normFiberVelocity

    def evalActiveFiberLengthForce(self, norm_fiber_length):
        b11, b21, b31, b41, b12, b22, b32, b42 = self.paramFLa
        b13, b23, b33, b43 = 0.1, 1.0, 0.5 * np.sqrt(0.5), 0.0
        num3 = norm_fiber_length - b23
        den3 = b33 + b43 * norm_fiber_length
        f3 = b13 * np.exp(-0.5 * (num3 / den3) ** 2)
        num1 = norm_fiber_length - b21
        den1 = b31 + b41 * norm_fiber_length
        f1 = b11 * np.exp(-0.5 * (num1 / den1) ** 2)
        num2 = norm_fiber_length - b22
        den2 = b32 + b42 * norm_fiber_length
        f2 = b12 * np.exp(-0.5 * (num2 / den2) ** 2)
        return f1 + f2 + f3

    def evalActiveFiberVelocityForce(self, norm_fiber_velocity):
        e1, e2, e3, e4 = self.paramFV
        z = e2 * norm_fiber_velocity + e3
        return e1 * np.log(z + np.sqrt(z**2 + 1.0)) + e4

    def evalPassiveFiberForce(self, norm_fiber_length):
        if self.ignorePassiveFiberForce:
            return np.zeros_like(norm_fiber_length)
        e0 = 0.6
        kpe = 4.0
        t5 = np.exp(kpe * (norm_fiber_length - 1.0) / e0)
        return np.maximum(0.0, ((t5 - 1.0) - self.paramFLp[0]) / self.paramFLp[1])

    def getActiveFiberLengthForce(self):
        self.getFiberLength()
        self.normActiveFiberLengthForce = self.evalActiveFiberLengthForce(
            self.normFiberLength
        )
        return self.normActiveFiberLengthForce

    def getActiveFiberVelocityForce(self):
        self.getFiberVelocity()
        self.normActiveFiberVelocityForce = self.evalActiveFiberVelocityForce(
            self.normFiberVelocity
        )
        return self.normActiveFiberVelocityForce

    def getActiveFiberForce(self):
        d = 0.01
        self.getActiveFiberLengthForce()
        self.getActiveFiberVelocityForce()

        self.normActiveFiberForce = (
            self.activation
            * self.normActiveFiberLengthForce
            * self.normActiveFiberVelocityForce
            + d * self.normFiberVelocity
        )

        activeFiberForce = (
            self.normActiveFiberForce * self.maximalIsometricForce
        )
        activeFiberForcePen = np.multiply(
            activeFiberForce, self.cosPennationAngle
        )
        return (
            activeFiberForce,
            self.normActiveFiberForce,
            activeFiberForcePen,
        )

    def getPassiveFiberForce(self):
        if self.ignorePassiveFiberForce:
            passiveFiberForce = 0
            self.normPassiveFiberForce = 0
            passiveFiberForcePen = 0
        else:
            self.getFiberLength()
            e0 = 0.6
            kpe = 4
            t5 = np.exp(kpe * (self.normFiberLength - 1) / e0)
            self.normPassiveFiberForce = np.divide(
                ((t5 - 1) - self.paramFLp[0]), self.paramFLp[1]
            )
            passiveFiberForce = (
                self.normPassiveFiberForce * self.maximalIsometricForce
            )
            passiveFiberForcePen = np.multiply(
                passiveFiberForce, self.cosPennationAngle
            )
        return (
            passiveFiberForce,
            self.normPassiveFiberForce,
            passiveFiberForcePen,
        )

    def deriveHillEquilibrium(self):
        self.getActiveFiberForce()
        self.getPassiveFiberForce()
        hillEquilibrium = (
            np.multiply(
                self.normActiveFiberForce + self.normPassiveFiberForce,
                self.cosPennationAngle,
            )
            - self.normTendonForce
        )
        return hillEquilibrium
