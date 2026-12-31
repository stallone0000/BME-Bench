import numpy as np
from arm import Arm

class TrackingCost:
    def __init__(self):
        self.psm = Arm()
        self.jointsLowerBounds = [-4.7124,-0.9250, 0.00, -4.5379, -1.3963, -1.3963]
        self.jointsUpperBounds = [ 4.7124,0.9250, 0.24,  4.5379,  1.3963,  1.3963]

    def initializeConditions(self, q_des, T_des, T_target, worldFrame, offset, ECM_T_PSM_RCM, psm3_T_cam, distanceReg = 1.0, orientationReg = 1.0, similarityReg = 1.0, positionReg=1.0,desOrientationReg=1.0,desiredDistance = 0.01):
        self.q_des = q_des
        self.T_des = T_des
        self.T_target = T_target
        self.ECM_T_PSM_RCM = ECM_T_PSM_RCM
        self.psm3_T_cam = psm3_T_cam
        self.offset = offset
        self.distanceReg = distanceReg
        self.orientationReg = orientationReg
        self.similarityReg = similarityReg
        self.positionReg=positionReg
        self.desiredOrientationReg=desOrientationReg
        self.desiredDistance = desiredDistance
        self.worldFrame = worldFrame
    def ECM_T_PSM(self, q):
        PSM_RCM_T_PSM = self.psm.fk_prograsp_420093(q)
        return self.ECM_T_PSM_RCM @ PSM_RCM_T_PSM

    def distanceError(self, ECM_T_PSM):
        return np.linalg.norm(self.T_target[0:3,3]  - ( (ECM_T_PSM @ self.psm3_T_cam)[0:3,3] + self.offset ) ) - self.desiredDistance
    def jointSimilarity(self, q):
        return q - self.q_des
    def centroidAngleError(self, ECM_T_PSM):
        c = self.T_target[0:3,3] - ( (ECM_T_PSM @ self.psm3_T_cam)[0:3,3] + self.offset )
        z = ECM_T_PSM[0:3,2]
        return 2*self.cosThetaMinusBetweenTwoVectors(c,z)
    def perpendicularToFloorError(self, ECM_T_PSM):
        x_computed = ECM_T_PSM[0:3,0]
        z_w =self.worldFrame[0:3,2]
        return np.abs(self.cosThetaBetweenTwoVectors(x_computed,z_w))
    def orientationError(self,ECM_T_PSM):
        return 0.5 * (self.perpendicularToFloorError(ECM_T_PSM) + self.centroidAngleError(ECM_T_PSM))
    def positionError(self,ECM_T_PSM):
        t_new,t_des=ECM_T_PSM[:3,3],self.T_des[:3,3]
        trans_error=np.linalg.norm(t_new-t_des)
        return trans_error

    def cosThetaMinusBetweenTwoVectors(self, a, b):
        cos_similarity=np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))
        return 1-cos_similarity
    def cosThetaBetweenTwoVectors(self, a, b):
        return np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))
    def computeCost(self, q):
        ECM_T_PSM=self.ECM_T_PSM(q)
        distanceCost = self.huberLoss(self.distanceError(ECM_T_PSM), delta=0.02)
        orientationCost= self.huberLoss(self.orientationError(ECM_T_PSM), delta = 0.17)
        positionCost=self.huberLoss(self.positionError(ECM_T_PSM), delta = 0.01)
        costTerm = self.distanceReg*distanceCost + self.orientationReg*orientationCost + self.positionReg*positionCost
        return costTerm

    def huberLoss(self,err,delta=1.0):
        if np.abs(err)<=delta:
            cost_term=0.5*(err**2)
        else:
            cost_term=delta*(np.abs(err)-0.5*delta)
        return cost_term

    # Begin editable section
    def estimate(self, obs):
        """Return N by 6 estimated ring centres and positive unit normals."""
        raise NotImplementedError
