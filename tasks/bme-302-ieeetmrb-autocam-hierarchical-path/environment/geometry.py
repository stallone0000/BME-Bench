"""World-frame array port of the pickup placement geometry."""
import numpy as np
from numpy import linalg as LA
from arm import PICKUP

def orient_camera(ecm_T_R, df=.11):
    y_R = ecm_T_R[0:3, 1]
    y_R = y_R / LA.norm(y_R)
    z_w = np.array([0.,0.,1.])
    z_cam = -1 * y_R
    x_cam = np.cross(z_w, z_cam) / LA.norm(np.cross(z_w, z_cam))
    y_cam = np.cross(z_cam, x_cam) / LA.norm(np.cross(z_cam, x_cam))
    ecm_T_cam_desired = np.eye(4)
    ecm_T_cam_desired[:3,:3] = np.column_stack([x_cam,y_cam,z_cam])
    ecm_T_cam_desired[:3,3] = ecm_T_R[:3,3] - df * z_cam
    return ecm_T_cam_desired @ np.linalg.inv(PICKUP)
