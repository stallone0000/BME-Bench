import numpy as np
import torch
import cv2
from scipy import ndimage


def preprocess_ultrasound_for_flow(img):
    img_denoised = cv2.bilateralFilter((img * 255).astype(np.uint8), 9, 75, 75).astype(np.float32) / 255.0
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_enhanced = clahe.apply((img_denoised * 255).astype(np.uint8)).astype(np.float32) / 255.0
    img_smooth = cv2.GaussianBlur(img_enhanced, (3, 3), 0.5)
    return img_smooth


def median_filter_flow(flow, kernel_size=3):
    return ndimage.median_filter(flow, size=kernel_size)

def compute_farneback_flow(img1, img2):
    img1_uint8 = (img1 * 255).astype(np.uint8)
    img2_uint8 = (img2 * 255).astype(np.uint8)
    flow = cv2.calcOpticalFlowFarneback(
        img1_uint8,
        img2_uint8,
        None,
        0.5,
        3,
        15,
        3,
        5,
        1.2,
        0
    )
    flow_u = median_filter_flow(flow[:, :, 0])
    flow_v = median_filter_flow(flow[:, :, 1])
    return np.stack([flow_u, flow_v], axis=0)




def register(images):
    # Dual-direction dense inverse search + robust quadratic projection.
    Y,X = np.indices(images.shape[1:],dtype='f')
    u,v = X/48-1,Y/40-1
    phi = np.stack([np.ones_like(X),u,v,u*u,u*v,v*v]).reshape(6,-1)
    def condition(img):
        g = cv2.GaussianBlur(img,(0,0),3.)
        return np.clip(img/(g+.08)*145,0,255).astype('uint8')
    frames = list(map(condition,images))
    out=[]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    dis.setPatchStride(2)
    dis.setGradientDescentIterations(32)
    for a,b in zip(frames,frames[1:]):
        f = dis.calc(b,a,None)
        rev = dis.calc(a,b,None)
        xx,yy = X+f[:,:,0],Y+f[:,:,1]
        cycle = f+cv2.remap(rev,xx,yy,cv2.INTER_LINEAR)
        mask = (xx>4)&(xx<X.max()-4)&(yy>4)&(yy<Y.max()-4)
        trust = (mask/(1+(cycle**2).sum(2))).ravel()
        d = -f.reshape(-1,2)
        w = trust
        for sigma in [3.,1.5,.8,.5,.3,.25]:
            P = phi*w
            p = np.linalg.solve(P@phi.T+np.diag([.01,.1,.1,1.,1.,1.]),P@d)
            fit = phi.T@p
            w = trust/(1+((d-fit)**2).sum(1)/sigma**2)
        out.append(fit.T.reshape(2,*X.shape))
    return np.asarray(out,dtype='f')
