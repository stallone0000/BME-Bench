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




# Robust fitting in a low-order deformation space.
def _normalize(image):
    log = np.log(image+.05)
    residual = log-cv2.GaussianBlur(log,(0,0),2.6)
    rms = cv2.GaussianBlur(residual**2,(0,0),3.4)
    return np.clip(residual/np.sqrt(rms+.012),-2,2)


def _fit_pair(old,new,basis,x,y):
    h,w = x.shape
    # Sample normalized block matches across the aperture, including
    # the flanks which disambiguate compression and translation.
    pairs,loc,score = [],[],[]
    for j in range(10,h-9,10):
        for i in range(10,w-9,10):
            y0,x0 = max(0,j-17),max(0,i-17)
            patch = new[j-6:j+7,i-6:i+7]
            window = old[y0:j+18,x0:i+18]
            result = cv2.matchTemplate(window,patch,cv2.TM_CCORR_NORMED)
            _,conf,_,(u,v) = cv2.minMaxLoc(result)
            loc.append(j*w+i)
            pairs.append((u+x0+6-i,v+y0+6-j))
            score.append(conf)
    obs = np.array(pairs).T
    reliability = np.maximum(.01,np.array(score)-.2)**3
    weight = reliability
    sub = basis[:,loc]
    penalty = np.diag([0.,.005,.005,.08,.08,.08])
    for scale in [4,2,1,.65]:
        a = sub*weight
        fit = np.linalg.solve(a@sub.T+penalty,a@obs.T).astype('f')
        res = obs-fit.T@sub
        weight = reliability/(1+(res**2).sum(0)/scale**2)

    # Symmetric image gradients mitigate interpolation bias.
    for blur,steps in [(1.1,4),(.45,4)]:
        A,B = [cv2.GaussianBlur(q,(0,0),blur) for q in (old,new)]
        gy,gx = np.gradient(A)
        vy,vx = np.gradient(B)
        pack = np.stack([A,gx,gy],-1)
        for _ in range(steps):
            u,v = (fit.T@basis).reshape(2,h,w)
            px,py = x+u,y+v
            r,ix,iy = cv2.remap(pack,px,py,cv2.INTER_LINEAR).transpose(2,0,1)
            valid = (px>2)&(px<w-3)&(py>2)&(py<h-3)&(x>2)&(x<w-3)&(y>2)&(y<h-3)
            err = r-B
            wt = (valid/(1+(err/(blur*.28+.6))**2)).ravel()
            J = np.vstack([basis*(ix+vx).ravel(),basis*(iy+vy).ravel()])*.5
            Jw = J*wt
            # Bend is mainly axial. Limit poorly observable curvature.
            damp = np.diag([0,0,0,26,20,26,0,0,0,1,14,16])
            delta = np.linalg.solve(Jw@J.T+damp,Jw@err.ravel()+damp@fit.T.ravel())
            fit -= .82*delta.reshape(2,-1).T
    return -(fit.T@basis).reshape(2,h,w)


def register(images):
    h,w = images.shape[1:]
    y,x = np.indices((h,w),dtype='f')
    a,b = (x-(w-1)/2)/(w/2),(y-(h-1)/2)/(h/2)
    basis = np.stack([np.ones_like(a),a,b,a*a,a*b,b*b]).reshape(6,-1)
    frames = [_normalize(img) for img in images]
    return np.stack([_fit_pair(i,j,basis,x,y) for i,j in zip(frames,frames[1:])])
