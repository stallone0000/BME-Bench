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
    """Return current-grid displacements for consecutive pairs."""
    clean = [preprocess_ultrasound_for_flow(x) for x in images]
    return np.stack([-compute_farneback_flow(b, a)
                     for a, b in zip(clean, clean[1:])])
