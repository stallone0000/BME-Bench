import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import cv2

def tensor2array(tensor):
    if torch.is_tensor(tensor):
        return tensor.detach().cpu().numpy()
    else:
        return tensor
    
def mse(img1, img2):
    return (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)

@torch.no_grad()
def psnr(img1, img2, mask=None):
    if mask is None:
        mse_mask = (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)
    else:
        if mask.shape[1] == 3:
            mse_mask = (((img1-img2)**2)*mask).sum() / ((mask.sum()+1e-10))
        else:
            mse_mask = (((img1-img2)**2)*mask).sum() / ((mask.sum()+1e-10)*3.0)

    return 20 * torch.log10(1.0 / torch.sqrt(mse_mask))

def rmse(a, b, mask):
    """Boundary detection helper."""
    
    gt_mask = cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY)
    
    
    sobel_x = cv2.Sobel(gt_mask, cv2.CV_64F, 1, 0, ksize=3)  
    sobel_y = cv2.Sobel(gt_mask, cv2.CV_64F, 0, 1, ksize=3)  
    
    
    gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    
    
    gradient_magnitude = cv2.normalize(gradient_magnitude, None, 0, 1, cv2.NORM_MINMAX)
    
    
    boundary_mask = (gradient_magnitude > threshold).astype(np.uint8)
    
    return boundary_mask

def smooth_sobel_edge_detection(image_tensor, threshold=0.1, sigma=1.0):
    """Boundary detection helper."""
    
    kernel_size = int(2 * sigma + 1)
    
    image_tensor = 0.2989*image_tensor[0:1]+0.5870*image_tensor[1:2]+0.1140*image_tensor[2:3]    
    smoothed = TF.gaussian_blur(image_tensor.unsqueeze(0), kernel_size=[kernel_size, kernel_size], sigma=[sigma, sigma])

    return sobel_edge_detection(smoothed, threshold)


def sobel_edge_detection(image_tensor, threshold=0.1):
    """Boundary detection helper."""
    
    sobel_kernel_x = torch.tensor([[-1, 0, 1],
                                   [-2, 0, 2],
                                   [-1, 0, 1]], dtype=image_tensor.dtype).view(1, 1, 3, 3)
    sobel_kernel_y = torch.tensor([[-1, -2, -1],
                                   [0, 0, 0],
                                   [1, 2, 1]], dtype=image_tensor.dtype).view(1, 1, 3, 3)
    
    
    grad_x = F.conv2d(image_tensor, sobel_kernel_x, padding=1)  # (1, 1, H, W)
    grad_y = F.conv2d(image_tensor, sobel_kernel_y, padding=1)  # (1, 1, H, W)
    
    
    gradient_magnitude = torch.sqrt(grad_x**2 + grad_y**2).squeeze(0)  # (1, 1, H, W)
    
    
    gradient_magnitude = (gradient_magnitude - gradient_magnitude.min()) / \
                         (gradient_magnitude.max() - gradient_magnitude.min())
    
    
    boundary_mask = (gradient_magnitude > threshold).squeeze(0)  # (H, W)
    
    return boundary_mask