# losses/gradient.py
import torch
import torch.nn.functional as F

def sobel_grad(x):
    device, dtype = x.device, x.dtype
    kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], device=device, dtype=dtype).view(1,1,3,3)
    ky = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], device=device, dtype=dtype).view(1,1,3,3)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return gx, gy

def gradient_loss(restored, clean):
    rx, ry = sobel_grad(restored)
    cx, cy = sobel_grad(clean)
    return (rx - cx).abs().mean() + (ry - cy).abs().mean()