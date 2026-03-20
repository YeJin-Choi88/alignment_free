import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from utils.io import load_gray01, read_H9
from utils.warp import warp_with_H_pix_align_corners_true

def resize_homography(H, old_h, old_w, new_h, new_w):
    sx = new_w / old_w
    sy = new_h / old_h
    S = np.array([
        [sx, 0, 0],
        [0, sy, 0],
        [0, 0, 1],
    ], dtype=np.float32)
    S_inv = np.linalg.inv(S)
    return (S @ H @ S_inv).astype(np.float32)

noisy_path = "/media/yejin/Hello/RGBT_Dataset/LLVIP/infrared_noisy/train/010001.jpg"
clean_path = "/media/yejin/Hello/RGBT_Dataset/LLVIP/infrared/train/010001.jpg"
gt_path    = "/media/yejin/Hello/RGBT_Dataset/LLVIP/infrared_noisy/train_gt/010001.txt"

device = "cuda" if torch.cuda.is_available() else "cpu"
new_h, new_w = 256, 256

noisy = load_gray01(noisy_path)
clean = load_gray01(clean_path)
old_h, old_w = noisy.shape

# 저장된 GT는 clean->noisy 였고, 학습엔 noisy->clean 필요
H_noisy2clean = np.linalg.inv(read_H9(gt_path)).astype(np.float32)
H_res = resize_homography(H_noisy2clean, old_h, old_w, new_h, new_w)

noisy_t = torch.from_numpy(noisy)[None, None].to(device)
clean_t = torch.from_numpy(clean)[None, None].to(device)

noisy_t = F.interpolate(noisy_t, size=(new_h, new_w), mode="bilinear", align_corners=True)
clean_t = F.interpolate(clean_t, size=(new_h, new_w), mode="bilinear", align_corners=True)

H_t = torch.from_numpy(H_res)[None].to(device)

with torch.no_grad():
    restored = warp_with_H_pix_align_corners_true(noisy_t, H_t)

restored_np = restored[0,0].detach().cpu().numpy()
clean_np = clean_t[0,0].detach().cpu().numpy()

l1 = np.mean(np.abs(restored_np - clean_np))
print("L1 resized GT warp =", l1)

Image.fromarray((restored_np * 255).clip(0,255).astype(np.uint8)).save("restored_resized_gt.png")
Image.fromarray((clean_np * 255).clip(0,255).astype(np.uint8)).save("clean_resized.png")