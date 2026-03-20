# utils/warp.py
import torch
import torch.nn.functional as F

_P_CLEAN_CACHE = {}

def _get_p_clean(H, W, device, dtype):
    key = (H, W, device.type, str(dtype))
    if key not in _P_CLEAN_CACHE:
        ys, xs = torch.meshgrid(
            torch.arange(H, device=device, dtype=dtype),
            torch.arange(W, device=device, dtype=dtype),
            indexing="ij"
        )
        ones = torch.ones_like(xs)
        p = torch.stack([xs, ys, ones], dim=0).view(3, -1)  # (3, HW)
        _P_CLEAN_CACHE[key] = p
    return _P_CLEAN_CACHE[key]

def warp_with_H_pix_align_corners_true(noisy: torch.Tensor, H_noisy2clean: torch.Tensor) -> torch.Tensor:
    """
    noisy: (B,1,H,W)
    H_noisy2clean: (B,3,3), pixel homography mapping noisy -> clean
    output: restored image in clean frame
    """
    B, C, H, W = noisy.shape
    device, dtype = noisy.device, noisy.dtype

    p_clean = _get_p_clean(H, W, device, dtype).unsqueeze(0).expand(B, -1, -1)  # (B,3,HW)

    H_clean2noisy = torch.linalg.inv(H_noisy2clean)
    p_noisy = torch.bmm(H_clean2noisy, p_clean)
    p_noisy_xy = p_noisy[:, :2, :] / (p_noisy[:, 2:3, :] + 1e-8)

    x = p_noisy_xy[:, 0, :].view(B, H, W)
    y = p_noisy_xy[:, 1, :].view(B, H, W)

    x_norm = (2.0 * x / (W - 1.0)) - 1.0
    y_norm = (2.0 * y / (H - 1.0)) - 1.0
    grid = torch.stack([x_norm, y_norm], dim=-1)

    return F.grid_sample(noisy, grid, mode="bilinear", padding_mode="zeros", align_corners=True)