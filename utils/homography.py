import torch

def dlt_homography_batch(src_pts: torch.Tensor, dst_pts: torch.Tensor) -> torch.Tensor:
    # 기존 코드 그대로 유지
    B = src_pts.shape[0]
    x, y = src_pts[:, :, 0], src_pts[:, :, 1]
    u, v = dst_pts[:, :, 0], dst_pts[:, :, 1]
    zeros, ones = torch.zeros_like(x), torch.ones_like(x)
    A1 = torch.stack([-x, -y, -ones, zeros, zeros, zeros, u*x, u*y, u], dim=-1)
    A2 = torch.stack([zeros, zeros, zeros, -x, -y, -ones, v*x, v*y, v], dim=-1)
    A = torch.stack([A1, A2], dim=2).view(B, 8, 9)
    _, _, Vh = torch.linalg.svd(A)
    H = Vh[:, -1, :].view(B, 3, 3)
    H = H / (H[:, 2:3, 2:3] + 1e-8)
    return H

def warp_perspective(img: torch.Tensor, H: torch.Tensor, out_hw: tuple) -> torch.Tensor:
    """3x3 Homography 행렬을 이용해 이미지를 Warping 합니다."""
    B, C, H_out, W_out = img.shape
    device = img.device
    
    # 1. 목표 좌표계의 기본 Grid 생성 [-1, 1]
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, H_out, device=device),
        torch.linspace(-1, 1, W_out, device=device),
        indexing='ij'
    )
    grid = torch.stack([x, y, torch.ones_like(x)], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)
    grid = grid.view(B, -1, 3) # (B, H*W, 3)
    
    # 2. H의 역행렬을 이용해 목표 픽셀이 원본 어디서 왔는지 추적
    # NaN 방지를 위해 일반 역행렬(inv) 대신 의사역행렬(pinv) 사용
    H_inv = torch.linalg.pinv(H) 
    
    warp_grid = torch.bmm(grid, H_inv.transpose(1, 2))
    warp_grid = warp_grid.view(B, H_out, W_out, 3)
    
    # 3. Perspective Division (동차 좌표계를 2D로 변환)
    grid_x = warp_grid[..., 0] / (warp_grid[..., 2] + 1e-8)
    grid_y = warp_grid[..., 1] / (warp_grid[..., 2] + 1e-8)
    
    final_grid = torch.stack([grid_x, grid_y], dim=-1)
    
    # 4. 이미지 샘플링
    return torch.nn.functional.grid_sample(img, final_grid, align_corners=True, padding_mode='zeros')