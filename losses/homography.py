import torch
import torch.nn.functional as F

def transform_points(H, pts):
    B, N, _ = pts.shape
    ones = torch.ones(B, N, 1, device=pts.device, dtype=pts.dtype)
    pts_h = torch.cat([pts, ones], dim=-1)  # (B,N,3)
    warped = torch.bmm(H, pts_h.transpose(1, 2)).transpose(1, 2)
    warped = warped[..., :2] / (warped[..., 2:3] + 1e-8)
    return warped

def gt_corner_displacement_from_H(H_gt, height, width):
    """
    H_gt: (B,3,3), noisy -> clean
    return:
        d_gt: (B,8)
    """
    device = H_gt.device
    dtype = H_gt.dtype
    B = H_gt.shape[0]

    corners = torch.tensor([
        [0.0, 0.0],
        [width - 1.0, 0.0],
        [width - 1.0, height - 1.0],
        [0.0, height - 1.0],
    ], device=device, dtype=dtype).unsqueeze(0).repeat(B, 1, 1)  # (B,4,2)

    warped = transform_points(H_gt, corners)  # (B,4,2)
    d_gt = warped - corners                   # noisy corner -> clean corner displacement
    return d_gt.reshape(B, 8)

# losses/homography.py 내의 displacement_loss 함수 수정 예시

def displacement_loss(d_pred, H_gt, height, width):
    """
    d_pred: 모델의 예측값 [Batch, 4, 2]
    H_gt: 정답 호모그래피 [Batch, 3, 3]
    """
    # 1. H_gt로부터 정답 displacement(d_gt) 추출
    d_gt = gt_corner_displacement_from_H(H_gt, height, width) # 아마 [Batch, 8] 혹은 [Batch, 4, 2] 반환
    
    # 2. 두 텐서의 모양을 [Batch, 8]로 통일 (가장 안전한 방법)
    d_pred_flat = d_pred.reshape(-1, 8)
    d_gt_flat = d_gt.reshape(-1, 8)
    
    # 3. Smooth L1 Loss 계산
    return F.smooth_l1_loss(d_pred_flat, d_gt_flat)