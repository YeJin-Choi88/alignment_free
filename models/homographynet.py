import torch
import torch.nn as nn


def dlt_homography_batch(src_pts: torch.Tensor, dst_pts: torch.Tensor) -> torch.Tensor:
    """
    src_pts: (B,4,2)
    dst_pts: (B,4,2)

    return:
        H: (B,3,3), mapping src -> dst
    """
    B = src_pts.shape[0]
    device = src_pts.device
    dtype = src_pts.dtype

    x = src_pts[:, :, 0]
    y = src_pts[:, :, 1]
    u = dst_pts[:, :, 0]
    v = dst_pts[:, :, 1]

    zeros = torch.zeros_like(x)
    ones = torch.ones_like(x)

    # 각 correspondence당 2개 식
    # [-x, -y, -1,  0,  0,  0, u*x, u*y, u]
    # [ 0,  0,  0, -x, -y, -1, v*x, v*y, v]
    A1 = torch.stack([
        -x, -y, -ones,
        zeros, zeros, zeros,
        u * x, u * y, u
    ], dim=-1)

    A2 = torch.stack([
        zeros, zeros, zeros,
        -x, -y, -ones,
        v * x, v * y, v
    ], dim=-1)

    A = torch.stack([A1, A2], dim=2).reshape(B, 8, 9)  # (B,8,9)

    # SVD로 Ah=0 풀이
    # h는 마지막 singular vector
    _, _, Vh = torch.linalg.svd(A)
    h = Vh[:, -1, :]  # (B,9)

    H = h.reshape(B, 3, 3)

    # H[2,2] = 1로 normalize
    H = H / (H[:, 2:3, 2:3] + 1e-8)
    return H


class HomographyNet(nn.Module):
    """
    입력: (B,2,H,W)  = concat(noisy, clean)
    출력:
      H_pred: (B,3,3), noisy -> clean
      d: (B,8), noisy 코너에서 clean 코너로 가는 4개 코너 displacement
    """
    def __init__(self, input_hw=(256, 256), max_disp=64.0):
        super().__init__()
        self.max_disp = float(max_disp)

        H, W = input_hw

        self.register_buffer('src_corners', torch.tensor([
            [0.0, 0.0],
            [W - 1.0, 0.0],
            [W - 1.0, H - 1.0],
            [0.0, H - 1.0],
        ]).unsqueeze(0)) # (1, 4, 2)

        self.features = nn.Sequential(
            nn.Conv2d(2, 64, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2), # 128x128

            nn.Conv2d(64, 64, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2), # 64x64

            nn.Conv2d(64, 128, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2), # 32x32

            nn.Conv2d(128, 128, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(2), # 16x16 👈 공간 정보를 어느 정도 남깁니다.
        )

        # 16x16x128 = 32768 차원을 받아서 처리
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 1024),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(512, 8),
        )

        nn.init.zeros_(self.fc[-1].weight)
        nn.init.zeros_(self.fc[-1].bias)

    def forward(self, x: torch.Tensor):
        B, _, H, W = x.shape
        feat = self.features(x)
        raw_d = self.fc(feat)

        # 2. 스케일링 추가: raw_d에 0.1 정도를 곱해 tanh가 천천히 변하게 함
        # 이렇게 하면 초기 Loss가 더 안정적으로 떨어집니다.
        d = self.max_disp * torch.tanh(raw_d * 0.1) 
        d = d.view(B, 4, 2)

        # 등록된 버퍼 사용
        src = self.src_corners.repeat(B, 1, 1)
        dst = src + d

        H_pred = dlt_homography_batch(src, dst)
        return H_pred, d.view(B, 8)