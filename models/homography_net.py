import torch
import torch.nn as nn

class HomographyNet(nn.Module):
    def __init__(self, input_hw=(256, 256), max_disp=64.0):
        super().__init__()
        h, w = input_hw
        self.register_buffer('src_corners', torch.tensor([
            [-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]
        ]).unsqueeze(0))
        
        self.max_disp = float(max_disp) / (w / 2.0)

        self.features = nn.Sequential(
            # 수정 1: 고주파(2ch) + 저주파(2ch) = 총 4채널 입력
            nn.Conv2d(4, 64, 3, padding=1), nn.LeakyReLU(0.1), 
            nn.Conv2d(64, 64, 3, padding=1), nn.LeakyReLU(0.1), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.LeakyReLU(0.1),
            nn.Conv2d(64, 64, 3, padding=1), nn.LeakyReLU(0.1), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.LeakyReLU(0.1),
            nn.Conv2d(128, 128, 3, padding=1), nn.LeakyReLU(0.1), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.LeakyReLU(0.1),
            nn.Conv2d(128, 128, 3, padding=1), nn.LeakyReLU(0.1), nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * (h//16) * (w//16), 1024), nn.LeakyReLU(0.1),
            nn.Linear(1024, 512), nn.LeakyReLU(0.1),
            nn.Linear(512, 8)
        )
        nn.init.zeros_(self.fc[-1].weight)
        nn.init.zeros_(self.fc[-1].bias)

    # 수정 2: 4개의 성분을 모두 입력받음
    def forward(self, rgb_b, rgb_d, ir_b, ir_d): 
        # 4개의 텐서를 채널 방향으로 결합 (B, 4, H, W)
        inputs = torch.cat([rgb_b, rgb_d, ir_b, ir_d], dim=1)
        feat = self.features(inputs)
        delta = self.max_disp * torch.tanh(self.fc(feat))
        return delta.view(-1, 4, 2)