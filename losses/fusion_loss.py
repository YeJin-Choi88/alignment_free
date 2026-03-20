import torch
import torch.nn as nn
import torch.nn.functional as F

class JointLoss(nn.Module):
    def __init__(self, wa=1.0, wi=1.0, wg=10.0):
        super().__init__()
        self.wa, self.wi, self.wg = wa, wi, wg

    def forward(self, fused, rgb, ir_w): 
        # 1. 강도(Intensity) Loss: 퓨전 이미지가 워핑된 IR의 열 정보를 잘 담고 있는가?
        l_int = F.l1_loss(fused, ir_w)
        
        # 2. 그래디언트(Gradient) Loss: 퓨전 이미지의 디테일(엣지)이 원본 RGB를 잘 따라가는가?
        f_grad = self.get_grad(fused)
        r_grad = self.get_grad(rgb)
        l_grad = F.l1_loss(f_grad, r_grad)

        # 3. 정렬(Alignment) Loss: 원본 RGB와 워핑된 IR이 서로 뼈대가 잘 맞는가?
        l_align = 1 - self.ncc(rgb, ir_w)

        return self.wi*l_int + self.wg*l_grad + self.wa*l_align

    def get_grad(self, x):
        dx = x[:, :, :, 1:] - x[:, :, :, :-1]
        dy = x[:, :, 1:, :] - x[:, :, :-1, :]
        return torch.abs(dx).mean() + torch.abs(dy).mean()

    def ncc(self, a, b):
        a_m = a - a.mean(dim=[1, 2, 3], keepdim=True)
        b_m = b - b.mean(dim=[1, 2, 3], keepdim=True)
        num = (a_m * b_m).sum(dim=[1, 2, 3])
        den = torch.sqrt((a_m**2).sum(dim=[1, 2, 3]) * (b_m**2).sum(dim=[1, 2, 3])) + 1e-6
        return (num / den).mean()