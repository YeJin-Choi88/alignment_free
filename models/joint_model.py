import torch
import torch.nn as nn
from .sub_modules import LearnableDecomposition, SelectionAttention
from .homography_net import HomographyNet
from utils.homography import dlt_homography_batch, warp_perspective

class JointFusionModel(nn.Module):
    def __init__(self, img_hw=(256, 256)):
        super().__init__()
        self.decomp = LearnableDecomposition()
        self.h_net = HomographyNet(input_hw=img_hw)
        self.attn_b = SelectionAttention()
        self.attn_d = SelectionAttention()

    def forward(self, rgb, ir):
        # 이미지 분해 (저주파: base, 고주파: detail)
        rb, rd = self.decomp(rgb)
        ib, id = self.decomp(ir)

        # 수정됨: 강력한 정렬을 위해 4가지 성분(Base+Detail) 모두 사용
        # 방향은 여전히 IR을 RGB에 맞추도록 (ir 성분 먼저 입력)
        delta = self.h_net(rb, rd, ib, id) 
        
        src = self.h_net.src_corners.repeat(rgb.shape[0], 1, 1)
        dst = src + delta
        H = dlt_homography_batch(src, dst)

        # IR 이미지를 RGB 기준점으로 Warping
        ib_w = warp_perspective(ib, H, (ib.size(2), ib.size(3)))
        id_w = warp_perspective(id, H, (id.size(2), id.size(3)))

        # Attention 및 Fusion (고정된 RGB + 움직인 IR)
        wb = self.attn_b(ib_w, rb)
        f_b = wb * ib_w + (1 - wb) * rb

        wd = self.attn_d(id_w, rd)
        f_d = wd * id_w + (1 - wd) * rd

        return f_b + f_d, H, ib_w + id_w