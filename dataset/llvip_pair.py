# datasets/llvip_homo_pair.py
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from utils.io import load_gray01, read_H9

class LLVIPHomoPairDataset(Dataset):
    """
    input: [noisy, clean] 2채널
    target: H(noisy -> clean)
    """
    def __init__(self, noisy_root: str, clean_root: str, gt_root: str,
                 crop_size=256, random_crop=False):
        self.noisy_root = Path(noisy_root)
        self.clean_root = Path(clean_root)
        self.gt_root = Path(gt_root)
        self.crop_size = int(crop_size)
        self.random_crop = bool(random_crop)

        noisy_files = []
        for ext in ("*.jpg","*.png","*.jpeg","*.bmp","*.tif","*.tiff"):
            noisy_files += list(self.noisy_root.rglob(ext))
        noisy_files = sorted(noisy_files)

        clean_index = {}
        for ext in ("*.jpg","*.png","*.jpeg","*.bmp","*.tif","*.tiff"):
            for p in self.clean_root.rglob(ext):
                clean_index[p.stem] = p

        gt_index = {}
        for p in self.gt_root.glob("*.txt"):
            gt_index[p.stem] = p

        items = []
        for p in noisy_files:
            stem = p.stem
            if stem in clean_index and stem in gt_index:
                items.append((p, clean_index[stem], gt_index[stem]))

        self.items = items
        print(f"[Dataset] pairs: {len(self.items)}")

    def __len__(self):
        return len(self.items)

    def _crop_pair(self, noisy, clean):
        H, W = noisy.shape
        cs = self.crop_size

        if H < cs or W < cs:
            n = torch.from_numpy(noisy)[None, None]
            c = torch.from_numpy(clean)[None, None]
            n = F.interpolate(n, size=(cs, cs), mode="bilinear", align_corners=True)
            c = F.interpolate(c, size=(cs, cs), mode="bilinear", align_corners=True)
            return n[0,0].numpy(), c[0,0].numpy()

        if self.random_crop:
            y0 = np.random.randint(0, H - cs + 1)
            x0 = np.random.randint(0, W - cs + 1)
        else:
            y0 = (H - cs) // 2
            x0 = (W - cs) // 2

        return noisy[y0:y0+cs, x0:x0+cs], clean[y0:y0+cs, x0:x0+cs]

    def _pair_resize_full(self, noisy, clean):
        """
        Crop을 하지 않고 이미지 전체를 cs x cs 크기로 Resize합니다.
        """
        H, W = noisy.shape
        cs = self.crop_size
        
        # 항등 행렬 생성
        T = np.eye(3, dtype=np.float32)

        if cs is None:
            return noisy, clean, T

        # 이미지를 PyTorch 텐서로 임시 변환 (Resize용)
        n = torch.from_numpy(noisy)[None, None]
        c = torch.from_numpy(clean)[None, None]
        
        # 전체 이미지를 cs x cs 크기로 압축 (Bilinear 사용)
        n = F.interpolate(n, size=(cs, cs), mode="bilinear", align_corners=True)
        c = F.interpolate(c, size=(cs, cs), mode="bilinear", align_corners=True)
        
        # 스케일 변화량(비율) 계산 및 T 행렬 업데이트
        # 원본 좌표 (x, y)가 새로운 좌표 (sx*x, sy*y)로 매핑됨
        sy = cs / H
        sx = cs / W
        T[0, 0] = sx
        T[1, 1] = sy
        
        return n[0, 0].numpy(), c[0, 0].numpy(), T

    def __getitem__(self, idx):
        noisy_path, clean_path, gt_path = self.items[idx]

        noisy = load_gray01(str(noisy_path))
        clean = load_gray01(str(clean_path))
        
        # 원본 GT: 원본 해상도 기준의 noisy -> clean 매핑
        H_noisy2clean = np.linalg.inv(read_H9(str(gt_path))).astype(np.float32)

        # 🚨 수정: _pair_crop 대신 _pair_resize_full 호출
        noisy_resized, clean_resized, T = self._pair_resize_full(noisy, clean)

        # 🚀 핵심 좌표계 동기화: 원본 H를 Resize된 256x256 좌표계에 맞게 변환
        # 공식: H_resized = T * H_original * T_inv
        T_inv = np.linalg.inv(T)
        H_final = T @ H_noisy2clean @ T_inv
        
        # 수치적 안정성을 위한 정규화
        H_final = H_final / (H_final[2, 2] + 1e-8)

        # 텐서 변환
        noisy_t = torch.from_numpy(noisy_resized)[None, ...]
        clean_t = torch.from_numpy(clean_resized)[None, ...]

        x = torch.cat([noisy_t, clean_t], dim=0)
        H_t = torch.from_numpy(H_final).float()

        return x, noisy_t, clean_t, H_t