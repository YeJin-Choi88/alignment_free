import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import TrainConfig
from models.homographynet import HomographyNet 
from dataset.llvip_pair import LLVIPHomoPairDataset

# 작성하신 Loss 함수들 임포트
from losses.homography import displacement_loss
from losses.ssim import ssim_loss
from losses.gradient import gradient_loss
from losses.alignment import alignment_l1
from utils.warp import warp_with_H_pix_align_corners_true # Warping 함수 필수

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def main():
    cfg = TrainConfig()
    set_seed(cfg.seed)

    save_dir = "result2"
    os.makedirs(save_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. 데이터셋 & 로더
    ds = LLVIPHomoPairDataset(
        noisy_root=cfg.noisy_root, clean_root=cfg.clean_root, gt_root=cfg.gt_root,
        crop_size=cfg.crop_size, random_crop=False        
    )
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, 
                    num_workers=cfg.num_workers, pin_memory=True, drop_last=True)

    # 2. 모델 초기화 (max_disp는 안정성을 위해 128보다 64 추천하지만 유지)
    net = HomographyNet(input_hw=(cfg.crop_size, cfg.crop_size), max_disp=128.0).to(device)
    
    # 3. Resume 로직 (동일)
    start_epoch = 1
    auto_ckpt = os.path.join(save_dir, "latest_checkpoint.pth")
    if os.path.exists(auto_ckpt):
        checkpoint = torch.load(auto_ckpt, map_location=device)
        net.load_state_dict(checkpoint["model"])
        start_epoch = checkpoint["epoch"] + 1

    # 4. Optimizer & Scheduler (동일)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=1e-5)
    for pg in opt.param_groups: pg['initial_lr'] = cfg.lr
    last_step = (start_epoch - 1) * len(dl) - 1
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, steps_per_epoch=len(dl), epochs=cfg.epochs, last_epoch=last_step
    )

    # 6. Training Loop
    for ep in range(start_epoch, cfg.epochs + 1):
        net.train()
        sum_loss = 0.0
        pbar = tqdm(enumerate(dl, start=1), total=len(dl), desc=f"Epoch {ep}")

        for step, (x, noisy, clean, H_gt) in pbar:
            x, noisy, clean, H_gt = x.to(device), noisy.to(device), clean.to(device), H_gt.to(device)
            
            # 1. 모델 예측
            H_pred, d_pred = net(x)
            
            # 2. 이미지 Warping (정합 수행)
            # 예측된 H를 이용해 Noisy 이미지를 Clean 쪽으로 이동시킴
            warped_noisy = warp_with_H_pix_align_corners_true(noisy, H_pred)
            
            # --- [Hybrid Loss 계산] ---
            # A. 기하학적 손실: 정답 코너와의 거리 (정규화 필수)
            loss_dist = displacement_loss(d_pred, H_gt, cfg.crop_size, cfg.crop_size)
            
            # B. 구조적 손실: SSIM (텍스처 차이에 강인함)
            loss_ssim = ssim_loss(warped_noisy, clean)
            
            # C. 에지 손실: Gradient (RGB-IR 정합의 핵심)
            loss_grad = gradient_loss(warped_noisy, clean)

            # D. 최종 결합 (스케일 조정)
            # loss_dist는 정규화되어 매우 작으므로 가중치를 크게 줍니다.
            total_loss = (loss_dist * 50.0) + (loss_ssim * 1.0) + (loss_grad * 0.5)

            opt.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=0.5)
            opt.step()
            scheduler.step()

            sum_loss += total_loss.item()

            if step % 10 == 0:
                pbar.set_postfix(
                    L=f"{total_loss.item():.4f}", 
                    dist=f"{loss_dist.item()*256:.1f}px", # 실제 픽셀 오차 체감용
                    lr=f"{scheduler.get_last_lr()[0]:.7f}"
                )

        # 저장 로직 (동일)
        if ep % cfg.save_interval == 0 or ep == cfg.epochs:
            save_dict = {"model": net.state_dict(), "epoch": ep, "loss": sum_loss/len(dl)}
            torch.save(save_dict, os.path.join(save_dir, f"model_epoch_{ep:03d}.pth"))
            torch.save(save_dict, auto_ckpt)

if __name__ == "__main__":
    main()