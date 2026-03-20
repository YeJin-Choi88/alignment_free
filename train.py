import os
import random
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader
from tqdm import tqdm  # pbar를 위한 추가

from config import TrainConfig
from dataset.llvip_pair import LLVIPHomoPairDataset
from models.homographynet import HomographyNet
from losses.homography import displacement_loss, gt_corner_displacement_from_H
from utils.warp import warp_with_H_pix_align_corners_true

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def main():
    cfg = TrainConfig()
    set_seed(cfg.seed)

    # 결과 및 체크포인트 저장 폴더
    save_dir = "result"
    os.makedirs(save_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. 데이터셋 & 로더
    ds = LLVIPHomoPairDataset(
        noisy_root=cfg.noisy_root,
        clean_root=cfg.clean_root,
        gt_root=cfg.gt_root,
        crop_size=cfg.crop_size,
        random_crop=False
    )
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, 
                    num_workers=cfg.num_workers, pin_memory=True, drop_last=True)

    # 2. 모델 초기화
    net = HomographyNet(input_hw=(cfg.crop_size, cfg.crop_size), max_disp=128.0).to(device)
    
    # 3. Optimizer 정의 (Resume 시 state_dict를 불러오기 위해 먼저 선언)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)

    # 4. [핵심] 자동 Resume 로직
    start_epoch = 1
    latest_ckpt_path = os.path.join(save_dir, "latest_checkpoint.pth")
    
    if os.path.exists(latest_ckpt_path):
        print(f"\n[AUTO-RESUME] 체크포인트를 찾았습니다: {latest_ckpt_path}")
        checkpoint = torch.load(latest_ckpt_path, map_location=device)
        net.load_state_dict(checkpoint["model"])
        opt.load_state_dict(checkpoint["optimizer"]) # Optimizer 상태도 복구 (중요!)
        start_epoch = checkpoint["epoch"] + 1
        print(f">>> {start_epoch} 에폭부터 학습을 재개합니다.\n")
    else:
        print("\n[NEW START] 이전 기록이 없습니다. 처음부터 학습을 시작합니다.\n")

    # 5. Scheduler 정의 (현재 진행된 step을 계산하여 반영)
    # last_epoch은 (이미 진행한 총 step 수 - 1) 이어야 합니다.
    last_step = (start_epoch - 1) * len(dl) - 1
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, 
        max_lr=cfg.lr, 
        steps_per_epoch=len(dl), 
        epochs=cfg.epochs,
        last_epoch=last_step
    )

    # 6. Training Loop
    for ep in range(start_epoch, cfg.epochs + 1):
        net.train()
        sum_loss = 0.0
        
        # tqdm pbar 설정
        pbar = tqdm(enumerate(dl, start=1), total=len(dl), desc=f"Epoch {ep}")

        for step, (x, noisy, clean, H_gt) in pbar:
            x = x.to(device, non_blocking=True)
            H_gt = H_gt.to(device, non_blocking=True)

            H_pred, d = net(x)
            _, _, H_img, W_img = x.shape
            
            loss = displacement_loss(d, H_gt, H_img, W_img)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            opt.step()
            scheduler.step()

            sum_loss += loss.item()

            # pbar 오른쪽 텍스트 업데이트
            if step % 10 == 0:
                curr_lr = scheduler.get_last_lr()[0]
                pbar.set_postfix(loss=f"{loss.item():.6f}", lr=f"{curr_lr:.8f}")

        # --- [에폭 종료 후 시각화] ---
        net.eval()
        with torch.no_grad():
            # 시각화용 샘플은 매 에폭 고정된 걸 보기 위해 새 로더에서 한 장만 가져옴
            test_x, test_noisy, test_clean, test_H_gt = next(iter(dl))
            test_x = test_x[:1].to(device)
            test_noisy = test_noisy[:1].to(device)
            
            H_pred_test, _ = net(test_x)
            restored_img = warp_with_H_pix_align_corners_true(test_noisy, H_pred_test)
            gt_restored_img = warp_with_H_pix_align_corners_true(test_noisy, test_H_gt[:1].to(device))

            comparison = torch.cat([test_noisy[0], restored_img[0], gt_restored_img[0], test_clean[0].to(device)], dim=2)
            torchvision.utils.save_image(comparison, f"{save_dir}/vis_epoch_{ep:03d}.png")

        # --- [저장 로직] ---
        # 1. 'latest'라는 이름으로 매 에폭 덮어쓰기 (Resume용)
        save_dict = {
            "model": net.state_dict(),
            "optimizer": opt.state_dict(),
            "epoch": ep,
            "loss": sum_loss / len(dl)
        }
        torch.save(save_dict, latest_ckpt_path)
        
        # 2. 특정 간격(cfg.save_interval)마다 백업용 저장
        if ep % cfg.save_interval == 0:
            backup_path = os.path.join(save_dir, f"model_epoch_{ep:03d}.pth")
            torch.save(save_dict, backup_path)
            print(f"\n[SAVE] 에폭 {ep} 백업 완료: {backup_path}")

    print(f"\n[FINISH] 모든 학습이 완료되었습니다!")

if __name__ == "__main__":
    main()