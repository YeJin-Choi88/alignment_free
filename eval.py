import argparse
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric
from skimage.metrics import mean_squared_error as mse_metric
import cv2

# 모델 및 유틸 임포트
from models.homographynet import HomographyNet 
from utils.warp import warp_with_H_pix_align_corners_true

def get_center_crop(img, crop_ratio=0.8):
    h, w = img.shape
    ch, cw = int(h * crop_ratio), int(w * crop_ratio)
    sy, sx = (h - ch) // 2, (w - cw) // 2
    return img[sy:sy+ch, sx:sx+cw]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="result/latest_checkpoint.pth")
    ap.add_argument("--test_noisy_dir", type=str, required=True)
    ap.add_argument("--test_clean_dir", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--crop_ratio", type=float, default=0.8)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # 1. 모델 로드 (이전에 정의한 HomographyNet 구조와 일치해야 함)
    # max_disp는 학습 시 설정한 값(예: 128.0)과 동일하게 맞추세요.
    net = HomographyNet(input_hw=(256, 256), max_disp=128.0).to(device)
    
    if os.path.exists(args.ckpt):
        ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
        # 만약 체크포인트가 dict 형태({"model": ...})라면 아래와 같이 로드
        state_dict = ckpt["model"] if "model" in ckpt else ckpt
        net.load_state_dict(state_dict)
        print(f"[INFO] Loaded checkpoint from {args.ckpt}")
    net.eval()

    noisy_paths = sorted(list(Path(args.test_noisy_dir).glob("*.jpg"))) + \
                  sorted(list(Path(args.test_noisy_dir).glob("*.png")))
    
    metrics = ["psnr", "ssim", "mse"]
    results = {m: [] for m in metrics}
    results_crop = {m: [] for m in metrics}

    print(f"[INFO] Center Crop({args.crop_ratio}) 모드로 평가를 시작합니다...")

    for n_path in tqdm(noisy_paths):
        c_path = Path(args.test_clean_dir) / n_path.name
        if not c_path.exists(): continue

        # 이미지 로드 (Gray01 스케일)
        noisy_raw = cv2.imread(str(n_path), cv2.IMREAD_GRAYSCALE)
        clean_raw = cv2.imread(str(c_path), cv2.IMREAD_GRAYSCALE)
        
        orig_h, orig_w = noisy_raw.shape
        noisy_np = noisy_raw.astype(np.float32) / 255.0
        clean_np = clean_raw.astype(np.float32) / 255.0

        with torch.no_grad():
            # 모델 입력을 위해 256x256 리사이즈 및 텐서 변환
            noisy_in = cv2.resize(noisy_np, (256, 256))
            clean_in = cv2.resize(clean_np, (256, 256))
            
            x = torch.from_numpy(np.stack([noisy_in, clean_in], axis=0))[None].to(device)
            
            # 모델 추론 (H_pred는 256x256 좌표계 기준의 3x3 행렬)
            H_pred_256, d_pred = net(x)
            H_256 = H_pred_256[0].cpu().numpy()

            # --- [핵심: H 스케일 복원] ---
            # 모델은 256x256 공간에서 움직임을 예측했으므로, 
            # 이를 원본 해상도(orig_w, orig_h)로 확대하는 보정이 필요합니다.
            S = np.array([[orig_w/256, 0, 0], 
                          [0, orig_h/256, 0], 
                          [0, 0, 1]], dtype=np.float32)
            
            # H_orig = S @ H_256 @ inv(S)
            H_orig = S @ H_256 @ np.linalg.inv(S)
            
            # 원본 해상도 이미지 워핑
            noisy_t = torch.from_numpy(noisy_np)[None, None].to(device)
            restored_t = warp_with_H_pix_align_corners_true(noisy_t, torch.from_numpy(H_orig)[None].to(device).float())
            restored_np = restored_t[0, 0].cpu().numpy().clip(0, 1)

            # 시각적 확인 (Overlap)
            if len(results["psnr"]) < 10:
                os.makedirs("eval_samples", exist_ok=True)
                # 정합된 이미지와 Clean 이미지를 겹쳐서 저장 (Checkerboard나 Blending)
                overlap = cv2.addWeighted((clean_np*255).astype(np.uint8), 0.5, 
                                          (restored_np*255).astype(np.uint8), 0.5, 0)
                cv2.imwrite(f"eval_samples/overlap_{n_path.stem}.png", overlap)

        # --- [평가 지표 계산] ---
        results["psnr"].append(psnr_metric(clean_np, restored_np, data_range=1.0))
        results["ssim"].append(ssim_metric(clean_np, restored_np, data_range=1.0))
        results["mse"].append(mse_metric(clean_np, restored_np))

        # Crop 영역 평가 (테두리 노이즈 제외하고 실제 객체 정합도 확인용)
        clean_crop = get_center_crop(clean_np, args.crop_ratio)
        restored_crop = get_center_crop(restored_np, args.crop_ratio)
        
        results_crop["psnr"].append(psnr_metric(clean_crop, restored_crop, data_range=1.0))
        results_crop["ssim"].append(ssim_metric(clean_crop, restored_crop, data_range=1.0))
        results_crop["mse"].append(mse_metric(clean_crop, restored_crop))

    # 결과 요약 출력
    print("\n" + "="*65)
    print(f"{'Metric':<10} | {'Full Resolution':<20} | {'Center Crop (0.8)':<20}")
    print("-" * 65)
    for m in metrics:
        f_avg, c_avg = np.mean(results[m]), np.mean(results_crop[m])
        print(f"{m.upper():<10} | {f_avg:<20.4f} | {c_avg:<20.4f}")
    print("="*65)

if __name__ == "__main__":
    main()