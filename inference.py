import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from models.homographynet import HomographyNet
from utils.io import load_gray01
from utils.warp import warp_with_H_pix_align_corners_true


def save_gray01_png(x01: np.ndarray, out_path: str):
    x = np.clip(x01, 0.0, 1.0)
    u8 = (x * 255.0 + 0.5).astype(np.uint8)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(u8, mode="L").save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="homographynet_supervised_ver2.pth")
    ap.add_argument("--noisy", type=str, required=True)
    ap.add_argument("--clean", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--resize_h", type=int, default=256)
    ap.add_argument("--resize_w", type=int, default=256)
    args = ap.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    # 1. 원본 이미지 로드 (고해상도)
    noisy_orig_np = load_gray01(args.noisy)   # (H, W), [0, 1]
    clean_orig_np = load_gray01(args.clean)   # (H, W), [0, 1]
    orig_h, orig_w = noisy_orig_np.shape

    # 2. 모델 입력을 위한 Resize (256x256)
    noisy_t = torch.from_numpy(noisy_orig_np.astype(np.float32))[None, None].to(device)
    clean_t = torch.from_numpy(clean_orig_np.astype(np.float32))[None, None].to(device)

    noisy_low = F.interpolate(
        noisy_t,
        size=(args.resize_h, args.resize_w),
        mode="bilinear",
        align_corners=True
    )
    clean_low = F.interpolate(
        clean_t,
        size=(args.resize_h, args.resize_w),
        mode="bilinear",
        align_corners=True
    )

    # 2-channel input
    x = torch.cat([noisy_low, clean_low], dim=1)

    # 3. 모델 로드
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    net = HomographyNet(input_hw=(args.resize_h, args.resize_w), max_disp=128).to(device)
    net.load_state_dict(ckpt["model"], strict=True)
    net.eval()

    # 4. 추론 (Low-res 기반 H 예측)
    with torch.no_grad():
        H_pred, d = net(x)   # 256x256 좌표계 기준의 H_pred (noisy -> clean)

    # 5. [핵심] 원본 해상도로 H 행렬 확장 (Coordinate Transformation)
    H_pred_np = H_pred[0].cpu().numpy()

    # T: 원본 -> 256x256 스케일 행렬
    sx = args.resize_w / orig_w
    sy = args.resize_h / orig_h
    T = np.array([
        [sx, 0,  0],
        [0,  sy, 0],
        [0,  0,  1]
    ], dtype=np.float32)

    T_inv = np.linalg.inv(T)

    # 원본 해상도용 H 계산: H_orig = T_inv @ H_pred @ T
    H_orig_np = T_inv @ H_pred_np @ T
    H_orig_t = torch.from_numpy(H_orig_np)[None].to(device)

    # 6. 고해상도 원본 이미지에 H 적용 (Warping)
    with torch.no_grad():
        restored_full = warp_with_H_pix_align_corners_true(noisy_t, H_orig_t)

    # 7. 결과 저장 (고해상도 유지)
    restored_np = restored_full[0, 0].detach().cpu().numpy()
    
    out_path = Path(args.out)
    save_gray01_png(restored_np, str(out_path))

    # 디버그용 이미지들도 고해상도로 저장 (비교 분석용)
    save_gray01_png(noisy_orig_np, str(out_path.with_name(out_path.stem + "_noisy_orig.png")))
    save_gray01_png(clean_orig_np, str(out_path.with_name(out_path.stem + "_clean_orig.png")))
    save_gray01_png(restored_np, str(out_path.with_name(out_path.stem + "_restored_full.png")))

    # 8. 로그 출력
    print(f"[INFO] Image saved to: {args.out}")
    print(f"[INFO] Resolution: {orig_w}x{orig_h}")
    print("H_pred (256x256):\n", H_pred_np)
    print("H_orig (Original):\n", H_orig_np)
    
    d_np = d[0].detach().cpu().numpy().reshape(4, 2)
    print("\ncorner displacement d (dx, dy) for 4 corners (at 256x256):")
    print(d_np)

    # 안정성 체크 (h31, h32 항이 너무 크면 기하학적으로 왜곡됨)
    if abs(H_pred_np[2, 0]) > 0.1 or abs(H_pred_np[2, 1]) > 0.1:
        print("[WARN] predicted H looks unstable (Perspective terms too high)")


if __name__ == "__main__":
    main()