import os
import yaml
import numpy as np
from PIL import Image
from tqdm import tqdm

# 평가 지표 계산용 표준 라이브러리
from skimage.metrics import structural_similarity as calculate_ssim
from sklearn.metrics import mutual_info_score
from sewar.full_ref import vifp

def load_config(config_path="config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def calculate_entropy(img_arr):
    """EN (Entropy): 정보량 계산"""
    hist, _ = np.histogram(img_arr, bins=256, range=(0, 255))
    hist = hist / float(np.sum(hist))
    return -np.sum(hist[hist > 0] * np.log2(hist[hist > 0]))

def calculate_sd(img_arr):
    """SD (Standard Deviation): 명암 대비 계산"""
    return np.std(img_arr)

def calculate_mi(fused, src1, src2):
    """MI (Mutual Information): 원본의 정보가 얼마나 잘 전달되었는가"""
    # 2D 히스토그램을 이용한 MI 계산
    hist_f_src1, _, _ = np.histogram2d(fused.ravel(), src1.ravel(), bins=256)
    mi_1 = mutual_info_score(None, None, contingency=hist_f_src1)
    
    hist_f_src2, _, _ = np.histogram2d(fused.ravel(), src2.ravel(), bins=256)
    mi_2 = mutual_info_score(None, None, contingency=hist_f_src2)
    return mi_1 + mi_2

def calculate_fusion_ssim(fused, src1, src2):
    """SSIM (Structural Similarity): 구조적 유사도 (0~1)"""
    # 원본 1과 2에 대한 SSIM의 평균을 사용
    ssim1 = calculate_ssim(src1, fused, data_range=255)
    ssim2 = calculate_ssim(src2, fused, data_range=255)
    return (ssim1 + ssim2) / 2.0

def calculate_fusion_vif(fused, src1, src2):
    """VIF (Visual Information Fidelity): 시각적 정보 충실도"""
    # 원본 1과 2에 대한 VIF의 평균을 사용
    vif1 = vifp(src1, fused)
    vif2 = vifp(src2, fused)
    return (vif1 + vif2) / 2.0

def evaluate():
    cfg = load_config("config.yaml")
    
    clean_root = cfg['dataset']['clean_root']   # RGB 원본 경로
    noisy_root = cfg['dataset']['noisy_root']   # IR 원본 경로
    fused_dir = "./results/fused"               # 생성된 퓨전 이미지 경로
    
    if not os.path.exists(fused_dir):
        print(f"❌ '{fused_dir}' 폴더가 없습니다. 먼저 inference.py를 실행하세요!")
        return

    fused_files = sorted(os.listdir(fused_dir))
    if len(fused_files) == 0:
        print("❌ 평가할 이미지가 없습니다.")
        return

    print(f"📊 총 {len(fused_files)}장의 이미지에 대한 5대 지표 평가를 시작합니다...")

    metrics = {'EN': 0.0, 'SD': 0.0, 'MI': 0.0, 'SSIM': 0.0, 'VIF': 0.0}

    for fname in tqdm(fused_files, desc="평가지표 계산 중"):
        fused_path = os.path.join(fused_dir, fname)
        rgb_path = os.path.join(clean_root, fname)
        ir_path = os.path.join(noisy_root, fname)
        
        # 이미지 로드 (GrayScale, Numpy 변환)
        fused_img = Image.open(fused_path).convert('L')
        rgb_img = Image.open(rgb_path).convert('L')
        ir_img = Image.open(ir_path).convert('L')

        # 🚨 추가된 부분: 원본 이미지들을 fused 이미지의 크기(가로, 세로)에 똑같이 맞춤
        target_size = fused_img.size # (width, height)
        rgb_img = rgb_img.resize(target_size, Image.Resampling.BILINEAR)
        ir_img = ir_img.resize(target_size, Image.Resampling.BILINEAR)

        # Numpy 배열로 변환
        fused_arr = np.array(fused_img)
        rgb_arr = np.array(rgb_img)
        ir_arr = np.array(ir_img)

        # 각 지표 계산 및 누적
        metrics['EN'] += calculate_entropy(fused_arr)
        metrics['SD'] += calculate_sd(fused_arr)
        metrics['MI'] += calculate_mi(fused_arr, rgb_arr, ir_arr)
        metrics['SSIM'] += calculate_fusion_ssim(fused_arr, rgb_arr, ir_arr)
        metrics['VIF'] += calculate_fusion_vif(fused_arr, rgb_arr, ir_arr)

    # 평균 계산
    num_imgs = len(fused_files)
    for k in metrics.keys():
        metrics[k] /= num_imgs

    # 결과 출력
    print("\n" + "="*50)
    print(f"🏆 최종 평가 결과 (Average over {num_imgs} images)")
    print("="*50)
    print(f"✔️ EN   (Entropy)             : {metrics['EN']:.4f}")
    print(f"✔️ SD   (Standard Deviation)  : {metrics['SD']:.4f}")
    print(f"✔️ MI   (Mutual Information)  : {metrics['MI']:.4f}")
    print(f"✔️ SSIM (Structural Similarity): {metrics['SSIM']:.4f}")
    print(f"✔️ VIF  (Visual Info Fidelity): {metrics['VIF']:.4f}")
    print("="*50)

if __name__ == '__main__':
    evaluate()