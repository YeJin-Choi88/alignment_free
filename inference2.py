import os
import yaml
import torch
import torchvision.transforms as transforms
from torchvision.utils import save_image
from PIL import Image
from tqdm import tqdm

from models.joint_model import JointFusionModel

def load_config(config_path="config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def inference():
    cfg = load_config("config.yaml")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 인퍼런스 시작 (디바이스: {device})")

    img_hw = tuple(cfg['dataset']['img_hw'])
    model = JointFusionModel(img_hw=img_hw).to(device)
    
    checkpoint_path = os.path.join(cfg['training']['save_dir'], 'best_joint_model.pth')
    if not os.path.exists(checkpoint_path):
        print(f"❌ 가중치 파일이 없습니다: {checkpoint_path}")
        return
        
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval() 

    clean_root = cfg['dataset']['clean_root'] 
    noisy_root = cfg['dataset']['noisy_root']
    
    output_dir = "./results"
    os.makedirs(os.path.join(output_dir, "fused"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "warped_rgb"), exist_ok=True)

    clean_files = set(os.listdir(clean_root))
    noisy_files = set(os.listdir(noisy_root))
    test_filenames = sorted(list(clean_files & noisy_files))[:50] # 일단 50장만 테스트

    transform = transforms.Compose([
        transforms.Resize(img_hw),
        transforms.ToTensor(),
    ])

    with torch.no_grad():
        for fname in tqdm(test_filenames, desc="이미지 생성 중"):
            rgb_path = os.path.join(clean_root, fname)
            ir_path = os.path.join(noisy_root, fname)
            
            rgb_img = Image.open(rgb_path).convert('L')
            ir_img = Image.open(ir_path).convert('L')
            
            rgb_tensor = transform(rgb_img).unsqueeze(0).to(device)
            ir_tensor = transform(ir_img).unsqueeze(0).to(device)

            fused_img, H_pred, rgb_warp = model(rgb_tensor, ir_tensor)

            # 0~1 사이로 값 고정 후 저장
            fused_img = torch.clamp(fused_img.squeeze(0), 0.0, 1.0)
            rgb_warp = torch.clamp(rgb_warp.squeeze(0), 0.0, 1.0)
            
            save_image(fused_img, os.path.join(output_dir, "fused", f"{fname}"))
            save_image(rgb_warp, os.path.join(output_dir, "warped_rgb", f"{fname}"))

    print(f"🎉 인퍼런스 완료! 결과물: {output_dir}")

if __name__ == '__main__':
    inference()