import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as transforms

class RGBIRDataset(Dataset):
    def __init__(self, clean_root, noisy_root, img_hw=(256, 256)):
        super().__init__()
        self.clean_root = clean_root
        self.noisy_root = noisy_root
        
        # 두 폴더에 공통으로 존재하는 파일명만 추출 (안전성 보장)
        clean_files = set(os.listdir(clean_root))
        noisy_files = set(os.listdir(noisy_root))
        self.filenames = sorted(list(clean_files & noisy_files))
        
        assert len(self.filenames) > 0, "매칭되는 이미지 파일이 없습니다. 경로를 확인해주세요!"

        # 전처리
        self.transform = transforms.Compose([
            transforms.Resize(img_hw),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        rgb_path = os.path.join(self.clean_root, fname)
        ir_path = os.path.join(self.noisy_root, fname)
        
        # 모델이 1채널을 받도록 구성되었으므로 Grayscale 로드
        rgb_img = Image.open(rgb_path).convert('L') 
        ir_img = Image.open(ir_path).convert('L')

        return {
            'rgb': self.transform(rgb_img),
            'ir': self.transform(ir_img),
            'name': fname
        }

def get_dataloaders(cfg):
    """Config를 받아 Train/Val DataLoader를 알아서 나눠서 반환합니다."""
    dataset = RGBIRDataset(
        clean_root=cfg['dataset']['clean_root'], 
        noisy_root=cfg['dataset']['noisy_root'], 
        img_hw=tuple(cfg['dataset']['img_hw'])
    )
    
    # Train / Val 비율 계산
    total_len = len(dataset)
    val_len = int(total_len * cfg['dataset']['val_ratio'])
    train_len = total_len - val_len
    
    # 랜덤 분할 (seed를 고정하면 매번 똑같이 나뉩니다)
    train_dataset, val_dataset = random_split(
        dataset, [train_len, val_len],
        generator=torch.Generator().manual_seed(42) 
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=cfg['training']['batch_size'], 
        shuffle=True, num_workers=cfg['dataset']['num_workers'], drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=cfg['training']['batch_size'], 
        shuffle=False, num_workers=cfg['dataset']['num_workers'], drop_last=False
    )
    
    return train_loader, val_loader