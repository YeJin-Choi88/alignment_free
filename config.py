from dataclasses import dataclass

@dataclass
class TrainConfig:
    noisy_root: str = "/media/yejin/Hello/RGBT_Dataset/LLVIP/infrared_homo_noisy/train"
    clean_root: str = "/media/yejin/Hello/RGBT_Dataset/LLVIP/infrared/train"
    gt_root: str = "/media/yejin/Hello/RGBT_Dataset/LLVIP/infrared_homo_noisy/train_gt"

    crop_size: int = 256
    random_crop: bool = False

    batch_size: int = 8
    num_workers: int = 0

    lr: float = 2e-4
    epochs: int = 40
    seed: int = 42

    # 저장 주기 추가
    save_interval: int = 5 

    w_h: float = 1.0
    w_align: float = 0.0
    w_grad: float = 0.0
    w_ssim: float = 0.0
    w_proj: float = 0.0

    save_path: str = "homographynet_final_ver2.pth"