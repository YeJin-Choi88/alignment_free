import os
import yaml
import torch
import torch.optim as optim
from tqdm import tqdm
from datetime import datetime
import logging

from dataset.rgb_ir_dataset import get_dataloaders
from models.joint_model import JointFusionModel
from losses.fusion_loss import JointLoss

def load_config(config_path="config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def setup_logger(log_dir):
    """터미널 출력과 텍스트 파일 저장을 동시에 해주는 로거 설정"""
    logger = logging.getLogger("TrainLogger")
    logger.setLevel(logging.INFO)
    
    # 이전 핸들러가 남아있다면 제거 (중복 출력 방지)
    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

    # 1. 파일 핸들러 (train_log.txt에 저장)
    file_handler = logging.FileHandler(os.path.join(log_dir, 'train_log.txt'), encoding='utf-8')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # 2. 스트림 핸들러 (터미널에 출력)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger

def train():
    cfg = load_config("config.yaml")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # ==========================================
    # 🌟 새 실험 폴더 생성 (run_YYYYMMDD_HHMMSS)
    # ==========================================
    base_save_dir = cfg['training']['save_dir']
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base_save_dir, f"run_{current_time}")
    os.makedirs(run_dir, exist_ok=True)

    # 로거 세팅
    logger = setup_logger(run_dir)
    logger.info(f"🚀 학습 시작! 디바이스: {device}")
    logger.info(f"📁 이번 실험 결과는 '{run_dir}'에 저장됩니다.")

    # 사용한 config 내용도 로그에 남겨두면 나중에 비교하기 좋습니다.
    logger.info(f"⚙️ 하이퍼파라미터 설정: {cfg['training']} / Loss 가중치: {cfg['loss_weights']}")

    # 1. 데이터 로더 준비
    logger.info("데이터를 분할하고 로더를 준비합니다...")
    train_loader, val_loader = get_dataloaders(cfg)
    logger.info(f"Train 데이터 수: {len(train_loader.dataset)}개 / Val 데이터 수: {len(val_loader.dataset)}개")

    # 2. 모델 & Loss 세팅
    model = JointFusionModel(img_hw=tuple(cfg['dataset']['img_hw'])).to(device)
    criterion = JointLoss(
        wa=cfg['loss_weights']['w_align'], 
        wi=cfg['loss_weights']['w_int'], 
        wg=cfg['loss_weights']['w_grad']
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg['training']['learning_rate'])

    best_val_loss = float('inf')
    num_epochs = cfg['training']['num_epochs']

    for epoch in range(1, num_epochs + 1):
        # ========== [ TRAIN ] ==========
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch}/{num_epochs}] Train", leave=False)

        for batch in pbar:
            rgb, ir = batch['rgb'].to(device), batch['ir'].to(device)

            # 모델 추론 (IR을 워핑)
            fused_img, H_pred, ir_warp = model(rgb, ir)
            
            # Loss 계산 (원본 RGB와 워핑된 IR 비교)
            loss = criterion(fused_img, rgb, ir_warp)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        avg_train_loss = train_loss / len(train_loader)

        # ========== [ VALIDATION ] ==========
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                rgb, ir = batch['rgb'].to(device), batch['ir'].to(device)
                
                fused_img, H_pred, ir_warp = model(rgb, ir)
                loss = criterion(fused_img, rgb, ir_warp)
                
                val_loss += loss.item()
                
        avg_val_loss = val_loss / len(val_loader)
        
        # Epoch 결과 로그 기록
        logger.info(f"Epoch [{epoch}/{num_epochs}] 완료 - Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # 최고 성능 모델 갱신 (Val Loss 기준)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path = os.path.join(run_dir, 'best_joint_model.pth')
            torch.save(model.state_dict(), save_path)
            logger.info(f"🌟 최고 성능 갱신! 모델 저장됨: {save_path}")

    logger.info("🎉 학습 완료!")

if __name__ == '__main__':
    train()