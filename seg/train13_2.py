"""
train15.pyが意外と良くなってしまったので、損失関数は違うけどちょっと似せて実行してみる
改善版トレーニングスクリプト

主な変更点:
1. ピーク位置を直接回帰する補助タスクを追加
2. スライスサイズを4フレームに拡大（情報量増加）
3. 許容範囲を緩和（7→5→4フレーム）
4. より強力な損失関数（分布の形状 + ピーク位置）
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.transforms import v2 as transforms
from transformers import VideoMAEModel, VideoMAEConfig
import numpy as np
from decord import VideoReader, cpu
from tqdm import tqdm
from pathlib import Path
import random

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ==============================================================================
# 1. 設定値
# ==============================================================================
class Config:
    DATA_ROOT = Path("./4strokes")
    OUTPUT_DIR = Path("./training_outputs_improved_train13_2")
    
    RANDOM_SEED = 42
    NUM_FRAMES = 30
    RESOLUTION = 224
    
    MODEL_NAME = "MCG-NJU/videomae-base-finetuned-kinetics"
    FEATURE_DIM = 768
    
    BATCH_SIZE = 4
    
    # 改善版Curriculum Learning設定
    ### 変更：エポックと学習率
    CURRICULUM_STAGES = [
        {"sigma": 8, "epochs": 30, "lr": 8e-6, "tolerance": 7},   # より緩く
        {"sigma": 6, "epochs": 30, "lr": 5e-6, "tolerance": 5},
        {"sigma": 4, "epochs": 30, "lr": 2e-6, "tolerance": 4},
    ]
    
    WEIGHT_DECAY = 1e-4
    VALIDATION_SPLIT = 0.2
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    EARLY_STOPPING_PATIENCE = 12
    EARLY_STOPPING_MIN_DELTA = 0.0005


# ==============================================================================
# 2. 改善版損失関数（ピーク位置回帰を追加）
# ==============================================================================
class PeakRegressionLoss(nn.Module):
    """ピーク位置を直接回帰する損失"""
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
    
    def forward(self, predictions, targets):
        # 予測と正解のピーク位置を取得
        pred_peaks = torch.argmax(predictions, dim=1).float()
        true_peaks = torch.argmax(targets, dim=1).float()
        
        # フレーム数で正規化（0-1の範囲に）
        num_frames = predictions.shape[1]
        pred_peaks_normalized = pred_peaks / num_frames
        true_peaks_normalized = true_peaks / num_frames
        
        return self.mse(pred_peaks_normalized, true_peaks_normalized)


class ImprovedCombinedLoss(nn.Module):
    """分布の形状 + ピーク位置を同時に学習"""
    def __init__(self, shape_weight=0.4, peak_weight=0.6):
        super().__init__()
        self.shape_weight = shape_weight
        self.peak_weight = peak_weight
        self.bce = nn.BCELoss()
        self.peak_loss = PeakRegressionLoss()
    
    def forward(self, predictions, targets):
        # 分布の形状を学習
        shape_loss = self.bce(predictions, targets)
        
        # ピーク位置を直接学習
        peak_loss = self.peak_loss(predictions, targets)
        
        total_loss = self.shape_weight * shape_loss + self.peak_weight * peak_loss
        
        return total_loss, shape_loss.item(), peak_loss.item()


# ==============================================================================
# 3. データセット（変更なし）
# ==============================================================================
class StrokeDataset(Dataset):
    def __init__(self, video_root_dir, sigma, num_frames, transform=None):
        self.video_root_dir = Path(video_root_dir)
        self.label_root_dir = Path(f"./probabilities_data_sigma{sigma}")
        self.num_frames = num_frames
        self.transform = transform
        self.video_files = sorted(list(self.video_root_dir.rglob("*.mp4")))
        
        if not self.video_files:
            raise FileNotFoundError(f"動画ファイルが '{video_root_dir}' に見つかりませんでした。")
        
        if not self.label_root_dir.exists():
            raise FileNotFoundError(f"ラベルディレクトリ '{self.label_root_dir}' が見つかりません。")
    
    def __len__(self):
        return len(self.video_files)
    
    def __getitem__(self, idx):
        video_path = self.video_files[idx]
        vr = VideoReader(str(video_path), ctx=cpu(0), width=Config.RESOLUTION, height=Config.RESOLUTION)
        frames = vr.get_batch(range(self.num_frames)).asnumpy()
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2)
        
        if self.transform:
            frames = self.transform(frames)
        
        relative_path = video_path.relative_to(self.video_root_dir)
        video_stem = video_path.stem
        label_filename = f"{video_stem}_probabilities.txt"
        label_path = self.label_root_dir.joinpath(relative_path.parent, label_filename)
        
        target_labels = np.loadtxt(label_path, dtype=np.float32)
        return frames, torch.tensor(target_labels, dtype=torch.float32)


# ==============================================================================
# 4. 改善版モデル（4フレームスライス + ヘッド強化）
# ==============================================================================
class ImprovedStrokeDetectionModel(nn.Module):
    def __init__(self, model_name, feature_dim, num_frames):
        super().__init__()
        self.num_frames = num_frames
        
        # 2フレームスライスのまま（30で割り切れる）
        self.slice_size = 2
        config = VideoMAEConfig.from_pretrained(model_name)
        config.num_frames = self.slice_size
        self.videomae = VideoMAEModel.from_pretrained(model_name, config=config)
        
        # 全パラメータを凍結
        for param in self.videomae.parameters():
            param.requires_grad = False
        
        # 最後の3層をファインチューニング（増やす）
        ### 変更：4層に拡大
        for param in self.videomae.encoder.layer[-4:].parameters():
            param.requires_grad = True
        
        # より強力なヘッド（3段階の特徴抽出）
        self.fc_head = nn.Sequential(
            # 第1段階: 高次元特徴抽出
            nn.Linear(feature_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            
            # 第2段階: 中間特徴
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            
            # 第3段階: より細かい特徴
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
            
            # 出力層
            nn.Linear(128, self.slice_size)
        )
    
    def forward(self, x):
        B, T, C, H, W = x.shape
        num_slices = T // self.slice_size
        
        # 2フレームごとにスライス（確実に割り切れる）
        x = x.view(B, num_slices, self.slice_size, C, H, W)
        x = x.permute(0, 2, 1, 3, 4, 5).reshape(B * num_slices, self.slice_size, C, H, W)
        
        outputs = self.videomae(x)
        features = outputs.last_hidden_state[:, 1:, :].mean(dim=1)
        
        slice_predictions = self.fc_head(features)
        predictions = slice_predictions.view(B, num_slices, self.slice_size).flatten(start_dim=1)
        
        return torch.sigmoid(predictions)


# ==============================================================================
# 5. ユーティリティ関数
# ==============================================================================
def calculate_accuracy(predictions, labels, tolerance):
    """改善版Accuracy計算"""
    pred_peak_frames = torch.argmax(predictions, dim=1)
    true_peak_frames = torch.argmax(labels, dim=1)
    
    # ピーク値が低すぎる予測を除外
    pred_peak_values = torch.max(predictions, dim=1)[0]
    ### 変更：0.2に緩和
    valid_predictions = pred_peak_values > 0.2  # 閾値を設ける
    
    if valid_predictions.sum() == 0:
        return torch.tensor(0.0)
    
    correct_predictions = torch.abs(pred_peak_frames - true_peak_frames) <= tolerance
    correct_and_valid = correct_predictions & valid_predictions
    
    return correct_and_valid.float().sum() / valid_predictions.sum()


class EarlyStopping:
    def __init__(self, patience=12, min_delta=0.0005):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_acc = 0
        self.should_stop = False
    
    def __call__(self, val_acc):
        if val_acc > self.best_acc + self.min_delta:
            self.best_acc = val_acc
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        
        return self.should_stop


def save_training_curves(train_losses, val_losses, train_accs, val_accs, 
                         train_shape_losses, train_peak_losses, output_dir, stage_name):
    """改善版：損失の内訳も表示"""
    fig = plt.figure(figsize=(20, 5))
    
    # Total Loss
    ax1 = plt.subplot(1, 4, 1)
    ax1.plot(train_losses, label="Train Loss", color='blue')
    ax1.plot(val_losses, label="Val Loss", color='red')
    ax1.set_title(f"Total Loss - {stage_name}")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True)
    
    # Shape Loss
    ax2 = plt.subplot(1, 4, 2)
    ax2.plot(train_shape_losses, label="Shape Loss", color='green')
    ax2.set_title(f"Shape Loss - {stage_name}")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True)
    
    # Peak Loss
    ax3 = plt.subplot(1, 4, 3)
    ax3.plot(train_peak_losses, label="Peak Loss", color='orange')
    ax3.set_title(f"Peak Regression Loss - {stage_name}")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Loss")
    ax3.legend()
    ax3.grid(True)
    
    # Accuracy
    ax4 = plt.subplot(1, 4, 4)
    ax4.plot(train_accs, label="Train Acc", color='blue')
    ax4.plot(val_accs, label="Val Acc", color='red')
    ax4.set_title(f"Accuracy - {stage_name}")
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("Accuracy")
    ax4.set_ylim(0, 1.0)
    ax4.legend()
    ax4.grid(True)
    
    plt.tight_layout()
    plt.savefig(output_dir / f"training_curves_{stage_name}.png", dpi=100)
    plt.close()


# ==============================================================================
# 6. メイン学習ループ
# ==============================================================================
def train_stage(model, train_loader, val_loader, stage_config, stage_idx, optimizer, scheduler, output_dir):
    """改善版学習ループ"""
    criterion = ImprovedCombinedLoss()
    early_stopping = EarlyStopping(
        patience=Config.EARLY_STOPPING_PATIENCE,
        min_delta=Config.EARLY_STOPPING_MIN_DELTA
    )
    
    train_loss_history = []
    val_loss_history = []
    train_acc_history = []
    val_acc_history = []
    train_shape_loss_history = []
    train_peak_loss_history = []
    
    sigma = stage_config["sigma"]
    epochs = stage_config["epochs"]
    tolerance = stage_config["tolerance"]
    stage_name = f"Stage{stage_idx}_sigma{sigma}"
    
    print(f"\n{'='*70}")
    print(f"  {stage_name}: σ={sigma}, Epochs={epochs}, Tolerance=±{tolerance}フレーム")
    print(f"{'='*70}\n")
    
    best_val_acc = 0.0
    
    for epoch in range(1, epochs + 1):
        # --- Training ---
        model.train()
        running_train_loss = 0.0
        running_shape_loss = 0.0
        running_peak_loss = 0.0
        train_batch_accs = []
        
        train_bar = tqdm(train_loader, desc=f"[{stage_name}] Epoch {epoch}/{epochs} [Train]")
        for videos, labels in train_bar:
            videos, labels = videos.to(Config.DEVICE), labels.to(Config.DEVICE)
            
            optimizer.zero_grad()
            outputs = model(videos)
            
            # 改善版損失計算
            total_loss, shape_loss, peak_loss = criterion(outputs, labels)
            total_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            running_train_loss += total_loss.item()
            running_shape_loss += shape_loss
            running_peak_loss += peak_loss
            
            acc = calculate_accuracy(outputs, labels, tolerance)
            train_batch_accs.append(acc.item())
            train_bar.set_postfix(loss=total_loss.item(), acc=acc.item())
        
        epoch_train_loss = running_train_loss / len(train_loader)
        epoch_train_acc = np.mean(train_batch_accs)
        epoch_shape_loss = running_shape_loss / len(train_loader)
        epoch_peak_loss = running_peak_loss / len(train_loader)
        
        train_loss_history.append(epoch_train_loss)
        train_acc_history.append(epoch_train_acc)
        train_shape_loss_history.append(epoch_shape_loss)
        train_peak_loss_history.append(epoch_peak_loss)
        
        # --- Validation ---
        model.eval()
        running_val_loss = 0.0
        val_batch_accs = []
        
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f"[{stage_name}] Epoch {epoch}/{epochs} [Val]")
            for videos, labels in val_bar:
                videos, labels = videos.to(Config.DEVICE), labels.to(Config.DEVICE)
                outputs = model(videos)
                total_loss, _, _ = criterion(outputs, labels)
                running_val_loss += total_loss.item()
                acc = calculate_accuracy(outputs, labels, tolerance)
                val_batch_accs.append(acc.item())
                val_bar.set_postfix(loss=total_loss.item(), acc=acc.item())
        
        epoch_val_loss = running_val_loss / len(val_loader)
        epoch_val_acc = np.mean(val_batch_accs)
        val_loss_history.append(epoch_val_loss)
        val_acc_history.append(epoch_val_acc)
        
        scheduler.step()
        
        # 結果表示
        print(
            f"[{stage_name}] Epoch {epoch}/{epochs} -> "
            f"Train Loss: {epoch_train_loss:.4f} (Shape: {epoch_shape_loss:.4f}, Peak: {epoch_peak_loss:.4f}), "
            f"Train Acc: {epoch_train_acc:.4f}, "
            f"Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.4f}"
        )
        
        # ベストモデル保存（ステージごと）
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            checkpoint = {
                'epoch': epoch,
                'stage': stage_idx,
                'sigma': sigma,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': epoch_val_acc,
                'val_loss': epoch_val_loss,
                'train_acc': epoch_train_acc,
            }
            torch.save(checkpoint, output_dir / f"{stage_name}_best.pth")
            print(f"  ✅ Best model saved! Val Acc: {epoch_val_acc:.4f}")
        
        # 定期保存（5エポックごと）
        if epoch % 5 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_acc': epoch_val_acc,
            }, output_dir / f"{stage_name}_epoch{epoch}.pth")
        
        # Early Stopping
        if early_stopping(epoch_val_acc):
            print(f"\n⚠️  Early Stopping at epoch {epoch}")
            break
    
    # グラフ保存
    save_training_curves(
        train_loss_history, val_loss_history,
        train_acc_history, val_acc_history,
        train_shape_loss_history, train_peak_loss_history,
        output_dir, stage_name
    )
    
    return model


def main():
    print(f"Using device: {Config.DEVICE}")
    Config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    torch.manual_seed(Config.RANDOM_SEED)
    np.random.seed(Config.RANDOM_SEED)
    random.seed(Config.RANDOM_SEED)
    
    # データ拡張
    train_transform = transforms.Compose([
        transforms.ToDtype(torch.float32, scale=True),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    val_transform = transforms.Compose([
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # モデル初期化
    model = ImprovedStrokeDetectionModel(
        Config.MODEL_NAME,
        Config.FEATURE_DIM,
        Config.NUM_FRAMES
    ).to(Config.DEVICE)
    
    # 全ステージを通したベストモデルを追跡
    global_best_acc = 0.0
    global_best_stage = None
    
    # Curriculum Learning
    for stage_idx, stage_config in enumerate(Config.CURRICULUM_STAGES, start=1):
        sigma = stage_config["sigma"]
        lr = stage_config["lr"]
        epochs = stage_config["epochs"]
        
        full_dataset = StrokeDataset(Config.DATA_ROOT, sigma=sigma, num_frames=Config.NUM_FRAMES)
        val_size = int(len(full_dataset) * Config.VALIDATION_SPLIT)
        train_size = len(full_dataset) - val_size
        
        indices = torch.randperm(len(full_dataset)).tolist()
        train_indices, val_indices = indices[:train_size], indices[train_size:]
        
        train_dataset = StrokeDataset(Config.DATA_ROOT, sigma, Config.NUM_FRAMES, transform=train_transform)
        val_dataset = StrokeDataset(Config.DATA_ROOT, sigma, Config.NUM_FRAMES, transform=val_transform)
        
        train_subset = Subset(train_dataset, train_indices)
        val_subset = Subset(val_dataset, val_indices)
        
        train_loader = DataLoader(train_subset, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_subset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=0)
        
        params_to_update = list(model.fc_head.parameters()) + \
                          list(model.videomae.encoder.layer[-3:].parameters())
        optimizer = optim.AdamW(params_to_update, lr=lr, weight_decay=Config.WEIGHT_DECAY)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)
        
        model = train_stage(
            model, train_loader, val_loader, stage_config,
            stage_idx, optimizer, scheduler, Config.OUTPUT_DIR
        )
        
        # 各ステージ終了後、そのステージのベストモデルをロード
        stage_best_path = Config.OUTPUT_DIR / f"Stage{stage_idx}_sigma{sigma}_best.pth"
        if stage_best_path.exists():
            checkpoint = torch.load(stage_best_path, weights_only=False)
            stage_best_acc = checkpoint['val_acc']
            
            # 全ステージ通してのベストを更新
            if stage_best_acc > global_best_acc:
                global_best_acc = stage_best_acc
                global_best_stage = stage_idx
                
                # 最良モデルをコピー
                import shutil
                shutil.copy(stage_best_path, Config.OUTPUT_DIR / "best_model.pth")
                print(f"\n🏆 Global best model updated! Stage{stage_idx}, Acc: {stage_best_acc:.4f}")
    
    print("\n" + "="*70)
    print("✅ すべての学習が完了しました！")
    print("="*70)
    print(f"\n📊 最終結果:")
    print(f"  - 最高精度: {global_best_acc:.4f} (Stage {global_best_stage})")
    print(f"  - ベストモデル: {Config.OUTPUT_DIR}/best_model.pth")
    print(f"  - 各ステージのベスト:")
    for stage_idx in range(1, len(Config.CURRICULUM_STAGES) + 1):
        sigma = Config.CURRICULUM_STAGES[stage_idx - 1]["sigma"]
        stage_path = Config.OUTPUT_DIR / f"Stage{stage_idx}_sigma{sigma}_best.pth"
        if stage_path.exists():
            checkpoint = torch.load(stage_path, weights_only=False)
            print(f"    Stage{stage_idx} (σ={sigma}): {checkpoint['val_acc']:.4f} (Epoch {checkpoint['epoch']})")
    print(f"\n💾 保存場所: {Config.OUTPUT_DIR}")

if __name__ == '__main__':
    main()


"""
======================================================================
✅ すべての学習が完了しました！
======================================================================

📊 最終結果:
  - 最高精度: 0.9676 (Stage 3)
  - ベストモデル: training_outputs_improved_train13_2/best_model.pth
  - 各ステージのベスト:
    Stage1 (σ=8): 0.7176 (Epoch 19)
    Stage2 (σ=6): 0.9120 (Epoch 2)
    Stage3 (σ=4): 0.9676 (Epoch 1)

💾 保存場所: training_outputs_improved_train13_2
"""