"""
卓球ストローク分類モデルの学習スクリプト
4種類のストローク技術を分類: backhand_backspin, backhand_topspin, forehand_backspin, forehand_topspin
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2 as transforms
from torchvision.io import read_video
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import random
from transformers import VideoMAEModel, VideoMAEConfig
import warnings
warnings.filterwarnings('ignore')

# シード固定
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# ========================================
# データセットクラス
# ========================================
class StrokeDataset(Dataset):
    """
    卓球ストローク動画のデータセット
    30フレームの動画を読み込む（train13_2.pyと同じ方式）
    """
    def __init__(self, video_paths, labels, transform=None):
        self.video_paths = video_paths
        self.labels = labels
        self.transform = transform
        self.resize = transforms.Resize((224, 224))
        
    def __len__(self):
        return len(self.video_paths)
    
    def __getitem__(self, idx):
        # 動画読み込み
        video_path = self.video_paths[idx]
        label = self.labels[idx]
        
        # 動画を読み込む (shape: [T, H, W, C])
        video, _, _ = read_video(str(video_path), pts_unit='sec')
        
        # [T, H, W, C] -> [T, C, H, W]
        video = video.permute(0, 3, 1, 2)
        
        # 30フレームに調整（足りない場合は最後のフレームを複製、多い場合は切り捨て）
        target_frames = 30
        if video.shape[0] < target_frames:
            # 足りない場合は最後のフレームを複製
            padding = target_frames - video.shape[0]
            last_frame = video[-1:].repeat(padding, 1, 1, 1)
            video = torch.cat([video, last_frame], dim=0)
        elif video.shape[0] > target_frames:
            # 多い場合は最初の30フレームを使用
            video = video[:target_frames]
        
        # リサイズ: 224x224に変換
        video = self.resize(video)
        
        # Transform適用（train13_2.pyと同じ方式）
        if self.transform:
            video = self.transform(video)
        
        # [30, C, H, W] の形式で返す
        return video, label


# ========================================
# モデル定義
# ========================================
class StrokeClassifier(nn.Module):
    """
    ストローク分類モデル
    VideoMAE (最後4層のみfine-tuning) + 4段階の全結合層
    train13_2.pyの処理方法を参考に実装
    """
    def __init__(self, num_classes=4, hidden_dims=[512, 256, 128], dropout=0.3):
        super(StrokeClassifier, self).__init__()
        
        # 2フレームスライス
        self.slice_size = 2
        
        # VideoMAEのロード (ViT-base)
        model_name = "MCG-NJU/videomae-base-finetuned-kinetics"
        config = VideoMAEConfig.from_pretrained(model_name)
        config.num_frames = self.slice_size  # 2フレームに設定
        self.videomae = VideoMAEModel.from_pretrained(model_name, config=config)
        
        # 全パラメータを凍結
        for param in self.videomae.parameters():
            param.requires_grad = False
        
        # Encoderの最後4層のみ学習可能にする
        for param in self.videomae.encoder.layer[-4:].parameters():
            param.requires_grad = True
        
        print(f"VideoMAE: 最後4層のみ学習対象に設定しました")
        
        # 特徴量の次元
        feature_dim = self.videomae.config.hidden_size  # 768
        
        # 全結合層（4段階）
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dims[1], hidden_dims[2]),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dims[2], num_classes)
        )
    
    def forward(self, x):
        """
        x: [batch, 30, C, H, W] - 30フレームの動画
        train13_2.pyと同じ処理方法を使用
        """
        B, T, C, H, W = x.shape
        num_slices = T // self.slice_size  # 30 // 2 = 15スライス
        
        # 2フレームごとにスライス
        # [B, 30, C, H, W] -> [B, 15, 2, C, H, W]
        x = x.view(B, num_slices, self.slice_size, C, H, W)
        
        # [B, 15, 2, C, H, W] -> [B*15, 2, C, H, W]
        x = x.permute(0, 2, 1, 3, 4, 5).reshape(B * num_slices, self.slice_size, C, H, W)
        
        # VideoMAEで特徴抽出
        outputs = self.videomae(x)
        
        # train13_2.pyと同じ方法で特徴を取得
        # [CLS]トークン以外の平均を取る
        features = outputs.last_hidden_state[:, 1:, :].mean(dim=1)  # [B*15, 768]
        
        # [B*15, 768] -> [B, 15, 768]
        features = features.view(B, num_slices, -1)
        
        # 15スライスの特徴を平均
        aggregated_features = torch.mean(features, dim=1)  # [B, 768]
        
        # 分類
        logits = self.classifier(aggregated_features)
        return logits


# ========================================
# データ準備関数
# ========================================
def prepare_dataset(data_dir, train_ratio=0.8):
    """
    データセットを準備し、train/valに分割
    クラス別に分割して、バランスを保つ
    """
    data_dir = Path(data_dir)
    classes = ['backhand_backspin', 'backhand_topspin', 'forehand_backspin', 'forehand_topspin']
    class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
    
    train_paths, train_labels = [], []
    val_paths, val_labels = [], []
    
    # 各プレイヤー、各クラスごとにデータを収集
    for player in ['player1', 'player2']:
        player_dir = data_dir / player
        if not player_dir.exists():
            continue
        
        for cls in classes:
            cls_dir = player_dir / cls
            if not cls_dir.exists():
                continue
            
            # クラス内の動画ファイルを取得
            video_files = sorted(list(cls_dir.glob('*.mp4')))
            labels = [class_to_idx[cls]] * len(video_files)
            
            # train/val分割（クラス別に8:2）
            num_train = int(len(video_files) * train_ratio)
            
            # シャッフル
            indices = list(range(len(video_files)))
            random.shuffle(indices)
            
            train_indices = indices[:num_train]
            val_indices = indices[num_train:]
            
            # 分割
            train_paths.extend([video_files[i] for i in train_indices])
            train_labels.extend([labels[i] for i in train_indices])
            
            val_paths.extend([video_files[i] for i in val_indices])
            val_labels.extend([labels[i] for i in val_indices])
    
    print(f"Train samples: {len(train_paths)}")
    print(f"Val samples: {len(val_paths)}")
    
    # クラス分布を表示
    print("\nTrain class distribution:")
    for cls, idx in class_to_idx.items():
        count = sum([1 for label in train_labels if label == idx])
        print(f"  {cls}: {count}")
    
    print("\nVal class distribution:")
    for cls, idx in class_to_idx.items():
        count = sum([1 for label in val_labels if label == idx])
        print(f"  {cls}: {count}")
    
    return train_paths, train_labels, val_paths, val_labels, class_to_idx


# ========================================
# 学習・評価関数
# ========================================
def train_epoch(model, dataloader, criterion, optimizer, device):
    """
    1エポックの学習
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc="Training")
    for inputs, labels in pbar:
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({'loss': loss.item(), 'acc': 100 * correct / total})
    
    epoch_loss = running_loss / total
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device):
    """
    検証
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # 混合行列用のリスト
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Validation")
        for inputs, labels in pbar:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # 混合行列用にpredictionとlabelを保存
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'loss': loss.item(), 'acc': 100 * correct / total})
    
    epoch_loss = running_loss / total
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc, all_predictions, all_labels


# ========================================
# 可視化関数
# ========================================
def plot_training_curves(history, save_path):
    """
    Loss/Accuracyのカーブをプロット
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss
    ax1.plot(history['train_loss'], label='Train Loss')
    ax1.plot(history['val_loss'], label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss Curve')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy
    ax2.plot(history['train_acc'], label='Train Acc')
    ax2.plot(history['val_acc'], label='Val Acc')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy Curve')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Training curves saved to {save_path}")


def plot_confusion_matrix(predictions, labels, class_names, save_path):
    """
    混合行列をプロット
    """
    from sklearn.metrics import confusion_matrix
    import seaborn as sns
    
    # 混合行列を計算
    cm = confusion_matrix(labels, predictions)
    
    # プロット
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Confusion matrix saved to {save_path}")


# ========================================
# メイン学習関数
# ========================================
def main():
    # ========================================
    # ハイパーパラメータ設定
    # ========================================
    CONFIG = {
        'data_dir': '4strokes',  # データセットのパス
        'checkpoint_dir': 'checkpoints',
        'output_dir': 'outputs',
        'batch_size': 8,
        'num_epochs': 100,
        'learning_rate': 1e-4,
        'weight_decay': 1e-4,
        'num_classes': 4,
        'hidden_dims': [512, 256, 128],
        'dropout': 0.3,
        'early_stopping_patience': 10,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    }
    
    # ディレクトリ作成
    os.makedirs(CONFIG['checkpoint_dir'], exist_ok=True)
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    
    device = CONFIG['device']
    print(f"Using device: {device}")
    
    # ========================================
    # データ準備
    # ========================================
    print("\n=== Preparing Dataset ===")
    train_paths, train_labels, val_paths, val_labels, class_to_idx = prepare_dataset(
        CONFIG['data_dir'], train_ratio=0.8
    )
    
    # Transform定義（train13_2.pyと同じ）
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
    
    # Dataset作成
    train_dataset = StrokeDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = StrokeDataset(val_paths, val_labels, transform=val_transform)
    
    # DataLoader作成
    train_loader = DataLoader(
        train_dataset, 
        batch_size=CONFIG['batch_size'], 
        shuffle=True, 
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=CONFIG['batch_size'], 
        shuffle=False, 
        num_workers=4,
        pin_memory=True
    )
    
    # ========================================
    # モデル準備
    # ========================================
    print("\n=== Initializing Model ===")
    model = StrokeClassifier(
        num_classes=CONFIG['num_classes'],
        hidden_dims=CONFIG['hidden_dims'],
        dropout=CONFIG['dropout']
    ).to(device)
    
    # 損失関数とオプティマイザ
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CONFIG['learning_rate'],
        weight_decay=CONFIG['weight_decay']
    )
    
    # ========================================
    # 学習ループ
    # ========================================
    print("\n=== Starting Training ===")
    
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0.0
    patience_counter = 0
    
    for epoch in range(1, CONFIG['num_epochs'] + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{CONFIG['num_epochs']}")
        print(f"{'='*50}")
        
        # 学習
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        
        # 検証
        val_loss, val_acc, val_predictions, val_labels = validate(model, val_loader, criterion, device)
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # 履歴保存
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # チェックポイント保存
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'train_acc': train_acc,
            'val_acc': val_acc,
            'class_to_idx': class_to_idx,
            'config': CONFIG
        }
        
        checkpoint_path = os.path.join(CONFIG['checkpoint_dir'], f'checkpoint_epoch_{epoch}.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # Best Modelの保存
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_path = os.path.join(CONFIG['output_dir'], 'best_model.pth')
            torch.save(checkpoint, best_model_path)
            print(f"✓ Best model saved! Val Acc: {val_acc:.2f}%")
            patience_counter = 0
            
            # Best modelの混合行列を保存
            class_names = list(class_to_idx.keys())
            cm_path = os.path.join(CONFIG['output_dir'], 'confusion_matrix_best.png')
            plot_confusion_matrix(val_predictions, val_labels, class_names, cm_path)
        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{CONFIG['early_stopping_patience']}")
        
        # Early Stopping
        if patience_counter >= CONFIG['early_stopping_patience']:
            print(f"\nEarly stopping triggered after {epoch} epochs")
            break
    
    # ========================================
    # 結果保存
    # ========================================
    print("\n=== Saving Results ===")
    
    # 学習履歴をCSVで保存
    df_history = pd.DataFrame(history)
    history_path = os.path.join(CONFIG['output_dir'], 'training_log.csv')
    df_history.to_csv(history_path, index=False)
    print(f"Training log saved to {history_path}")
    
    # カーブをプロット
    curves_path = os.path.join(CONFIG['output_dir'], 'training_curves.png')
    plot_training_curves(history, curves_path)
    
    # 最終エポックの混合行列を保存
    class_names = list(class_to_idx.keys())
    cm_final_path = os.path.join(CONFIG['output_dir'], 'confusion_matrix_final.png')
    plot_confusion_matrix(val_predictions, val_labels, class_names, cm_final_path)
    
    print("\n=== Training Completed ===")
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"Best model saved at: {os.path.join(CONFIG['output_dir'], 'best_model.pth')}")
    print(f"Best model confusion matrix: {os.path.join(CONFIG['output_dir'], 'confusion_matrix_best.png')}")
    print(f"Final confusion matrix: {cm_final_path}")


if __name__ == '__main__':
    main()