# ViSTec モデル使用方法ガイド

このドキュメントは、ViSTecシステムで使用する2つのモデル（SegmentationModelとClassificationModel）の正しい使い方と、最適化されたパラメータ設定を記録したものです。

---

## 目次

1. [モデル概要](#モデル概要)
2. [最適化されたパラメータ設定](#最適化されたパラメータ設定)
3. [SegmentationModel（ストローク検出）](#segmentationmodelストローク検出)
4. [ClassificationModel（ストローク分類）](#classificationmodelストローク分類)
5. [動画読み込みと前処理](#動画読み込みと前処理)
6. [ピーク検出アルゴリズム](#ピーク検出アルゴリズム)
7. [評価指標と結果](#評価指標と結果)
8. [完全な推論フロー](#完全な推論フロー)
9. [重要な注意事項](#重要な注意事項)

---

## モデル概要

ViSTecシステムは2段階のパイプラインで構成されています：

```
動画入力
  ↓
[1] SegmentationModel: ストロークポイント検出（フレームごとの確率予測）
  ↓
[2] ピーク検出: 確率のピークからストロークポイントを抽出
  ↓
[3] 30フレーム抽出: 各ストロークポイント前後14+15フレーム
  ↓
[4] ClassificationModel: ストローク種類分類（BB/BT/FB/FT）
  ↓
ストロークシーケンス出力
```

### 使用モデル

- **ベースモデル**: `MCG-NJU/videomae-base-finetuned-kinetics`
- **フレームワーク**: PyTorch + Hugging Face Transformers
- **入力解像度**: 224x224
- **スライスサイズ**: 2フレーム（VideoMAEの入力単位）

---

## 最適化されたパラメータ設定

### グリッドサーチ履歴

| 回数 | 目的 | 結果 | パラメータ |
|------|------|------|-----------|
| 1回目 | tolerance=5, GT重複あり | pred/gt=1.00倍, MAE=39.86 | MIN_DISTANCE=10, PERCENTILE=85, PROMINENCE=0.1, SMOOTHING=9, TOLERANCE=7 |
| 2回目 | tolerance=10, シーケンシャルマッチング | pred/gt=0.97倍, MAE=44.01 | MIN_DISTANCE=20, PERCENTILE=90, PROMINENCE=0.2, SMOOTHING=7, TOLERANCE=3 |
| 3回目 | improved_edit_distance最適化 | improved_dist=4.88, pred/gt=0.99倍 | MIN_DISTANCE=20, PERCENTILE=70, PROMINENCE=0.2, SMOOTHING=5, TOLERANCE=3 |
| **4回目** | **FRAME_THRESHOLD=30設定** | **exact_match_with_frame=4.17%, improved_dist=4.38** | **MIN_DISTANCE=20, PERCENTILE=70, PROMINENCE=0.2, SMOOTHING=5, TOLERANCE=3, FRAME_THRESHOLD=30** |

**追加実験**: TOLERANCE=5,7、v3アルゴリズム（スコアベース）を試行 → 効果なし、元に戻す

### 現在の最適パラメータ（確定版）

```python
# ピーク検出パラメータ
MIN_DISTANCE = 20                      # ピーク間の最小距離（フレーム）
ADAPTIVE_THRESHOLD_PERCENTILE = 70    # 適応的閾値のパーセンタイル
MIN_PROMINENCE = 0.2                   # Scipyピーク検出の最小prominence
SMOOTHING_WINDOW = 5                   # Savitzky-Golayフィルタのウィンドウサイズ
TOLERANCE = 3                          # ピーク検証のtolerance（フレーム）
FRAME_THRESHOLD = 30                   # フレームタイミング一致判定の閾値（フレーム）

# フレーム抽出設定
FRAMES_BEFORE = 14                     # ストロークポイント前のフレーム数
FRAMES_AFTER = 15                      # ストロークポイント後のフレーム数
TOTAL_FRAMES = 30                      # 分類用の総フレーム数

# モデル設定
MODEL_NAME = "MCG-NJU/videomae-base-finetuned-kinetics"
FEATURE_DIM = 768
RESOLUTION = 224
EDGE_MARGIN = 30                       # 動画端からの除外マージン（フレーム）
```

### パラメータ選択の理由

1. **MIN_DISTANCE=20**: ストローク間隔を適切に保ち、過剰検出を防ぐ
2. **PERCENTILE=70**: adaptive peaksの検出感度を適度に設定
3. **TOLERANCE=3**: 他の手法（scipy, gradient）との一致判定を厳格に
4. **FRAME_THRESHOLD=30**: タイミング一致の許容範囲（1秒相当、30fps想定）
5. **SMOOTHING_WINDOW=5**: ノイズ除去と真のピーク保持のバランス

---

## SegmentationModel（ストローク検出）

### 目的

動画の各フレームに対して「ストロークポイントである確率」を予測します。

### モデル定義

```python
import torch
import torch.nn as nn
from transformers import VideoMAEModel, VideoMAEConfig

class SegmentationModel(nn.Module):
    """ストローク検出モデル"""

    def __init__(self, model_name: str, feature_dim: int, num_frames: int):
        super().__init__()
        self.num_frames = num_frames
        self.slice_size = 2  # VideoMAEは2フレーム単位で処理

        # VideoMAEの設定
        config = VideoMAEConfig.from_pretrained(model_name)
        config.num_frames = self.slice_size
        self.videomae = VideoMAEModel.from_pretrained(model_name, config=config)

        # エンコーダの最後の4層のみファインチューニング
        for param in self.videomae.parameters():
            param.requires_grad = False

        for param in self.videomae.encoder.layer[-4:].parameters():
            param.requires_grad = True

        # 分類ヘッド（2値分類：ストロークポイントか否か）
        self.fc_head = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),  # ⚠️ 最後のDropoutは0.2
            nn.Linear(128, self.slice_size)  # ⚠️ self.slice_sizeを出力
        )

    def forward(self, x):
        """
        フォワードパス

        Args:
            x: (B, T, C, H, W) - バッチ、フレーム数、チャンネル、高さ、幅

        Returns:
            predictions: (B, T) - 各フレームのストローク確率
        """
        B, T, C, H, W = x.shape
        num_slices = T // self.slice_size

        # (B, T, C, H, W) → (B, num_slices, slice_size, C, H, W)
        x = x.view(B, num_slices, self.slice_size, C, H, W)

        # (B, num_slices, slice_size, C, H, W) → (B, slice_size, num_slices, C, H, W)
        # → (B * num_slices, slice_size, C, H, W)
        x = x.permute(0, 2, 1, 3, 4, 5).reshape(B * num_slices, self.slice_size, C, H, W)

        # VideoMAEで特徴抽出
        outputs = self.videomae(x)

        # パッチトークン（CLSトークン除外）の平均を取得
        # ⚠️ [:, 0, :] ではなく [:, 1:, :] を使用
        features = outputs.last_hidden_state[:, 1:, :].mean(dim=1)

        # 分類ヘッドで予測
        slice_predictions = self.fc_head(features)  # (B * num_slices, slice_size)

        # (B * num_slices, slice_size) → (B, num_slices, slice_size) → (B, T)
        predictions = slice_predictions.view(B, num_slices, self.slice_size).flatten(start_dim=1)

        # ⚠️ Sigmoidを適用して確率に変換
        return torch.sigmoid(predictions)
```

### 使用方法

```python
# モデルのロード
seg_model = SegmentationModel(
    model_name="MCG-NJU/videomae-base-finetuned-kinetics",
    feature_dim=768,
    num_frames=30  # この値は使われない（動的に計算される）
).to(device)

checkpoint = torch.load("./seg/best_model_segmentation.pth",
                        map_location=device,
                        weights_only=False)
seg_model.load_state_dict(checkpoint['model_state_dict'])
seg_model.eval()

# 推論
with torch.no_grad():
    frames_batch = frames.unsqueeze(0).to(device)  # (1, T, C, H, W)
    predictions = seg_model(frames_batch)  # (1, T)
    predictions = predictions.squeeze(0).cpu().numpy()  # (T,)

# スムージング
from scipy.signal import savgol_filter

if len(predictions) > SMOOTHING_WINDOW:
    window_length = SMOOTHING_WINDOW
    if window_length % 2 == 0:
        window_length += 1
    predictions = savgol_filter(predictions, window_length, 2)
```

### 重要なポイント

1. **出力層は `self.slice_size` を出力**
   - ❌ `nn.Linear(128, 2)` ではダメ
   - ✅ `nn.Linear(128, self.slice_size)` が正解

2. **最後のDropoutは0.2**
   - ❌ `nn.Dropout(0.3)` ではダメ
   - ✅ `nn.Dropout(0.2)` が正解

3. **パッチトークンの平均を使用**
   - ❌ `[:, 0, :]` (CLSトークン) ではダメ
   - ✅ `[:, 1:, :]` (パッチトークン) が正解

4. **Sigmoidを適用**
   - 最終出力には必ず `torch.sigmoid()` を適用

5. **バッチ処理**
   - ループではなく、reshape + batch処理を使用

---

## ClassificationModel（ストローク分類）

### 目的

30フレームのストローク動画を4クラス（BB/BT/FB/FT）に分類します。

### クラス定義

```python
CLASSES = [
    'backhand_backspin',   # BB
    'backhand_topspin',    # BT
    'forehand_backspin',   # FB
    'forehand_topspin'     # FT
]

CLASS_TO_ABBREV = {
    'backhand_backspin': 'BB',
    'backhand_topspin': 'BT',
    'forehand_backspin': 'FB',
    'forehand_topspin': 'FT'
}

ABBREV_TO_CLASS = {v: k for k, v in CLASS_TO_ABBREV.items()}
```

### モデル定義

```python
class ClassificationModel(nn.Module):
    """ストローク分類モデル"""

    def __init__(self, model_name: str, num_classes: int = 4):
        super().__init__()
        self.slice_size = 2  # VideoMAEは2フレーム単位で処理

        # VideoMAEの設定
        config = VideoMAEConfig.from_pretrained(model_name)
        config.num_frames = self.slice_size
        self.videomae = VideoMAEModel.from_pretrained(model_name, config=config)

        # エンコーダの最後の4層のみファインチューニング
        for param in self.videomae.parameters():
            param.requires_grad = False

        for param in self.videomae.encoder.layer[-4:].parameters():
            param.requires_grad = True

        # ⚠️ feature_dimを動的に取得
        feature_dim = self.videomae.config.hidden_size

        # 分類ヘッド（4クラス分類）
        # ⚠️ self.classifier という名前で定義（fc_headではない）
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),  # ⚠️ ReLU使用（LayerNorm + GELUではない）
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        """
        フォワードパス

        Args:
            x: (B, T, C, H, W) - T=30フレーム

        Returns:
            logits: (B, num_classes) - 各クラスのスコア
        """
        B, T, C, H, W = x.shape
        num_slices = T // self.slice_size  # 30 // 2 = 15

        # (B, T, C, H, W) → (B, num_slices, slice_size, C, H, W)
        x = x.view(B, num_slices, self.slice_size, C, H, W)

        # (B, num_slices, slice_size, C, H, W) → (B, slice_size, num_slices, C, H, W)
        # → (B * num_slices, slice_size, C, H, W)
        x = x.permute(0, 2, 1, 3, 4, 5).reshape(B * num_slices, self.slice_size, C, H, W)

        # VideoMAEで特徴抽出
        outputs = self.videomae(x)

        # パッチトークン（CLSトークン除外）の平均を取得
        # ⚠️ [:, 0, :] ではなく [:, 1:, :] を使用
        features = outputs.last_hidden_state[:, 1:, :].mean(dim=1)

        # (B * num_slices, feature_dim) → (B, num_slices, feature_dim)
        features = features.view(B, num_slices, -1)

        # 全スライスの特徴を平均
        aggregated_features = torch.mean(features, dim=1)  # (B, feature_dim)

        # 分類
        logits = self.classifier(aggregated_features)

        return logits
```

### 使用方法

```python
# モデルのロード
cls_model = ClassificationModel(
    model_name="MCG-NJU/videomae-base-finetuned-kinetics",
    num_classes=4
).to(device)

checkpoint = torch.load("./cls/best_model_classification.pth",
                        map_location=device,
                        weights_only=False)
cls_model.load_state_dict(checkpoint['model_state_dict'])
cls_model.eval()

# 推論
with torch.no_grad():
    frames_batch = frames_30.unsqueeze(0).to(device)  # (1, 30, C, H, W)
    logits = cls_model(frames_batch)  # (1, 4)

    # ⚠️ Softmax → NumPy変換
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    # 予測クラスを取得
    class_idx = np.argmax(probs)
    class_name = CLASSES[class_idx]
    probability = probs[class_idx]

print(f"Predicted: {class_name} ({probability:.2%})")
```

### 重要なポイント

1. **分類ヘッドの名前は `self.classifier`**
   - ❌ `self.fc_head` ではダメ
   - ✅ `self.classifier` が正解（保存されたモデルと一致）

2. **活性化関数はReLU**
   - ❌ `LayerNorm + GELU` ではダメ
   - ✅ `ReLU` が正解

3. **feature_dimを動的に取得**
   - ✅ `feature_dim = self.videomae.config.hidden_size`

4. **パッチトークンの平均を使用**
   - ❌ `[:, 0, :]` (CLSトークン) ではダメ
   - ✅ `[:, 1:, :]` (パッチトークン) が正解

5. **バッチ処理（ループではない）**
   - ❌ forループで15スライスを個別処理はダメ
   - ✅ reshape + batch処理が正解

6. **Softmax + NumPy変換**
   - ✅ `torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()`

---

## 動画読み込みと前処理

### load_video() 関数

```python
import numpy as np
import torch
from decord import VideoReader, cpu
from torchvision.transforms import v2 as transforms
from typing import Tuple

def load_video(video_path: str, resolution: int) -> Tuple[torch.Tensor, int]:
    """
    動画をロードして前処理

    Args:
        video_path: 動画ファイルのパス
        resolution: 出力解像度（224を推奨）

    Returns:
        frames: (T, C, H, W) の前処理済みテンソル
        original_num_frames: 元のフレーム数
    """
    # ⚠️ width/heightを指定してVideoReaderで直接リサイズ
    vr = VideoReader(str(video_path), ctx=cpu(0),
                     width=resolution, height=resolution)
    original_num_frames = len(vr)

    # 全フレームを読み込み
    frames = vr.get_batch(range(original_num_frames)).asnumpy()

    # ⚠️ フレーム数を偶数にする（slice_size=2なので）
    if original_num_frames % 2 == 1:
        last_frame = frames[-1:, :, :, :]
        frames = np.concatenate([frames, last_frame], axis=0)

    # (T, H, W, C) → (T, C, H, W)
    frames = torch.from_numpy(frames).permute(0, 3, 1, 2)

    # 正規化
    transform = transforms.Compose([
        transforms.ToDtype(torch.float32, scale=True),  # [0, 255] → [0, 1]
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225]),  # ImageNet正規化
    ])

    frames = transform(frames)

    return frames, original_num_frames
```

### extract_30_frames() 関数

```python
def extract_30_frames(frames: torch.Tensor, center_frame: int,
                      frames_before: int = 14,
                      frames_after: int = 15) -> torch.Tensor:
    """
    ストロークポイントを中心に30フレーム分を抽出

    Args:
        frames: (T, C, H, W) の動画テンソル
        center_frame: ストロークポイントのフレーム番号
        frames_before: 前に取るフレーム数（デフォルト14）
        frames_after: 後に取るフレーム数（デフォルト15）

    Returns:
        extracted: (30, C, H, W) の30フレーム、範囲外ならNone
    """
    total_frames = frames.shape[0]

    start_frame = center_frame - frames_before
    end_frame = center_frame + frames_after + 1  # +1は範囲の終端

    # 範囲チェック
    if start_frame < 0 or end_frame > total_frames:
        return None

    extracted = frames[start_frame:end_frame]

    return extracted
```

### 重要なポイント

1. **VideoReaderで直接リサイズ**
   - ✅ `VideoReader(..., width=resolution, height=resolution)`
   - ❌ 後から `transforms.Resize()` を使わない

2. **フレーム数を偶数に**
   - slice_size=2なので、必ず偶数フレームにする

3. **正規化方法**
   - ✅ `transforms.ToDtype(torch.float32, scale=True)`
   - ❌ `torch.from_numpy(frames).float() / 255.0` は使わない

---

## ピーク検出アルゴリズム

### detect_peaks_adaptive_centered_ensemble_v2()

現在使用している最適なピーク検出アルゴリズムです。

```python
from scipy.signal import find_peaks
import numpy as np

def detect_peaks_adaptive_threshold(predictions: np.ndarray,
                                   percentile: int = 70,
                                   min_distance: int = 20) -> np.ndarray:
    """適応的閾値によるピーク検出"""
    threshold = np.percentile(predictions, percentile)
    peaks, _ = find_peaks(predictions, height=threshold, distance=min_distance)
    return peaks

def detect_peaks_scipy(predictions: np.ndarray,
                      min_distance: int = 100,
                      min_prominence: float = 0.3):
    """Scipyのピーク検出（高いprominence）"""
    peaks, properties = find_peaks(predictions,
                                  distance=min_distance,
                                  prominence=min_prominence)
    return peaks, properties

def detect_peaks_gradient_based(predictions: np.ndarray,
                                min_distance: int = 100) -> np.ndarray:
    """勾配ベースのピーク検出"""
    gradient = np.gradient(predictions)
    gradient_sign_changes = np.diff(np.sign(gradient))
    peak_candidates = np.where(gradient_sign_changes < 0)[0] + 1

    if len(peak_candidates) == 0:
        return np.array([])

    filtered_peaks = []
    for peak in peak_candidates:
        if len(filtered_peaks) == 0 or peak - filtered_peaks[-1] >= min_distance:
            filtered_peaks.append(peak)

    return np.array(filtered_peaks)

def detect_peaks_adaptive_centered_ensemble_v2(
    predictions: np.ndarray,
    min_distance: int = 20,
    percentile: int = 70,
    tolerance: int = 3
) -> np.ndarray:
    """
    適応的閾値中心アンサンブル v2

    3つの手法でピークを検出し、adaptive peaksを中心に検証する。
    support_count >= 2 (adaptive + 他手法1つ以上) のピークのみ採用。

    Args:
        predictions: SegmentationModelの出力（確率配列）
        min_distance: ピーク間の最小距離
        percentile: adaptive閾値のパーセンタイル
        tolerance: ピーク一致判定の許容範囲（フレーム）

    Returns:
        validated_peaks: 検証済みピークのインデックス配列
    """
    # 1. Adaptive peaks（中心）
    peaks_adaptive = detect_peaks_adaptive_threshold(predictions, percentile, min_distance)

    if len(peaks_adaptive) == 0:
        return np.array([])

    # 2. 検証用の他手法
    peaks_scipy, _ = detect_peaks_scipy(predictions, min_distance=min_distance * 5, min_prominence=0.3)
    peaks_gradient = detect_peaks_gradient_based(predictions, min_distance=min_distance * 5)

    # 3. Adaptive peaksを検証
    validated_peaks = []
    num_frames = len(predictions)
    edge_margin = 30

    for peak in peaks_adaptive:
        # エッジ除外
        if peak < edge_margin or peak >= num_frames - edge_margin:
            continue

        support_count = 1  # adaptive自身

        # Scipyからのサポート
        if len(peaks_scipy) > 0 and np.min(np.abs(peaks_scipy - peak)) <= tolerance:
            support_count += 1

        # Gradientからのサポート
        if len(peaks_gradient) > 0 and np.min(np.abs(peaks_gradient - peak)) <= tolerance:
            support_count += 1

        # 2つ以上の手法で支持されれば採用
        if support_count >= 2:
            validated_peaks.append(int(peak))

    return np.array(validated_peaks)
```

### アルゴリズムの特徴

1. **Adaptive peaks中心**: 最も感度の高いadaptive peaksを基準とする
2. **他手法で検証**: scipy（高prominence）とgradient（勾配変化）で二重チェック
3. **Support count閾値**: 2つ以上の手法で支持されたピークのみ採用
4. **エッジ除外**: 動画の最初と最後30フレームは除外

### 試行したが効果がなかった手法

- **TOLERANCE=5, 7**: より緩い一致判定 → 結果変わらず
- **v3アルゴリズム（スコアベース）**: 予測スコア上位を追加採用 → 過剰検出で悪化

---

## 評価指標と結果

### 評価指標

#### 1. Exact Match Rate (Sequence only)
ストロークシーケンス（種類のみ）が完全一致した動画の割合

#### 2. Exact Match Rate (Sequence + Frame timing)
ストロークシーケンスとフレームタイミングの両方が完全一致した動画の割合
- フレーム差が`FRAME_THRESHOLD`以内なら一致とみなす

#### 3. Edit Distance (type only)
ストロークシーケンス間の編集距離（Levenshtein距離）

#### 4. Edit Distance (type + timing) - improved_levenshtein_distance
ストローク種類とフレームタイミングを統合した編集距離
- 時系列制約: 予測が正解より前 → コスト999
- フレーム差が閾値以内: 属性ベースコスト
- フレーム差が閾値超: コスト4
- 挿入/削除コスト: 2

#### 5. Stroke-wise Metrics
各ストローク種類（BB/BT/FB/FT）ごとのPrecision/Recall/F1

### 現在の性能（24動画で評価）

```
[Exact Match Rate (Sequence only)]
  5/24 = 20.83%

[Exact Match Rate (Sequence + Frame timing)]
  1/24 = 4.17%

[Average Edit Distance (type only)]
  1.71

[Average Edit Distance (type + timing)]
  4.38

[Stroke-wise Metrics]

  BB (backhand_backspin):
    Recall:    33.33% (2/6)
    Precision: 22.22% (2/9)
    F1-score:  26.67%

  BT (backhand_topspin):
    Recall:    45.45% (5/11)
    Precision: 33.33% (5/15)
    F1-score:  38.46%

  FB (forehand_backspin):
    Recall:    0.00% (0/10)
    Precision: 0.00% (0/0)
    F1-score:  0.00%

  FT (forehand_topspin):
    Recall:    25.00% (2/8)
    Precision: 28.57% (2/7)
    F1-score:  26.67%
```

### 予測バランス

- **平均ストローク数**: GT=1.46個/動画, Pred=1.46個/動画
- **予測数比率**: pred/gt ≈ 0.99倍（ほぼ一致）

### 課題と限界

1. **フレームタイミング精度**: 平均45.7フレームの誤差（30fps想定で約1.5秒）
2. **FB（forehand_backspin）検出**: Recall 0%、このクラスは検出できていない
3. **ピーク検出の限界**: Segmentationモデルの出力精度が根本的な制約

---

## 完全な推論フロー

### 評価スクリプト（evaluate_search_parameter.py）

```python
import torch
import numpy as np
from pathlib import Path
from scipy.signal import savgol_filter

# ========================================
# 設定
# ========================================
MODEL_NAME = "MCG-NJU/videomae-base-finetuned-kinetics"
FEATURE_DIM = 768
RESOLUTION = 224
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

SEGMENTATION_MODEL_PATH = "./seg/best_model_segmentation.pth"
CLASSIFICATION_MODEL_PATH = "./cls/best_model_classification.pth"

# ピーク検出パラメータ（最適化済み）
MIN_DISTANCE = 20
ADAPTIVE_THRESHOLD_PERCENTILE = 70
MIN_PROMINENCE = 0.2
SMOOTHING_WINDOW = 5
TOLERANCE = 3
FRAME_THRESHOLD = 30

# フレーム抽出設定
FRAMES_BEFORE = 14
FRAMES_AFTER = 15

# 分類クラス
CLASSES = ['backhand_backspin', 'backhand_topspin',
           'forehand_backspin', 'forehand_topspin']

# ========================================
# 1. モデルロード
# ========================================
seg_model = SegmentationModel(MODEL_NAME, FEATURE_DIM, 30).to(DEVICE)
checkpoint = torch.load(SEGMENTATION_MODEL_PATH, map_location=DEVICE, weights_only=False)
seg_model.load_state_dict(checkpoint['model_state_dict'])
seg_model.eval()

cls_model = ClassificationModel(MODEL_NAME, num_classes=4).to(DEVICE)
checkpoint = torch.load(CLASSIFICATION_MODEL_PATH, map_location=DEVICE, weights_only=False)
cls_model.load_state_dict(checkpoint['model_state_dict'])
cls_model.eval()

# ========================================
# 2. 動画読み込み
# ========================================
video_path = "path/to/video.mp4"
frames, original_num_frames = load_video(video_path, RESOLUTION)
print(f"Loaded {original_num_frames} frames, shape: {frames.shape}")

# ========================================
# 3. ストロークポイント検出
# ========================================
with torch.no_grad():
    frames_batch = frames.unsqueeze(0).to(DEVICE)  # (1, T, C, H, W)
    predictions = seg_model(frames_batch)  # (1, T)
    predictions = predictions.squeeze(0).cpu().numpy()  # (T,)

# スムージング
if len(predictions) > SMOOTHING_WINDOW:
    window_length = SMOOTHING_WINDOW
    if window_length % 2 == 0:
        window_length += 1
    predictions = savgol_filter(predictions, window_length, 2)

# ピーク検出
stroke_points = detect_peaks_adaptive_centered_ensemble_v2(
    predictions,
    min_distance=MIN_DISTANCE,
    percentile=ADAPTIVE_THRESHOLD_PERCENTILE,
    tolerance=TOLERANCE
)

print(f"Detected {len(stroke_points)} stroke points: {stroke_points}")

# ========================================
# 4. ストローク分類
# ========================================
predicted_sequence = []
predicted_frames = []
predicted_probs = []

for stroke_point in stroke_points:
    # 30フレーム抽出
    frames_30 = extract_30_frames(frames, stroke_point,
                                  frames_before=FRAMES_BEFORE,
                                  frames_after=FRAMES_AFTER)

    if frames_30 is None:
        print(f"Skipping stroke point {stroke_point} (out of range)")
        continue

    # 分類
    with torch.no_grad():
        frames_batch = frames_30.unsqueeze(0).to(DEVICE)  # (1, 30, C, H, W)
        logits = cls_model(frames_batch)  # (1, 4)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    class_idx = np.argmax(probs)
    class_name = CLASSES[class_idx]
    probability = probs[class_idx]

    predicted_sequence.append(class_name)
    predicted_frames.append(int(stroke_point))
    predicted_probs.append(float(probability))

    print(f"Stroke at frame {stroke_point}: {class_name} ({probability:.2%})")

# ========================================
# 5. 結果
# ========================================
print(f"\nPredicted sequence: {predicted_sequence}")
print(f"Predicted frames: {predicted_frames}")
print(f"Predicted probabilities: {[f'{p:.4f}' for p in predicted_probs]}")
```

### 分析スクリプト（analyze_predictions.py）

```bash
# 単一動画の詳細分析
python analyze_predictions.py --video_id 18

# 全24動画を分析
python analyze_predictions.py --all
```

出力：
- `analysis_results/video_{id}/segmentation_analysis_{id}.png`: Segmentation予測の可視化
- `analysis_results/video_{id}/classification_analysis_{id}.png`: 分類結果の可視化
- `analysis_results/video_{id}/analysis_report_{id}.txt`: 分析レポート

---

## 重要な注意事項

### ❌ よくある間違い

1. **SegmentationModelのfc_head**
   ```python
   # ❌ 間違い
   nn.Linear(128, 2)
   nn.Dropout(0.3)

   # ✅ 正解
   nn.Linear(128, self.slice_size)
   nn.Dropout(0.2)
   ```

2. **ClassificationModelの名前**
   ```python
   # ❌ 間違い
   self.fc_head = nn.Sequential(...)

   # ✅ 正解
   self.classifier = nn.Sequential(...)
   ```

3. **ClassificationModelの活性化関数**
   ```python
   # ❌ 間違い
   nn.LayerNorm(512)
   nn.GELU()

   # ✅ 正解
   nn.ReLU()
   ```

4. **特徴抽出（両モデル共通）**
   ```python
   # ❌ 間違い（CLSトークン）
   features = outputs.last_hidden_state[:, 0, :]

   # ✅ 正解（パッチトークンの平均）
   features = outputs.last_hidden_state[:, 1:, :].mean(dim=1)
   ```

5. **ClassificationModelのforward（バッチ処理）**
   ```python
   # ❌ 間違い（ループ）
   for i in range(15):
       slice_frames = x[:, i*2:(i+1)*2, :, :, :]
       outputs = self.videomae(pixel_values=slice_frames)
       ...

   # ✅ 正解（バッチ処理）
   x = x.view(B, num_slices, self.slice_size, C, H, W)
   x = x.permute(0, 2, 1, 3, 4, 5).reshape(B * num_slices, self.slice_size, C, H, W)
   outputs = self.videomae(x)
   ```

6. **load_video()のリサイズ**
   ```python
   # ❌ 間違い
   vr = VideoReader(video_path, ctx=cpu(0))
   transform = transforms.Compose([
       transforms.Resize((resolution, resolution), antialias=True),
       ...
   ])

   # ✅ 正解
   vr = VideoReader(str(video_path), ctx=cpu(0),
                    width=resolution, height=resolution)
   transform = transforms.Compose([
       transforms.ToDtype(torch.float32, scale=True),
       ...
   ])
   ```

7. **classify_stroke()の出力**
   ```python
   # ❌ 間違い（Torchのまま）
   probs = torch.softmax(logits, dim=1)
   class_idx = torch.argmax(probs, dim=1).item()
   probability = probs[0, class_idx].item()

   # ✅ 正解（NumPy変換）
   probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
   class_idx = np.argmax(probs)
   probability = probs[class_idx]
   ```

### ✅ チェックリスト

新しいスクリプトを作成する際は、以下を必ず確認してください：

- [ ] **SegmentationModel**
  - [ ] `self.fc_head` の最終層: `nn.Linear(128, self.slice_size)`
  - [ ] 最終Dropout: `nn.Dropout(0.2)`
  - [ ] forward()でバッチ処理（ループなし）
  - [ ] `[:, 1:, :].mean(dim=1)` でパッチトークン平均
  - [ ] 出力に `torch.sigmoid()` を適用

- [ ] **ClassificationModel**
  - [ ] 分類ヘッド名: `self.classifier`
  - [ ] 活性化関数: `nn.ReLU()`
  - [ ] `feature_dim = self.videomae.config.hidden_size`
  - [ ] forward()でバッチ処理（ループなし）
  - [ ] `[:, 1:, :].mean(dim=1)` でパッチトークン平均

- [ ] **load_video()**
  - [ ] `VideoReader(..., width=resolution, height=resolution)`
  - [ ] `transforms.ToDtype(torch.float32, scale=True)`
  - [ ] フレーム数を偶数に調整

- [ ] **classify_stroke()**
  - [ ] `probs = torch.softmax(...).squeeze(0).cpu().numpy()`
  - [ ] `class_idx = np.argmax(probs)`

- [ ] **パラメータ設定**
  - [ ] MIN_DISTANCE = 20
  - [ ] ADAPTIVE_THRESHOLD_PERCENTILE = 70
  - [ ] TOLERANCE = 3
  - [ ] FRAME_THRESHOLD = 30
  - [ ] SMOOTHING_WINDOW = 5

---

## 参考ファイル

### 正しい実装

- **evaluate_search_parameter.py**: 評価・グリッドサーチスクリプト（最新パラメータ適用済み）
- **analyze_predictions.py**: 詳細分析ツール（可視化・レポート生成）
- **main.py**: 推論専用スクリプト（正しい実装）

### 出力ファイル

- **evaluation_results/evaluation_with_frame.csv**: 評価結果（予測確率含む）
- **grid_search_results.json**: グリッドサーチ結果（1,280パラメータセット）

---

## まとめ

このガイドを参考にすることで、以下を防ぐことができます：

1. モデル構造の不一致によるstate_dict読み込みエラー
2. forward()の実装ミスによる出力形状の不一致
3. 動画読み込みの前処理の違いによる予測結果の変化
4. ループベース実装によるパフォーマンス低下
5. 非最適なパラメータ使用による性能低下

**必ず evaluate_search_parameter.py と analyze_predictions.py の実装を参考にしてください。**

---

最終更新: 2025-11-24
パラメータバージョン: v4 (FRAME_THRESHOLD=30)
