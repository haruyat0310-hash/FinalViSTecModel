# 最終ピーク検出手法ドキュメント

## 概要

このドキュメントは、動画からストローク（打法）を検出するための最終的なピーク検出手法をまとめたものです。
他の生成AIがこのドキュメントを読んで、同じ機能を持つコードを生成できるように詳細に記述しています。

---

## 1. 全体の流れ

```
動画入力
  ↓
VideoMAEモデルで各フレームの確率予測
  ↓
Savitzky-Golayフィルタでノイズ除去
  ↓
適応的閾値中心アンサンブル v2 でピーク検出
  ↓
検出されたストロークフレーム番号を出力
```

---

## 2. 使用モデル

### モデルアーキテクチャ

**ベースモデル**: `MCG-NJU/videomae-base-finetuned-kinetics` (Hugging Face Transformers)

**カスタムモデル構造**:
```python
class ImprovedStrokeDetectionModel(nn.Module):
    def __init__(self, model_name: str, feature_dim: int, num_frames: int):
        super().__init__()
        self.num_frames = num_frames
        self.slice_size = 2  # 重要: 2フレームずつスライス処理

        # VideoMAE設定
        config = VideoMAEConfig.from_pretrained(model_name)
        config.num_frames = self.slice_size
        self.videomae = VideoMAEModel.from_pretrained(model_name, config=config)

        # VideoMAEの大部分を凍結（最後の4層のみ学習可能）
        for param in self.videomae.parameters():
            param.requires_grad = False
        for param in self.videomae.encoder.layer[-4:].parameters():
            param.requires_grad = True

        # 分類ヘッド（fc_head）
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
            nn.Dropout(0.2),
            nn.Linear(128, self.slice_size)  # 出力: 2フレーム分の予測
        )

    def forward(self, x):
        # x: [B, T, C, H, W]
        B, T, C, H, W = x.shape
        num_slices = T // self.slice_size

        # 2フレームずつスライスに分割
        x = x.view(B, num_slices, self.slice_size, C, H, W)
        x = x.permute(0, 2, 1, 3, 4, 5).reshape(B * num_slices, self.slice_size, C, H, W)

        # VideoMAEで特徴抽出
        outputs = self.videomae(x)
        features = outputs.last_hidden_state[:, 1:, :].mean(dim=1)

        # 分類ヘッドで確率予測
        slice_predictions = self.fc_head(features)
        predictions = slice_predictions.view(B, num_slices, self.slice_size).flatten(start_dim=1)

        return torch.sigmoid(predictions)
```

### モデルパラメータ

- **feature_dim**: 768
- **num_frames**: 30（動画の総フレーム数に応じて変わるが、学習時は30）
- **slice_size**: 2（固定）
- **チェックポイントパス**: `./training_outputs_improved_train13_2/best_model.pth`

---

## 3. 動画の前処理

### 動画読み込み

```python
from decord import VideoReader, cpu
import torch
from torchvision import transforms

def load_and_preprocess_video(video_path: str, resolution: int = 224):
    """
    動画を読み込んで前処理

    Args:
        video_path: 動画ファイルのパス
        resolution: リサイズ後の解像度（224x224）

    Returns:
        frames: 前処理済みのフレームテンソル [T, C, H, W]
        num_frames: フレーム数
    """
    # Decordで動画読み込み（自動的に224x224にリサイズ）
    vr = VideoReader(str(video_path), ctx=cpu(0), width=resolution, height=resolution)
    num_frames = len(vr)

    # 全フレーム取得
    frames = vr.get_batch(range(num_frames)).asnumpy()

    # フレーム数が奇数の場合、最後のフレームを複製して偶数にする
    # （slice_size=2のため、偶数フレーム必須）
    if num_frames % 2 == 1:
        last_frame = frames[-1:, :, :, :]
        frames = np.concatenate([frames, last_frame], axis=0)
        num_frames = len(frames)

    # NumPy配列をPyTorchテンソルに変換 [T, H, W, C] -> [T, C, H, W]
    frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0

    # 正規化（ImageNet統計値）
    transform = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    frames = transform(frames)
    return frames, num_frames
```

### モデルで確率予測

```python
# モデルロード
checkpoint = torch.load(model_path, map_location=device, weights_only=False)
model = ImprovedStrokeDetectionModel(model_name, feature_dim=768, num_frames=30).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 動画読み込み
frames, num_frames = load_and_preprocess_video(video_path, resolution=224)
frames = frames.unsqueeze(0).to(device)  # バッチ次元追加 [1, T, C, H, W]

# 予測
with torch.no_grad():
    predictions = model(frames)  # [1, T]

predictions = predictions.cpu().numpy()[0]  # [T]
```

---

## 4. ノイズ除去（Savitzky-Golayフィルタ）

予測確率にはノイズが含まれるため、Savitzky-Golayフィルタで平滑化します。

```python
from scipy.signal import savgol_filter

def smooth_predictions(predictions: np.ndarray, window_length: int = 5) -> np.ndarray:
    """
    Savitzky-Golayフィルタでノイズ除去

    Args:
        predictions: 予測確率配列 [T]
        window_length: ウィンドウサイズ（奇数）デフォルト=5

    Returns:
        smoothed: 平滑化された予測確率 [T]
    """
    if len(predictions) < window_length:
        return predictions

    # window_lengthは奇数である必要がある
    if window_length % 2 == 0:
        window_length += 1

    return savgol_filter(predictions, window_length, 2)  # 2次多項式
```

**パラメータ**:
- `window_length`: 5（固定）
- `polyorder`: 2（2次多項式フィット）

---

## 5. ピーク検出手法：適応的閾値中心アンサンブル v2

### 概要

**適応的閾値中心アンサンブル v2** は、以下の3つの手法を組み合わせたアンサンブル手法です：

1. **適応的閾値**（基準となる候補検出器）
2. **scipy.find_peaks**（検証器1）
3. **勾配ベース**（検証器2）

### アルゴリズム

```
1. 適応的閾値で候補ピークを広く検出（高感度）
   ↓
2. 各候補について、近く（tolerance=5フレーム以内）に
   scipyまたは勾配ベースが検出したピークがあるか確認
   ↓
3. 2つ以上の手法でサポートされている候補のみを採用
   （適応的閾値 + scipy または gradient）
   ↓
4. 動画の最初と最後の30フレームは除外
   ↓
5. 最終的な検出ピーク（ストロークフレーム）
```

### 実装

#### 5.1 適応的閾値検出

```python
def detect_peaks_adaptive_threshold(predictions: np.ndarray,
                                    percentile: int = 80,
                                    min_distance: int = 10) -> np.ndarray:
    """
    適応的閾値ベースのピーク検出

    Args:
        predictions: 予測確率配列 [T]
        percentile: パーセンタイル閾値（デフォルト: 80 = 上位20%）
        min_distance: 最小距離制約（デフォルト: 10フレーム）

    Returns:
        peaks: 検出されたピークのインデックス配列
    """
    # percentileで閾値を決定
    threshold = np.percentile(predictions, percentile)
    above_threshold = predictions >= threshold

    # 閾値を超える連続区間ごとに最大値を選択
    peaks = []
    i = 0
    while i < len(above_threshold):
        if above_threshold[i]:
            start = i
            # 連続する区間を見つける
            while i < len(above_threshold) and above_threshold[i]:
                i += 1
            end = i

            # 区間内の最大値を選択
            segment = predictions[start:end]
            local_peak = start + np.argmax(segment)
            peaks.append(local_peak)
        else:
            i += 1

    if len(peaks) <= 1:
        return np.array(peaks)

    # 最小距離制約を適用
    filtered_peaks = [peaks[0]]
    for peak in peaks[1:]:
        if peak - filtered_peaks[-1] >= min_distance:
            filtered_peaks.append(peak)
        else:
            # 距離が近い場合、確率値が高い方を採用
            if predictions[peak] > predictions[filtered_peaks[-1]]:
                filtered_peaks[-1] = peak

    return np.array(filtered_peaks)
```

**パラメータ**:
- `percentile`: **80**（上位20%を候補として検出）
- `min_distance`: **10**

#### 5.2 scipy.find_peaks

```python
from scipy.signal import find_peaks

def detect_peaks_scipy(predictions: np.ndarray,
                       min_distance: int = 50,
                       min_prominence: float = 0.3) -> Tuple[np.ndarray, dict]:
    """
    scipyのfind_peaksを使用したピーク検出

    Args:
        predictions: 予測確率配列 [T]
        min_distance: 最小距離制約（デフォルト: 50フレーム）
        min_prominence: 最小突出度（デフォルト: 0.3）

    Returns:
        peaks: 検出されたピークのインデックス配列
        properties: ピークの特性情報
    """
    peaks, properties = find_peaks(
        predictions,
        distance=min_distance,
        prominence=min_prominence
    )
    return peaks, properties
```

**パラメータ**:
- `min_distance`: **50**（`Config.MIN_DISTANCE * 5` = 10 * 5）
- `min_prominence`: **0.3**

#### 5.3 勾配ベース検出

```python
def detect_peaks_gradient_based(predictions: np.ndarray,
                                min_distance: int = 50) -> np.ndarray:
    """
    勾配ベースのピーク検出

    微分値がプラスからマイナスに変わる点（ゼロ交差）をピークとして検出

    Args:
        predictions: 予測確率配列 [T]
        min_distance: 最小距離制約（デフォルト: 50フレーム）

    Returns:
        peaks: 検出されたピークのインデックス配列
    """
    # 1次微分を計算
    gradient = np.gradient(predictions)

    # ゼロ交差点を検出（プラス→マイナス）
    zero_crossings = []
    for i in range(len(gradient) - 1):
        if gradient[i] > 0 and gradient[i + 1] <= 0:
            zero_crossings.append(i)

    if len(zero_crossings) == 0:
        return np.array([])

    # 重複除去
    unique_peaks = sorted(list(set(zero_crossings)))

    # 確率値でソート（高い順）
    peaks_sorted_by_prob = sorted(unique_peaks, key=lambda x: predictions[x], reverse=True)

    # 最小距離制約を適用（確率値が高い順に選択）
    filtered_peaks = []
    for peak in peaks_sorted_by_prob:
        if all(abs(peak - selected) >= min_distance for selected in filtered_peaks):
            filtered_peaks.append(peak)

    # フレーム順でソート
    filtered_peaks = sorted(filtered_peaks)

    return np.array(filtered_peaks)
```

**パラメータ**:
- `min_distance`: **50**（`Config.MIN_DISTANCE * 5` = 10 * 5）

#### 5.4 適応的閾値中心アンサンブル v2（最終手法）

```python
def detect_peaks_adaptive_centered_ensemble_v2(predictions: np.ndarray,
                                                min_distance: int = 10,
                                                percentile: int = 80,
                                                tolerance: int = 5) -> Tuple[np.ndarray, dict]:
    """
    適応的閾値中心のアンサンブル v2（scipy + gradientで検証）

    アルゴリズム:
    1. 適応的閾値で候補を検出（基準）
    2. scipyとgradientで近くにピークがあるか検証
    3. 2つ以上の手法でサポートされている候補のみ採用
    4. 最初と最後の30フレームは除外

    Args:
        predictions: 予測確率配列 [T]
        min_distance: 最小距離制約（デフォルト: 10）
        percentile: 適応的閾値のパーセンタイル（デフォルト: 80）
        tolerance: 近傍範囲（デフォルト: 5フレーム）

    Returns:
        validated_peaks: 最終的な検出ピーク配列
        details: 各手法の検出結果の詳細
    """
    # 1. 適応的閾値で候補を検出（基準）
    peaks_adaptive = detect_peaks_adaptive_threshold(predictions, percentile, min_distance)

    if len(peaks_adaptive) == 0:
        return np.array([]), {
            'adaptive': peaks_adaptive,
            'scipy': np.array([]),
            'gradient': np.array([])
        }

    # 2. 他の手法でも検出
    peaks_scipy, _ = detect_peaks_scipy(predictions, min_distance * 5, min_prominence=0.3)
    peaks_gradient = detect_peaks_gradient_based(predictions, min_distance * 5)

    # 3. 適応的閾値の各ピークを検証
    validated_peaks = []
    num_frames = len(predictions)
    edge_margin = 30  # 最初と最後の30フレームを除外

    for peak in peaks_adaptive:
        # 最初と最後の30フレームは除外
        if peak < edge_margin or peak >= num_frames - edge_margin:
            continue

        support_count = 1  # 適応的閾値で既に検出済み

        # scipyで近く（tolerance範囲内）に検出があるか
        if len(peaks_scipy) > 0 and np.min(np.abs(peaks_scipy - peak)) <= tolerance:
            support_count += 1

        # 勾配ベースで近く（tolerance範囲内）に検出があるか
        if len(peaks_gradient) > 0 and np.min(np.abs(peaks_gradient - peak)) <= tolerance:
            support_count += 1

        # 2つ以上の手法でサポートされていれば採用
        # （適応的閾値 + 他の1つ以上）
        if support_count >= 2:
            validated_peaks.append(int(peak))

    return np.array(validated_peaks), {
        'adaptive': peaks_adaptive,
        'scipy': peaks_scipy,
        'gradient': peaks_gradient
    }
```

**パラメータ**:
- `min_distance`: **10**
- `percentile`: **80**
- `tolerance`: **5**
- `edge_margin`: **30**（最初と最後の30フレームを除外）
- `support_count_threshold`: **2**（2つ以上の手法で同意が必要）

**scipy/gradientのパラメータ**:
- `scipy.min_distance`: **50**（= min_distance * 5）
- `scipy.min_prominence`: **0.3**
- `gradient.min_distance`: **50**（= min_distance * 5）

---

## 6. 完全な実装例

```python
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from decord import VideoReader, cpu
from torchvision import transforms
from transformers import VideoMAEConfig, VideoMAEModel
from scipy.signal import find_peaks, savgol_filter
from typing import Tuple

# モデル定義（セクション2参照）
class ImprovedStrokeDetectionModel(nn.Module):
    # ... （省略、セクション2のコード）
    pass

# 前処理関数（セクション3参照）
def load_and_preprocess_video(video_path: str, resolution: int = 224):
    # ... （省略、セクション3のコード）
    pass

# ノイズ除去（セクション4参照）
def smooth_predictions(predictions: np.ndarray, window_length: int = 5):
    # ... （省略、セクション4のコード）
    pass

# ピーク検出関数（セクション5参照）
def detect_peaks_adaptive_threshold(predictions, percentile=80, min_distance=10):
    # ... （省略、セクション5.1のコード）
    pass

def detect_peaks_scipy(predictions, min_distance=50, min_prominence=0.3):
    # ... （省略、セクション5.2のコード）
    pass

def detect_peaks_gradient_based(predictions, min_distance=50):
    # ... （省略、セクション5.3のコード）
    pass

def detect_peaks_adaptive_centered_ensemble_v2(predictions, min_distance=10, percentile=80, tolerance=5):
    # ... （省略、セクション5.4のコード）
    pass

# メイン処理
def main():
    # 設定
    video_path = "test_video.mp4"
    model_path = "./training_outputs_improved_train13_2/best_model.pth"
    model_name = "MCG-NJU/videomae-base-finetuned-kinetics"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. モデルロード
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model = ImprovedStrokeDetectionModel(model_name, feature_dim=768, num_frames=30).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 2. 動画読み込みと前処理
    frames, num_frames = load_and_preprocess_video(video_path, resolution=224)
    frames = frames.unsqueeze(0).to(device)

    # 3. 予測
    with torch.no_grad():
        predictions = model(frames)
    predictions = predictions.cpu().numpy()[0]

    # 4. ノイズ除去
    smoothed = smooth_predictions(predictions, window_length=5)

    # 5. ピーク検出
    peaks, details = detect_peaks_adaptive_centered_ensemble_v2(
        smoothed,
        min_distance=10,
        percentile=80,
        tolerance=5
    )

    # 6. 結果出力
    print(f"検出されたストローク数: {len(peaks)}")
    print(f"ストロークフレーム: {peaks}")

    return peaks

if __name__ == "__main__":
    detected_strokes = main()
```

---

## 7. パラメータ一覧

### グローバルパラメータ

| パラメータ | 値 | 説明 |
|----------|-----|------|
| `RESOLUTION` | 224 | 動画のリサイズ解像度 |
| `FEATURE_DIM` | 768 | VideoMAEの特徴次元 |
| `SMOOTHING_WINDOW` | 5 | Savitzky-Golayフィルタのウィンドウサイズ |
| `SLICE_SIZE` | 2 | モデルのスライスサイズ（固定） |

### ピーク検出パラメータ

#### 適応的閾値
| パラメータ | 値 | 説明 |
|----------|-----|------|
| `percentile` | 80 | パーセンタイル閾値（上位20%） |
| `min_distance` | 10 | 最小距離制約 |

#### scipy.find_peaks
| パラメータ | 値 | 説明 |
|----------|-----|------|
| `min_distance` | 50 | 最小距離制約（= 10 * 5） |
| `min_prominence` | 0.3 | 最小突出度 |

#### 勾配ベース
| パラメータ | 値 | 説明 |
|----------|-----|------|
| `min_distance` | 50 | 最小距離制約（= 10 * 5） |

#### アンサンブル v2
| パラメータ | 値 | 説明 |
|----------|-----|------|
| `min_distance` | 10 | 基準となる最小距離 |
| `percentile` | 80 | 適応的閾値のパーセンタイル |
| `tolerance` | 5 | 近傍範囲（フレーム） |
| `edge_margin` | 30 | 動画の最初/最後の除外フレーム数 |
| `support_count_threshold` | 2 | 必要なサポート数（2つ以上） |

---

## 8. 注意事項

### 8.1 フレーム数の制約

- **モデルは2フレームごとにスライス処理**を行うため、入力動画のフレーム数は**偶数**である必要があります
- 奇数フレームの場合、自動的に最後のフレームを複製して偶数にします

### 8.2 エッジフレームの除外

- 動画の**最初の30フレーム**と**最後の30フレーム**は、打法が含まれないと仮定して除外されます
- この範囲内で検出されたピークは自動的に無視されます

### 8.3 パラメータチューニング

現在のパラメータ設定（tolerance=5, percentile=80）で十分な性能が得られていますが、
データセットによっては以下の調整が有効な場合があります：

- **過検出が多い場合**:
  - `tolerance`を小さく（3, 2など）
  - `percentile`を大きく（85, 90など）
  - `support_count_threshold`を3に（全手法の同意が必要）

- **見逃しが多い場合**:
  - `tolerance`を大きく（7, 10など）
  - `percentile`を小さく（75, 70など）

### 8.4 モデルチェックポイント

- 使用するチェックポイント: `./training_outputs_improved_train13_2/best_model.pth`
- このチェックポイントには`model_state_dict`キーでモデルの重みが保存されています
- 他の情報（`val_acc`など）も含まれる場合があります

---

## 9. 期待される性能

- **Precision（適合率）**: 検出したピークのうち、実際の正解に近いものの割合
- **Recall（再現率）**: 実際の正解のうち、検出できたものの割合
- **F1スコア**: PrecisionとRecallの調和平均

現在の設定では、過検出を抑えつつ高いRecallを維持することを重視しています。

---

## 10. ライブラリ依存関係

```
torch>=2.0.0
torchvision>=0.15.0
transformers>=4.30.0
decord>=0.6.0
scipy>=1.10.0
numpy>=1.24.0
```

---

## 11. ライセンスと著作権

このドキュメントで説明されている手法は、研究・開発目的で自由に使用できます。
商用利用の場合は、使用するモデル（VideoMAE）のライセンスを確認してください。

---

## 12. 変更履歴

- **2025-01-XX**: 初版作成
  - 適応的閾値中心アンサンブル v2 を最終手法として決定
  - パラメータ: tolerance=5, percentile=80, min_distance(scipy/gradient)=50

---

## 13. 問い合わせ

このドキュメントに関する質問や不明点がある場合は、コード実装を参照するか、
元のドキュメント（`PEAK_DETECTION_SUMMARY.md`）を確認してください。
