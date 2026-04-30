"""
ViSTec - 卓球ストローク分類システム メインスクリプト

処理の流れ:
1. 動画を入力
2. Segmentation Moduleでストロークポイントを検出
3. 検出されたポイントを中心に30フレーム分を抽出
4. Classification Moduleでストローク技術を分類
5. ストロークシーケンスを出力
"""

import torch
import torch.nn as nn
from transformers import VideoMAEModel, VideoMAEConfig
import numpy as np
from decord import VideoReader, cpu
from pathlib import Path
from torchvision.transforms import v2 as transforms
from scipy.signal import find_peaks, savgol_filter
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings('ignore')


# ==============================================================================
# 設定
# ==============================================================================
class Config:
    """システム設定"""
    # 動画設定
    VIDEO_PATH = "4strokes.mp4"  # ここで動画パスを指定

    # モデルパス
    SEGMENTATION_MODEL_PATH = "./seg/best_model_segmentation.pth"
    CLASSIFICATION_MODEL_PATH = "./cls/best_model_classification.pth"

    # モデル設定
    MODEL_NAME = "MCG-NJU/videomae-base-finetuned-kinetics"
    FEATURE_DIM = 768
    RESOLUTION = 224

    # 出力設定
    OUTPUT_DIR = Path("results")

    # ピーク検出パラメータ（adaptive_centered_ensemble.pyと同じ）
    MIN_DISTANCE = 10
    ADAPTIVE_THRESHOLD_PERCENTILE = 80
    MIN_PROMINENCE = 0.3
    SMOOTHING_WINDOW = 5
    TOLERANCE = 5

    # フレーム抽出設定
    FRAMES_BEFORE = 14  # ストロークポイントの前に抽出するフレーム数
    FRAMES_AFTER = 15   # ストロークポイントの後に抽出するフレーム数
    TOTAL_FRAMES = 30   # 合計フレーム数

    # 分類クラス
    CLASSES = ['backhand_backspin', 'backhand_topspin', 'forehand_backspin', 'forehand_topspin']

    # デバイス
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ==============================================================================
# Segmentationモデル定義
# ==============================================================================
class SegmentationModel(nn.Module):
    """ストローク検出モデル（train13_2.pyと同じ構造）"""

    def __init__(self, model_name: str, feature_dim: int, num_frames: int):
        super().__init__()
        self.num_frames = num_frames
        self.slice_size = 2

        config = VideoMAEConfig.from_pretrained(model_name)
        config.num_frames = self.slice_size
        self.videomae = VideoMAEModel.from_pretrained(model_name, config=config)

        for param in self.videomae.parameters():
            param.requires_grad = False

        for param in self.videomae.encoder.layer[-4:].parameters():
            param.requires_grad = True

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
            nn.Linear(128, self.slice_size)
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        num_slices = T // self.slice_size

        x = x.view(B, num_slices, self.slice_size, C, H, W)
        x = x.permute(0, 2, 1, 3, 4, 5).reshape(B * num_slices, self.slice_size, C, H, W)

        outputs = self.videomae(x)
        features = outputs.last_hidden_state[:, 1:, :].mean(dim=1)

        slice_predictions = self.fc_head(features)
        predictions = slice_predictions.view(B, num_slices, self.slice_size).flatten(start_dim=1)

        return torch.sigmoid(predictions)


# ==============================================================================
# Classificationモデル定義
# ==============================================================================
class ClassificationModel(nn.Module):
    """ストローク分類モデル（train_cls.pyと同じ構造）"""

    def __init__(self, model_name: str, num_classes: int = 4):
        super().__init__()
        self.slice_size = 2

        config = VideoMAEConfig.from_pretrained(model_name)
        config.num_frames = self.slice_size
        self.videomae = VideoMAEModel.from_pretrained(model_name, config=config)

        for param in self.videomae.parameters():
            param.requires_grad = False

        for param in self.videomae.encoder.layer[-4:].parameters():
            param.requires_grad = True

        feature_dim = self.videomae.config.hidden_size  # 768

        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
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
        B, T, C, H, W = x.shape
        num_slices = T // self.slice_size  # 30 // 2 = 15

        x = x.view(B, num_slices, self.slice_size, C, H, W)
        x = x.permute(0, 2, 1, 3, 4, 5).reshape(B * num_slices, self.slice_size, C, H, W)

        outputs = self.videomae(x)
        features = outputs.last_hidden_state[:, 1:, :].mean(dim=1)
        features = features.view(B, num_slices, -1)
        aggregated_features = torch.mean(features, dim=1)

        logits = self.classifier(aggregated_features)
        return logits


# ==============================================================================
# 動画処理関数
# ==============================================================================
def load_video(video_path: str, resolution: int) -> Tuple[torch.Tensor, int]:
    """
    動画をロードして前処理

    Returns:
        frames: [T, C, H, W] のテンソル
        num_frames: 元のフレーム数（偶数調整前）
    """
    vr = VideoReader(str(video_path), ctx=cpu(0), width=resolution, height=resolution)
    original_num_frames = len(vr)

    frames = vr.get_batch(range(original_num_frames)).asnumpy()

    # 奇数フレームの場合、最後のフレームを複製して偶数にする
    if original_num_frames % 2 == 1:
        last_frame = frames[-1:, :, :, :]
        frames = np.concatenate([frames, last_frame], axis=0)

    # [T, H, W, C] -> [T, C, H, W]
    frames = torch.from_numpy(frames).permute(0, 3, 1, 2)

    # 正規化
    transform = transforms.Compose([
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    frames = transform(frames)

    return frames, original_num_frames


def extract_30_frames(frames: torch.Tensor, center_frame: int,
                      frames_before: int = 14, frames_after: int = 15) -> torch.Tensor:
    """
    ストロークポイントを中心に30フレーム分を抽出

    Args:
        frames: [T, C, H, W] の全フレーム
        center_frame: ストロークポイントのフレーム番号
        frames_before: 前に抽出するフレーム数（デフォルト14）
        frames_after: 後に抽出するフレーム数（デフォルト15）

    Returns:
        extracted_frames: [30, C, H, W] の抽出されたフレーム
        None: 境界外の場合
    """
    total_frames = frames.shape[0]

    start_frame = center_frame - frames_before
    end_frame = center_frame + frames_after + 1  # +1は中心フレーム含む

    # 境界チェック：最初や最後で30フレーム確保できない場合はスキップ
    if start_frame < 0 or end_frame > total_frames:
        return None

    extracted = frames[start_frame:end_frame]

    return extracted


# ==============================================================================
# ピーク検出関数（adaptive_centered_ensemble.pyから移植）
# ==============================================================================
def detect_peaks_adaptive_threshold(predictions: np.ndarray,
                                     percentile: int = 80,
                                     min_distance: int = 10) -> np.ndarray:
    """
    適応的閾値ベースのピーク検出

    閾値以上の連続区間ごとに最大値を選択し、最小距離制約を適用
    """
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


def detect_peaks_scipy(predictions: np.ndarray,
                       min_distance: int = 50,
                       min_prominence: float = 0.3) -> Tuple[np.ndarray, dict]:
    """
    scipyのfind_peaksを使用したピーク検出

    デフォルトのmin_distance=50（min_distance * 5）
    """
    peaks, properties = find_peaks(
        predictions,
        distance=min_distance,
        prominence=min_prominence
    )
    return peaks, properties


def detect_peaks_gradient_based(predictions: np.ndarray,
                                min_distance: int = 50) -> np.ndarray:
    """
    勾配ベースのピーク検出

    微分値がプラスからマイナスに変わる点（ゼロ交差）をピークとして検出
    デフォルトのmin_distance=50（min_distance * 5）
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


def detect_peaks_adaptive_centered_ensemble_v2(
    predictions: np.ndarray,
    min_distance: int = 10,
    percentile: int = 80,
    tolerance: int = 5
) -> np.ndarray:
    """
    適応的閾値中心アンサンブル v2（scipy + gradientで検証）

    アルゴリズム:
    1. 適応的閾値で候補を検出（基準）
    2. scipyとgradientで近くにピークがあるか検証
    3. 2つ以上の手法でサポートされている候補のみ採用
    4. 最初と最後の30フレームは除外

    Returns:
        validated_peaks: 検証済みピークのインデックス配列
    """
    # ステップ1: 適応的閾値で候補を検出
    peaks_adaptive = detect_peaks_adaptive_threshold(predictions, percentile, min_distance)

    if len(peaks_adaptive) == 0:
        return np.array([])

    # ステップ2: 他の手法で検証用ピークを検出
    peaks_scipy, _ = detect_peaks_scipy(predictions, min_distance=min_distance * 5, min_prominence=0.3)
    peaks_gradient = detect_peaks_gradient_based(predictions, min_distance=min_distance * 5)

    # ステップ3: 適応的閾値の各ピークを検証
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

    return np.array(validated_peaks)


# ==============================================================================
# メイン処理
# ==============================================================================
def predict_stroke_points(seg_model: SegmentationModel,
                          frames: torch.Tensor,
                          device: torch.device) -> np.ndarray:
    """
    Segmentation Moduleでストロークポイントを検出

    Returns:
        predictions: 各フレームのストローク確率 [T]
    """
    seg_model.eval()

    with torch.no_grad():
        frames_batch = frames.unsqueeze(0).to(device)  # [1, T, C, H, W]
        predictions = seg_model(frames_batch)  # [1, T]
        predictions = predictions.squeeze(0).cpu().numpy()  # [T]

    # Savitzky-Golayフィルタでスムージング
    if len(predictions) > Config.SMOOTHING_WINDOW:
        window_length = Config.SMOOTHING_WINDOW
        if window_length % 2 == 0:
            window_length += 1
        predictions = savgol_filter(predictions, window_length, 2)

    return predictions


def classify_stroke(cls_model: ClassificationModel,
                   frames_30: torch.Tensor,
                   device: torch.device) -> Tuple[str, float]:
    """
    Classification Moduleでストローク技術を分類

    Args:
        frames_30: [30, C, H, W] の30フレーム

    Returns:
        class_name: 分類されたクラス名
        probability: その確率
    """
    cls_model.eval()

    with torch.no_grad():
        frames_batch = frames_30.unsqueeze(0).to(device)  # [1, 30, C, H, W]
        logits = cls_model(frames_batch)  # [1, 4]
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()  # [4]

    class_idx = np.argmax(probs)
    class_name = Config.CLASSES[class_idx]
    probability = probs[class_idx]

    return class_name, probability


def save_results(video_name: str, results: List[Dict], output_dir: Path):
    """
    結果をテキストファイルに保存

    Args:
        video_name: 動画ファイル名（拡張子なし）
        results: [{'frame': int, 'class': str, 'prob': float}, ...]
        output_dir: 出力ディレクトリ
    """
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / f"{video_name}.txt"

    with open(output_file, 'w', encoding='utf-8') as f:
        # 各ストロークの詳細を出力
        for result in results:
            f.write(f"Frame {result['frame']}: {result['class']} ({result['prob']:.2f})\n")

        # シーケンスを出力
        f.write("\n")
        sequence = " → ".join([result['class'] for result in results])
        f.write(f"Sequence: {sequence}\n")

    print(f"✅ 結果を保存しました: {output_file}")


def main():
    """メイン処理"""
    print(f"Using device: {Config.DEVICE}")
    print(f"\n{'='*70}")
    print(f"  ViSTec - 卓球ストローク分類システム")
    print(f"{'='*70}\n")

    # ========================================
    # 1. 動画読み込み
    # ========================================
    print(f"📹 動画をロード中: {Config.VIDEO_PATH}")
    video_path = Path(Config.VIDEO_PATH)

    if not video_path.exists():
        print(f"❌ エラー: 動画ファイルが見つかりません: {Config.VIDEO_PATH}")
        return

    frames, original_num_frames = load_video(Config.VIDEO_PATH, Config.RESOLUTION)
    print(f"✅ 動画ロード完了 (フレーム数: {original_num_frames} → {frames.shape[0]})")

    # ========================================
    # 2. Segmentation Modelロード
    # ========================================
    print(f"\n📥 Segmentation Modelをロード中...")
    seg_model = SegmentationModel(Config.MODEL_NAME, Config.FEATURE_DIM, 30).to(Config.DEVICE)
    checkpoint = torch.load(Config.SEGMENTATION_MODEL_PATH, map_location=Config.DEVICE, weights_only=False)
    seg_model.load_state_dict(checkpoint['model_state_dict'])
    seg_model.eval()
    print(f"✅ Segmentation Modelロード完了")

    # ========================================
    # 3. ストロークポイント検出
    # ========================================
    print(f"\n🔍 ストロークポイントを検出中...")
    predictions = predict_stroke_points(seg_model, frames, Config.DEVICE)

    stroke_points = detect_peaks_adaptive_centered_ensemble_v2(
        predictions,
        min_distance=Config.MIN_DISTANCE,
        percentile=Config.ADAPTIVE_THRESHOLD_PERCENTILE,
        tolerance=Config.TOLERANCE
    )

    print(f"✅ ストロークポイント検出完了: {len(stroke_points)}個")
    print(f"   位置: {list(stroke_points)}")

    if len(stroke_points) == 0:
        print("\n⚠️  ストロークポイントが検出されませんでした")
        return

    # ========================================
    # 4. Classification Modelロード
    # ========================================
    print(f"\n📥 Classification Modelをロード中...")
    cls_model = ClassificationModel(Config.MODEL_NAME, num_classes=4).to(Config.DEVICE)
    checkpoint = torch.load(Config.CLASSIFICATION_MODEL_PATH, map_location=Config.DEVICE, weights_only=False)
    cls_model.load_state_dict(checkpoint['model_state_dict'])
    cls_model.eval()
    print(f"✅ Classification Modelロード完了")

    # ========================================
    # 5. 各ストロークポイントを分類
    # ========================================
    print(f"\n🎾 ストローク技術を分類中...")
    results = []
    skipped_count = 0

    for stroke_point in stroke_points:
        # 30フレーム抽出
        frames_30 = extract_30_frames(frames, stroke_point,
                                      Config.FRAMES_BEFORE, Config.FRAMES_AFTER)

        if frames_30 is None:
            print(f"   ⚠️  Frame {stroke_point}: 境界外のためスキップ")
            skipped_count += 1
            continue

        # 分類
        class_name, probability = classify_stroke(cls_model, frames_30, Config.DEVICE)

        results.append({
            'frame': int(stroke_point),
            'class': class_name,
            'prob': float(probability)
        })

        print(f"   Frame {stroke_point}: {class_name} ({probability:.2f})")

    print(f"\n✅ 分類完了 ({len(results)}個分類、{skipped_count}個スキップ)")

    # ========================================
    # 6. 結果保存
    # ========================================
    if len(results) > 0:
        print(f"\n💾 結果を保存中...")
        video_name = video_path.stem  # 拡張子なしのファイル名
        save_results(video_name, results, Config.OUTPUT_DIR)

        # シーケンス表示
        print(f"\n{'='*70}")
        print(f"  ストロークシーケンス")
        print(f"{'='*70}")
        sequence = " → ".join([result['class'] for result in results])
        print(f"{sequence}\n")
    else:
        print(f"\n⚠️  分類可能なストロークがありませんでした")

    print(f"{'='*70}")
    print(f"✅ 処理完了！")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
