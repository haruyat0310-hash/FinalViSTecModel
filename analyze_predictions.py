"""
ViSTec 予測分析ツール

指定した動画の詳細な予測分析を実行:
1. Segmentationモデルのフレームごとの予測可視化
2. ピーク検出の詳細分析
3. 分類結果の可視化
4. 正解との比較・エラー分析
5. 分析レポートの生成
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
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # GUIなし
import csv
import warnings
warnings.filterwarnings('ignore')


# ==============================================================================
# 設定
# ==============================================================================
class Config:
    """分析設定"""
    # データパス
    VIDEOS_DIR = Path("haruya/videos")
    DATA_DIR = Path("haruya/data")  # ストロークシーケンス
    FRAME_DIR = Path("haruya/frame")  # ストロークポイント

    # モデルパス
    SEGMENTATION_MODEL_PATH = "./seg/best_model_segmentation.pth"
    CLASSIFICATION_MODEL_PATH = "./cls/best_model_classification.pth"

    # モデル設定
    MODEL_NAME = "MCG-NJU/videomae-base-finetuned-kinetics"
    FEATURE_DIM = 768
    RESOLUTION = 224

    # ピーク検出パラメータ
    # 【グリッドサーチ履歴】
    # 1回目（tolerance=5, GT重複あり）: pred/gt=1.00倍, MAE=39.86
    #   MIN_DISTANCE=10, PERCENTILE=85, PROMINENCE=0.1, SMOOTHING=9, TOLERANCE=7
    # 2回目（tolerance=10, シーケンシャルマッチング）: pred/gt=0.97倍, MAE=44.01
    #   MIN_DISTANCE=20, PERCENTILE=90, PROMINENCE=0.2, SMOOTHING=7, TOLERANCE=3
    # 3回目（improved_edit_distance最適化）: improved_dist=4.88, pred/gt=0.99倍
    #   MIN_DISTANCE=20, PERCENTILE=70, PROMINENCE=0.2, SMOOTHING=5, TOLERANCE=3
    # 4回目（FRAME_THRESHOLD=30設定）: exact_match_with_frame=4.17%, improved_dist=4.38 ← 現在
    #   MIN_DISTANCE=20, PERCENTILE=70, PROMINENCE=0.2, SMOOTHING=5, TOLERANCE=3, FRAME_THRESHOLD=30
    # 追加実験：TOLERANCE=5,7、v3アルゴリズム試行 → 効果なし、元に戻す

    MIN_DISTANCE = 20
    ADAPTIVE_THRESHOLD_PERCENTILE = 70
    MIN_PROMINENCE = 0.2
    SMOOTHING_WINDOW = 5
    TOLERANCE = 3
    FRAME_THRESHOLD = 30  # フレームタイミング一致判定の閾値

    # フレーム抽出設定
    FRAMES_BEFORE = 14
    FRAMES_AFTER = 15
    TOTAL_FRAMES = 30

    # 分類クラス
    CLASSES = ['backhand_backspin', 'backhand_topspin', 'forehand_backspin', 'forehand_topspin']

    # 略語マッピング
    ABBREV_TO_CLASS = {
        'BB': 'backhand_backspin',
        'BT': 'backhand_topspin',
        'FB': 'forehand_backspin',
        'FT': 'forehand_topspin'
    }

    CLASS_TO_ABBREV = {v: k for k, v in ABBREV_TO_CLASS.items()}

    # デバイス
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ==============================================================================
# モデル定義（evaluate.pyから）
# ==============================================================================
class SegmentationModel(nn.Module):
    """ストローク検出モデル"""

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


class ClassificationModel(nn.Module):
    """ストローク分類モデル"""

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

        feature_dim = self.videomae.config.hidden_size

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
        num_slices = T // self.slice_size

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
    """動画をロードして前処理"""
    vr = VideoReader(str(video_path), ctx=cpu(0), width=resolution, height=resolution)
    original_num_frames = len(vr)

    frames = vr.get_batch(range(original_num_frames)).asnumpy()

    if original_num_frames % 2 == 1:
        last_frame = frames[-1:, :, :, :]
        frames = np.concatenate([frames, last_frame], axis=0)

    frames = torch.from_numpy(frames).permute(0, 3, 1, 2)

    transform = transforms.Compose([
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    frames = transform(frames)

    return frames, original_num_frames


def extract_30_frames(frames: torch.Tensor, center_frame: int,
                      frames_before: int = 14, frames_after: int = 15) -> torch.Tensor:
    """ストロークポイントを中心に30フレーム分を抽出"""
    total_frames = frames.shape[0]

    start_frame = center_frame - frames_before
    end_frame = center_frame + frames_after + 1

    if start_frame < 0 or end_frame > total_frames:
        return None

    extracted = frames[start_frame:end_frame]

    return extracted


# ==============================================================================
# ピーク検出関数
# ==============================================================================
def detect_peaks_adaptive_threshold(predictions: np.ndarray,
                                     percentile: int = 80,
                                     min_distance: int = 10) -> np.ndarray:
    """適応的閾値ベースのピーク検出"""
    threshold = np.percentile(predictions, percentile)
    above_threshold = predictions >= threshold

    peaks = []
    i = 0
    while i < len(above_threshold):
        if above_threshold[i]:
            start = i
            while i < len(above_threshold) and above_threshold[i]:
                i += 1
            end = i

            segment = predictions[start:end]
            local_peak = start + np.argmax(segment)
            peaks.append(local_peak)
        else:
            i += 1

    if len(peaks) <= 1:
        return np.array(peaks)

    filtered_peaks = [peaks[0]]
    for peak in peaks[1:]:
        if peak - filtered_peaks[-1] >= min_distance:
            filtered_peaks.append(peak)
        else:
            if predictions[peak] > predictions[filtered_peaks[-1]]:
                filtered_peaks[-1] = peak

    return np.array(filtered_peaks)


def detect_peaks_scipy(predictions: np.ndarray,
                       min_distance: int = 50,
                       min_prominence: float = 0.3) -> Tuple[np.ndarray, dict]:
    """scipyのfind_peaksを使用したピーク検出"""
    peaks, properties = find_peaks(
        predictions,
        distance=min_distance,
        prominence=min_prominence
    )
    return peaks, properties


def detect_peaks_gradient_based(predictions: np.ndarray,
                                min_distance: int = 50) -> np.ndarray:
    """勾配ベースのピーク検出"""
    gradient = np.gradient(predictions)

    zero_crossings = []
    for i in range(len(gradient) - 1):
        if gradient[i] > 0 and gradient[i + 1] <= 0:
            zero_crossings.append(i)

    if len(zero_crossings) == 0:
        return np.array([])

    unique_peaks = sorted(list(set(zero_crossings)))
    peaks_sorted_by_prob = sorted(unique_peaks, key=lambda x: predictions[x], reverse=True)

    filtered_peaks = []
    for peak in peaks_sorted_by_prob:
        if all(abs(peak - selected) >= min_distance for selected in filtered_peaks):
            filtered_peaks.append(peak)

    filtered_peaks = sorted(filtered_peaks)
    return np.array(filtered_peaks)


def detect_peaks_adaptive_centered_ensemble_v2(
    predictions: np.ndarray,
    min_distance: int = 10,
    percentile: int = 80,
    tolerance: int = 5
) -> np.ndarray:
    """適応的閾値中心アンサンブル v2"""
    peaks_adaptive = detect_peaks_adaptive_threshold(predictions, percentile, min_distance)

    if len(peaks_adaptive) == 0:
        return np.array([])

    peaks_scipy, _ = detect_peaks_scipy(predictions, min_distance=min_distance * 5, min_prominence=0.3)
    peaks_gradient = detect_peaks_gradient_based(predictions, min_distance=min_distance * 5)

    validated_peaks = []
    num_frames = len(predictions)
    edge_margin = 30

    for peak in peaks_adaptive:
        if peak < edge_margin or peak >= num_frames - edge_margin:
            continue

        support_count = 1

        if len(peaks_scipy) > 0 and np.min(np.abs(peaks_scipy - peak)) <= tolerance:
            support_count += 1

        if len(peaks_gradient) > 0 and np.min(np.abs(peaks_gradient - peak)) <= tolerance:
            support_count += 1

        if support_count >= 2:
            validated_peaks.append(int(peak))

    return np.array(validated_peaks)


# ==============================================================================
# 予測関数
# ==============================================================================
def predict_stroke_points(seg_model: SegmentationModel,
                          frames: torch.Tensor,
                          device: torch.device) -> np.ndarray:
    """Segmentation Moduleでストロークポイントを検出"""
    seg_model.eval()

    with torch.no_grad():
        frames_batch = frames.unsqueeze(0).to(device)
        predictions = seg_model(frames_batch)
        predictions = predictions.squeeze(0).cpu().numpy()

    if len(predictions) > Config.SMOOTHING_WINDOW:
        window_length = Config.SMOOTHING_WINDOW
        if window_length % 2 == 0:
            window_length += 1
        predictions = savgol_filter(predictions, window_length, 2)

    return predictions


def classify_stroke(cls_model: ClassificationModel,
                   frames_30: torch.Tensor,
                   device: torch.device) -> Tuple[str, float, np.ndarray]:
    """Classification Moduleでストローク技術を分類"""
    cls_model.eval()

    with torch.no_grad():
        frames_batch = frames_30.unsqueeze(0).to(device)
        logits = cls_model(frames_batch)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    class_idx = np.argmax(probs)
    class_name = Config.CLASSES[class_idx]
    probability = probs[class_idx]

    return class_name, probability, probs


# ==============================================================================
# データ読み込み関数
# ==============================================================================
def load_ground_truth_sequence(txt_path: Path) -> List[str]:
    """正解ストロークシーケンスを読み込み"""
    with open(txt_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]

    sequence = [Config.ABBREV_TO_CLASS[abbrev] for abbrev in lines]
    return sequence


def load_ground_truth_frames(txt_path: Path) -> List[int]:
    """正解ストロークポイント（フレーム番号）を読み込み"""
    with open(txt_path, 'r') as f:
        frames = [int(line.strip()) for line in f if line.strip()]
    return frames


# ==============================================================================
# 分析・可視化関数
# ==============================================================================
def plot_segmentation_analysis(predictions: np.ndarray,
                               stroke_points: np.ndarray,
                               gt_frames: List[int],
                               gt_sequence: List[str],
                               output_dir: Path,
                               video_id: str):
    """Segmentation予測の詳細分析プロット"""
    # すべてのピーク検出手法を実行
    peaks_adaptive = detect_peaks_adaptive_threshold(
        predictions,
        percentile=Config.ADAPTIVE_THRESHOLD_PERCENTILE,
        min_distance=Config.MIN_DISTANCE
    )
    peaks_scipy, _ = detect_peaks_scipy(
        predictions,
        min_distance=Config.MIN_DISTANCE * 5,
        min_prominence=Config.MIN_PROMINENCE
    )
    peaks_gradient = detect_peaks_gradient_based(
        predictions,
        min_distance=Config.MIN_DISTANCE * 5
    )

    # プロット
    fig, ax = plt.subplots(figsize=(20, 8))

    # 予測確率をプロット
    frames = np.arange(len(predictions))
    ax.plot(frames, predictions, 'b-', linewidth=2, label='Segmentation Probability', alpha=0.7)

    # 適応的閾値のラインを表示
    threshold = np.percentile(predictions, Config.ADAPTIVE_THRESHOLD_PERCENTILE)
    ax.axhline(y=threshold, color='orange', linestyle='--',
               label=f'Adaptive Threshold ({Config.ADAPTIVE_THRESHOLD_PERCENTILE}%ile)', linewidth=1.5)

    # 各手法で検出されたピークをプロット
    if len(peaks_adaptive) > 0:
        ax.scatter(peaks_adaptive, predictions[peaks_adaptive],
                  marker='o', s=100, c='orange', edgecolors='black',
                  label=f'Adaptive Peaks ({len(peaks_adaptive)})', zorder=5, alpha=0.7)

    if len(peaks_scipy) > 0:
        ax.scatter(peaks_scipy, predictions[peaks_scipy],
                  marker='s', s=100, c='green', edgecolors='black',
                  label=f'Scipy Peaks ({len(peaks_scipy)})', zorder=5, alpha=0.7)

    if len(peaks_gradient) > 0:
        ax.scatter(peaks_gradient, predictions[peaks_gradient],
                  marker='^', s=100, c='purple', edgecolors='black',
                  label=f'Gradient Peaks ({len(peaks_gradient)})', zorder=5, alpha=0.7)

    # 最終的に検出されたストロークポイント
    if len(stroke_points) > 0:
        ax.scatter(stroke_points, predictions[stroke_points],
                  marker='*', s=400, c='red', edgecolors='black', linewidths=2,
                  label=f'Final Detected Strokes ({len(stroke_points)})', zorder=10)

    # 正解ストロークポイントを垂直線で表示
    colors = {
        'backhand_backspin': 'orange',
        'backhand_topspin': 'green',
        'forehand_backspin': 'blue',
        'forehand_topspin': 'red'
    }

    for i, (gt_frame, gt_stroke) in enumerate(zip(gt_frames, gt_sequence)):
        color = colors.get(gt_stroke, 'gray')
        abbr = Config.CLASS_TO_ABBREV[gt_stroke]

        if i == 0:
            ax.axvline(x=gt_frame, color=color, linestyle=':', linewidth=2, alpha=0.7,
                      label='Ground Truth Stroke Points')
        else:
            ax.axvline(x=gt_frame, color=color, linestyle=':', linewidth=2, alpha=0.7)

        # 上部にマーカーとラベル
        ax.scatter([gt_frame], [1.05], marker='v', s=150, c=color,
                  edgecolors='black', linewidths=1, zorder=10, clip_on=False)
        ax.text(gt_frame, 1.08, abbr, ha='center', va='bottom',
               fontsize=10, fontweight='bold', color=color)

    ax.set_xlabel('Frame', fontsize=14)
    ax.set_ylabel('Stroke Probability', fontsize=14)
    ax.set_title(f'Segmentation Analysis - Video {video_id}', fontsize=16, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, len(predictions))
    ax.set_ylim(0, 1.15)

    plt.tight_layout()
    plot_path = output_dir / f"segmentation_analysis_{video_id}.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Segmentation分析プロット保存: {plot_path}")


def plot_classification_analysis(classification_results: List[Dict],
                                 gt_sequence: List[str],
                                 output_dir: Path,
                                 video_id: str):
    """分類結果の詳細分析プロット"""
    if len(classification_results) == 0:
        print("  分類結果がないため、分類分析プロットをスキップ")
        return

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))

    # 上段: 各ストロークの全クラス確率
    n_strokes = len(classification_results)
    x = np.arange(n_strokes)
    width = 0.2

    for i, cls in enumerate(Config.CLASSES):
        probs = [result['all_probs'][i] for result in classification_results]
        ax1.bar(x + i * width, probs, width, label=Config.CLASS_TO_ABBREV[cls], alpha=0.7)

    ax1.set_xlabel('Stroke Index', fontsize=12)
    ax1.set_ylabel('Probability', fontsize=12)
    ax1.set_title(f'Classification Probabilities - Video {video_id}', fontsize=14)
    ax1.set_xticks(x + width * 1.5)
    ax1.set_xticklabels([f'S{i+1}' for i in range(n_strokes)])
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_ylim(0, 1)

    # 下段: 予測 vs 正解の比較
    pred_sequence = [result['predicted_class'] for result in classification_results]
    pred_abbrev = [Config.CLASS_TO_ABBREV[cls] for cls in pred_sequence]

    # 正解シーケンスを調整（長さを合わせる）
    min_len = min(len(pred_sequence), len(gt_sequence))
    gt_sequence_aligned = gt_sequence[:min_len]
    pred_sequence_aligned = pred_sequence[:min_len]

    gt_abbrev = [Config.CLASS_TO_ABBREV[cls] for cls in gt_sequence_aligned]

    colors_map = {
        'BB': 'orange',
        'BT': 'green',
        'FB': 'blue',
        'FT': 'red'
    }

    x_aligned = np.arange(min_len)

    # 正解
    for i, abbr in enumerate(gt_abbrev):
        color = colors_map.get(abbr, 'gray')
        ax2.scatter([i], [1], marker='v', s=200, c=color, edgecolors='black',
                   linewidths=1.5, label='Ground Truth' if i == 0 else '', zorder=10)
        ax2.text(i, 1.1, abbr, ha='center', va='bottom', fontsize=11, fontweight='bold')

    # 予測
    for i, abbr in enumerate(pred_abbrev[:min_len]):
        color = colors_map.get(abbr, 'gray')
        marker = 'o' if pred_sequence_aligned[i] == gt_sequence_aligned[i] else 'x'
        ax2.scatter([i], [0], marker=marker, s=200, c=color, edgecolors='black',
                   linewidths=1.5, label='Prediction' if i == 0 else '', zorder=10)
        ax2.text(i, -0.1, abbr, ha='center', va='top', fontsize=11, fontweight='bold')

    # 余分な予測（正解より長い場合）
    if len(pred_sequence) > len(gt_sequence):
        for i in range(len(gt_sequence), len(pred_sequence)):
            abbr = pred_abbrev[i]
            color = colors_map.get(abbr, 'gray')
            ax2.scatter([i], [0], marker='x', s=200, c=color, edgecolors='black',
                       linewidths=1.5, zorder=10)
            ax2.text(i, -0.1, f"{abbr}\n(FP)", ha='center', va='top',
                    fontsize=11, fontweight='bold', color='red')

    # 見逃した正解（正解より短い場合）
    if len(gt_sequence) > len(pred_sequence):
        for i in range(len(pred_sequence), len(gt_sequence)):
            abbr = Config.CLASS_TO_ABBREV[gt_sequence[i]]  # 元のgt_sequenceから取得
            color = colors_map.get(abbr, 'gray')
            ax2.scatter([i], [1], marker='v', s=200, c=color, edgecolors='black',
                       linewidths=1.5, zorder=10)
            ax2.text(i, 1.1, f"{abbr}\n(FN)", ha='center', va='bottom',
                    fontsize=11, fontweight='bold', color='red')

    ax2.set_xlabel('Stroke Index', fontsize=12)
    ax2.set_title('Prediction vs Ground Truth', fontsize=14)
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(['Predicted', 'Ground Truth'])
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3, axis='x')
    ax2.set_xlim(-0.5, max(len(pred_sequence), len(gt_sequence)) - 0.5)
    ax2.set_ylim(-0.5, 1.5)

    plt.tight_layout()
    plot_path = output_dir / f"classification_analysis_{video_id}.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  分類分析プロット保存: {plot_path}")


def save_analysis_report(video_id: str,
                        predictions: np.ndarray,
                        stroke_points: np.ndarray,
                        classification_results: List[Dict],
                        gt_sequence: List[str],
                        gt_frames: List[int],
                        pred_sequence: List[str],
                        pred_frames: List[int],
                        edit_distance: int,
                        output_dir: Path):
    """分析レポートをテキストファイルに保存"""
    report_path = output_dir / f"analysis_report_{video_id}.txt"

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write(f"ViSTec 予測分析レポート - Video {video_id}\n")
        f.write("=" * 80 + "\n\n")

        # パラメータ
        f.write("【パラメータ】\n")
        f.write(f"  MIN_DISTANCE: {Config.MIN_DISTANCE}\n")
        f.write(f"  ADAPTIVE_THRESHOLD_PERCENTILE: {Config.ADAPTIVE_THRESHOLD_PERCENTILE}\n")
        f.write(f"  TOLERANCE: {Config.TOLERANCE}\n")
        f.write(f"  SMOOTHING_WINDOW: {Config.SMOOTHING_WINDOW}\n\n")

        # 基本情報
        f.write("【動画情報】\n")
        f.write(f"  総フレーム数: {len(predictions)}\n")
        f.write(f"  正解ストローク数: {len(gt_sequence)}\n")
        f.write(f"  検出ストローク数: {len(pred_sequence)}\n\n")

        # シーケンス比較
        gt_abbrev = [Config.CLASS_TO_ABBREV[cls] for cls in gt_sequence]
        pred_abbrev = [Config.CLASS_TO_ABBREV[cls] for cls in pred_sequence]

        f.write("【シーケンス比較】\n")
        f.write(f"  正解: {' -> '.join(gt_abbrev)}\n")
        f.write(f"  予測: {' -> '.join(pred_abbrev)}\n")
        f.write(f"  Edit Distance: {edit_distance}\n")
        f.write(f"  Exact Match: {'Yes' if pred_sequence == gt_sequence else 'No'}\n\n")

        # フレームレベルの詳細
        f.write("【フレームレベルの詳細】\n\n")
        f.write("  正解ストロークポイント:\n")
        for i, (gt_frame, gt_cls) in enumerate(zip(gt_frames, gt_sequence), 1):
            abbr = Config.CLASS_TO_ABBREV[gt_cls]
            f.write(f"    {i}. フレーム {gt_frame:4d}: {abbr} ({gt_cls})\n")

        f.write("\n  予測ストロークポイント:\n")
        for i, (pred_frame, pred_cls) in enumerate(zip(pred_frames, pred_sequence), 1):
            abbr = Config.CLASS_TO_ABBREV[pred_cls]

            # 最も近い正解フレームを探す
            if len(gt_frames) > 0:
                closest_gt_idx = np.argmin([abs(pred_frame - gf) for gf in gt_frames])
                closest_gt_frame = gt_frames[closest_gt_idx]
                distance = pred_frame - closest_gt_frame
                distance_str = f"(GT#{closest_gt_idx+1} から {distance:+d}フレーム)"
            else:
                distance_str = "(正解なし)"

            f.write(f"    {i}. フレーム {pred_frame:4d}: {abbr} ({pred_cls}) {distance_str}\n")

        # 分類の詳細
        if len(classification_results) > 0:
            f.write("\n【分類の詳細】\n\n")
            for i, result in enumerate(classification_results, 1):
                pred_cls = result['predicted_class']
                confidence = result['confidence']
                abbr = Config.CLASS_TO_ABBREV[pred_cls]

                f.write(f"  ストローク {i} (フレーム {result['frame']}):\n")
                f.write(f"    予測: {abbr} ({pred_cls})\n")
                f.write(f"    信頼度: {confidence:.3f}\n")
                f.write(f"    全クラス確率:\n")
                for j, cls in enumerate(Config.CLASSES):
                    cls_abbr = Config.CLASS_TO_ABBREV[cls]
                    prob = result['all_probs'][j]
                    f.write(f"      {cls_abbr}: {prob:.3f}\n")
                f.write("\n")

        # Segmentation統計
        f.write("【Segmentation統計】\n")
        f.write(f"  最大確率: {np.max(predictions):.3f}\n")
        f.write(f"  最小確率: {np.min(predictions):.3f}\n")
        f.write(f"  平均確率: {np.mean(predictions):.3f}\n")
        f.write(f"  標準偏差: {np.std(predictions):.3f}\n")
        f.write(f"  適応的閾値: {np.percentile(predictions, Config.ADAPTIVE_THRESHOLD_PERCENTILE):.3f}\n\n")

        # ピーク検出の詳細
        peaks_adaptive = detect_peaks_adaptive_threshold(
            predictions, Config.ADAPTIVE_THRESHOLD_PERCENTILE, Config.MIN_DISTANCE
        )
        peaks_scipy, _ = detect_peaks_scipy(
            predictions, Config.MIN_DISTANCE * 5, Config.MIN_PROMINENCE
        )
        peaks_gradient = detect_peaks_gradient_based(
            predictions, Config.MIN_DISTANCE * 5
        )

        f.write("【ピーク検出の詳細】\n")
        f.write(f"  適応的閾値: {len(peaks_adaptive)}個\n")
        f.write(f"  Scipy: {len(peaks_scipy)}個\n")
        f.write(f"  Gradient: {len(peaks_gradient)}個\n")
        f.write(f"  最終検出: {len(stroke_points)}個\n\n")

        f.write("=" * 80 + "\n")

    print(f"  分析レポート保存: {report_path}")


# ==============================================================================
# メイン分析関数
# ==============================================================================
def analyze_single_video(video_id: str,
                        seg_model: SegmentationModel,
                        cls_model: ClassificationModel,
                        device: torch.device,
                        output_dir: Path):
    """1つの動画を詳細分析"""
    print(f"\n{'='*80}")
    print(f"Video {video_id} の分析を開始")
    print(f"{'='*80}")

    # パス設定
    video_path = Config.VIDEOS_DIR / f"{video_id}.mp4"
    data_file = Config.DATA_DIR / f"{video_id}.txt"
    frame_file = Config.FRAME_DIR / f"{video_id}.txt"

    if not video_path.exists() or not data_file.exists() or not frame_file.exists():
        print(f"  エラー: 必要なファイルが見つかりません")
        return None

    # 正解データ読み込み
    gt_sequence = load_ground_truth_sequence(data_file)
    gt_frames = load_ground_truth_frames(frame_file)

    print(f"  正解: {[Config.CLASS_TO_ABBREV[cls] for cls in gt_sequence]}")
    print(f"  正解フレーム: {gt_frames}")

    # 動画読み込み
    print(f"  動画読み込み中...")
    frames, original_num_frames = load_video(str(video_path), Config.RESOLUTION)
    print(f"  フレーム数: {original_num_frames}, shape: {frames.shape}")

    # ストロークポイント検出
    print(f"  Segmentation予測中...")
    predictions = predict_stroke_points(seg_model, frames, device)

    stroke_points = detect_peaks_adaptive_centered_ensemble_v2(
        predictions,
        min_distance=Config.MIN_DISTANCE,
        percentile=Config.ADAPTIVE_THRESHOLD_PERCENTILE,
        tolerance=Config.TOLERANCE
    )

    print(f"  検出されたストロークポイント: {len(stroke_points)}個 - {list(stroke_points)}")

    # 各ストロークポイントを分類
    print(f"  分類中...")
    predicted_sequence = []
    predicted_frames = []
    classification_results = []

    for stroke_point in stroke_points:
        frames_30 = extract_30_frames(frames, stroke_point,
                                      Config.FRAMES_BEFORE, Config.FRAMES_AFTER)

        if frames_30 is None:
            print(f"    警告: フレーム {stroke_point} は範囲外のためスキップ")
            continue

        class_name, probability, all_probs = classify_stroke(cls_model, frames_30, device)
        predicted_sequence.append(class_name)
        predicted_frames.append(int(stroke_point))

        classification_results.append({
            'frame': int(stroke_point),
            'predicted_class': class_name,
            'confidence': float(probability),
            'all_probs': all_probs.tolist()
        })

    print(f"  予測: {[Config.CLASS_TO_ABBREV[cls] for cls in predicted_sequence]}")

    # Edit Distance計算
    from evaluate import levenshtein_distance
    edit_dist = levenshtein_distance(gt_sequence, predicted_sequence)

    print(f"  Edit Distance: {edit_dist}")
    print(f"  Exact Match: {'Yes' if predicted_sequence == gt_sequence else 'No'}")

    # 出力ディレクトリ作成
    video_output_dir = output_dir / f"video_{video_id}"
    video_output_dir.mkdir(parents=True, exist_ok=True)

    # 可視化
    print(f"  可視化作成中...")
    plot_segmentation_analysis(predictions, stroke_points, gt_frames, gt_sequence,
                               video_output_dir, video_id)
    plot_classification_analysis(classification_results, gt_sequence,
                                video_output_dir, video_id)

    # レポート保存
    save_analysis_report(video_id, predictions, stroke_points, classification_results,
                        gt_sequence, gt_frames, predicted_sequence, predicted_frames,
                        edit_dist, video_output_dir)

    print(f"  分析完了！")

    return {
        'video_id': video_id,
        'gt_sequence': gt_sequence,
        'pred_sequence': predicted_sequence,
        'edit_distance': edit_dist,
        'exact_match': predicted_sequence == gt_sequence
    }


def main():
    """メイン関数"""
    import argparse

    # コマンドライン引数のパース
    parser = argparse.ArgumentParser(description='ViSTec 予測分析ツール')
    parser.add_argument('--video_id', type=str, help='分析する動画ID（例: 11）')
    parser.add_argument('--all', action='store_true', help='全24動画を分析')
    args = parser.parse_args()

    print(f"\n{'='*80}")
    print(f"  ViSTec 予測分析ツール")
    print(f"{'='*80}\n")

    # 出力ディレクトリ
    output_dir = Path("analysis_results")
    output_dir.mkdir(exist_ok=True)

    # モデルロード
    print(f"モデルをロード中...")
    seg_model = SegmentationModel(Config.MODEL_NAME, Config.FEATURE_DIM, 30).to(Config.DEVICE)
    checkpoint = torch.load(Config.SEGMENTATION_MODEL_PATH, map_location=Config.DEVICE, weights_only=False)
    seg_model.load_state_dict(checkpoint['model_state_dict'])
    seg_model.eval()

    cls_model = ClassificationModel(Config.MODEL_NAME, num_classes=4).to(Config.DEVICE)
    checkpoint = torch.load(Config.CLASSIFICATION_MODEL_PATH, map_location=Config.DEVICE, weights_only=False)
    cls_model.load_state_dict(checkpoint['model_state_dict'])
    cls_model.eval()
    print(f"モデルロード完了\n")

    # ========================================
    # 分析する動画を指定
    # ========================================
    if args.all:
        VIDEO_IDS = [str(i) for i in range(1, 25)]  # 全24動画
    elif args.video_id:
        VIDEO_IDS = [args.video_id]  # コマンドライン引数で指定
    else:
        VIDEO_IDS = ["11"]  # デフォルト

    # ========================================
    # 分析実行
    # ========================================
    results = []
    for video_id in VIDEO_IDS:
        result = analyze_single_video(video_id, seg_model, cls_model,
                                     Config.DEVICE, output_dir)
        if result is not None:
            results.append(result)

    # サマリー
    print(f"\n{'='*80}")
    print(f"分析完了サマリー")
    print(f"{'='*80}\n")
    print(f"分析動画数: {len(results)}")
    print(f"Exact Match: {sum(1 for r in results if r['exact_match'])}/{len(results)}")
    print(f"平均 Edit Distance: {np.mean([r['edit_distance'] for r in results]):.2f}")
    print(f"\n結果は {output_dir} に保存されました")


if __name__ == "__main__":
    main()
