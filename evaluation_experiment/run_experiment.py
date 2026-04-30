"""
ViSTec 本実験スクリプト

3人分（ryoma, tomoya, tatuya）の動画を評価し、詳細な分析を実行
- 個別評価結果（CSV）
- 全体評価結果（CSV + サマリー）
- 混同行列（2種類: フレームマッチング / シーケンスマッチング）
- 可視化グラフ（全動画）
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
matplotlib.use('Agg')
import csv
import warnings
from collections import defaultdict
import pandas as pd
import seaborn as sns
from datetime import datetime
warnings.filterwarnings('ignore')


# ==============================================================================
# 設定
# ==============================================================================
class Config:
    """評価設定"""
    # データパス（実験用）
    BASE_DIR = Path("../Evaluation Video")  # evaluation_experimentフォルダから見た相対パス
    PERSONS = ["ryoma", "tomoya", "tatuya"]

    # モデルパス
    SEGMENTATION_MODEL_PATH = "../seg/best_model_segmentation.pth"
    CLASSIFICATION_MODEL_PATH = "../cls/best_model_classification.pth"

    # モデル設定
    MODEL_NAME = "MCG-NJU/videomae-base-finetuned-kinetics"
    FEATURE_DIM = 768
    RESOLUTION = 224

    # 最適化パラメータ（MODEL_USAGE_GUIDE.mdより）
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
# モデル定義（evaluate_search_parameter.pyから）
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
# 動画読み込み・前処理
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
                   device: torch.device) -> Tuple[str, float]:
    """Classification Moduleでストローク技術を分類"""
    cls_model.eval()

    with torch.no_grad():
        frames_batch = frames_30.unsqueeze(0).to(device)
        logits = cls_model(frames_batch)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    class_idx = np.argmax(probs)
    class_name = Config.CLASSES[class_idx]
    probability = probs[class_idx]

    return class_name, probability


def load_ground_truth_sequence(txt_path: Path) -> List[str]:
    """正解ストロークシーケンスを読み込み（略語→フルネーム変換）"""
    with open(txt_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]

    # 略語をフルネームに変換
    sequence = [Config.ABBREV_TO_CLASS[abbrev] for abbrev in lines]
    return sequence


def load_ground_truth_frames(txt_path: Path) -> List[int]:
    """正解ストロークポイント（フレーム番号）を読み込み"""
    with open(txt_path, 'r') as f:
        frames = [int(line.strip()) for line in f if line.strip()]
    return frames


# ==============================================================================
# Edit Distance 評価関数
# ==============================================================================
def character_difference(stroke1: str, stroke2: str) -> int:
    """2つのストローク間の文字レベルの違いを計算"""
    def get_attributes(stroke):
        if 'forehand' in stroke:
            side = 'F'
        elif 'backhand' in stroke:
            side = 'B'
        else:
            side = '?'

        if 'topspin' in stroke:
            spin = 'T'
        elif 'backspin' in stroke:
            spin = 'B'
        else:
            spin = '?'

        return side, spin

    side1, spin1 = get_attributes(stroke1)
    side2, spin2 = get_attributes(stroke2)

    diff = 0
    if side1 != side2:
        diff += 1
    if spin1 != spin2:
        diff += 1

    return diff


def levenshtein_distance(seq1: List[str], seq2: List[str]) -> int:
    """改良版編集距離を計算（ストローク種類のみ）"""
    m, n = len(seq1), len(seq2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq1[i-1] == seq2[j-1]:
                cost = 0
            else:
                cost = character_difference(seq1[i-1], seq2[j-1])

            dp[i][j] = min(
                dp[i-1][j] + 1,
                dp[i][j-1] + 1,
                dp[i-1][j-1] + cost
            )

    return dp[m][n]


def improved_levenshtein_distance(
    predicted_points: List[Tuple[int, str]],
    gt_points: List[Tuple[int, str]],
    frame_threshold: int = 30
) -> Tuple[int, List[Tuple[int, int]]]:
    """
    改良版編集距離（フレームタイミングも考慮）+ マッチング情報を返す

    ViSTecモデル用の実装:
    - 挿入/削除のコスト: 2
    - フレーム差 <= frame_threshold: 属性ベースコスト (0-2)
    - フレーム差 > frame_threshold: cost = 4
    - 時系列制約なし (pred_frame > gt_frame も許容)
    """
    m, n = len(predicted_points), len(gt_points)
    dp = [[float('inf')] * (n + 1) for _ in range(m + 1)]
    backtrack = [[None] * (n + 1) for _ in range(m + 1)]

    dp[0][0] = 0

    # 初期化: 挿入/削除のコストは2
    for i in range(1, m + 1):
        dp[i][0] = i * 2
        backtrack[i][0] = ('delete', i - 1, None)

    for j in range(1, n + 1):
        dp[0][j] = j * 2
        backtrack[0][j] = ('insert', None, j - 1)

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            pred_frame, pred_stroke = predicted_points[i-1]
            gt_frame, gt_stroke = gt_points[j-1]

            # フレームタイミングのずれを計算
            frame_diff = abs(pred_frame - gt_frame)

            # タイミングがframe_threshold以内 → 置換を検討
            if frame_diff <= frame_threshold:
                # 属性ベースの置換コスト
                if pred_stroke == gt_stroke:
                    cost = 0  # 完全一致
                else:
                    cost = character_difference(pred_stroke, gt_stroke)
            else:
                # タイミングがframe_threshold以上ずれている → 置換を許さない
                # 削除+挿入として扱う (コスト4相当)
                cost = 4

            candidates = [
                (dp[i-1][j] + 2, ('delete', i - 1, None)),        # 削除 (コスト2)
                (dp[i][j-1] + 2, ('insert', None, j - 1)),        # 挿入 (コスト2)
                (dp[i-1][j-1] + cost, ('match' if cost == 0 else 'substitute', i - 1, j - 1))
            ]

            min_cost, operation = min(candidates, key=lambda x: x[0])
            dp[i][j] = min_cost
            backtrack[i][j] = operation

    # Backtrackしてマッチング情報を取得
    matches = []
    i, j = m, n

    while i > 0 or j > 0:
        if backtrack[i][j] is None:
            break

        op, pred_idx, gt_idx = backtrack[i][j]

        if op in ['match', 'substitute'] and pred_idx is not None and gt_idx is not None:
            matches.append((pred_idx, gt_idx))
            i -= 1
            j -= 1
        elif op == 'delete':
            i -= 1
        elif op == 'insert':
            j -= 1

    matches.reverse()

    return dp[m][n], matches


# ==============================================================================
# Stroke-wise metrics
# ==============================================================================
def calculate_stroke_wise_metrics(results: List[Dict]) -> Dict:
    """ストローク別のRecall/Precision/F1を計算（improved_levenshtein_distanceベース）"""
    stroke_stats = {
        stroke: {'tp': 0, 'fp': 0, 'fn': 0}
        for stroke in Config.CLASSES
    }

    for result in results:
        predicted_points = result['predicted_points']
        gt_points = result['gt_points']
        matches = result['matches']

        matched_pred_indices = set()
        matched_gt_indices = set()

        for pred_idx, gt_idx in matches:
            pred_stroke = predicted_points[pred_idx][1]
            gt_stroke = gt_points[gt_idx][1]

            matched_pred_indices.add(pred_idx)
            matched_gt_indices.add(gt_idx)

            if pred_stroke == gt_stroke:
                stroke_stats[gt_stroke]['tp'] += 1
            else:
                stroke_stats[gt_stroke]['fn'] += 1
                stroke_stats[pred_stroke]['fp'] += 1

        for i, (_, stroke) in enumerate(predicted_points):
            if i not in matched_pred_indices:
                stroke_stats[stroke]['fp'] += 1

        for i, (_, stroke) in enumerate(gt_points):
            if i not in matched_gt_indices:
                stroke_stats[stroke]['fn'] += 1

    metrics = {}
    for stroke in Config.CLASSES:
        tp = stroke_stats[stroke]['tp']
        fp = stroke_stats[stroke]['fp']
        fn = stroke_stats[stroke]['fn']

        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        metrics[stroke] = {
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'recall': recall,
            'precision': precision,
            'f1': f1
        }

    return metrics


def calculate_frame_timing_metrics(predicted_frames: List[int], gt_frames: List[int],
                                   frame_threshold: int = 30) -> Dict[str, float]:
    """
    Frame Timing Metricsを計算（1対1マッチング方式）

    - Recall: 正解ストロークのうち、30フレーム以内に予測とマッチしたものの割合
    - Precision: 予測ストロークのうち、30フレーム以内に正解とマッチしたものの割合
    - F1: Recall と Precision の調和平均

    1対1マッチング: 1つの予測は1つの正解にのみマッチする（貪欲マッチング）

    Args:
        predicted_frames: 予測フレーム番号のリスト
        gt_frames: 正解フレーム番号のリスト
        frame_threshold: フレームタイミング一致判定の閾値（デフォルト30フレーム）

    Returns:
        dict: {'recall': float, 'precision': float, 'f1': float}
    """
    if len(gt_frames) == 0 and len(predicted_frames) == 0:
        return {'recall': 1.0, 'precision': 1.0, 'f1': 1.0}

    if len(gt_frames) == 0:
        return {'recall': 0.0, 'precision': 0.0, 'f1': 0.0}

    if len(predicted_frames) == 0:
        return {'recall': 0.0, 'precision': 0.0, 'f1': 0.0}

    # 距離行列を作成
    distances = np.zeros((len(predicted_frames), len(gt_frames)))
    for i, pred_frame in enumerate(predicted_frames):
        for j, gt_frame in enumerate(gt_frames):
            distances[i, j] = abs(pred_frame - gt_frame)

    # 貪欲マッチング（距離が近い順にマッチング）
    matched_pred = set()
    matched_gt = set()

    while True:
        min_dist = float('inf')
        min_i, min_j = -1, -1

        for i in range(len(predicted_frames)):
            if i in matched_pred:
                continue
            for j in range(len(gt_frames)):
                if j in matched_gt:
                    continue
                if distances[i, j] < min_dist:
                    min_dist = distances[i, j]
                    min_i, min_j = i, j

        # これ以上マッチングできない、または閾値超え
        if min_i == -1 or min_dist > frame_threshold:
            break

        matched_pred.add(min_i)
        matched_gt.add(min_j)

    # Recall: マッチした正解数 / 全正解数
    recall = len(matched_gt) / len(gt_frames)

    # Precision: マッチした予測数 / 全予測数
    precision = len(matched_pred) / len(predicted_frames)

    # F1-score
    if recall + precision > 0:
        f1 = 2 * recall * precision / (recall + precision)
    else:
        f1 = 0.0

    return {
        'recall': recall,
        'precision': precision,
        'f1': f1
    }


# ==============================================================================
# 混同行列（2種類）
# ==============================================================================
def create_confusion_matrix_frame_matching(results: List[Dict]) -> pd.DataFrame:
    """混同行列（フレームマッチングベース）"""
    confusion = defaultdict(lambda: defaultdict(int))

    for result in results:
        predicted_points = result['predicted_points']
        gt_points = result['gt_points']

        matched_gt_indices = set()

        for gt_idx, (gt_frame, gt_stroke) in enumerate(gt_points):
            matched = False

            for pred_frame, pred_stroke in predicted_points:
                if abs(pred_frame - gt_frame) <= Config.FRAME_THRESHOLD:
                    confusion[gt_stroke][pred_stroke] += 1
                    matched_gt_indices.add(gt_idx)
                    matched = True
                    break

            if not matched:
                confusion[gt_stroke]['miss'] += 1

    confusion_matrix = []
    for gt in Config.CLASSES:
        row = []
        for pred in Config.CLASSES + ['miss']:
            row.append(confusion[gt][pred])
        confusion_matrix.append(row)

    confusion_df = pd.DataFrame(
        confusion_matrix,
        index=[Config.CLASS_TO_ABBREV[s] for s in Config.CLASSES],
        columns=[Config.CLASS_TO_ABBREV.get(s, 'miss') for s in Config.CLASSES + ['miss']]
    )

    return confusion_df


def create_confusion_matrix_sequence_matching(results: List[Dict]) -> pd.DataFrame:
    """混同行列（シーケンスマッチングベース: improved_levenshtein_distance）"""
    confusion = defaultdict(lambda: defaultdict(int))

    for result in results:
        predicted_points = result['predicted_points']
        gt_points = result['gt_points']
        matches = result['matches']

        matched_gt_indices = set()

        for pred_idx, gt_idx in matches:
            pred_stroke = predicted_points[pred_idx][1]
            gt_stroke = gt_points[gt_idx][1]

            confusion[gt_stroke][pred_stroke] += 1
            matched_gt_indices.add(gt_idx)

        for gt_idx, (_, gt_stroke) in enumerate(gt_points):
            if gt_idx not in matched_gt_indices:
                confusion[gt_stroke]['miss'] += 1

    confusion_matrix = []
    for gt in Config.CLASSES:
        row = []
        for pred in Config.CLASSES + ['miss']:
            row.append(confusion[gt][pred])
        confusion_matrix.append(row)

    confusion_df = pd.DataFrame(
        confusion_matrix,
        index=[Config.CLASS_TO_ABBREV[s] for s in Config.CLASSES],
        columns=[Config.CLASS_TO_ABBREV.get(s, 'miss') for s in Config.CLASSES + ['miss']]
    )

    return confusion_df


def plot_confusion_matrix(confusion_df: pd.DataFrame, output_path: Path, title: str):
    """混同行列をヒートマップとして可視化"""
    plt.figure(figsize=(10, 8))

    confusion_normalized = confusion_df.div(confusion_df.sum(axis=1), axis=0) * 100

    sns.heatmap(confusion_normalized, annot=True, fmt='.1f', cmap='RdYlGn_r',
                vmin=0, vmax=100, cbar_kws={'label': 'Percentage (%)'})

    plt.title(f'{title}\n(Each row sums to 100%)', fontsize=14)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Ground Truth', fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


# ==============================================================================
# 可視化関数
# ==============================================================================
def plot_segmentation_analysis(predictions: np.ndarray, detected_peaks: np.ndarray,
                               gt_frames: List[int], video_id: str, person: str,
                               output_path: Path):
    """Segmentation予測の可視化"""
    fig, ax = plt.subplots(figsize=(16, 6))

    frames_axis = np.arange(len(predictions))
    ax.plot(frames_axis, predictions, label='Segmentation Prediction', linewidth=2, color='blue', alpha=0.7)

    threshold = np.percentile(predictions, Config.ADAPTIVE_THRESHOLD_PERCENTILE)
    ax.axhline(y=threshold, color='orange', linestyle='--', linewidth=1.5,
               label=f'Adaptive Threshold (P{Config.ADAPTIVE_THRESHOLD_PERCENTILE})')

    if len(detected_peaks) > 0:
        ax.scatter(detected_peaks, predictions[detected_peaks],
                  color='red', s=100, zorder=5, label=f'Detected Peaks ({len(detected_peaks)})', marker='o')

    if len(gt_frames) > 0:
        ax.scatter(gt_frames, [threshold * 0.5] * len(gt_frames),
                  color='green', s=150, zorder=5, label=f'Ground Truth ({len(gt_frames)})', marker='x', linewidths=3)

    ax.set_xlabel('Frame Number', fontsize=12)
    ax.set_ylabel('Stroke Probability', fontsize=12)
    ax.set_title(f'Segmentation Analysis - {person} Video {video_id}', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()


def plot_classification_analysis(predicted_points: List[Tuple[int, str, float]],
                                 gt_points: List[Tuple[int, str]],
                                 video_id: str, person: str,
                                 output_path: Path):
    """Classification結果の可視化"""
    fig, ax = plt.subplots(figsize=(14, 8))

    y_positions = {'BB': 4, 'BT': 3, 'FB': 2, 'FT': 1}
    colors = {'BB': 'blue', 'BT': 'cyan', 'FB': 'orange', 'FT': 'red'}

    for frame, stroke, prob in predicted_points:
        abbr = Config.CLASS_TO_ABBREV[stroke]
        y = y_positions[abbr]
        ax.scatter(frame, y, color=colors[abbr], s=200, alpha=0.6, marker='o', edgecolors='black', linewidths=1.5)
        ax.text(frame, y + 0.15, f'{prob:.2f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    for frame, stroke in gt_points:
        abbr = Config.CLASS_TO_ABBREV[stroke]
        y = y_positions[abbr]
        ax.scatter(frame, y, color=colors[abbr], s=300, alpha=1.0, marker='x', linewidths=3)

    ax.set_yticks([1, 2, 3, 4])
    ax.set_yticklabels(['FT', 'FB', 'BT', 'BB'], fontsize=12)
    ax.set_xlabel('Frame Number', fontsize=12)
    ax.set_ylabel('Stroke Type', fontsize=12)
    ax.set_title(f'Classification Results - {person} Video {video_id}\n(Circle=Predicted, X=Ground Truth)',
                 fontsize=14, fontweight='bold')
    ax.grid(True, axis='x', alpha=0.3)
    ax.set_ylim(0.5, 4.5)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=colors['BB'], label='BB (Backhand Backspin)'),
        Patch(facecolor=colors['BT'], label='BT (Backhand Topspin)'),
        Patch(facecolor=colors['FB'], label='FB (Forehand Backspin)'),
        Patch(facecolor=colors['FT'], label='FT (Forehand Topspin)'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()


# ==============================================================================
# 単一動画評価
# ==============================================================================
def evaluate_single_video(
    video_id: str,
    video_file: Path,
    person: str,
    data_dir: Path,
    frame_dir: Path,
    seg_model: SegmentationModel,
    cls_model: ClassificationModel,
    device: torch.device,
    vis_dir: Path
) -> Dict:
    """1つの動画を評価"""
    try:
        # 正解データ読み込み
        gt_sequence_path = data_dir / f"{video_id}.txt"
        gt_frames_path = frame_dir / f"{video_id}.txt"

        if not gt_sequence_path.exists() or not gt_frames_path.exists():
            print(f"  Warning: Ground truth not found for video {video_id}")
            return None

        gt_sequence = load_ground_truth_sequence(gt_sequence_path)
        gt_frames = load_ground_truth_frames(gt_frames_path)

        if len(gt_sequence) != len(gt_frames):
            print(f"  Warning: GT sequence and frames length mismatch for video {video_id}")
            return None

        # 動画読み込み
        frames, original_num_frames = load_video(str(video_file), Config.RESOLUTION)

        # Segmentation予測
        predictions = predict_stroke_points(seg_model, frames, device)

        # ピーク検出
        detected_peaks = detect_peaks_adaptive_centered_ensemble_v2(
            predictions,
            min_distance=Config.MIN_DISTANCE,
            percentile=Config.ADAPTIVE_THRESHOLD_PERCENTILE,
            tolerance=Config.TOLERANCE
        )

        # Classification
        predicted_strokes = []
        predicted_probs = []

        for peak_frame in detected_peaks:
            frames_30 = extract_30_frames(frames, peak_frame, Config.FRAMES_BEFORE, Config.FRAMES_AFTER)

            if frames_30 is None:
                continue

            stroke_class, probability = classify_stroke(cls_model, frames_30, device)
            predicted_strokes.append(stroke_class)
            predicted_probs.append(float(probability))

        # 予測ポイント作成
        predicted_frames = detected_peaks[:len(predicted_strokes)].tolist()
        predicted_points = [(predicted_frames[i], predicted_strokes[i]) for i in range(len(predicted_strokes))]
        predicted_points_with_prob = [(predicted_frames[i], predicted_strokes[i], predicted_probs[i])
                                      for i in range(len(predicted_strokes))]

        # 正解ポイント作成
        gt_points = [(gt_frames[i], gt_sequence[i]) for i in range(len(gt_sequence))]

        # Edit Distance計算
        edit_dist = levenshtein_distance(predicted_strokes, gt_sequence)
        improved_edit_dist, matches = improved_levenshtein_distance(predicted_points, gt_points,
                                                                    frame_threshold=Config.FRAME_THRESHOLD)

        # Exact Match判定
        exact_match = (predicted_strokes == gt_sequence)

        # Exact Match with Frame: improved_edit_distanceが0の場合のみTrue
        # (evaluate_search_parameter.pyと同じ実装)
        exact_match_with_frame = (improved_edit_dist == 0)

        # Frame Timing Metrics計算
        frame_timing = calculate_frame_timing_metrics(predicted_frames, gt_frames, Config.FRAME_THRESHOLD)

        # 可視化
        seg_vis_path = vis_dir / f"{video_id}_segmentation.png"
        plot_segmentation_analysis(predictions, detected_peaks, gt_frames, video_id, person, seg_vis_path)

        cls_vis_path = vis_dir / f"{video_id}_classification.png"
        plot_classification_analysis(predicted_points_with_prob, gt_points, video_id, person, cls_vis_path)

        return {
            'video_id': video_id,
            'person': person,
            'ground_truth': gt_sequence,
            'predicted': predicted_strokes,
            'gt_frames': gt_frames,
            'predicted_frames': predicted_frames,
            'predicted_probs': predicted_probs,
            'predicted_points': predicted_points,
            'gt_points': gt_points,
            'matches': matches,
            'edit_distance': edit_dist,
            'improved_edit_distance': improved_edit_dist,
            'exact_match': exact_match,
            'exact_match_with_frame': exact_match_with_frame,
            'frame_recall': frame_timing['recall'],
            'frame_precision': frame_timing['precision'],
            'frame_f1': frame_timing['f1'],
            'gt_length': len(gt_sequence),
            'pred_length': len(predicted_strokes)
        }

    except Exception as e:
        print(f"  Error processing video {video_id}: {e}")
        import traceback
        traceback.print_exc()
        return None


# ==============================================================================
# メイン実験実行
# ==============================================================================
def main():
    print("=" * 80)
    print("ViSTec 本実験開始")
    print("=" * 80)
    print(f"実験開始時刻: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"デバイス: {Config.DEVICE}")
    print(f"評価対象: {', '.join(Config.PERSONS)} ({sum([len(list((Config.BASE_DIR / p / 'videos').glob('*.mp4'))) for p in Config.PERSONS])}動画)")
    print()

    # モデルロード
    print("モデルをロード中...")
    seg_model = SegmentationModel(
        Config.MODEL_NAME,
        Config.FEATURE_DIM,
        num_frames=30
    ).to(Config.DEVICE)

    cls_model = ClassificationModel(
        Config.MODEL_NAME,
        num_classes=len(Config.CLASSES)
    ).to(Config.DEVICE)

    checkpoint = torch.load(Config.SEGMENTATION_MODEL_PATH, map_location=Config.DEVICE, weights_only=False)
    seg_model.load_state_dict(checkpoint['model_state_dict'])

    checkpoint = torch.load(Config.CLASSIFICATION_MODEL_PATH, map_location=Config.DEVICE, weights_only=False)
    cls_model.load_state_dict(checkpoint['model_state_dict'])

    seg_model.eval()
    cls_model.eval()
    print("モデルロード完了\n")

    # 各人ごとに評価
    all_results = []
    person_results = {person: [] for person in Config.PERSONS}

    for person in Config.PERSONS:
        print(f"\n{'='*80}")
        print(f"{person.upper()}の評価開始")
        print(f"{'='*80}")

        videos_dir = Config.BASE_DIR / person / "videos"
        data_dir = Config.BASE_DIR / person / "data"
        frame_dir = Config.BASE_DIR / person / "frame"
        vis_dir = Path("visualizations") / person
        vis_dir.mkdir(parents=True, exist_ok=True)

        video_files = sorted(list(videos_dir.glob("*.mp4")))

        print(f"動画数: {len(video_files)}\n")

        for i, video_file in enumerate(video_files, 1):
            video_id = video_file.stem
            print(f"[{i}/{len(video_files)}] Processing {person}/{video_id}.mp4...")

            result = evaluate_single_video(
                video_id, video_file, person, data_dir, frame_dir,
                seg_model, cls_model, Config.DEVICE, vis_dir
            )

            if result is not None:
                all_results.append(result)
                person_results[person].append(result)

                gt_abbr = ','.join([Config.CLASS_TO_ABBREV[s] for s in result['ground_truth']])
                pred_abbr = ','.join([Config.CLASS_TO_ABBREV[s] for s in result['predicted']])
                print(f"  GT: {gt_abbr} | Pred: {pred_abbr} | Edit Dist: {result['edit_distance']} | "
                      f"Improved Dist: {result['improved_edit_distance']}")

        # 各人のCSV保存
        csv_path = Path("results3") / f"{person}_evaluation_with_frame.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)

        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'video_id', 'ground_truth', 'predicted', 'gt_frames', 'pred_frames', 'pred_probs',
                'edit_distance', 'improved_edit_distance',
                'exact_match', 'exact_match_with_frame',
                'frame_recall', 'frame_precision', 'frame_f1',
                'gt_length', 'pred_length'
            ])
            writer.writeheader()

            # video_idでソート（数値として）
            sorted_results = sorted(person_results[person], key=lambda x: int(x['video_id']))
            for r in sorted_results:
                writer.writerow({
                    'video_id': r['video_id'],
                    'ground_truth': ','.join([Config.CLASS_TO_ABBREV[s] for s in r['ground_truth']]),
                    'predicted': ','.join([Config.CLASS_TO_ABBREV[s] for s in r['predicted']]),
                    'gt_frames': ','.join([str(f) for f in r['gt_frames']]),
                    'pred_frames': ','.join([str(f) for f in r['predicted_frames']]),
                    'pred_probs': ','.join([f'{p:.4f}' for p in r['predicted_probs']]),
                    'edit_distance': r['edit_distance'],
                    'improved_edit_distance': r['improved_edit_distance'],
                    'exact_match': r['exact_match'],
                    'exact_match_with_frame': r['exact_match_with_frame'],
                    'frame_recall': f"{r['frame_recall']:.4f}",
                    'frame_precision': f"{r['frame_precision']:.4f}",
                    'frame_f1': f"{r['frame_f1']:.4f}",
                    'gt_length': r['gt_length'],
                    'pred_length': r['pred_length']
                })

        print(f"\n{person}の結果を {csv_path} に保存しました")

        # 各人のサマリーレポート作成
        summary_path = Path("results") / f"{person}_summary.txt"

        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write(f"{person.upper()} 評価サマリーレポート\n")
            f.write("=" * 80 + "\n")
            f.write(f"評価動画数: {len(person_results[person])}動画\n")
            f.write("\n")

            # 評価指標
            person_exact_matches = sum(1 for r in person_results[person] if r['exact_match'])
            person_exact_match_rate = person_exact_matches / len(person_results[person]) if len(person_results[person]) > 0 else 0.0

            person_exact_matches_with_frame = sum(1 for r in person_results[person] if r['exact_match_with_frame'])
            person_exact_match_with_frame_rate = person_exact_matches_with_frame / len(person_results[person]) if len(person_results[person]) > 0 else 0.0

            person_avg_edit_distance = sum(r['edit_distance'] for r in person_results[person]) / len(person_results[person]) if len(person_results[person]) > 0 else 0.0
            person_avg_improved_edit_distance = sum(r['improved_edit_distance'] for r in person_results[person]) / len(person_results[person]) if len(person_results[person]) > 0 else 0.0

            # Frame Timing Metricsの平均
            person_avg_frame_recall = sum(r['frame_recall'] for r in person_results[person]) / len(person_results[person]) if len(person_results[person]) > 0 else 0.0
            person_avg_frame_precision = sum(r['frame_precision'] for r in person_results[person]) / len(person_results[person]) if len(person_results[person]) > 0 else 0.0
            person_avg_frame_f1 = sum(r['frame_f1'] for r in person_results[person]) / len(person_results[person]) if len(person_results[person]) > 0 else 0.0

            f.write("=" * 80 + "\n")
            f.write("評価指標\n")
            f.write("=" * 80 + "\n")
            f.write(f"Exact Match Rate (Sequence only): {person_exact_match_rate:.2%} ({person_exact_matches}/{len(person_results[person])})\n")
            f.write(f"Exact Match Rate (Sequence + Frame): {person_exact_match_with_frame_rate:.2%} ({person_exact_matches_with_frame}/{len(person_results[person])})\n")
            f.write(f"Average Edit Distance (type only): {person_avg_edit_distance:.2f}\n")
            f.write(f"Average Edit Distance (type + timing): {person_avg_improved_edit_distance:.2f}\n")
            f.write("\n")

            f.write("=" * 80 + "\n")
            f.write("Frame Timing Metrics (Average)\n")
            f.write("=" * 80 + "\n")
            f.write(f"Recall:    {person_avg_frame_recall:.2%}\n")
            f.write(f"Precision: {person_avg_frame_precision:.2%}\n")
            f.write(f"F1-score:  {person_avg_frame_f1:.2%}\n")
            f.write("\n")

            # Stroke-wise metrics (各人版)
            person_stroke_metrics = calculate_stroke_wise_metrics(person_results[person])

            f.write("=" * 80 + "\n")
            f.write("Stroke-wise Metrics\n")
            f.write("=" * 80 + "\n")
            for stroke in Config.CLASSES:
                abbr = Config.CLASS_TO_ABBREV[stroke]
                metrics = person_stroke_metrics[stroke]
                f.write(f"{abbr} ({stroke}):\n")
                f.write(f"  Recall:    {metrics['recall']:.2%} ({metrics['tp']}/{metrics['tp'] + metrics['fn']})\n")
                f.write(f"  Precision: {metrics['precision']:.2%} ({metrics['tp']}/{metrics['tp'] + metrics['fp']})\n")
                f.write(f"  F1-score:  {metrics['f1']:.2%}\n")
                f.write("\n")

            # 予測数のバランス
            total_gt = sum(r['gt_length'] for r in person_results[person])
            total_pred = sum(r['pred_length'] for r in person_results[person])
            pred_gt_ratio = total_pred / total_gt if total_gt > 0 else 0.0

            f.write("=" * 80 + "\n")
            f.write("予測数のバランス\n")
            f.write("=" * 80 + "\n")
            f.write(f"正解ストローク総数: {total_gt}\n")
            f.write(f"予測ストローク総数: {total_pred}\n")
            f.write(f"予測/正解比率: {pred_gt_ratio:.2f}\n")
            f.write("\n")

            # 動画ごとの詳細結果
            f.write("=" * 80 + "\n")
            f.write("動画ごとの詳細結果\n")
            f.write("=" * 80 + "\n")
            for r in person_results[person]:
                gt_abbr = ','.join([Config.CLASS_TO_ABBREV[s] for s in r['ground_truth']])
                pred_abbr = ','.join([Config.CLASS_TO_ABBREV[s] for s in r['predicted']])

                f.write(f"Video {r['video_id']:>3}: GT=[{gt_abbr:>15}] Pred=[{pred_abbr:>15}] | ")
                f.write(f"EditDist={r['edit_distance']:>2} ImprDist={r['improved_edit_distance']:>2} | ")
                f.write(f"ExactMatch={'✓' if r['exact_match'] else '✗'} FrameMatch={'✓' if r['exact_match_with_frame'] else '✗'}\n")

        print(f"{person}のサマリーレポートを {summary_path} に保存しました")

    # 全体評価結果
    print(f"\n\n{'='*80}")
    print("全体評価結果")
    print(f"{'='*80}")

    total_videos = len(all_results)

    # Exact Match Rate (Sequence only)
    exact_matches = sum(1 for r in all_results if r['exact_match'])
    exact_match_rate = exact_matches / total_videos if total_videos > 0 else 0.0

    print(f"\n[Exact Match Rate (Sequence only)]")
    print(f"  {exact_matches}/{total_videos} = {exact_match_rate:.2%}")

    # Exact Match Rate (Sequence + Frame timing)
    exact_matches_with_frame = sum(1 for r in all_results if r['exact_match_with_frame'])
    exact_match_with_frame_rate = exact_matches_with_frame / total_videos if total_videos > 0 else 0.0

    print(f"\n[Exact Match Rate (Sequence + Frame timing)]")
    print(f"  {exact_matches_with_frame}/{total_videos} = {exact_match_with_frame_rate:.2%}")

    # Average Edit Distance (type only)
    avg_edit_distance = sum(r['edit_distance'] for r in all_results) / total_videos if total_videos > 0 else 0.0

    print(f"\n[Average Edit Distance (type only)]")
    print(f"  {avg_edit_distance:.2f}")

    # Average Improved Edit Distance (type + timing)
    avg_improved_edit_distance = sum(r['improved_edit_distance'] for r in all_results) / total_videos if total_videos > 0 else 0.0

    print(f"\n[Average Edit Distance (type + timing)]")
    print(f"  {avg_improved_edit_distance:.2f}")

    # Stroke-wise metrics
    print(f"\n[Stroke-wise Metrics]")
    stroke_metrics = calculate_stroke_wise_metrics(all_results)

    for stroke in Config.CLASSES:
        abbr = Config.CLASS_TO_ABBREV[stroke]
        metrics = stroke_metrics[stroke]
        print(f"\n  {abbr} ({stroke}):")
        print(f"    Recall:    {metrics['recall']:.2%} ({metrics['tp']}/{metrics['tp'] + metrics['fn']})")
        print(f"    Precision: {metrics['precision']:.2%} ({metrics['tp']}/{metrics['tp'] + metrics['fp']})")
        print(f"    F1-score:  {metrics['f1']:.2%}")

    # 全体結果CSV保存
    overall_csv_path = Path("results2") / "overall_evaluation_with_frame.csv"
    overall_csv_path.parent.mkdir(parents=True, exist_ok=True)

    with open(overall_csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'video_id', 'person', 'ground_truth', 'predicted', 'gt_frames', 'pred_frames', 'pred_probs',
            'edit_distance', 'improved_edit_distance',
            'exact_match', 'exact_match_with_frame',
            'frame_recall', 'frame_precision', 'frame_f1',
            'gt_length', 'pred_length'
        ])
        writer.writeheader()

        # personとvideo_idでソート（person優先、その中でvideo_idを数値ソート）
        sorted_results = sorted(all_results, key=lambda x: (x['person'], int(x['video_id'])))
        for r in sorted_results:
            writer.writerow({
                'video_id': r['video_id'],
                'person': r['person'],
                'ground_truth': ','.join([Config.CLASS_TO_ABBREV[s] for s in r['ground_truth']]),
                'predicted': ','.join([Config.CLASS_TO_ABBREV[s] for s in r['predicted']]),
                'gt_frames': ','.join([str(f) for f in r['gt_frames']]),
                'pred_frames': ','.join([str(f) for f in r['predicted_frames']]),
                'pred_probs': ','.join([f'{p:.4f}' for p in r['predicted_probs']]),
                'edit_distance': r['edit_distance'],
                'improved_edit_distance': r['improved_edit_distance'],
                'exact_match': r['exact_match'],
                'exact_match_with_frame': r['exact_match_with_frame'],
                'frame_recall': f"{r['frame_recall']:.4f}",
                'frame_precision': f"{r['frame_precision']:.4f}",
                'frame_f1': f"{r['frame_f1']:.4f}",
                'gt_length': r['gt_length'],
                'pred_length': r['pred_length']
            })

    print(f"\n全体結果を {overall_csv_path} に保存しました")

    # 混同行列作成（2種類）
    print(f"\n{'='*80}")
    print("混同行列作成中...")
    print(f"{'='*80}")

    # 1. フレームマッチングベース
    confusion_frame = create_confusion_matrix_frame_matching(all_results)
    confusion_frame_normalized = confusion_frame.div(confusion_frame.sum(axis=1), axis=0) * 100

    frame_match_dir = Path("confusion_matrices/frame_matching")
    frame_match_dir.mkdir(parents=True, exist_ok=True)

    confusion_frame.to_csv(frame_match_dir / "confusion_matrix.csv", encoding='utf-8-sig')
    confusion_frame_normalized.to_csv(frame_match_dir / "confusion_matrix_normalized.csv", encoding='utf-8-sig')
    plot_confusion_matrix(confusion_frame, frame_match_dir / "confusion_matrix.png",
                         "Confusion Matrix (Frame Matching)")

    print("\n[Frame Matching Confusion Matrix]")
    print(confusion_frame)
    print("\nNormalized (%):")
    print(confusion_frame_normalized.round(1))

    # 2. シーケンスマッチングベース
    confusion_seq = create_confusion_matrix_sequence_matching(all_results)
    confusion_seq_normalized = confusion_seq.div(confusion_seq.sum(axis=1), axis=0) * 100

    seq_match_dir = Path("confusion_matrices/sequence_matching")
    seq_match_dir.mkdir(parents=True, exist_ok=True)

    confusion_seq.to_csv(seq_match_dir / "confusion_matrix.csv", encoding='utf-8-sig')
    confusion_seq_normalized.to_csv(seq_match_dir / "confusion_matrix_normalized.csv", encoding='utf-8-sig')
    plot_confusion_matrix(confusion_seq, seq_match_dir / "confusion_matrix.png",
                         "Confusion Matrix (Sequence Matching)")

    print("\n[Sequence Matching Confusion Matrix]")
    print(confusion_seq)
    print("\nNormalized (%):")
    print(confusion_seq_normalized.round(1))

    # サマリーレポート保存
    summary_path = Path("results") / "overall_summary.txt"

    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("ViSTec 本実験サマリーレポート\n")
        f.write("=" * 80 + "\n")
        f.write(f"実験日時: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"評価動画数: {total_videos}動画\n")
        f.write(f"  - ryoma: {len(person_results['ryoma'])}動画\n")
        f.write(f"  - tomoya: {len(person_results['tomoya'])}動画\n")
        f.write(f"  - tatuya: {len(person_results['tatuya'])}動画\n")
        f.write("\n")

        f.write("=" * 80 + "\n")
        f.write("評価指標\n")
        f.write("=" * 80 + "\n")
        f.write(f"Exact Match Rate (Sequence only): {exact_match_rate:.2%} ({exact_matches}/{total_videos})\n")
        f.write(f"Exact Match Rate (Sequence + Frame): {exact_match_with_frame_rate:.2%} ({exact_matches_with_frame}/{total_videos})\n")
        f.write(f"Average Edit Distance (type only): {avg_edit_distance:.2f}\n")
        f.write(f"Average Edit Distance (type + timing): {avg_improved_edit_distance:.2f}\n")
        f.write("\n")

        # Frame Timing Metricsの平均
        avg_frame_recall = sum(r['frame_recall'] for r in all_results) / len(all_results) if len(all_results) > 0 else 0.0
        avg_frame_precision = sum(r['frame_precision'] for r in all_results) / len(all_results) if len(all_results) > 0 else 0.0
        avg_frame_f1 = sum(r['frame_f1'] for r in all_results) / len(all_results) if len(all_results) > 0 else 0.0

        f.write("=" * 80 + "\n")
        f.write("Frame Timing Metrics (Average)\n")
        f.write("=" * 80 + "\n")
        f.write(f"Recall:    {avg_frame_recall:.2%}\n")
        f.write(f"Precision: {avg_frame_precision:.2%}\n")
        f.write(f"F1-score:  {avg_frame_f1:.2%}\n")
        f.write("\n")

        f.write("=" * 80 + "\n")
        f.write("Stroke-wise Metrics\n")
        f.write("=" * 80 + "\n")
        for stroke in Config.CLASSES:
            abbr = Config.CLASS_TO_ABBREV[stroke]
            metrics = stroke_metrics[stroke]
            f.write(f"{abbr} ({stroke}):\n")
            f.write(f"  Recall:    {metrics['recall']:.2%} ({metrics['tp']}/{metrics['tp'] + metrics['fn']})\n")
            f.write(f"  Precision: {metrics['precision']:.2%} ({metrics['tp']}/{metrics['tp'] + metrics['fp']})\n")
            f.write(f"  F1-score:  {metrics['f1']:.2%}\n")
            f.write("\n")

    print(f"\nサマリーレポートを {summary_path} に保存しました")

    print(f"\n{'='*80}")
    print("実験完了！")
    print(f"{'='*80}")
    print(f"実験終了時刻: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()


if __name__ == "__main__":
    main()
