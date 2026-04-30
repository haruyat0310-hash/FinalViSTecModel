"""
ピーク検出パラメータのグリッドサーチ

全動画に対して複数のパラメータセットを試し、最適なパラメータを見つける。
評価指標：
- フレーム番号の平均絶対誤差（MAE）
- 正解ストローク数の再現率（Recall）
- 適合率（Precision）
"""

import sys
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from typing import List, Tuple, Dict
from decord import VideoReader, cpu
from torchvision import transforms
from scipy.signal import savgol_filter, find_peaks
from transformers import VideoMAEModel, VideoMAEConfig
import itertools
import json
from tqdm import tqdm


# ==============================================================================
# 設定
# ==============================================================================
class Config:
    """設定"""
    # データパス
    VIDEOS_DIR = Path("haruya/videos")
    DATA_DIR = Path("haruya/data")
    FRAME_DIR = Path("haruya/frame")

    # モデルパス
    SEGMENTATION_MODEL_PATH = "./seg/best_model_segmentation.pth"
    CLASSIFICATION_MODEL_PATH = "./cls/best_model_classification.pth"

    # モデル設定
    MODEL_NAME = "MCG-NJU/videomae-base-finetuned-kinetics"
    FEATURE_DIM = 768
    RESOLUTION = 224
    SLICE_SIZE = 2

    # デフォルトパラメータ
    SMOOTHING_WINDOW = 5
    EDGE_MARGIN = 30

    # デバイス
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ==============================================================================
# モデル定義
# ==============================================================================
class SegmentationModel(nn.Module):
    """Segmentation Module"""
    def __init__(self, model_name: str, feature_dim: int = 768, slice_size: int = 2):
        super(SegmentationModel, self).__init__()
        self.slice_size = slice_size

        config = VideoMAEConfig.from_pretrained(model_name)
        config.num_frames = self.slice_size
        self.videomae = VideoMAEModel.from_pretrained(model_name, config=config)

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

        outputs = self.videomae(pixel_values=x)
        features = outputs.last_hidden_state[:, 1:, :].mean(dim=1)
        features = features.view(B, num_slices, -1)

        logits = self.fc_head(features)
        logits = logits.view(B, -1)
        probs = torch.sigmoid(logits)

        return probs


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
# データ読み込み
# ==============================================================================
def load_video(video_path: str, resolution: int) -> Tuple[torch.Tensor, int]:
    """動画を読み込んで前処理"""
    vr = VideoReader(str(video_path), ctx=cpu(0), width=resolution, height=resolution)
    original_num_frames = len(vr)

    frames = vr.get_batch(range(original_num_frames)).asnumpy()

    if original_num_frames % 2 == 1:
        last_frame = frames[-1:, :, :, :]
        frames = np.concatenate([frames, last_frame], axis=0)

    frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0

    transform = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    frames = transform(frames)
    return frames, original_num_frames


def load_ground_truth_frames(txt_path: Path) -> List[int]:
    """正解フレーム番号を読み込み"""
    with open(txt_path, 'r') as f:
        frames = [int(line.strip()) for line in f if line.strip()]
    return frames


def load_ground_truth_sequence(txt_path: Path) -> List[str]:
    """正解ストロークシーケンスを読み込み（略語→フルネーム変換）"""
    ABBREV_TO_CLASS = {
        'BB': 'backhand_backspin',
        'BT': 'backhand_topspin',
        'FB': 'forehand_backspin',
        'FT': 'forehand_topspin'
    }

    with open(txt_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]

    # 略語をフルネームに変換
    sequence = [ABBREV_TO_CLASS[abbrev] for abbrev in lines]
    return sequence


def extract_30_frames(frames: torch.Tensor, center_frame: int,
                      frames_before: int = 14, frames_after: int = 15):
    """ストロークポイントを中心に30フレーム分を抽出"""
    total_frames = frames.shape[0]

    start_frame = center_frame - frames_before
    end_frame = center_frame + frames_after + 1

    if start_frame < 0 or end_frame > total_frames:
        return None

    extracted = frames[start_frame:end_frame]

    return extracted


def classify_stroke(cls_model, frames_30: torch.Tensor, device: torch.device) -> str:
    """Classification Moduleでストローク技術を分類"""
    CLASSES = ['backhand_backspin', 'backhand_topspin', 'forehand_backspin', 'forehand_topspin']

    cls_model.eval()

    with torch.no_grad():
        frames_batch = frames_30.unsqueeze(0).to(device)
        logits = cls_model(frames_batch)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    class_idx = np.argmax(probs)
    class_name = CLASSES[class_idx]

    return class_name


# ==============================================================================
# ピーク検出関数
# ==============================================================================
def detect_peaks_adaptive_threshold(predictions: np.ndarray,
                                     percentile: int,
                                     min_distance: int) -> np.ndarray:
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
                       min_distance: int,
                       min_prominence: float) -> np.ndarray:
    """scipyのfind_peaksを使用したピーク検出"""
    peaks, _ = find_peaks(
        predictions,
        distance=min_distance,
        prominence=min_prominence
    )
    return peaks


def detect_peaks_gradient_based(predictions: np.ndarray,
                                min_distance: int) -> np.ndarray:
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


def detect_peaks_with_params(
    predictions: np.ndarray,
    min_distance: int,
    percentile: int,
    min_prominence: float,
    tolerance: int,
    edge_margin: int
) -> np.ndarray:
    """パラメータを指定してピーク検出（アンサンブル）"""
    # 適応的閾値ベース
    peaks_adaptive = detect_peaks_adaptive_threshold(predictions, percentile, min_distance)

    if len(peaks_adaptive) == 0:
        return np.array([])

    # Scipy
    peaks_scipy = detect_peaks_scipy(predictions, min_distance=min_distance * 5, min_prominence=min_prominence)

    # 勾配ベース
    peaks_gradient = detect_peaks_gradient_based(predictions, min_distance=min_distance * 5)

    # アンサンブル検証
    validated_peaks = []
    num_frames = len(predictions)

    for peak in peaks_adaptive:
        # エッジマージンフィルタ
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
                          device: torch.device,
                          smoothing_window: int) -> np.ndarray:
    """Segmentation Moduleでストロークポイントを検出"""
    seg_model.eval()

    with torch.no_grad():
        frames_batch = frames.unsqueeze(0).to(device)
        predictions = seg_model(frames_batch)
        predictions = predictions.squeeze(0).cpu().numpy()

    if len(predictions) > smoothing_window:
        window_length = smoothing_window
        if window_length % 2 == 0:
            window_length += 1
        predictions = savgol_filter(predictions, window_length, 2)

    return predictions


# ==============================================================================
# 評価関数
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


def improved_levenshtein_distance(pred_points: List[Dict], gt_points: List[Dict], frame_threshold: int = 15) -> int:
    """
    改良版編集距離: ストロークの種類 + フレームタイミングを統合評価

    時系列制約を含む:
    - pred_frame > gt_frame の場合、マッチング不可（cost=999）
    - フレーム差が15フレーム以内: 属性ベースの置換コスト (0, 1, 2)
    - フレーム差が15フレーム以上: 削除+挿入として扱う (cost=4)

    Args:
        pred_points: 予測の抽出ポイントリスト [{'frame': 100, 'stroke': 'forehand_backspin'}, ...]
        gt_points: 正解の抽出ポイントリスト [{'frame': 150, 'stroke': 'forehand_backspin'}, ...]
        frame_threshold: フレームタイミング一致判定の閾値（デフォルト15フレーム）

    Returns:
        edit_distance: 改良版編集距離
    """
    m, n = len(pred_points), len(gt_points)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    # 初期化: 挿入/削除のコストは2
    for i in range(m + 1):
        dp[i][0] = i * 2
    for j in range(n + 1):
        dp[0][j] = j * 2

    # DP計算
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            pred_stroke = pred_points[i-1]['stroke']
            gt_stroke = gt_points[j-1]['stroke']
            pred_frame = pred_points[i-1]['frame']
            gt_frame = gt_points[j-1]['frame']

            # 時系列制約: 予測フレームが正解フレームより後にある場合、マッチング不可
            if pred_frame > gt_frame:
                cost = 999  # 実質的に置換不可
            else:
                # フレームタイミングのずれを計算
                frame_diff = abs(pred_frame - gt_frame)

                # タイミングが15フレーム以内 → 置換を検討
                if frame_diff <= frame_threshold:
                    # 属性ベースの置換コスト
                    if pred_stroke == gt_stroke:
                        cost = 0  # 完全一致
                    else:
                        cost = character_difference(pred_stroke, gt_stroke)
                else:
                    # タイミングが15フレーム以上ずれている → 置換を許さない
                    # 削除+挿入として扱う (コスト4相当)
                    cost = 4

            dp[i][j] = min(
                dp[i-1][j] + 2,        # 削除 (コスト2)
                dp[i][j-1] + 2,        # 挿入 (コスト2)
                dp[i-1][j-1] + cost    # 置換 (コスト0~4 or 999)
            )

    return dp[m][n]


def calculate_frame_mae(predicted_frames: List[int], gt_frames: List[int], penalty: int = 50) -> float:
    """フレーム番号の平均絶対誤差（MAE）を計算（時系列順マッチング）

    時系列順を考慮して、各正解フレームに最も近い未使用の予測フレームを割り当てる。

    Args:
        predicted_frames: 予測フレーム番号リスト（昇順ソート済み想定）
        gt_frames: 正解フレーム番号リスト（昇順ソート済み想定）
        penalty: 未マッチのペナルティ（フレーム数相当）

    Returns:
        平均絶対誤差（MAE）
    """
    if len(predicted_frames) == 0 or len(gt_frames) == 0:
        return float('inf')

    pred_used = [False] * len(predicted_frames)
    errors = []

    # 各正解フレームに対して、最も近い未使用の予測フレームを探す
    for gt_frame in gt_frames:
        best_idx = None
        best_dist = float('inf')

        for i, pred_frame in enumerate(predicted_frames):
            if not pred_used[i]:
                dist = abs(pred_frame - gt_frame)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = i

        if best_idx is not None:
            errors.append(best_dist)
            pred_used[best_idx] = True
        else:
            # 対応する予測がない場合（見逃し）
            errors.append(penalty)

    # 未マッチの予測にもペナルティ（誤検出）
    for used in pred_used:
        if not used:
            errors.append(penalty)

    return np.mean(errors)


def calculate_metrics(predicted_frames: List[int], gt_frames: List[int], tolerance: int = 10) -> Dict[str, float]:
    """評価指標を計算（シーケンシャルマッチング）

    時系列を考慮し、各正解フレームに最も近い未使用の予測フレームをマッチング。
    GT重複参照を防ぐ。

    Args:
        predicted_frames: 予測フレーム番号リスト
        gt_frames: 正解フレーム番号リスト
        tolerance: 正解とみなす許容フレーム数（デフォルト10）

    Returns:
        precision: 適合率（予測のうち正解に近いものの割合）
        recall: 再現率（正解のうち検出できたものの割合）
        f1: F1スコア
        mae: 平均絶対誤差
        num_predicted: 予測数
        num_gt: 正解数
        pred_gt_ratio: 予測数/正解数の比率
    """
    if len(predicted_frames) == 0:
        return {
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'mae': float('inf'),
            'num_predicted': 0,
            'num_gt': len(gt_frames),
            'pred_gt_ratio': 0.0
        }

    if len(gt_frames) == 0:
        return {
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'mae': float('inf'),
            'num_predicted': len(predicted_frames),
            'num_gt': 0,
            'pred_gt_ratio': float('inf')
        }

    # シーケンシャルマッチング（GT重複なし、時系列考慮）
    pred_used = [False] * len(predicted_frames)
    matched_count = 0

    for gt_frame in gt_frames:
        best_idx = None
        best_dist = float('inf')

        for i, pred_frame in enumerate(predicted_frames):
            if not pred_used[i]:
                dist = abs(pred_frame - gt_frame)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = i

        # tolerance以内でマッチ
        if best_idx is not None and best_dist <= tolerance:
            matched_count += 1
            pred_used[best_idx] = True

    # Precision: マッチした予測 / 全予測
    # Recall: マッチした正解 / 全正解
    precision = matched_count / len(predicted_frames) if len(predicted_frames) > 0 else 0.0
    recall = matched_count / len(gt_frames) if len(gt_frames) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    mae = calculate_frame_mae(predicted_frames, gt_frames)

    pred_gt_ratio = len(predicted_frames) / len(gt_frames) if len(gt_frames) > 0 else float('inf')

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'mae': mae,
        'num_predicted': len(predicted_frames),
        'num_gt': len(gt_frames),
        'pred_gt_ratio': pred_gt_ratio
    }


# ==============================================================================
# グリッドサーチ
# ==============================================================================
def grid_search(seg_model: SegmentationModel, cls_model, device: torch.device, video_ids: List[str]):
    """グリッドサーチで最適なパラメータを探す

    Args:
        seg_model: Segmentationモデル
        cls_model: Classificationモデル（improved_edit_distance計算用）
        device: デバイス
        video_ids: 動画IDリスト
    """

    # パラメータグリッド
    param_grid = {
        'min_distance': [5, 10, 15, 20],
        'percentile': [70, 75, 80, 85, 90],
        'min_prominence': [0.1, 0.2, 0.3, 0.4],
        'tolerance': [3, 5, 7, 10],
        'smoothing_window': [3, 5, 7, 9]
    }

    # 固定パラメータ
    edge_margin = Config.EDGE_MARGIN

    print("=" * 80)
    print("ピーク検出パラメータのグリッドサーチ")
    print("=" * 80)
    print(f"対象動画数: {len(video_ids)}")
    print(f"パラメータグリッド:")
    for key, values in param_grid.items():
        print(f"  {key}: {values}")
    print(f"  edge_margin: {edge_margin} (固定)")

    total_combinations = 1
    for values in param_grid.values():
        total_combinations *= len(values)
    print(f"\n総組み合わせ数: {total_combinations}")
    print("=" * 80)
    print()

    # 全組み合わせを生成
    param_names = list(param_grid.keys())
    param_values = list(param_grid.values())
    all_combinations = list(itertools.product(*param_values))

    results = []

    # 各パラメータセットを試す
    for combination in tqdm(all_combinations, desc="Grid Search"):
        params = dict(zip(param_names, combination))

        # 全動画で評価
        video_metrics = []
        for video_id in video_ids:
            video_path = Config.VIDEOS_DIR / f"{video_id}.mp4"
            frame_path = Config.FRAME_DIR / f"{video_id}.txt"
            data_path = Config.DATA_DIR / f"{video_id}.txt"

            # 動画読み込み
            frames, _ = load_video(video_path, Config.RESOLUTION)

            # 正解読み込み
            gt_frames = load_ground_truth_frames(frame_path)
            gt_sequence = load_ground_truth_sequence(data_path)

            # 予測
            predictions = predict_stroke_points(seg_model, frames, device, params['smoothing_window'])

            # ピーク検出
            detected_peaks = detect_peaks_with_params(
                predictions,
                min_distance=params['min_distance'],
                percentile=params['percentile'],
                min_prominence=params['min_prominence'],
                tolerance=params['tolerance'],
                edge_margin=edge_margin
            )

            # 各ストロークポイントを分類
            predicted_frames = []
            predicted_sequence = []
            for stroke_point in detected_peaks:
                frames_30 = extract_30_frames(frames, stroke_point, 14, 15)
                if frames_30 is None:
                    continue

                class_name = classify_stroke(cls_model, frames_30, device)
                predicted_frames.append(int(stroke_point))
                predicted_sequence.append(class_name)

            # 予測ポイントリスト作成
            pred_points = [{'frame': predicted_frames[i], 'stroke': predicted_sequence[i]} for i in range(len(predicted_frames))]
            gt_points = [{'frame': gt_frames[i], 'stroke': gt_sequence[i]} for i in range(len(gt_sequence))]

            # improved_edit_distanceを計算（FRAME_THRESHOLD=30）
            if len(pred_points) > 0 and len(gt_points) > 0:
                improved_dist = improved_levenshtein_distance(pred_points, gt_points, frame_threshold=30)
            elif len(pred_points) == 0 and len(gt_points) == 0:
                improved_dist = 0
            else:
                # 片方が空の場合、挿入/削除コスト
                improved_dist = max(len(pred_points), len(gt_points)) * 2

            # Exact match with frame判定
            exact_match_with_frame = (improved_dist == 0)

            # フレーム差のMAE計算（ストロークタイプ一致時のみ）
            frame_mae = float('inf')
            if len(predicted_frames) == len(gt_frames):
                # 予測と正解が同数の場合のみ、フレーム差を計算
                frame_diffs = [abs(predicted_frames[i] - gt_frames[i]) for i in range(len(predicted_frames))]
                frame_mae = np.mean(frame_diffs) if frame_diffs else float('inf')

            # 従来の評価指標も計算
            metrics = calculate_metrics(predicted_frames, gt_frames, tolerance=10)
            metrics['improved_edit_distance'] = improved_dist
            metrics['exact_match_with_frame'] = exact_match_with_frame
            metrics['frame_mae'] = frame_mae
            video_metrics.append(metrics)

        # 平均スコアを計算
        avg_precision = np.mean([m['precision'] for m in video_metrics])
        avg_recall = np.mean([m['recall'] for m in video_metrics])
        avg_f1 = np.mean([m['f1'] for m in video_metrics])
        avg_mae = np.mean([m['mae'] for m in video_metrics if m['mae'] != float('inf')])
        avg_pred_gt_ratio = np.mean([m['pred_gt_ratio'] for m in video_metrics if m['pred_gt_ratio'] != float('inf')])
        avg_improved_edit_distance = np.mean([m['improved_edit_distance'] for m in video_metrics])

        # 新指標: exact_match_with_frame数とフレーム差MAE
        exact_match_count = sum([1 for m in video_metrics if m['exact_match_with_frame']])
        avg_frame_mae = np.mean([m['frame_mae'] for m in video_metrics if m['frame_mae'] != float('inf')])

        results.append({
            'params': params,
            'avg_precision': avg_precision,
            'avg_recall': avg_recall,
            'avg_f1': avg_f1,
            'avg_mae': avg_mae,
            'avg_pred_gt_ratio': avg_pred_gt_ratio,
            'avg_improved_edit_distance': avg_improved_edit_distance,
            'exact_match_count': exact_match_count,
            'avg_frame_mae': avg_frame_mae,
            'video_metrics': video_metrics
        })

    return results


def save_results(results: List[Dict], output_path: str = "grid_search_results.json"):
    """結果を保存"""
    # JSON用にデータを整形
    json_results = []
    for result in results:
        json_result = {
            'params': result['params'],
            'avg_precision': float(result['avg_precision']),
            'avg_recall': float(result['avg_recall']),
            'avg_f1': float(result['avg_f1']),
            'avg_mae': float(result['avg_mae']) if result['avg_mae'] != float('inf') else None,
            'avg_pred_gt_ratio': float(result['avg_pred_gt_ratio']) if result['avg_pred_gt_ratio'] != float('inf') else None,
            'avg_improved_edit_distance': float(result['avg_improved_edit_distance']),
            'exact_match_count': int(result['exact_match_count']),
            'avg_frame_mae': float(result['avg_frame_mae']) if result['avg_frame_mae'] != float('inf') else None,
        }
        json_results.append(json_result)

    with open(output_path, 'w') as f:
        json.dump(json_results, f, indent=2)

    print(f"\n結果を保存しました: {output_path}")


def print_top_results(results: List[Dict], top_n: int = 10):
    """上位N件の結果を表示"""
    print("\n" + "=" * 80)
    print(f"Top {top_n} パラメータセット（Exact Match Count順）")
    print("=" * 80)

    # Exact Match Count でソート（多い方が良い）
    sorted_results_exact = sorted(results, key=lambda x: x['exact_match_count'], reverse=True)

    for i, result in enumerate(sorted_results_exact[:top_n], 1):
        params = result['params']
        print(f"\n{i}. Exact Match Count={result['exact_match_count']}/24, "
              f"Frame MAE={result.get('avg_frame_mae', 'N/A'):.2f if result.get('avg_frame_mae') != float('inf') else 'N/A'}, "
              f"Improved Edit Dist={result['avg_improved_edit_distance']:.2f}")
        print(f"   パラメータ:")
        for key, value in params.items():
            print(f"     {key}: {value}")

    print("\n" + "=" * 80)
    print(f"Top {top_n} パラメータセット（Frame MAE順）")
    print("=" * 80)

    # Frame MAEでソート（小さい方が良い）
    sorted_results_frame_mae = sorted(
        results,
        key=lambda x: x.get('avg_frame_mae', float('inf')) if x.get('avg_frame_mae') != float('inf') else float('inf')
    )

    for i, result in enumerate(sorted_results_frame_mae[:top_n], 1):
        params = result['params']
        frame_mae = result.get('avg_frame_mae', float('inf'))
        print(f"\n{i}. Frame MAE={frame_mae:.2f if frame_mae != float('inf') else 'N/A'}, "
              f"Exact Match={result['exact_match_count']}/24, "
              f"F1={result['avg_f1']:.4f}")
        print(f"   パラメータ:")
        for key, value in params.items():
            print(f"     {key}: {value}")


# ==============================================================================
# メイン
# ==============================================================================
def main():
    print("モデルを読み込み中...")

    # Segmentationモデル
    seg_model = SegmentationModel(
        model_name=Config.MODEL_NAME,
        feature_dim=Config.FEATURE_DIM,
        slice_size=Config.SLICE_SIZE
    )
    checkpoint = torch.load(Config.SEGMENTATION_MODEL_PATH, map_location=Config.DEVICE, weights_only=False)
    seg_model.load_state_dict(checkpoint['model_state_dict'])
    seg_model = seg_model.to(Config.DEVICE)
    seg_model.eval()

    # Classificationモデル
    cls_model = ClassificationModel(Config.MODEL_NAME, num_classes=4).to(Config.DEVICE)
    checkpoint = torch.load(Config.CLASSIFICATION_MODEL_PATH, map_location=Config.DEVICE, weights_only=False)
    cls_model.load_state_dict(checkpoint['model_state_dict'])
    cls_model.eval()

    print("モデル読み込み完了")

    # 全動画ID
    video_ids = [str(i) for i in range(1, 25)]

    # グリッドサーチ実行
    results = grid_search(seg_model, cls_model, Config.DEVICE, video_ids)

    # 結果を保存
    save_results(results)

    # 上位結果を表示
    print_top_results(results, top_n=10)

    print("\nグリッドサーチ完了！")


if __name__ == "__main__":
    main()
