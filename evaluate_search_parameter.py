"""
ViSTec 評価スクリプト (Edit Distance + Frame Matching)

haruya/videos/内の動画を評価し、正解データと比較
- Edit Distance評価
- フレームマッチング評価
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
    """評価設定"""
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
    TOLERANCE = 3  # ピーク検証のtolerance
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

    # 評価設定（廃止: FRAME_THRESHOLDに統合）
    # FRAME_TOLERANCE = 15  # 旧設定（使用されていない）

    # デバイス
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ==============================================================================
# モデル定義（main.pyと同じ）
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


def detect_peaks_adaptive_centered_ensemble_v3(
    predictions: np.ndarray,
    min_distance: int = 10,
    percentile: int = 80,
    tolerance: int = 5,
    score_threshold_ratio: float = 0.85
) -> np.ndarray:
    """適応的閾値中心アンサンブル v3 - 予測スコアも考慮

    Args:
        score_threshold_ratio: 最高スコアに対する比率閾値（デフォルト0.85）
                              最高スコア * ratio 以上のピークのみ追加採用
    """
    peaks_adaptive = detect_peaks_adaptive_threshold(predictions, percentile, min_distance)

    if len(peaks_adaptive) == 0:
        return np.array([])

    peaks_scipy, _ = detect_peaks_scipy(predictions, min_distance=min_distance * 5, min_prominence=0.3)
    peaks_gradient = detect_peaks_gradient_based(predictions, min_distance=min_distance * 5)

    num_frames = len(predictions)
    edge_margin = 30

    # Adaptive peaksを予測スコアでソート
    peaks_adaptive_filtered = [p for p in peaks_adaptive if edge_margin <= p < num_frames - edge_margin]
    if len(peaks_adaptive_filtered) == 0:
        return np.array([])

    peak_scores = [(peak, predictions[peak]) for peak in peaks_adaptive_filtered]
    peak_scores.sort(key=lambda x: x[1], reverse=True)  # スコア降順

    # 最高スコアを取得
    max_score = peak_scores[0][1] if len(peak_scores) > 0 else 0
    score_threshold = max_score * score_threshold_ratio

    # Phase 1: support_count >= 2 のピークを無条件採用
    validated_peaks = []
    for peak, score in peak_scores:
        support_count = 1

        if len(peaks_scipy) > 0 and np.min(np.abs(peaks_scipy - peak)) <= tolerance:
            support_count += 1

        if len(peaks_gradient) > 0 and np.min(np.abs(peaks_gradient - peak)) <= tolerance:
            support_count += 1

        if support_count >= 2:
            validated_peaks.append(int(peak))

    # Phase 2: support_count == 1 でもスコアが閾値以上なら追加
    for peak, score in peak_scores:
        if peak not in validated_peaks and score >= score_threshold:
            validated_peaks.append(int(peak))

    # フレーム順にソート
    validated_peaks.sort()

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
        dp[i][0] = i * 2
    for j in range(n + 1):
        dp[0][j] = j * 2

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq1[i - 1] == seq2[j - 1]:
                cost = 0
            else:
                cost = character_difference(seq1[i - 1], seq2[j - 1])

            dp[i][j] = min(
                dp[i - 1][j] + 2,
                dp[i][j - 1] + 2,
                dp[i - 1][j - 1] + cost
            )

    return dp[m][n]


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


# ==============================================================================
# ストロークごとの評価指標計算
# ==============================================================================
def calculate_stroke_wise_metrics(results: List[Dict]) -> Dict:
    """ストロークごとのRecall, Precision, F1を計算"""
    stroke_metrics = {}

    for cls in Config.CLASSES:
        tp = 0
        fp = 0
        fn = 0

        for result in results:
            gt_seq = result['ground_truth']
            pred_seq = result['predicted']

            min_len = min(len(gt_seq), len(pred_seq))
            gt_seq_aligned = gt_seq[:min_len]
            pred_seq_aligned = pred_seq[:min_len]

            tp += sum([1 for p, g in zip(pred_seq_aligned, gt_seq_aligned) if p == cls and g == cls])
            fp += sum([1 for p, g in zip(pred_seq_aligned, gt_seq_aligned) if p == cls and g != cls])
            fn += sum([1 for p, g in zip(pred_seq_aligned, gt_seq_aligned) if p != cls and g == cls])

            if len(gt_seq) > len(pred_seq):
                fn += sum([1 for s in gt_seq[min_len:] if s == cls])
            elif len(pred_seq) > len(gt_seq):
                fp += sum([1 for s in pred_seq[min_len:] if s == cls])

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        stroke_metrics[cls] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': tp,
            'fp': fp,
            'fn': fn
        }

    return stroke_metrics


# ==============================================================================
# メイン評価処理
# ==============================================================================
def evaluate_single_video(video_id: str,
                         video_path: Path,
                         seg_model: SegmentationModel,
                         cls_model: ClassificationModel,
                         device: torch.device) -> Dict:
    """1つの動画を評価"""
    # 正解データのパス
    data_file = Config.DATA_DIR / f"{video_id}.txt"
    frame_file = Config.FRAME_DIR / f"{video_id}.txt"

    if not data_file.exists() or not frame_file.exists():
        return None

    # 正解データ読み込み
    gt_sequence = load_ground_truth_sequence(data_file)
    gt_frames = load_ground_truth_frames(frame_file)

    # 動画読み込み
    frames, _ = load_video(str(video_path), Config.RESOLUTION)

    # ストロークポイント検出
    predictions = predict_stroke_points(seg_model, frames, device)
    stroke_points = detect_peaks_adaptive_centered_ensemble_v2(
        predictions,
        min_distance=Config.MIN_DISTANCE,
        percentile=Config.ADAPTIVE_THRESHOLD_PERCENTILE,
        tolerance=Config.TOLERANCE
    )

    # 各ストロークポイントを分類
    predicted_sequence = []
    predicted_frames = []
    predicted_points = []  # improved_levenshtein_distance用
    predicted_probs = []  # 予測確率

    for stroke_point in stroke_points:
        frames_30 = extract_30_frames(frames, stroke_point,
                                      Config.FRAMES_BEFORE, Config.FRAMES_AFTER)

        if frames_30 is None:
            continue

        class_name, probability = classify_stroke(cls_model, frames_30, device)
        predicted_sequence.append(class_name)
        predicted_frames.append(int(stroke_point))
        predicted_points.append({'frame': int(stroke_point), 'stroke': class_name})
        predicted_probs.append(float(probability))  # 確率を保存

    # 正解ポイントリストを作成
    gt_points = [{'frame': gt_frames[i], 'stroke': gt_sequence[i]} for i in range(len(gt_sequence))]

    # Edit Distance計算（ストローク種類のみ、従来版）
    edit_dist = levenshtein_distance(gt_sequence, predicted_sequence)

    # Improved Edit Distance計算（ストローク種類 + フレームタイミング統合）
    improved_edit_dist = improved_levenshtein_distance(predicted_points, gt_points, frame_threshold=30)

    exact_match = (predicted_sequence == gt_sequence)

    # Exact match with frame (タイミングも考慮して完全一致)
    exact_match_with_frame = (improved_edit_dist == 0)

    return {
        'video_id': video_id,
        'ground_truth': gt_sequence,
        'predicted': predicted_sequence,
        'gt_frames': gt_frames,
        'predicted_frames': predicted_frames,
        'predicted_probs': predicted_probs,  # 予測確率を追加
        'edit_distance': edit_dist,
        'improved_edit_distance': improved_edit_dist,
        'exact_match': exact_match,
        'exact_match_with_frame': exact_match_with_frame,
        'gt_length': len(gt_sequence),
        'pred_length': len(predicted_sequence)
    }


def print_video_report(result: Dict):
    """動画ごとの評価レポートを表示"""
    video_id = result['video_id']
    gt_sequence = result['ground_truth']
    pred_sequence = result['predicted']
    edit_dist = result['edit_distance']
    improved_edit_dist = result['improved_edit_distance']
    exact_match = result['exact_match']
    exact_match_with_frame = result['exact_match_with_frame']

    # 略語に変換
    gt_abbrev = [Config.CLASS_TO_ABBREV[cls] for cls in gt_sequence]
    pred_abbrev = [Config.CLASS_TO_ABBREV[cls] for cls in pred_sequence]

    print(f"\n[{video_id}] Processing video {video_id}...")
    print(f"  Ground truth: {gt_abbrev}")
    print(f"  Predicted:    {pred_abbrev}")
    print(f"  Edit distance (type only): {edit_dist}")
    print(f"  Edit distance (type + timing): {improved_edit_dist}")
    print(f"  Exact match (type only): {'Yes' if exact_match else 'No'}")
    print(f"  Exact match with frame: {'Yes' if exact_match_with_frame else 'No'}")


def main():
    """メイン処理"""
    print(f"Using device: {Config.DEVICE}")
    print(f"\n{'='*80}")
    print(f"  ViSTec 評価システム (Edit Distance + Frame Matching)")
    print(f"{'='*80}\n")

    # モデルロード
    print(f"Loading models...")
    seg_model = SegmentationModel(Config.MODEL_NAME, Config.FEATURE_DIM, 30).to(Config.DEVICE)
    checkpoint = torch.load(Config.SEGMENTATION_MODEL_PATH, map_location=Config.DEVICE, weights_only=False)
    seg_model.load_state_dict(checkpoint['model_state_dict'])
    seg_model.eval()

    cls_model = ClassificationModel(Config.MODEL_NAME, num_classes=4).to(Config.DEVICE)
    checkpoint = torch.load(Config.CLASSIFICATION_MODEL_PATH, map_location=Config.DEVICE, weights_only=False)
    cls_model.load_state_dict(checkpoint['model_state_dict'])
    cls_model.eval()
    print(f"Models loaded successfully.\n")

    # 動画ファイルを取得
    video_files = sorted(list(Config.VIDEOS_DIR.glob("*.mp4")))

    if len(video_files) == 0:
        print(f"Error: No video files found in {Config.VIDEOS_DIR}")
        return

    print(f"{'='*80}")
    print(f"Starting evaluation")
    print(f"Number of videos: {len(video_files)}")
    print(f"{'='*80}")

    # 各動画を評価
    results = []
    for i, video_file in enumerate(video_files, 1):
        video_id = video_file.stem

        result = evaluate_single_video(
            video_id, video_file, seg_model, cls_model, Config.DEVICE
        )

        if result is not None:
            results.append(result)
            print_video_report(result)
        else:
            print(f"  Error: Failed to process video {video_id}")

    # 全体評価結果
    print(f"\n{'='*80}")
    print(f"OVERALL EVALUATION RESULTS")
    print(f"{'='*80}")

    # Exact Match Rate (Sequence only)
    exact_matches = sum(1 for r in results if r['exact_match'])
    total_videos = len(results)
    exact_match_rate = exact_matches / total_videos if total_videos > 0 else 0.0

    print(f"\n[Exact Match Rate (Sequence only)]")
    print(f"  {exact_matches}/{total_videos} = {exact_match_rate:.2%}")

    # Exact Match Rate (Sequence + Frame timing)
    exact_matches_with_frame = sum(1 for r in results if r['exact_match_with_frame'])
    exact_match_with_frame_rate = exact_matches_with_frame / total_videos if total_videos > 0 else 0.0

    print(f"\n[Exact Match Rate (Sequence + Frame timing)]")
    print(f"  {exact_matches_with_frame}/{total_videos} = {exact_match_with_frame_rate:.2%}")

    # Average Edit Distance (type only)
    avg_edit_distance = sum(r['edit_distance'] for r in results) / total_videos if total_videos > 0 else 0.0

    print(f"\n[Average Edit Distance (type only)]")
    print(f"  {avg_edit_distance:.2f}")

    # Average Improved Edit Distance (type + timing)
    avg_improved_edit_distance = sum(r['improved_edit_distance'] for r in results) / total_videos if total_videos > 0 else 0.0

    print(f"\n[Average Edit Distance (type + timing)]")
    print(f"  {avg_improved_edit_distance:.2f}")

    # Stroke-wise metrics
    print(f"\n[Stroke-wise Metrics]")
    stroke_metrics = calculate_stroke_wise_metrics(results)

    for stroke in Config.CLASSES:
        abbr = Config.CLASS_TO_ABBREV[stroke]
        metrics = stroke_metrics[stroke]
        print(f"\n  {abbr} ({stroke}):")
        print(f"    Recall:    {metrics['recall']:.2%} ({metrics['tp']}/{metrics['tp'] + metrics['fn']})")
        print(f"    Precision: {metrics['precision']:.2%} ({metrics['tp']}/{metrics['tp'] + metrics['fp']})")
        print(f"    F1-score:  {metrics['f1']:.2%}")

    # Save results to CSV
    import csv
    output_dir = Path("evaluation_results")
    output_dir.mkdir(exist_ok=True)

    csv_path = output_dir / "evaluation_with_frame.csv"

    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'video_id', 'ground_truth', 'predicted', 'gt_frames', 'pred_frames', 'pred_probs',
            'edit_distance', 'improved_edit_distance',
            'exact_match', 'exact_match_with_frame', 'gt_length', 'pred_length'
        ])
        writer.writeheader()

        for r in results:
            writer.writerow({
                'video_id': r['video_id'],
                'ground_truth': ','.join([Config.CLASS_TO_ABBREV[s] for s in r['ground_truth']]),
                'predicted': ','.join([Config.CLASS_TO_ABBREV[s] for s in r['predicted']]),
                'gt_frames': ','.join([str(f) for f in r['gt_frames']]),
                'pred_frames': ','.join([str(f) for f in r['predicted_frames']]),
                'pred_probs': ','.join([f'{p:.4f}' for p in r['predicted_probs']]),  # 確率を追加
                'edit_distance': r['edit_distance'],
                'improved_edit_distance': r['improved_edit_distance'],
                'exact_match': r['exact_match'],
                'exact_match_with_frame': r['exact_match_with_frame'],
                'gt_length': r['gt_length'],
                'pred_length': r['pred_length']
            })

    print(f"\n{'='*80}")
    print(f"Results saved to: {csv_path}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
