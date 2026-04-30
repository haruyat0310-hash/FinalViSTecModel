"""
適応的閾値中心アンサンブル - 参照実装

低確率環境でのピーク検出に特化したアンサンブル手法

【アルゴリズムの概要】
1. 適応的閾値で高感度にピーク候補を検出（ベース検出器）
2. 他の手法（異なる視点）で近傍検証
3. 複数手法がサポートすれば採用

【特徴】
- percentile基準（統計）+ prominence（突出度）+ 勾配（微分）+ 谷の深さ（形状）
- 完全一致ではなく「近傍」判定（tolerance範囲内）
- 検証用手法は厳しいパラメータで過検出を抑制
"""

import torch
import torch.nn as nn
from transformers import VideoMAEModel, VideoMAEConfig
import numpy as np
from decord import VideoReader, cpu
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchvision.transforms import v2 as transforms
from scipy.signal import find_peaks, savgol_filter
from typing import Tuple, Dict
import japanize_matplotlib


# ==============================================================================
# 0. 設定とモデル定義
# ==============================================================================

class Config:
    """設定パラメータ"""
    # 動画とモデル
    VIDEONAME = "test_play2"  # 変更可能
    VIDEO_PATH = f"{VIDEONAME}.mp4"
    MODEL_PATH = "./training_outputs_improved_train13_2/best_model.pth"
    MODEL_NAME = "MCG-NJU/videomae-base-finetuned-kinetics"

    # 出力
    OUTPUT_DIR = Path("output")
    GROUND_TRUTH_PATH = f"{VIDEONAME}.txt"

    # ピーク検出パラメータ
    MIN_DISTANCE = 10
    ADAPTIVE_THRESHOLD_PERCENTILE = 80
    MIN_PROMINENCE = 0.3

    # その他
    RESOLUTION = 224
    FEATURE_DIM = 768
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    SMOOTHING_WINDOW = 5  # Savitzky-Golayフィルタのウィンドウサイズ


class ImprovedStrokeDetectionModel(nn.Module):
    """VideoMAEベースのストローク検出モデル"""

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


def load_and_preprocess_video(video_path: str, resolution: int):
    """動画をロードして前処理"""
    vr = VideoReader(str(video_path), ctx=cpu(0), width=resolution, height=resolution)
    num_frames = len(vr)

    frames = vr.get_batch(range(num_frames)).asnumpy()

    # フレーム数が奇数の場合、最後のフレームを複製して偶数にする
    if num_frames % 2 == 1:
        last_frame = frames[-1:, :, :, :]
        frames = np.concatenate([frames, last_frame], axis=0)
        num_frames = len(frames)

    frames = torch.from_numpy(frames).permute(0, 3, 1, 2)

    transform = transforms.Compose([
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    frames = transform(frames)
    return frames, num_frames


def load_ground_truth(gt_path: str):
    """正解データをロード"""
    if not Path(gt_path).exists():
        print(f"⚠️  正解データが見つかりません: {gt_path}")
        return None

    with open(gt_path, 'r') as f:
        frames = [int(line.strip()) for line in f if line.strip()]

    return frames


def predict_all_frames(model, frames, device):
    """全フレームの予測を実行"""
    model.eval()

    with torch.no_grad():
        frames_batch = frames.unsqueeze(0).to(device)  # [1, T, C, H, W]
        predictions = model(frames_batch)  # [1, T]
        predictions = predictions.squeeze(0).cpu().numpy()  # [T]

    # Savitzky-Golayフィルタでスムージング
    if len(predictions) > Config.SMOOTHING_WINDOW:
        window_length = Config.SMOOTHING_WINDOW
        if window_length % 2 == 0:
            window_length += 1
        predictions = savgol_filter(predictions, window_length, 2)

    return predictions


# ==============================================================================
# 1. 適応的閾値（ベース検出器）
# ==============================================================================

def detect_peaks_adaptive_threshold(predictions: np.ndarray,
                                     percentile: int = 80,
                                     min_distance: int = 10) -> np.ndarray:
    """
    適応的閾値によるピーク検出

    確率分布の統計情報（percentile）を使って動的に閾値を設定
    感度が高く、正解データに近い位置を検出できるが過検出も多い

    Parameters:
        predictions: 確率値の配列
        percentile: 閾値として使用するパーセンタイル値（0-100）
        min_distance: 最小ピーク間隔（フレーム数）

    Returns:
        検出されたピークのインデックス配列
    """
    # percentileで動的に閾値を設定
    threshold = np.percentile(predictions, percentile)

    # scipy.signal.find_peaksで検出
    peaks, _ = find_peaks(predictions, height=threshold, distance=min_distance)

    return peaks


# ==============================================================================
# 2. scipy（prominence基準）
# ==============================================================================

def detect_peaks_scipy(predictions: np.ndarray,
                       min_distance: int = 10,
                       min_prominence: float = 0.3) -> Tuple[np.ndarray, dict]:
    """
    scipy.signal.find_peaksによる検出

    prominenceパラメータで突出度を評価
    周囲に比べてどれだけ高いかを基準にする

    Parameters:
        predictions: 確率値の配列
        min_distance: 最小ピーク間隔
        min_prominence: 最小突出度（高いほど厳しい）

    Returns:
        peaks: 検出されたピークのインデックス
        properties: find_peaksが返す詳細情報
    """
    peaks, properties = find_peaks(
        predictions,
        distance=min_distance,
        prominence=min_prominence
    )

    return peaks, properties


# ==============================================================================
# 3. 勾配ベース（変化率基準）
# ==============================================================================

def detect_peaks_gradient_based(predictions: np.ndarray,
                                min_distance: int = 100) -> np.ndarray:
    """
    勾配（変化率）ベースのピーク検出

    確率の変化率（微分）を計算し、ゼロクロス点（勾配が正→負）を検出
    確率値の絶対値に依存せず、形状変化を捉える

    Parameters:
        predictions: 確率値の配列
        min_distance: 最小ピーク間隔（大きいほど厳しい）

    Returns:
        検出されたピークのインデックス配列

    【重要な実装ポイント】
    - 確率値が高い順に処理（フレーム順ではない）
    - 既存選択ピークからmin_distance以上離れているもののみ採用
    """
    # 勾配（1次微分）を計算
    gradient = np.gradient(predictions)

    # ゼロクロス点を検出（勾配が正→負に変わる点 = ピーク）
    zero_crossings = []
    for i in range(1, len(gradient)):
        if gradient[i-1] > 0 and gradient[i] <= 0:
            # 前後で確率が最も高い点を選ぶ（微小な誤差補正）
            window_start = max(0, i - 2)
            window_end = min(len(predictions), i + 2)
            local_peak = window_start + np.argmax(predictions[window_start:window_end])
            zero_crossings.append(local_peak)

    if len(zero_crossings) == 0:
        return np.array([])

    # 重複除去
    unique_peaks = sorted(list(set(zero_crossings)))

    # ★重要★ 確率値でソートして、高い順に処理
    # フレーム順だと低確率ピークが優先され、後の高確率ピークがスキップされるバグがある
    peaks_sorted_by_prob = sorted(unique_peaks, key=lambda x: predictions[x], reverse=True)

    # 最小距離制約を適用
    filtered_peaks = []
    for peak in peaks_sorted_by_prob:
        # 既に選択されたピークから十分離れているか確認
        if all(abs(peak - selected) >= min_distance for selected in filtered_peaks):
            filtered_peaks.append(peak)

    # フレーム順でソート（出力用）
    filtered_peaks = sorted(filtered_peaks)

    return np.array(filtered_peaks)


# ==============================================================================
# 4. 谷の深さ（形状基準）
# ==============================================================================

def detect_peaks_valley_depth(predictions: np.ndarray,
                               min_distance: int = 100,
                               min_valley_depth: float = 0.3) -> np.ndarray:
    """
    谷の深さベースのピーク検出

    ピークの前後で確率がどれだけ落ち込むか（谷の深さ）を評価
    明確なピーク形状を持つもののみを検出

    Parameters:
        predictions: 確率値の配列
        min_distance: 最小ピーク間隔
        min_valley_depth: ピーク値からの最小落ち込み割合（0.3 = 30%以上落ち込む必要）

    Returns:
        検出されたピークのインデックス配列

    【評価基準】
    - 左側の谷の深さ = (peak_value - left_valley) / peak_value
    - 右側の谷の深さ = (peak_value - right_valley) / peak_value
    - 平均谷深さ >= min_valley_depth なら採用
    """
    # まず局所最大値を全て検出
    local_maxima = []
    for i in range(1, len(predictions) - 1):
        if predictions[i] > predictions[i-1] and predictions[i] > predictions[i+1]:
            local_maxima.append(i)

    if len(local_maxima) == 0:
        return np.array([])

    # 各ピークについて、前後の谷の深さを評価
    peaks_with_depth = []

    for peak in local_maxima:
        peak_value = predictions[peak]

        # 前方向の最小値を探す（min_distance範囲内）
        left_start = max(0, peak - min_distance)
        left_valley = np.min(predictions[left_start:peak]) if left_start < peak else peak_value

        # 後方向の最小値を探す（min_distance範囲内）
        right_end = min(len(predictions), peak + min_distance + 1)
        right_valley = np.min(predictions[peak+1:right_end]) if peak+1 < right_end else peak_value

        # 両側の谷の深さを計算（ピーク値からの相対的な落ち込み）
        left_depth = (peak_value - left_valley) / (peak_value + 1e-8)
        right_depth = (peak_value - right_valley) / (peak_value + 1e-8)

        # 平均谷深さ
        avg_depth = (left_depth + right_depth) / 2

        # 十分に深い谷を持つピークのみ採用
        if avg_depth >= min_valley_depth:
            peaks_with_depth.append((peak, avg_depth, peak_value))

    if len(peaks_with_depth) == 0:
        return np.array([])

    # 谷の深さと確率値の両方を考慮してソート（深さ優先、次に確率値）
    peaks_with_depth.sort(key=lambda x: (x[1], x[2]), reverse=True)

    # 最小距離制約を適用
    filtered_peaks = []
    for peak, _depth, _prob in peaks_with_depth:
        if all(abs(peak - selected) >= min_distance for selected in filtered_peaks):
            filtered_peaks.append(peak)

    # フレーム順でソート
    filtered_peaks = sorted(filtered_peaks)

    return np.array(filtered_peaks)


# ==============================================================================
# 5. 適応的閾値中心アンサンブル（メインアルゴリズム）
# ==============================================================================

def detect_peaks_adaptive_centered_ensemble(
    predictions: np.ndarray,
    min_distance: int = 10,
    percentile: int = 80,
    tolerance: int = 5
) -> Tuple[np.ndarray, Dict]:
    """
    適応的閾値中心アンサンブル

    【アルゴリズムの流れ】
    1. 適応的閾値でピーク候補を検出（高感度、percentile=80）
    2. 各候補について、他の手法が近傍（tolerance範囲内）で検出しているかチェック
       - scipy（prominence基準）
       - 勾配ベース（変化率基準）
       - 谷の深さ（形状基準）
    3. support_count >= 2（適応的閾値 + 他1つ以上）なら採用

    Parameters:
        predictions: 確率値の配列（smoothing済み推奨）
        min_distance: 最小ピーク間隔（適応的閾値用）
        percentile: 適応的閾値のパーセンタイル値（80推奨）
        tolerance: 近傍判定の許容範囲（フレーム数、5推奨）

    Returns:
        validated_peaks: 検証済みピークのインデックス配列
        details: 各手法の検出結果を含む詳細情報

    【パラメータ設定の理由】
    - percentile=80: 感度高め（上位20%）で候補を広く拾う
    - tolerance=5: ±5フレームの許容でフレームズレに対応
    - min_distance=10: 基本間隔、検証用手法はこの10倍（100）で厳しく
    - scipy min_prominence=0.3: 厳しめの突出度で過検出抑制
    - 勾配/谷 min_distance=100: 10倍厳しい距離制約
    - 谷 min_valley_depth=0.3: ピークから30%以上落ち込む必要
    """

    # ========================================
    # ステップ1: 適応的閾値で候補を検出（ベース検出器）
    # ========================================
    peaks_adaptive = detect_peaks_adaptive_threshold(predictions, percentile, min_distance)

    if len(peaks_adaptive) == 0:
        # 候補が見つからなければ空で返す
        return np.array([]), {
            'adaptive': peaks_adaptive,
            'scipy': np.array([]),
            'gradient': np.array([]),
            'valley': np.array([])
        }

    # ========================================
    # ステップ2: 他の手法で検証用ピークを検出（厳しいパラメータ）
    # ========================================

    # scipy（prominence基準）- 厳しめ設定
    peaks_scipy, _ = detect_peaks_scipy(
        predictions,
        min_distance=min_distance,
        min_prominence=0.3  # 高い突出度を要求
    )

    # 勾配ベース（変化率基準）- 10倍厳しい距離制約
    peaks_gradient = detect_peaks_gradient_based(
        predictions,
        min_distance=min_distance * 10  # 100フレーム
    )

    # 谷の深さ（形状基準）- 10倍厳しい距離制約 + 深い谷を要求
    peaks_valley = detect_peaks_valley_depth(
        predictions,
        min_distance=min_distance * 10,  # 100フレーム
        min_valley_depth=0.3  # 30%以上の落ち込み
    )

    # ========================================
    # ステップ3: 適応的閾値の各ピークを検証
    # ========================================
    validated_peaks = []

    for peak in peaks_adaptive:
        # サポートカウント（適応的閾値で既に1カウント）
        support_count = 1

        # scipyで近くに検出があるか（tolerance範囲内）
        if len(peaks_scipy) > 0 and np.min(np.abs(peaks_scipy - peak)) <= tolerance:
            support_count += 1

        # 勾配ベースで近くに検出があるか
        if len(peaks_gradient) > 0 and np.min(np.abs(peaks_gradient - peak)) <= tolerance:
            support_count += 1

        # 谷の深さベースで近くに検出があるか
        if len(peaks_valley) > 0 and np.min(np.abs(peaks_valley - peak)) <= tolerance:
            support_count += 1

        # 2つ以上の手法でサポートされていれば採用
        # （適応的閾値 + 他の1つ以上）
        if support_count >= 2:
            validated_peaks.append(int(peak))

    # ========================================
    # 結果を返す
    # ========================================
    return np.array(validated_peaks), {
        'adaptive': peaks_adaptive,      # 候補（ベース）
        'scipy': peaks_scipy,            # 検証用
        'gradient': peaks_gradient,      # 検証用
        'valley': peaks_valley,          # 検証用
        'validated': validated_peaks     # 最終結果
    }


# ==============================================================================
# 6. 可視化
# ==============================================================================

def visualize_results(predictions: np.ndarray,
                     peaks_dict: Dict,
                     gt_frames: list,
                     video_name: str,
                     output_dir: Path):
    """結果を可視化"""

    output_dir.mkdir(exist_ok=True)
    num_frames = len(predictions)
    frame_numbers = np.arange(num_frames)

    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle(f'適応的閾値中心アンサンブル - ピーク検出結果\n動画: {video_name}',
                fontsize=16, fontweight='bold')

    # 各サブプロット
    methods = [
        ('adaptive', '適応的閾値（候補）', 0, 0),
        ('scipy', 'scipy検証', 0, 1),
        ('gradient', '勾配ベース検証', 1, 0),
        ('validated', '最終結果（アンサンブル）', 1, 1),
    ]

    for method_key, method_name, row, col in methods:
        ax = axes[row, col]

        # 確率曲線
        ax.plot(frame_numbers, predictions, linewidth=2, color='blue', alpha=0.6, label='予測確率')

        # 検出されたピーク
        peaks = peaks_dict.get(method_key, np.array([]))
        if len(peaks) > 0:
            ax.scatter(peaks, predictions[peaks], color='red', s=150, zorder=5,
                      marker='o', edgecolors='darkred', linewidths=2, label=f'検出ピーク ({len(peaks)}個)')

            for i, peak in enumerate(peaks):
                ax.axvline(x=peak, color='red', linestyle='--', alpha=0.5, linewidth=1.5)

        # 正解データ
        if gt_frames:
            for i, gt_frame in enumerate(gt_frames):
                if gt_frame < num_frames:
                    ax.axvline(x=gt_frame, color='green', linestyle=':', alpha=0.7, linewidth=2.5)
                    gt_prob = predictions[gt_frame] if gt_frame < len(predictions) else 0
                    ax.scatter([gt_frame], [gt_prob], color='green', s=150, zorder=6,
                             marker='x', linewidths=3.5,
                             label=f'正解 ({len(gt_frames)}個)' if i == 0 else '')

        ax.set_xlabel('フレーム番号', fontsize=11, fontweight='bold')
        ax.set_ylabel('確率', fontsize=11, fontweight='bold')
        ax.set_title(f'{method_name}', fontsize=12, fontweight='bold', pad=10)
        ax.set_xlim(0, num_frames - 1)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(fontsize=9, loc='upper right', framealpha=0.9)
        ax.set_facecolor('#f8f9fa')

    plt.tight_layout()
    output_path = output_dir / f"{video_name}_adaptive_centered_ensemble.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✅ 可視化を保存: {output_path}")


def calculate_metrics(predictions: np.ndarray, ground_truth: list, tolerance: int = 10):
    """評価指標を計算"""
    if not ground_truth or len(predictions) == 0:
        return 0.0, 0.0, 0.0

    matched_pairs = []
    used_gt = set()

    for i, pred in enumerate(predictions):
        best_gt_idx = None
        min_diff = float('inf')

        for j, gt in enumerate(ground_truth):
            if j not in used_gt:
                diff = abs(pred - gt)
                if diff <= tolerance and diff < min_diff:
                    min_diff = diff
                    best_gt_idx = j

        if best_gt_idx is not None:
            matched_pairs.append((i, best_gt_idx, pred - ground_truth[best_gt_idx]))
            used_gt.add(best_gt_idx)

    precision = len(matched_pairs) / len(predictions) if len(predictions) > 0 else 0
    recall = len(matched_pairs) / len(ground_truth)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return precision, recall, f1


# ==============================================================================
# 7. メイン処理
# ==============================================================================

if __name__ == "__main__":
    """
    動画を入力として、VideoMAEモデルで予測し、ピーク検出を実行
    """

    print(f"Using device: {Config.DEVICE}")
    print(f"\n=== 適応的閾値中心アンサンブル - 実行 ===\n")

    # ========================================
    # モデルロードと動画処理
    # ========================================

    # モデルロード
    print("📥 モデルをロード中...")
    checkpoint = torch.load(Config.MODEL_PATH, map_location=Config.DEVICE, weights_only=False)
    model = ImprovedStrokeDetectionModel(Config.MODEL_NAME, Config.FEATURE_DIM, 30).to(Config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"✅ モデルロード完了 (精度: {checkpoint.get('val_acc', 'N/A')})")

    # 正解データロード
    gt_frames = load_ground_truth(Config.GROUND_TRUTH_PATH)
    if gt_frames:
        print(f"✅ 正解データ: {len(gt_frames)}個のストローク at {gt_frames}")

    # 動画ロードと予測
    print(f"📹 動画をロード中: {Config.VIDEO_PATH}")
    frames, num_frames = load_and_preprocess_video(Config.VIDEO_PATH, Config.RESOLUTION)

    print(f"🔮 予測を実行中... (総フレーム数: {num_frames})")
    predictions = predict_all_frames(model, frames, Config.DEVICE)
    print(f"✅ 予測完了")

    # ========================================
    # 各手法を個別に実行
    # ========================================

    print("\n【ステップ1】適応的閾値（ベース検出器）")
    peaks_adaptive = detect_peaks_adaptive_threshold(
        predictions,
        percentile=Config.ADAPTIVE_THRESHOLD_PERCENTILE,
        min_distance=Config.MIN_DISTANCE
    )
    print(f"検出数: {len(peaks_adaptive)}個")
    print(f"位置: {list(peaks_adaptive)}\n")

    print("【ステップ2】検証用手法の実行")

    peaks_scipy, _ = detect_peaks_scipy(predictions, min_distance=10, min_prominence=0.3)
    print(f"scipy: {len(peaks_scipy)}個 at {list(peaks_scipy)}")

    peaks_gradient = detect_peaks_gradient_based(predictions, min_distance=100)
    print(f"勾配ベース: {len(peaks_gradient)}個 at {list(peaks_gradient)}")

    peaks_valley = detect_peaks_valley_depth(predictions, min_distance=100, min_valley_depth=0.3)
    print(f"谷の深さ: {len(peaks_valley)}個 at {list(peaks_valley)}\n")

    # ========================================
    # アンサンブル実行
    # ========================================

    print("【ステップ3】適応的閾値中心アンサンブル")
    validated_peaks, details = detect_peaks_adaptive_centered_ensemble(
        predictions,
        min_distance=Config.MIN_DISTANCE,
        percentile=Config.ADAPTIVE_THRESHOLD_PERCENTILE,
        tolerance=5
    )

    print(f"最終検出数: {len(validated_peaks)}個")
    print(f"位置: {list(validated_peaks)}\n")

    # ========================================
    # 結果の評価
    # ========================================

    print("=== 結果の詳細 ===")
    print(f"適応的閾値（候補）: {len(details['adaptive'])}個")
    print(f"最終結果（検証後）: {len(validated_peaks)}個 - 過検出抑制済み\n")

    # 正解との比較
    if gt_frames:
        print("【正解データとの比較】")
        precision, recall, f1 = calculate_metrics(validated_peaks, gt_frames, tolerance=10)

        for i, peak in enumerate(validated_peaks):
            # 最も近い正解を探す
            if len(gt_frames) > 0:
                nearest_gt = min(gt_frames, key=lambda x: abs(x - peak))
                diff = abs(peak - nearest_gt)
                if diff <= 10:
                    print(f"✓ 検出 {peak} → 正解 {nearest_gt} (差分: {diff})")
                else:
                    print(f"✗ 検出 {peak} → 正解から離れている (最寄り: {nearest_gt}, 差分: {diff})")

        print(f"\nPrecision: {precision:.2f}")
        print(f"Recall: {recall:.2f}")
        print(f"F1-score: {f1:.2f}")

    # ========================================
    # 可視化
    # ========================================

    print("\n📊 結果を可視化中...")
    peaks_dict = {
        'adaptive': details['adaptive'],
        'scipy': details['scipy'],
        'gradient': details['gradient'],
        'validated': validated_peaks
    }

    visualize_results(predictions, peaks_dict, gt_frames, Config.VIDEONAME, Config.OUTPUT_DIR)

    # ========================================
    # パラメータ情報
    # ========================================

    print("\n=== 使用パラメータ ===")
    print("適応的閾値:")
    print(f"  - percentile: {Config.ADAPTIVE_THRESHOLD_PERCENTILE}")
    print(f"  - min_distance: {Config.MIN_DISTANCE}")
    print("\n検証用手法:")
    print("  scipy:")
    print(f"    - min_prominence: {Config.MIN_PROMINENCE}")
    print("  勾配ベース:")
    print(f"    - min_distance: {Config.MIN_DISTANCE * 10} (10倍)")
    print("  谷の深さ:")
    print(f"    - min_distance: {Config.MIN_DISTANCE * 10} (10倍)")
    print("    - min_valley_depth: 0.3")
    print("\nアンサンブル:")
    print("  - tolerance: 5フレーム")
    print("  - support_count: >= 2")

    print("\n✅ 処理完了！")
