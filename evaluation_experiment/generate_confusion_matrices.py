"""
各人とoverall用の混同行列（ストローク別）を生成するスクリプト
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict
from typing import List, Tuple


# ストローク略称
STROKE_ABBREV = ['BB', 'BT', 'FB', 'FT']
STROKE_FULL = {
    'BB': 'backhand_backspin',
    'BT': 'backhand_topspin',
    'FB': 'forehand_backspin',
    'FT': 'forehand_topspin'
}
ABBREV_TO_FULL = {v: k for k, v in STROKE_FULL.items()}


def parse_strokes(stroke_str: str) -> List[str]:
    """ストローク文字列をリストに変換"""
    if pd.isna(stroke_str) or stroke_str == '' or stroke_str == 'nan':
        return []
    # カンマ区切りの略称を完全名に変換
    abbrevs = [s.strip() for s in str(stroke_str).split(',')]
    return [STROKE_FULL.get(abbr, abbr) for abbr in abbrevs if abbr]


def parse_frames(frame_str: str) -> List[int]:
    """フレーム文字列をリストに変換"""
    if pd.isna(frame_str) or frame_str == '' or frame_str == 'nan':
        return []
    return [int(f.strip()) for f in str(frame_str).split(',')]


def match_strokes_with_frames(pred_strokes: List[str], pred_frames: List[int],
                               gt_strokes: List[str], gt_frames: List[int],
                               frame_threshold: int = 30) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    フレームベースでストロークをマッチング

    Returns:
        matches: [(pred_idx, gt_idx), ...]
        unmatched_pred: [pred_idx, ...]
        unmatched_gt: [gt_idx, ...]
    """
    if len(pred_strokes) == 0 and len(gt_strokes) == 0:
        return [], [], []

    if len(pred_strokes) == 0:
        return [], [], list(range(len(gt_strokes)))

    if len(gt_strokes) == 0:
        return [], list(range(len(pred_strokes))), []

    # 各予測に対して最も近い正解を見つける
    matches = []
    matched_pred = set()
    matched_gt = set()

    # 距離行列を作成
    distances = np.zeros((len(pred_strokes), len(gt_strokes)))
    for i, pred_frame in enumerate(pred_frames):
        for j, gt_frame in enumerate(gt_frames):
            distances[i, j] = abs(pred_frame - gt_frame)

    # 貪欲マッチング（距離が近い順）
    while True:
        # 未マッチの中で最小距離を探す
        min_dist = float('inf')
        min_i, min_j = -1, -1

        for i in range(len(pred_strokes)):
            if i in matched_pred:
                continue
            for j in range(len(gt_strokes)):
                if j in matched_gt:
                    continue
                if distances[i, j] < min_dist:
                    min_dist = distances[i, j]
                    min_i, min_j = i, j

        # これ以上マッチングできない、または閾値超え
        if min_i == -1 or min_dist > frame_threshold:
            break

        matches.append((min_i, min_j))
        matched_pred.add(min_i)
        matched_gt.add(min_j)

    unmatched_pred = [i for i in range(len(pred_strokes)) if i not in matched_pred]
    unmatched_gt = [j for j in range(len(gt_strokes)) if j not in matched_gt]

    return matches, unmatched_pred, unmatched_gt


def create_confusion_matrix(csv_path: Path, frame_threshold: int = 30):
    """CSVファイルから混同行列を作成"""
    df = pd.read_csv(csv_path)

    # 混同行列を初期化（行:GT, 列:Pred + miss）
    confusion = defaultdict(lambda: defaultdict(int))

    for _, row in df.iterrows():
        gt_strokes = parse_strokes(row['ground_truth'])
        pred_strokes = parse_strokes(row['predicted'])
        gt_frames = parse_frames(row['gt_frames'])
        pred_frames = parse_frames(row['pred_frames'])

        # フレームベースでマッチング
        matches, unmatched_pred, unmatched_gt = match_strokes_with_frames(
            pred_strokes, pred_frames, gt_strokes, gt_frames, frame_threshold
        )

        # マッチしたストロークをカウント
        for pred_idx, gt_idx in matches:
            gt_stroke = ABBREV_TO_FULL.get(gt_strokes[gt_idx], gt_strokes[gt_idx])
            pred_stroke = ABBREV_TO_FULL.get(pred_strokes[pred_idx], pred_strokes[pred_idx])
            confusion[gt_stroke][pred_stroke] += 1

        # 未マッチの正解（見逃し）
        for gt_idx in unmatched_gt:
            gt_stroke = ABBREV_TO_FULL.get(gt_strokes[gt_idx], gt_strokes[gt_idx])
            confusion[gt_stroke]['miss'] += 1

        # 未マッチの予測（false positive、混同行列には含めない）
        # ※ false positiveは各ストローク列の合計 - TPで計算可能

    # DataFrameに変換
    cols = STROKE_ABBREV + ['miss']
    rows = STROKE_ABBREV

    matrix = np.zeros((len(rows), len(cols)), dtype=int)
    for i, gt in enumerate(rows):
        for j, pred in enumerate(cols):
            matrix[i, j] = confusion[gt][pred]

    df_confusion = pd.DataFrame(matrix, index=rows, columns=cols)

    return df_confusion


def plot_confusion_matrix(confusion_matrix: pd.DataFrame, title: str, save_path: Path):
    """混同行列をヒートマップとしてプロット"""
    # 正規化版を作成（各行の合計で割る）
    row_sums = confusion_matrix.sum(axis=1)
    normalized = confusion_matrix.div(row_sums, axis=0) * 100
    normalized = normalized.fillna(0)  # 0除算対策

    # プロット
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # カウント版
    sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues',
                ax=ax1, cbar_kws={'label': 'Count'})
    ax1.set_title(f'{title} - Count', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Predicted', fontsize=12)
    ax1.set_ylabel('Ground Truth', fontsize=12)

    # 正規化版（%）
    sns.heatmap(normalized, annot=True, fmt='.1f', cmap='RdYlGn_r',
                ax=ax2, cbar_kws={'label': 'Percentage (%)'}, vmin=0, vmax=100)
    ax2.set_title(f'{title} - Normalized (%)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Predicted', fontsize=12)
    ax2.set_ylabel('Ground Truth', fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Confusion matrix saved to {save_path}")

    # CSV保存
    csv_path = save_path.with_suffix('.csv')
    confusion_matrix.to_csv(csv_path, encoding='utf-8-sig')

    csv_normalized_path = save_path.parent / f"{save_path.stem}_normalized.csv"
    normalized.to_csv(csv_normalized_path, encoding='utf-8-sig')

    print(f"  Count CSV: {csv_path}")
    print(f"  Normalized CSV: {csv_normalized_path}")


def main():
    print("=" * 80)
    print("混同行列生成（ストローク別）")
    print("=" * 80)
    print()

    results_dir = Path("results")
    output_dir = results_dir / "confusion_matrices"
    output_dir.mkdir(exist_ok=True, parents=True)

    # 各人の混同行列
    for person in ['ryoma', 'tomoya', 'tatuya']:
        csv_path = results_dir / f"{person}_evaluation_with_frame.csv"

        if not csv_path.exists():
            print(f"Warning: {csv_path} not found, skipping...")
            continue

        print(f"Processing {person}...")
        confusion = create_confusion_matrix(csv_path, frame_threshold=30)

        save_path = output_dir / f"{person}_confusion_matrix.png"
        plot_confusion_matrix(confusion, f"{person.upper()}", save_path)
        print()

    # Overall混同行列
    overall_csv = results_dir / "overall_evaluation_with_frame.csv"

    if overall_csv.exists():
        print("Processing overall...")
        confusion = create_confusion_matrix(overall_csv, frame_threshold=30)

        save_path = output_dir / "overall_confusion_matrix.png"
        plot_confusion_matrix(confusion, "OVERALL", save_path)
        print()
    else:
        print("Warning: overall_evaluation_with_frame.csv not found")

    print("=" * 80)
    print("完了！")
    print(f"混同行列は {output_dir} に保存されました")
    print("=" * 80)


if __name__ == "__main__":
    main()
