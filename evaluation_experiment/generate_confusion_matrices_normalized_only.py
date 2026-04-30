"""
正規化版とカウント版の混同行列を生成（プレイヤー番号付き）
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

# プレイヤー番号マッピング
PLAYER_NUMBERS = {
    'ryoma': 3,
    'tomoya': 5,
    'tatuya': 4
}


def parse_strokes(stroke_str: str) -> List[str]:
    """ストローク文字列をリストに変換"""
    if pd.isna(stroke_str) or stroke_str == '' or stroke_str == 'nan':
        return []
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
    """フレームベースでストロークをマッチング"""
    if len(pred_strokes) == 0 and len(gt_strokes) == 0:
        return [], [], []

    if len(pred_strokes) == 0:
        return [], [], list(range(len(gt_strokes)))

    if len(gt_strokes) == 0:
        return [], list(range(len(pred_strokes))), []

    matches = []
    matched_pred = set()
    matched_gt = set()

    # 距離行列を作成
    distances = np.zeros((len(pred_strokes), len(gt_strokes)))
    for i, pred_frame in enumerate(pred_frames):
        for j, gt_frame in enumerate(gt_frames):
            distances[i, j] = abs(pred_frame - gt_frame)

    # 貪欲マッチング
    while True:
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

    confusion = defaultdict(lambda: defaultdict(int))

    for _, row in df.iterrows():
        gt_strokes = parse_strokes(row['ground_truth'])
        pred_strokes = parse_strokes(row['predicted'])
        gt_frames = parse_frames(row['gt_frames'])
        pred_frames = parse_frames(row['pred_frames'])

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

    # DataFrameに変換
    cols = STROKE_ABBREV + ['miss']
    rows = STROKE_ABBREV

    matrix = np.zeros((len(rows), len(cols)), dtype=int)
    for i, gt in enumerate(rows):
        for j, pred in enumerate(cols):
            matrix[i, j] = confusion[gt][pred]

    df_confusion = pd.DataFrame(matrix, index=rows, columns=cols)

    return df_confusion


def plot_confusion_matrices(confusion_matrix: pd.DataFrame, title: str, save_path: Path):
    """正規化版とカウント版の混同行列をプロット"""
    # 正規化版を作成（各行の合計で割る）
    row_sums = confusion_matrix.sum(axis=1)
    normalized = confusion_matrix.div(row_sums, axis=0) * 100
    normalized = normalized.fillna(0)  # 0除算対策

    # 正規化版をプロット
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(normalized, annot=True, fmt='.1f', cmap='RdYlGn_r',
                ax=ax, cbar_kws={'label': 'Percentage (%)'}, vmin=0, vmax=100,
                linewidths=0)
    ax.set_title(title, fontsize=16, pad=10)
    ax.set_xlabel('Predicted', fontsize=14)
    ax.set_ylabel('Ground Truth', fontsize=14)
    ax.tick_params(axis='both', which='major', labelsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Normalized confusion matrix saved to {save_path}")

    # カウント版をプロット
    count_save_path = save_path.parent / f"{save_path.stem}_count.png"
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='RdYlGn_r',
                ax=ax, cbar_kws={'label': 'Count'},
                linewidths=0)
    ax.set_title(title, fontsize=16)
    ax.set_xlabel('Predicted', fontsize=14)
    ax.set_ylabel('Ground Truth', fontsize=14)
    ax.tick_params(axis='both', which='major', labelsize=12)
    plt.tight_layout()
    plt.savefig(count_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Count confusion matrix saved to {count_save_path}")

    # CSV保存（正規化版）
    csv_normalized_path = save_path.with_suffix('.csv')
    normalized.to_csv(csv_normalized_path, encoding='utf-8-sig')
    print(f"  Normalized CSV: {csv_normalized_path}")

    # CSV保存（カウント版）
    csv_count_path = save_path.parent / f"{save_path.stem}_count.csv"
    confusion_matrix.to_csv(csv_count_path, encoding='utf-8-sig')
    print(f"  Count CSV: {csv_count_path}")


def main():
    print("=" * 80)
    print("混同行列生成（正規化版とカウント版、プレイヤー番号付き）")
    print("=" * 80)
    print()

    results_dir = Path("results2")
    output_dir = results_dir / "confusion_matrices"
    output_dir.mkdir(exist_ok=True, parents=True)

    # 各人の混同行列
    for person in ['ryoma', 'tatuya', 'tomoya']:
        csv_path = results_dir / f"{person}_evaluation_with_frame.csv"

        if not csv_path.exists():
            print(f"Warning: {csv_path} not found, skipping...")
            continue

        player_num = PLAYER_NUMBERS[person]
        title = f"Confusion Matrix(Existing Method) - Player {player_num}"

        print(f"Processing {person} (Player {player_num})...")
        confusion = create_confusion_matrix(csv_path, frame_threshold=30)

        save_path = output_dir / f"player{player_num}_confusion_matrix.png"
        plot_confusion_matrices(confusion, title, save_path)
        print()

    # Overall混同行列
    overall_csv = results_dir / "overall_evaluation_with_frame.csv"

    if overall_csv.exists():
        title = "Confusion Matrix(Existing Method) - ALL"

        print("Processing overall...")
        confusion = create_confusion_matrix(overall_csv, frame_threshold=30)

        save_path = output_dir / "overall_confusion_matrix.png"
        plot_confusion_matrices(confusion, title, save_path)
        print()
    else:
        print("Warning: overall_evaluation_with_frame.csv not found")

    print("=" * 80)
    print("完了！")
    print(f"混同行列は {output_dir} に保存されました")
    print("正規化版:")
    print("  - player3_confusion_matrix.png (ryoma)")
    print("  - player4_confusion_matrix.png (tatuya)")
    print("  - player5_confusion_matrix.png (tomoya)")
    print("  - overall_confusion_matrix.png")
    print("カウント版:")
    print("  - player3_confusion_matrix_count.png (ryoma)")
    print("  - player4_confusion_matrix_count.png (tatuya)")
    print("  - player5_confusion_matrix_count.png (tomoya)")
    print("  - overall_confusion_matrix_count.png")
    print("=" * 80)


if __name__ == "__main__":
    main()
