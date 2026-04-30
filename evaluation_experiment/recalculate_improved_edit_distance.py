"""
既存のCSVファイルから正しいImproved Edit Distanceを再計算するスクリプト
"""

import pandas as pd
from pathlib import Path
from typing import List, Tuple

# 略語マッピング
ABBREV_TO_CLASS = {
    'BB': 'backhand_backspin',
    'BT': 'backhand_topspin',
    'FB': 'forehand_backspin',
    'FT': 'forehand_topspin'
}

FRAME_THRESHOLD = 30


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


def improved_levenshtein_distance(
    predicted_points: List[Tuple[int, str]],
    gt_points: List[Tuple[int, str]],
    frame_threshold: int = 30
) -> int:
    """
    改良版編集距離（ViSTecモデル用の実装）
    - 挿入/削除のコスト: 2
    - フレーム差 <= frame_threshold: 属性ベースコスト (0-2)
    - フレーム差 > frame_threshold: cost = 4
    - 時系列制約なし (pred_frame > gt_frame も許容)
    """
    m, n = len(predicted_points), len(gt_points)
    dp = [[float('inf')] * (n + 1) for _ in range(m + 1)]

    dp[0][0] = 0

    # 初期化: 挿入/削除のコストは2
    for i in range(1, m + 1):
        dp[i][0] = i * 2

    for j in range(1, n + 1):
        dp[0][j] = j * 2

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

            dp[i][j] = min(
                dp[i-1][j] + 2,        # 削除 (コスト2)
                dp[i][j-1] + 2,        # 挿入 (コスト2)
                dp[i-1][j-1] + cost    # 置換 (コスト0~4)
            )

    return int(dp[m][n])


def recalculate_csv(csv_path: Path):
    """CSVファイルのimproved_edit_distanceを再計算"""
    df = pd.read_csv(csv_path)

    print(f"Processing {csv_path.name}...")
    print(f"  Total rows: {len(df)}")

    new_improved_distances = []

    for idx, row in df.iterrows():
        # GTポイント作成
        gt_strokes_str = str(row['ground_truth']) if pd.notna(row['ground_truth']) else ''
        gt_frames_str = str(row['gt_frames']) if pd.notna(row['gt_frames']) else ''

        gt_strokes = [ABBREV_TO_CLASS[s.strip()] for s in gt_strokes_str.split(',') if s.strip() in ABBREV_TO_CLASS]
        gt_frames = [int(f.strip()) for f in gt_frames_str.split(',') if f.strip().isdigit()]

        gt_points = [(gt_frames[i], gt_strokes[i]) for i in range(min(len(gt_frames), len(gt_strokes)))]

        # 予測ポイント作成
        pred_strokes_str = str(row['predicted']) if pd.notna(row['predicted']) else ''
        pred_frames_str = str(row['pred_frames']) if pd.notna(row['pred_frames']) else ''

        pred_strokes = [ABBREV_TO_CLASS[s.strip()] for s in pred_strokes_str.split(',') if s.strip() in ABBREV_TO_CLASS]
        pred_frames = [int(f.strip()) for f in pred_frames_str.split(',') if f.strip().isdigit()]

        pred_points = [(pred_frames[i], pred_strokes[i]) for i in range(min(len(pred_frames), len(pred_strokes)))]

        # 再計算
        new_dist = improved_levenshtein_distance(pred_points, gt_points, FRAME_THRESHOLD)
        new_improved_distances.append(new_dist)

    # DataFrameを更新
    df['improved_edit_distance'] = new_improved_distances

    # 保存
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')

    print(f"  Old avg: {row['improved_edit_distance'] if 'improved_edit_distance' in row else 'N/A'}")
    print(f"  New avg: {sum(new_improved_distances) / len(new_improved_distances):.2f}")
    print(f"  Saved to {csv_path}")
    print()


def main():
    results_dir = Path("evaluation_experiment/results")

    csv_files = [
        results_dir / "ryoma_evaluation_with_frame.csv",
        results_dir / "tomoya_evaluation_with_frame.csv",
        results_dir / "tatuya_evaluation_with_frame.csv",
        results_dir / "overall_evaluation_with_frame.csv"
    ]

    print("=" * 80)
    print("Recalculating Improved Edit Distance with Correct Implementation")
    print("=" * 80)
    print()

    for csv_file in csv_files:
        if csv_file.exists():
            recalculate_csv(csv_file)
        else:
            print(f"Warning: {csv_file} not found")

    print("=" * 80)
    print("Done!")
    print("=" * 80)


if __name__ == "__main__":
    main()
