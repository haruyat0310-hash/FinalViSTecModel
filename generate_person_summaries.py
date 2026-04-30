"""
各人のサマリーレポートを生成するスクリプト
"""

import pandas as pd
from pathlib import Path

# 設定
CLASSES = ['backhand_backspin', 'backhand_topspin', 'forehand_backspin', 'forehand_topspin']
CLASS_TO_ABBREV = {
    'backhand_backspin': 'BB',
    'backhand_topspin': 'BT',
    'forehand_backspin': 'FB',
    'forehand_topspin': 'FT'
}
ABBREV_TO_CLASS = {v: k for k, v in CLASS_TO_ABBREV.items()}

PERSONS = ["ryoma", "tomoya", "tatuya"]
RESULTS_DIR = Path("evaluation_experiment/results")


def calculate_stroke_wise_metrics_from_csv(df: pd.DataFrame):
    """CSVから各ストロークのmetricsを計算（簡易版）"""
    from collections import defaultdict

    stroke_stats = {stroke: {'tp': 0, 'fp': 0, 'fn': 0} for stroke in CLASSES}

    for _, row in df.iterrows():
        gt_strokes = str(row['ground_truth']).split(',') if pd.notna(row['ground_truth']) and str(row['ground_truth']) else []
        pred_strokes = str(row['predicted']).split(',') if pd.notna(row['predicted']) and str(row['predicted']) else []

        # 略語→フルネーム変換
        gt_full = [ABBREV_TO_CLASS[s.strip()] for s in gt_strokes if s.strip() in ABBREV_TO_CLASS]
        pred_full = [ABBREV_TO_CLASS[s.strip()] for s in pred_strokes if s.strip() in ABBREV_TO_CLASS]

        # 簡易マッチング（順序ベース）
        matched_indices = set()
        for i, gt in enumerate(gt_full):
            if i < len(pred_full):
                pred = pred_full[i]
                if gt == pred:
                    stroke_stats[gt]['tp'] += 1
                    matched_indices.add(i)
                else:
                    stroke_stats[gt]['fn'] += 1
                    stroke_stats[pred]['fp'] += 1
            else:
                stroke_stats[gt]['fn'] += 1

        # 予測が正解より多い場合
        for i in range(len(gt_full), len(pred_full)):
            stroke_stats[pred_full[i]]['fp'] += 1

    metrics = {}
    for stroke in CLASSES:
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


def generate_person_summary(person: str):
    """各人のサマリーレポートを生成"""
    csv_path = RESULTS_DIR / f"{person}_evaluation_with_frame.csv"

    if not csv_path.exists():
        print(f"Error: {csv_path} が見つかりません")
        return

    df = pd.read_csv(csv_path)

    summary_path = RESULTS_DIR / f"{person}_summary.txt"

    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write(f"{person.upper()} 評価サマリーレポート\n")
        f.write("=" * 80 + "\n")
        f.write(f"評価動画数: {len(df)}動画\n")
        f.write("\n")

        # 評価指標
        exact_matches = df['exact_match'].sum()
        exact_match_rate = df['exact_match'].mean()

        exact_matches_with_frame = df['exact_match_with_frame'].sum()
        exact_match_with_frame_rate = df['exact_match_with_frame'].mean()

        avg_edit_distance = df['edit_distance'].mean()
        avg_improved_edit_distance = df['improved_edit_distance'].mean()

        f.write("=" * 80 + "\n")
        f.write("評価指標\n")
        f.write("=" * 80 + "\n")
        f.write(f"Exact Match Rate (Sequence only): {exact_match_rate:.2%} ({exact_matches}/{len(df)})\n")
        f.write(f"Exact Match Rate (Sequence + Frame): {exact_match_with_frame_rate:.2%} ({exact_matches_with_frame}/{len(df)})\n")
        f.write(f"Average Edit Distance (type only): {avg_edit_distance:.2f}\n")
        f.write(f"Average Edit Distance (type + timing): {avg_improved_edit_distance:.2f}\n")
        f.write("\n")

        # Stroke-wise metrics
        stroke_metrics = calculate_stroke_wise_metrics_from_csv(df)

        f.write("=" * 80 + "\n")
        f.write("Stroke-wise Metrics\n")
        f.write("=" * 80 + "\n")
        for stroke in CLASSES:
            abbr = CLASS_TO_ABBREV[stroke]
            metrics = stroke_metrics[stroke]
            f.write(f"{abbr} ({stroke}):\n")
            f.write(f"  Recall:    {metrics['recall']:.2%} ({metrics['tp']}/{metrics['tp'] + metrics['fn']})\n")
            f.write(f"  Precision: {metrics['precision']:.2%} ({metrics['tp']}/{metrics['tp'] + metrics['fp']})\n")
            f.write(f"  F1-score:  {metrics['f1']:.2%}\n")
            f.write("\n")

        # 予測数のバランス
        total_gt = df['gt_length'].sum()
        total_pred = df['pred_length'].sum()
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
        for _, row in df.iterrows():
            gt = str(row['ground_truth']) if pd.notna(row['ground_truth']) else ''
            pred = str(row['predicted']) if pd.notna(row['predicted']) else ''
            video_id = str(row['video_id'])

            f.write(f"Video {video_id:>3}: GT=[{gt:>15}] Pred=[{pred:>15}] | ")
            f.write(f"EditDist={int(row['edit_distance']):>2} ImprDist={int(row['improved_edit_distance']):>2} | ")
            f.write(f"ExactMatch={'✓' if row['exact_match'] else '✗'} FrameMatch={'✓' if row['exact_match_with_frame'] else '✗'}\n")

    print(f"{person}のサマリーレポートを {summary_path} に保存しました")


def main():
    print("各人のサマリーレポートを生成中...\n")

    for person in PERSONS:
        generate_person_summary(person)

    print("\n完了！")


if __name__ == "__main__":
    main()
