"""
既存のCSVファイルにFrame Timing Metricsを追加するスクリプト
"""
import pandas as pd
from pathlib import Path
from typing import List


def calculate_frame_timing_metrics(predicted_frames: List[int], gt_frames: List[int],
                                   frame_threshold: int = 30) -> dict:
    """
    Frame Timing Metricsを計算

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

    # Recall: 各正解フレームについて、frame_threshold以内に予測があるか
    matched_gt_count = 0
    for gt_frame in gt_frames:
        min_distance = min(abs(pred_frame - gt_frame) for pred_frame in predicted_frames)
        if min_distance <= frame_threshold:
            matched_gt_count += 1

    recall = matched_gt_count / len(gt_frames)

    # Precision: 各予測フレームについて、frame_threshold以内に正解があるか
    matched_pred_count = 0
    for pred_frame in predicted_frames:
        min_distance = min(abs(pred_frame - gt_frame) for gt_frame in gt_frames)
        if min_distance <= frame_threshold:
            matched_pred_count += 1

    precision = matched_pred_count / len(predicted_frames)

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


def add_frame_timing_to_csv(csv_path: Path):
    """CSVファイルにFrame Timing Metricsを追加"""
    print(f"Processing {csv_path.name}...")

    df = pd.read_csv(csv_path)

    # Frame Timing Metricsを計算
    frame_timing_recalls = []
    frame_timing_precisions = []
    frame_timing_f1s = []

    for _, row in df.iterrows():
        # フレーム番号を解析
        gt_frames_str = str(row['gt_frames'])
        pred_frames_str = str(row['pred_frames'])

        if gt_frames_str and gt_frames_str != 'nan' and gt_frames_str != '':
            gt_frames = [int(f.strip()) for f in gt_frames_str.split(',')]
        else:
            gt_frames = []

        if pred_frames_str and pred_frames_str != 'nan' and pred_frames_str != '':
            pred_frames = [int(f.strip()) for f in pred_frames_str.split(',')]
        else:
            pred_frames = []

        # メトリクス計算
        metrics = calculate_frame_timing_metrics(pred_frames, gt_frames, frame_threshold=30)

        frame_timing_recalls.append(f"{metrics['recall']:.4f}")
        frame_timing_precisions.append(f"{metrics['precision']:.4f}")
        frame_timing_f1s.append(f"{metrics['f1']:.4f}")

    # 新しいカラムを追加
    df['frame_timing_recall'] = frame_timing_recalls
    df['frame_timing_precision'] = frame_timing_precisions
    df['frame_timing_f1'] = frame_timing_f1s

    # CSVを保存
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')

    # 平均値を表示
    avg_recall = sum(float(r) for r in frame_timing_recalls) / len(frame_timing_recalls)
    avg_precision = sum(float(p) for p in frame_timing_precisions) / len(frame_timing_precisions)
    avg_f1 = sum(float(f) for f in frame_timing_f1s) / len(frame_timing_f1s)

    print(f"  Average Frame Timing Metrics:")
    print(f"    Recall:    {avg_recall:.2%}")
    print(f"    Precision: {avg_precision:.2%}")
    print(f"    F1-score:  {avg_f1:.2%}")
    print()


def main():
    print("=" * 80)
    print("Adding Frame Timing Metrics to CSV files")
    print("=" * 80)
    print()

    results_dir = Path("results")

    # 各人のCSVに追加
    for person in ['ryoma', 'tomoya', 'tatuya']:
        csv_path = results_dir / f"{person}_evaluation_with_frame.csv"
        if csv_path.exists():
            add_frame_timing_to_csv(csv_path)
        else:
            print(f"Warning: {csv_path} not found, skipping...")

    # overallのCSVに追加
    overall_csv_path = results_dir / "overall_evaluation_with_frame.csv"
    if overall_csv_path.exists():
        add_frame_timing_to_csv(overall_csv_path)
    else:
        print(f"Warning: {overall_csv_path} not found, skipping...")

    print("=" * 80)
    print("Done!")
    print("=" * 80)


if __name__ == "__main__":
    main()
