# -*- coding: utf-8 -*-
"""
ストローク抽出結果の混同分析

実際に抽出されたストロークが正解とどう対応しているかを分析
- 正解FTが何と予測されたか（または検出されなかったか）
- 予測BBは正解の何に対応しているか（または誤検出か）
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

from ultralytics import YOLO
from tensorflow.keras.models import load_model

from evaluation_utils import (
    load_ground_truth_sequence,
    extract_sequence_from_video_with_cache,
    apply_diff_filter_to_change_points,
    filter_consecutive_strokes_without_none,
    STROKE_REVERSE_MAPPING
)

# グローバル設定
SIDEVIEW_YOLO = r"C:\Users\haruy\TableTennisResearch\basic\model\sideview.pt"
LSTM_MODEL_PATH = r"C:\Users\haruy\TableTennisResearch\LSTMmodel2\NEWLSTM_AGAIN_cross_validation_results42\fold_4\best_model.h5"
LSTM_INPUT_TYPE = 66
DIFF = 13
OFFSET = 10


def load_stroke_points(frame_dir, video_id):
    """正解フレーム番号を読み込む"""
    frame_path = os.path.join(frame_dir, f"{video_id}.txt")
    stroke_points = []

    if os.path.exists(frame_path):
        with open(frame_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    stroke_points.append(int(line))

    return stroke_points


def match_predictions_to_ground_truth(extraction_points, gt_points, FRAME_THRESHOLD=30):
    """
    予測を正解にマッチング（30フレーム以内）

    Returns:
        matches: [(pred_idx, gt_idx, pred_stroke, gt_stroke), ...]
        unmatched_preds: 正解に対応しない予測のリスト
        unmatched_gts: 予測に対応しない正解のリスト
    """
    matches = []
    matched_gt_indices = set()
    matched_pred_indices = set()

    # 予測と正解をマッチング
    for pred_idx, pred in enumerate(extraction_points):
        best_match = None
        best_distance = float('inf')

        for gt_idx, gt in enumerate(gt_points):
            if gt_idx in matched_gt_indices:
                continue

            frame_diff = abs(pred['frame'] - gt['frame'])
            if frame_diff < FRAME_THRESHOLD and frame_diff < best_distance:
                best_match = gt_idx
                best_distance = frame_diff

        if best_match is not None:
            matches.append({
                'pred_idx': pred_idx,
                'gt_idx': best_match,
                'pred_stroke': pred['stroke'],
                'gt_stroke': gt_points[best_match]['stroke'],
                'pred_frame': pred['frame'],
                'gt_frame': gt_points[best_match]['frame'],
                'frame_diff': best_distance
            })
            matched_gt_indices.add(best_match)
            matched_pred_indices.add(pred_idx)

    # マッチしなかった予測（False Positive）
    unmatched_preds = [
        {
            'stroke': extraction_points[i]['stroke'],
            'frame': extraction_points[i]['frame']
        }
        for i in range(len(extraction_points))
        if i not in matched_pred_indices
    ]

    # マッチしなかった正解（False Negative = 検出漏れ）
    unmatched_gts = [
        {
            'stroke': gt_points[i]['stroke'],
            'frame': gt_points[i]['frame']
        }
        for i in range(len(gt_points))
        if i not in matched_gt_indices
    ]

    return matches, unmatched_preds, unmatched_gts


def analyze_single_video(video_id, video_path, data_dir, frame_dir, model_lstm, model_yolo):
    """1つの動画を分析"""
    txt_path = os.path.join(data_dir, f"{video_id}.txt")
    ground_truth = load_ground_truth_sequence(txt_path)
    stroke_points = load_stroke_points(frame_dir, video_id)

    # LSTM予測 + 抽出
    change_points, frame_count = extract_sequence_from_video_with_cache(
        video_path, model_lstm, model_yolo,
        view="side", LSTM_INPUT_TYPE=LSTM_INPUT_TYPE
    )

    if change_points is None:
        return None

    # 段階的DIFF低下
    current_diff = DIFF
    predicted = None
    extraction_points = None

    while current_diff >= 1:
        predicted, extraction_points = apply_diff_filter_to_change_points(
            change_points, frame_count,
            DIFF=current_diff, OFFSET=OFFSET
        )

        if predicted and len(predicted) > 0:
            break

        current_diff -= 1

    if not predicted or len(predicted) == 0:
        predicted = []
        extraction_points = []
    else:
        # 連続ストロークフィルタ
        extraction_points = filter_consecutive_strokes_without_none(
            extraction_points, change_points, OFFSET
        )
        predicted = [point['stroke'] for point in extraction_points]

        if not predicted or len(predicted) == 0:
            predicted = []
            extraction_points = []

    # 正解ポイント作成
    gt_points = [
        {'frame': stroke_points[i], 'stroke': ground_truth[i]}
        for i in range(min(len(stroke_points), len(ground_truth)))
    ]

    # マッチング
    matches, unmatched_preds, unmatched_gts = match_predictions_to_ground_truth(
        extraction_points, gt_points
    )

    return {
        'video_id': video_id,
        'ground_truth': ground_truth,
        'predicted': predicted,
        'gt_points': gt_points,
        'extraction_points': extraction_points,
        'matches': matches,
        'unmatched_preds': unmatched_preds,
        'unmatched_gts': unmatched_gts
    }


def create_confusion_matrix_from_matches(all_results):
    """
    マッチング結果から混同行列を作成

    正解ストロークが何と予測されたか？
    - 正しく予測された
    - 別のストロークと予測された
    - 検出されなかった（miss）
    """
    strokes = ['backhand_backspin', 'backhand_topspin', 'forehand_backspin', 'forehand_topspin']
    confusion = defaultdict(lambda: defaultdict(int))

    for result in all_results:
        if result is None:
            continue

        # マッチした予測
        for match in result['matches']:
            gt_stroke = match['gt_stroke']
            pred_stroke = match['pred_stroke']
            confusion[gt_stroke][pred_stroke] += 1

        # 検出されなかった正解（miss）
        for unmatched_gt in result['unmatched_gts']:
            gt_stroke = unmatched_gt['stroke']
            confusion[gt_stroke]['miss'] += 1

    # DataFrameに変換
    confusion_matrix = []
    for gt in strokes:
        row = []
        for pred in strokes + ['miss']:
            row.append(confusion[gt][pred])
        confusion_matrix.append(row)

    confusion_df = pd.DataFrame(
        confusion_matrix,
        index=[STROKE_REVERSE_MAPPING[s] for s in strokes],
        columns=[STROKE_REVERSE_MAPPING.get(s, 'miss') for s in strokes + ['miss']]
    )

    return confusion_df


def analyze_false_positives(all_results):
    """
    False Positive（誤検出）の分析

    予測されたが正解に対応しないストロークは何か？
    """
    fp_by_stroke = defaultdict(int)
    fp_details = []

    for result in all_results:
        if result is None:
            continue

        for unmatched_pred in result['unmatched_preds']:
            stroke = unmatched_pred['stroke']
            fp_by_stroke[stroke] += 1
            fp_details.append({
                'video_id': result['video_id'],
                'stroke': stroke,
                'frame': unmatched_pred['frame']
            })

    return fp_by_stroke, fp_details


def plot_confusion_matrix(confusion_df, output_path):
    """混同行列を可視化"""
    plt.figure(figsize=(10, 8))

    # 正規化版（各行を100%で正規化）
    confusion_normalized = confusion_df.div(confusion_df.sum(axis=1), axis=0) * 100

    sns.heatmap(confusion_normalized, annot=True, fmt='.1f', cmap='RdYlGn_r',
                vmin=0, vmax=100, cbar_kws={'label': 'Percentage (%)'})

    plt.title('Confusion Matrix: Ground Truth vs Predicted\n(Each row sums to 100%)', fontsize=14)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('Ground Truth', fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix plot saved to: {output_path}")


def main():
    """メイン処理"""
    video_dir = r"C:\Users\haruy\TableTennis\videos\videos for evalution\haruya\videos"
    data_dir = r"C:\Users\haruy\TableTennis\videos\videos for evalution\haruya\data"
    frame_dir = r"C:\Users\haruy\TableTennis\videos\videos for evalution\haruya\frame"

    print("Loading models...")
    model_lstm = load_model(LSTM_MODEL_PATH)
    model_yolo = YOLO(SIDEVIEW_YOLO)
    print("Models loaded successfully.\n")

    video_ids = [str(i) for i in range(1, 25)]

    print("=" * 80)
    print("Stroke Confusion Analysis")
    print("=" * 80)

    all_results = []

    for i, video_id in enumerate(video_ids, 1):
        print(f"\n[{i}/24] Analyzing video {video_id}...")
        video_path = os.path.join(video_dir, f"{video_id}.mp4")

        result = analyze_single_video(
            video_id, video_path, data_dir, frame_dir, model_lstm, model_yolo
        )

        if result is None:
            print(f"  Error: Failed to process video")
            continue

        all_results.append(result)

        print(f"  Ground truth: {[STROKE_REVERSE_MAPPING[s] for s in result['ground_truth']]}")
        print(f"  Predicted:    {[STROKE_REVERSE_MAPPING[s] for s in result['predicted']]}")
        print(f"  Matches: {len(result['matches'])}, FP: {len(result['unmatched_preds'])}, Miss: {len(result['unmatched_gts'])}")

    print("\n" + "=" * 80)
    print("Creating Analysis Results")
    print("=" * 80)

    # 1. 混同行列
    print("\n[1/3] Creating confusion matrix...")
    confusion_df = create_confusion_matrix_from_matches(all_results)
    print("\nConfusion Matrix (counts):")
    print(confusion_df)
    print()

    # 正規化版
    confusion_normalized = confusion_df.div(confusion_df.sum(axis=1), axis=0) * 100
    print("Confusion Matrix (normalized by row, %):")
    print(confusion_normalized.round(1))

    # 2. False Positive分析
    print("\n[2/3] Analyzing False Positives...")
    fp_by_stroke, fp_details = analyze_false_positives(all_results)
    total_fp = sum(fp_by_stroke.values())
    print(f"\nTotal False Positives: {total_fp}")
    print("By stroke type:")
    for stroke in ['backhand_backspin', 'backhand_topspin', 'forehand_backspin', 'forehand_topspin']:
        abbr = STROKE_REVERSE_MAPPING[stroke]
        count = fp_by_stroke[stroke]
        print(f"  {abbr}: {count} ({count/total_fp*100:.1f}%)" if total_fp > 0 else f"  {abbr}: {count}")

    # 3. 可視化
    print("\n[3/3] Creating visualizations...")
    output_dir = "stroke_confusion_analysis"
    os.makedirs(output_dir, exist_ok=True)

    # 混同行列プロット
    plot_confusion_matrix(confusion_df, os.path.join(output_dir, "confusion_matrix.png"))

    # CSVに保存
    confusion_df.to_csv(os.path.join(output_dir, "confusion_matrix.csv"), encoding='utf-8-sig')
    confusion_normalized.to_csv(os.path.join(output_dir, "confusion_matrix_normalized.csv"), encoding='utf-8-sig')

    # False Positive詳細
    fp_df = pd.DataFrame(fp_details)
    if len(fp_df) > 0:
        fp_df.to_csv(os.path.join(output_dir, "false_positives_detail.csv"), index=False, encoding='utf-8-sig')

    # 動画別の詳細結果
    video_details = []
    for result in all_results:
        gt_abbr = [STROKE_REVERSE_MAPPING[s] for s in result['ground_truth']]
        pred_abbr = [STROKE_REVERSE_MAPPING[s] for s in result['predicted']]

        video_details.append({
            'video_id': result['video_id'],
            'ground_truth': ','.join(gt_abbr),
            'predicted': ','.join(pred_abbr),
            'gt_count': len(result['ground_truth']),
            'pred_count': len(result['predicted']),
            'matches': len(result['matches']),
            'false_positives': len(result['unmatched_preds']),
            'misses': len(result['unmatched_gts'])
        })

    video_df = pd.DataFrame(video_details)
    video_df.to_csv(os.path.join(output_dir, "video_summary.csv"), index=False, encoding='utf-8-sig')

    print(f"\nAll results saved to: {output_dir}/")
    print("=" * 80)


if __name__ == "__main__":
    main()
