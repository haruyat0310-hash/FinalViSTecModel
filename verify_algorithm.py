# -*- coding: utf-8 -*-
"""
Verification script for algorithm evaluation on unseen videos
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ultralytics import YOLO
from tensorflow.keras.models import load_model
import pandas as pd

from evaluation_utils import (
    load_ground_truth_sequence,
    levenshtein_distance,
    extract_sequence_from_video,
    calculate_stroke_wise_metrics,
    STROKE_REVERSE_MAPPING
)

# Global settings
SIDEVIEW_YOLO = r"C:\Users\haruy\TableTennisResearch\basic\model\sideview.pt"
LSTM_MODEL_PATH = r"C:\Users\haruy\TableTennisResearch\LSTMmodel2\NEWLSTM_AGAIN_cross_validation_results42\fold_4\best_model.h5"
LSTM_INPUT_TYPE = 66

# Recommended parameters from tIoU optimization
RECOMMENDED_DIFF = 19
RECOMMENDED_OFFSET = 10


def load_stroke_points(frame_dir, video_id):
    """Load stroke point frame numbers from text file"""
    frame_path = os.path.join(frame_dir, f"{video_id}.txt")
    stroke_points = []

    if os.path.exists(frame_path):
        with open(frame_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    stroke_points.append(int(line))

    return stroke_points


def check_frame_accuracy(extraction_points, stroke_points):
    """
    Check if extracted frames match ground truth stroke points

    Args:
        extraction_points: List of extraction point dicts with 'frame' key
        stroke_points: List of ground truth stroke point frame numbers

    Returns:
        matched_count: Number of correctly timed extractions
        match_rate: Percentage of correctly timed extractions
    """
    if len(extraction_points) != len(stroke_points):
        # If lengths don't match, timing check is not applicable
        return 0, 0.0

    matched_count = 0
    for extract_point, gt_point in zip(extraction_points, stroke_points):
        extract_frame = extract_point['frame']
        # Check if ground truth point is within the 30-frame extraction window
        if extract_frame <= gt_point < extract_frame + 30:
            matched_count += 1

    match_rate = (matched_count / len(stroke_points)) * 100 if len(stroke_points) > 0 else 0.0

    return matched_count, match_rate


def evaluate_single_video(video_id, video_dir, data_dir, frame_dir, model_lstm, model_yolo,
                          DIFF=15, OFFSET=10):
    """Evaluate algorithm on a single video"""
    video_path = os.path.join(video_dir, f"{video_id}.mp4")
    txt_path = os.path.join(data_dir, f"{video_id}.txt")

    ground_truth = load_ground_truth_sequence(txt_path) # シーケンスで取得

    predicted, extraction_points = extract_sequence_from_video(
        video_path, model_lstm, model_yolo,
        view="side", LSTM_INPUT_TYPE=LSTM_INPUT_TYPE,
        DIFF=DIFF, OFFSET=OFFSET
    ) # 動画のシーケンスのリストと抽出ポイントが返ってくる

    if predicted is None:
        return None

    edit_dist = levenshtein_distance(predicted, ground_truth)
    exact_match = (predicted == ground_truth)

    # Load stroke points and check frame accuracy
    stroke_points = load_stroke_points(frame_dir, video_id)
    frame_matched_count, frame_match_rate = check_frame_accuracy(extraction_points, stroke_points)

    # Exact match with frame accuracy
    exact_match_with_frame = exact_match and (frame_match_rate == 100.0)

    return {
        'video_id': video_id,
        'ground_truth': ground_truth,
        'predicted': predicted,
        'extraction_points': extraction_points,
        'stroke_points': stroke_points,
        'edit_distance': edit_dist,
        'exact_match': exact_match,
        'frame_matched_count': frame_matched_count,
        'frame_match_rate': frame_match_rate,
        'exact_match_with_frame': exact_match_with_frame,
        'gt_length': len(ground_truth),
        'pred_length': len(predicted)
    }


def main():
    """Main function: verify algorithm on 24 evaluation videos with multiple DIFF values"""
    video_dir = r"C:\Users\haruy\TableTennis\videos\videos for evalution\haruya\videos"
    data_dir = r"C:\Users\haruy\TableTennis\videos\videos for evalution\haruya\data"
    frame_dir = r"C:\Users\haruy\TableTennis\videos\videos for evalution\haruya\frame"

    print("Loading models...")
    model_lstm = load_model(LSTM_MODEL_PATH)
    model_yolo = YOLO(SIDEVIEW_YOLO)
    print("Models loaded successfully.")

    video_ids = [str(i) for i in range(1, 25)]
    OFFSET = RECOMMENDED_OFFSET

    # Multiple DIFF values to test
    DIFF_VALUES = [i for i in range(10,21)]

    for DIFF in DIFF_VALUES:
        print("\n" + "=" * 80)
        print(f"Starting evaluation with DIFF={DIFF}, OFFSET={OFFSET}")
        print(f"Number of videos: {len(video_ids)}")
        print("=" * 80)

        results = []
        for i, video_id in enumerate(video_ids, 1):
            print(f"\n[{i}/{len(video_ids)}] Processing video {video_id}...")

            result = evaluate_single_video(
                video_id, video_dir, data_dir, frame_dir, model_lstm, model_yolo,
                DIFF=DIFF, OFFSET=OFFSET
            )

            if result is not None:
                results.append(result)

                gt_abbr = [STROKE_REVERSE_MAPPING[s] for s in result['ground_truth']]
                pred_abbr = [STROKE_REVERSE_MAPPING[s] for s in result['predicted']]

                print(f"  Ground truth: {gt_abbr}")
                print(f"  Predicted:    {pred_abbr}")
                print(f"  Edit distance: {result['edit_distance']}")
                print(f"  Exact match: {'Yes' if result['exact_match'] else 'No'}")
                print(f"  Frame match rate: {result['frame_match_rate']:.1f}%")
                print(f"  Exact match with frame: {'Yes' if result['exact_match_with_frame'] else 'No'}")
            else:
                print(f"  Error: Failed to process video")

        # Overall results
        print("\n" + "=" * 80)
        print(f"OVERALL EVALUATION RESULTS (DIFF={DIFF})")
        print("=" * 80)

        exact_matches = sum(1 for r in results if r['exact_match'])
        exact_matches_with_frame = sum(1 for r in results if r['exact_match_with_frame'])
        total_videos = len(results)
        exact_match_rate = exact_matches / total_videos if total_videos > 0 else 0.0
        exact_match_with_frame_rate = exact_matches_with_frame / total_videos if total_videos > 0 else 0.0

        avg_edit_distance = sum(r['edit_distance'] for r in results) / total_videos if total_videos > 0 else 0.0
        avg_frame_match_rate = sum(r['frame_match_rate'] for r in results) / total_videos if total_videos > 0 else 0.0

        print(f"\n[Exact Match Rate (Sequence only)]")
        print(f"  {exact_matches}/{total_videos} = {exact_match_rate:.2%}")

        print(f"\n[Exact Match Rate (Sequence + Frame timing)]")
        print(f"  {exact_matches_with_frame}/{total_videos} = {exact_match_with_frame_rate:.2%}")

        print(f"\n[Average Edit Distance]")
        print(f"  {avg_edit_distance:.2f}")

        print(f"\n[Average Frame Match Rate]")
        print(f"  {avg_frame_match_rate:.1f}%")

        # Stroke-wise metrics
        print(f"\n[Stroke-wise Metrics]")
        stroke_metrics = calculate_stroke_wise_metrics(results)

        for stroke, metrics in stroke_metrics.items():
            abbr = STROKE_REVERSE_MAPPING[stroke]
            print(f"\n  {abbr} ({stroke}):")
            print(f"    Recall:    {metrics['recall']:.2%} ({metrics['tp']}/{metrics['tp'] + metrics['fn']})")
            print(f"    Precision: {metrics['precision']:.2%} ({metrics['tp']}/{metrics['tp'] + metrics['fp']})")
            print(f"    F1-score:  {metrics['f1']:.2%}")

        # Save results to CSV
        output_dir = "algorithm"
        os.makedirs(output_dir, exist_ok=True)

        df = pd.DataFrame([
            {
                'video_id': r['video_id'],
                'ground_truth': ','.join([STROKE_REVERSE_MAPPING[s] for s in r['ground_truth']]),
                'predicted': ','.join([STROKE_REVERSE_MAPPING[s] for s in r['predicted']]),
                'edit_distance': r['edit_distance'],
                'exact_match': r['exact_match'],
                'frame_matched_count': r['frame_matched_count'],
                'frame_match_rate': r['frame_match_rate'],
                'exact_match_with_frame': r['exact_match_with_frame'],
                'gt_length': r['gt_length'],
                'pred_length': r['pred_length']
            }
            for r in results
        ])

        csv_path = os.path.join(output_dir, f"DIFF{DIFF}.csv")
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    main()
