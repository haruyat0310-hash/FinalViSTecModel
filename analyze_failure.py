# -*- coding: utf-8 -*-
"""
失敗ケースの根本原因分析ツール

このスクリプトは以下を実行します:
1. 指定した評価動画のフレーム単位のLSTM予測を可視化
2. クラス変化点と最終的な検出結果を表示
3. 正解と予測の比較
4. 予測の時系列変化をプロット（オプション）
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model
from collections import deque
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # バックエンドを設定（GUIなし）

from basic.functions_new import (
    initialize_kalman_filters,
    detect_player,
    get_pose_landmarks,
    apply_kalman_filter_to_landmarks,
    predict_with_kalman,
    extract_skeleton_data,
    draw_skeleton,
    KF_PARAMS
)

from evaluation_utils import (
    load_ground_truth_sequence,
    STROKE_MAPPING,
    STROKE_REVERSE_MAPPING
)

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

# Model paths
SIDEVIEW_YOLO = r"C:\Users\haruy\TableTennisResearch\basic\model\sideview.pt"
LSTM_MODEL_PATH = r"C:\Users\haruy\TableTennisResearch\LSTMmodel2\NEWLSTM_AGAIN_cross_validation_results42\fold_4\best_model.h5"
LSTM_INPUT_TYPE = 66
CLASSES = ["backhand_backspin", "backhand_topspin", "forehand_backspin", "forehand_topspin", "none"]

# Parameters
WINDOWSIZE = 30
THRESHOLD = 0.5
DIFF = 10
OFFSET = 10


def analyze_video_detailed(video_path, ground_truth_path, output_dir,
                           DIFF=20, OFFSET=10, create_visualization=True,
                           stroke_points_path=None):
    """
    動画を詳細に分析し、失敗の原因を特定する

    Parameters:
        video_path: 評価動画のパス
        ground_truth_path: 正解ラベルのテキストファイルパス
        output_dir: 出力ディレクトリ
        DIFF: DIFFパラメータ
        OFFSET: OFFSETパラメータ
        create_visualization: 可視化動画を作成するか
        stroke_points_path: ストロークポイントのフレーム番号ファイルパス（オプション）
    """
    os.makedirs(output_dir, exist_ok=True)

    # 正解ラベルを読み込む
    ground_truth = load_ground_truth_sequence(ground_truth_path)
    ground_truth_abbr = [STROKE_REVERSE_MAPPING[s] for s in ground_truth]

    print("=" * 80)
    print("動画分析開始")
    print("=" * 80)
    print(f"動画: {video_path}")
    print(f"正解ラベル: {ground_truth_abbr}")
    print(f"パラメータ: DIFF={DIFF}, OFFSET={OFFSET}")
    print()

    # モデルをロード
    model_yolo = YOLO(SIDEVIEW_YOLO)
    model_lstm = load_model(LSTM_MODEL_PATH)

    # 動画を開く
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"動画を開けません: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dt = 1.0 / fps

    print(f"動画情報: FPS={fps}, 総フレーム数={total_frame}, 解像度={width}x{height}")

    # 可視化動画の準備
    if create_visualization:
        output_video_path = os.path.join(output_dir, "visualization.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    # カルマンフィルタ初期化
    joint_filters = initialize_kalman_filters(dt, KF_PARAMS)

    # 前フレームの座標
    previous_coords = {}
    previous_crop_info = None

    # LSTMウィンドウ
    window = deque(maxlen=WINDOWSIZE)

    # 全予測を記録
    frame_predictions = []  # フレームごとの予測（フレーム番号、予測クラス、信頼度、全クラスの確率）
    results_log = []  # 閾値以上の予測のみ

    frame_count = 0

    print("\nフレーム処理中...")

    # ============== フレームごとの処理 ==============
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # プレイヤー検出
        bbox = detect_player(frame, model_yolo, player_cls=2, match=False)

        if bbox is not None:
            landmarks, crop_info = get_pose_landmarks(frame, bbox)

            if landmarks is not None:
                coords = apply_kalman_filter_to_landmarks(
                    landmarks, frame_count, crop_info, joint_filters, KF_PARAMS
                )
                previous_coords = coords
                previous_crop_info = crop_info
            else:
                coords = predict_with_kalman(joint_filters, previous_coords, previous_crop_info)
        else:
            coords = predict_with_kalman(joint_filters, previous_coords, previous_crop_info)

        # 骨格データを抽出
        data = extract_skeleton_data(coords, LSTM_INPUT_TYPE)
        window.append(data)

        # LSTM予測
        current_prediction = None
        if len(window) == WINDOWSIZE:
            window_data = np.array(list(window))
            window_data = window_data.reshape(1, WINDOWSIZE, LSTM_INPUT_TYPE)

            predictions = model_lstm.predict(window_data, verbose=0)
            pred_class_idx = np.argmax(predictions[0])
            pred_class = CLASSES[pred_class_idx]
            confidence = predictions[0][pred_class_idx]

            # すべてのフレームの予測を記録
            frame_predictions.append({
                'frame': frame_count,
                'predicted_class': pred_class,
                'confidence': confidence,
                'all_probs': predictions[0].tolist(),
                'start_frame': frame_count - (WINDOWSIZE - 1)
            })

            current_prediction = pred_class

            # 閾値以上の予測を記録
            if confidence > THRESHOLD:
                results_log.append({
                    "class": pred_class,
                    "confidence": float(confidence),
                    "start_frame": frame_count - (WINDOWSIZE - 1)
                })

        # 可視化動画作成
        if create_visualization:
            vis_frame = frame.copy()

            # 骨格を描画
            if coords:
                draw_skeleton(vis_frame, coords)

            # 予測ラベルを表示
            if current_prediction:
                label_text = f"{current_prediction}: {confidence:.2f}"
                cv2.putText(vis_frame, label_text, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            # フレーム番号を表示
            cv2.putText(vis_frame, f"Frame: {frame_count}", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            out.write(vis_frame)

        frame_count += 1

        if frame_count % 100 == 0:
            print(f"  処理済みフレーム: {frame_count}/{total_frame}")

    cap.release()
    if create_visualization:
        out.release()
        print(f"\n可視化動画を保存: {output_video_path}")

    print(f"\n総処理フレーム数: {frame_count}")
    print(f"LSTM予測数: {len(frame_predictions)}")

    # ============== ストロークポイントの読み込み ==============
    stroke_points = []
    if stroke_points_path and os.path.exists(stroke_points_path):
        with open(stroke_points_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    stroke_points.append(int(line))
        print(f"\nストロークポイント: {stroke_points}")

    # ============== クラス変化点の検出 ==============
    change_points = []
    last_class = None
    for log in results_log:
        current_class = log["class"]
        frame_idx = log["start_frame"]

        if current_class != last_class:
            change_points.append({"start_frame": frame_idx, "class": current_class})
            last_class = current_class
    change_points.append({"start_frame": frame_count - (WINDOWSIZE - 1), "class": last_class})

    print(f"\nクラス変化点数: {len(change_points)}")
    print("\nクラス変化点の詳細:")
    for i, cp in enumerate(change_points):
        if i < len(change_points) - 1:
            duration = change_points[i + 1]["start_frame"] - cp["start_frame"]
            print(f"  {i+1}. フレーム {cp['start_frame']}: {cp['class']} (継続: {duration}フレーム)")

    # ============== DIFFフィルタリング ==============
    extraction_points = []

    # 最初のnoneを検出してから開始
    none_detected = False

    for i in range(len(change_points) - 1):
        start = change_points[i]["start_frame"]
        end = change_points[i + 1]["start_frame"]
        cls = change_points[i]["class"]

        # 最初のnoneが検出されるまで無視
        if not none_detected:
            if cls == "none":
                none_detected = True
                print(f"\n  [開始] 最初のnoneを検出 (フレーム {start})")
            continue

        # 最後のセグメントは抽出しない（動画の最後は必ずnoneであるべき）
        if i == len(change_points) - 2:
            print(f"\n  [除外] {cls} (最後のセグメント - フレーム {start}-{end})")
            continue

        if cls == "none":
            continue

        segment_duration = end - start

        # DIFFフィルタリング
        if segment_duration < DIFF:
            print(f"\n  [除外] {cls} (フレーム {start}-{end}, 継続={segment_duration}フレーム < DIFF={DIFF})")
            continue

        # 60フレーム以上なら分割
        if segment_duration >= 60:
            num_clips = segment_duration // 30
            print(f"\n  [分割] {cls} (フレーム {start}-{end}, 継続={segment_duration}フレーム) → {num_clips}個に分割")
            for j in range(num_clips):
                sub_start = start + 30 * j
                extraction_points.append({
                    "frame": sub_start + OFFSET,
                    "stroke": cls,
                    "confidence": 1.0
                })
        else:
            print(f"\n  [採用] {cls} (フレーム {start}-{end}, 継続={segment_duration}フレーム)")
            extraction_points.append({
                "frame": start + OFFSET,
                "stroke": cls,
                "confidence": 1.0
            })

    # ============== 最終結果 ==============
    predicted_sequence = [point['stroke'] for point in extraction_points]
    predicted_sequence_abbr = [STROKE_REVERSE_MAPPING[s] for s in predicted_sequence]

    print("\n" + "=" * 80)
    print("最終結果")
    print("=" * 80)
    print(f"正解ラベル: {ground_truth_abbr}")
    print(f"予測ラベル: {predicted_sequence_abbr}")
    print(f"一致: {'✓' if predicted_sequence == ground_truth else '✗'}")
    print()

    # ============== 予測の時系列プロット ==============
    plot_predictions_timeline(frame_predictions, ground_truth, predicted_sequence,
                              output_dir, DIFF, total_frame, stroke_points, extraction_points)

    # ============== 統計情報 ==============
    save_analysis_report(frame_predictions, results_log, change_points,
                        extraction_points, ground_truth, predicted_sequence,
                        stroke_points, output_dir, DIFF, OFFSET)

    print(f"\n分析結果を保存: {output_dir}")
    print("=" * 80)


def plot_predictions_timeline(frame_predictions, ground_truth, predicted_sequence,
                              output_dir, DIFF, total_frame, stroke_points=None,
                              extraction_points=None):
    """予測の時系列変化をプロット"""
    if not frame_predictions:
        return

    # ウィンドウの開始フレームを使用（予測の書き始め）
    frames = [p['start_frame'] for p in frame_predictions]

    # 各クラスの確率の時系列
    probs = {cls: [] for cls in CLASSES}
    for p in frame_predictions:
        for i, cls in enumerate(CLASSES):
            probs[cls].append(p['all_probs'][i])

    # プロット
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))

    # 上段: 各クラスの確率
    colors = {
        'forehand_topspin': 'red',
        'forehand_backspin': 'blue',
        'backhand_topspin': 'green',
        'backhand_backspin': 'orange',
        'none': 'gray'
    }

    for cls in CLASSES:
        ax1.plot(frames, probs[cls], label=cls, color=colors[cls], alpha=0.7)

    ax1.axhline(y=0.5, color='black', linestyle='--', label='Threshold (0.5)')

    # ストロークポイントを打法の色に合わせて垂直線とマーカーで表示
    if stroke_points and ground_truth:
        for i, (sp, gt_stroke) in enumerate(zip(stroke_points, ground_truth)):
            stroke_color = colors.get(gt_stroke, 'purple')
            # 垂直線
            if i == 0:
                ax1.axvline(x=sp, color=stroke_color, linestyle=':', linewidth=2, alpha=0.8,
                           label='Ground Truth Stroke Points')
            else:
                ax1.axvline(x=sp, color=stroke_color, linestyle=':', linewidth=2, alpha=0.8)
            # 上部に下向き三角マーカー
            ax1.scatter([sp], [0.95], marker='v', s=100, c=stroke_color,
                       edgecolors='black', linewidths=1, zorder=10)

    ax1.set_xlabel('Frame', fontsize=12)
    ax1.set_ylabel('Confidence', fontsize=12)
    ax1.set_title('LSTM Prediction Confidence Over Time', fontsize=14)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, total_frame)
    ax1.set_ylim(0, 1)

    # 下段: 予測されたクラス
    pred_classes = [p['predicted_class'] for p in frame_predictions]
    class_to_num = {cls: i for i, cls in enumerate(CLASSES)}
    pred_nums = [class_to_num[cls] for cls in pred_classes]

    ax2.scatter(frames, pred_nums, c=[colors[cls] for cls in pred_classes],
                s=10, alpha=0.5)

    # ストロークポイントを打法の色に合わせて垂直線とマーカーで表示
    if stroke_points and ground_truth:
        for i, (sp, gt_stroke) in enumerate(zip(stroke_points, ground_truth)):
            stroke_color = colors.get(gt_stroke, 'purple')
            # 垂直線
            ax2.axvline(x=sp, color=stroke_color, linestyle=':', linewidth=2, alpha=0.8)
            # 上部に下向き三角マーカー（打法の位置に配置）
            gt_num = class_to_num.get(gt_stroke, 0)
            ax2.scatter([sp], [gt_num], marker='v', s=150, c=stroke_color,
                       edgecolors='black', linewidths=1.5, zorder=9,
                       label='Ground Truth' if i == 0 else '')

    # 抽出ポイントをマーカーで表示
    if extraction_points:
        extraction_frames = [point['frame'] for point in extraction_points]
        extraction_classes = [point['stroke'] for point in extraction_points]
        extraction_nums = [class_to_num[cls] for cls in extraction_classes]
        ax2.scatter(extraction_frames, extraction_nums, marker='*', s=300,
                   c='red', edgecolors='black', linewidths=1.5,
                   label='Extracted Strokes', zorder=10)

    ax2.set_xlabel('Frame', fontsize=12)
    ax2.set_ylabel('Predicted Class', fontsize=12)
    ax2.set_title(f'Predicted Class Over Time (DIFF={DIFF})', fontsize=14)
    ax2.set_yticks(range(len(CLASSES)))
    ax2.set_yticklabels(CLASSES)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, total_frame)

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "prediction_timeline.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()

    print(f"\n予測の時系列プロットを保存: {plot_path}")


def save_analysis_report(frame_predictions, results_log, change_points,
                        extraction_points, ground_truth, predicted_sequence,
                        stroke_points, output_dir, DIFF, OFFSET):
    """分析レポートをテキストファイルに保存"""
    report_path = os.path.join(output_dir, "analysis_report.txt")

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("動画分析レポート\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"パラメータ: DIFF={DIFF}, OFFSET={OFFSET}\n")
        f.write(f"総フレーム数: {len(frame_predictions)}\n\n")

        f.write("正解ラベル: " + ", ".join([STROKE_REVERSE_MAPPING[s] for s in ground_truth]) + "\n")
        f.write("予測ラベル: " + ", ".join([STROKE_REVERSE_MAPPING[s] for s in predicted_sequence]) + "\n")
        f.write(f"一致: {'✓' if predicted_sequence == ground_truth else '✗'}\n\n")

        # 正解フレーム番号を追加
        if stroke_points:
            f.write("正解フレーム番号: " + ", ".join([str(sp) for sp in stroke_points]) + "\n")
            if len(stroke_points) == len(ground_truth):
                f.write("正解ラベルとフレーム番号の対応:\n")
                for i, (gt, sp) in enumerate(zip(ground_truth, stroke_points), 1):
                    gt_abbr = STROKE_REVERSE_MAPPING[gt]
                    f.write(f"  {i}. {gt_abbr} - フレーム {sp}\n")
            f.write("\n")

        f.write("=" * 80 + "\n")
        f.write("各クラスの予測統計\n")
        f.write("=" * 80 + "\n\n")

        for cls in CLASSES:
            cls_predictions = [p for p in frame_predictions if p['predicted_class'] == cls]
            count = len(cls_predictions)
            percentage = (count / len(frame_predictions)) * 100 if frame_predictions else 0
            avg_conf = np.mean([p['confidence'] for p in cls_predictions]) if cls_predictions else 0

            f.write(f"{cls}:\n")
            f.write(f"  予測回数: {count} ({percentage:.1f}%)\n")
            f.write(f"  平均信頼度: {avg_conf:.3f}\n\n")

        f.write("=" * 80 + "\n")
        f.write("クラス変化点の詳細\n")
        f.write("=" * 80 + "\n\n")

        # 抽出されたフレーム番号のセットを作成
        extracted_frames = {point['frame'] for point in extraction_points}

        for i in range(len(change_points) - 1):
            cp = change_points[i]
            duration = change_points[i + 1]["start_frame"] - cp["start_frame"]
            cls = cp['class']
            start_frame = cp['start_frame']

            # このセグメントが抽出されたかチェック
            # OFFSETを考慮して、start_frame + OFFSET が extracted_frames に含まれるか確認
            is_extracted = (start_frame + OFFSET) in extracted_frames

            f.write(f"{i+1}. フレーム {start_frame}: {cls}\n")
            f.write(f"   継続時間: {duration}フレーム ({duration/30:.2f}秒)\n")
            f.write(f"   DIFFフィルタ: {'通過' if duration >= DIFF else f'除外 ({duration} < {DIFF})'}\n")
            f.write(f"   抽出: {'○' if is_extracted else '×'}\n\n")

        f.write("=" * 80 + "\n")
        f.write("最終的な検出ストローク\n")
        f.write("=" * 80 + "\n\n")

        for i, point in enumerate(extraction_points):
            f.write(f"{i+1}. フレーム {point['frame']}: {point['stroke']} (信頼度: {point['confidence']:.3f})\n")

    print(f"\n分析レポートを保存: {report_path}")


def main():
    """
    メイン関数

    分析する動画とDIFFパラメータを指定して実行
    """
    # ==================== 設定 ====================
    # 分析する動画ID（1-24から選択）
    VIDEO_ID = "9"  # BT → 空（DIFF=20で失敗）

    # DIFFパラメータ
    DIFF = 17
    OFFSET = 10

    # 可視化動画を作成するか（処理時間がかかるので注意）
    CREATE_VISUALIZATION = True

    # ==================== パス設定 ====================
    video_dir = r"C:\Users\haruy\TableTennis\videos\videos for evalution\haruya\videos"
    data_dir = r"C:\Users\haruy\TableTennis\videos\videos for evalution\haruya\data"
    frame_dir = r"C:\Users\haruy\TableTennis\videos\videos for evalution\haruya\frame"

    video_path = os.path.join(video_dir, f"{VIDEO_ID}.mp4")
    ground_truth_path = os.path.join(data_dir, f"{VIDEO_ID}.txt")
    stroke_points_path = os.path.join(frame_dir, f"{VIDEO_ID}.txt")
    output_dir = os.path.join("algorithm", "alysis", f"video_{VIDEO_ID}_DIFF{DIFF}")

    # ==================== 分析実行 ====================
    analyze_video_detailed(
        video_path=video_path,
        ground_truth_path=ground_truth_path,
        output_dir=output_dir,
        DIFF=DIFF,
        OFFSET=OFFSET,
        create_visualization=CREATE_VISUALIZATION,
        stroke_points_path=stroke_points_path
    )

def main2():
    """
    メイン関数

    分析する動画とDIFFパラメータを指定して実行
    """
    # ==================== 設定 ====================
    # 分析する動画ID（1-24から選択）
    VIDEO_ID = "9"  # BT → 空（DIFF=20で失敗）

    # DIFFパラメータ
    DIFF = 13
    OFFSET = 10

    # 可視化動画を作成するか（処理時間がかかるので注意）
    CREATE_VISUALIZATION = True

    # ==================== パス設定 ====================
    video_dir = r"C:\Users\haruy\TableTennis\videos\videos for evalution\haruya\videos"
    data_dir = r"C:\Users\haruy\TableTennis\videos\videos for evalution\haruya\data"
    frame_dir = r"C:\Users\haruy\TableTennis\videos\videos for evalution\haruya\frame"

    video_path =[os.path.join(video_dir, f"{i}.mp4") for i in range(9,25)] 
    ground_truth_path = os.path.join(data_dir, f"{VIDEO_ID}.txt")
    stroke_points_path = os.path.join(frame_dir, f"{VIDEO_ID}.txt")
    output_dir = os.path.join("algorithm", "analysis", f"video_{VIDEO_ID}_DIFF{DIFF}")

    # ==================== 分析実行 ====================
    for i in range(1,25):
        analyze_video_detailed(
            video_path=os.path.join(video_dir, f"{i}.mp4"),
            ground_truth_path=os.path.join(data_dir, f"{i}.txt"),
            output_dir=os.path.join("algorithm", "analysis", f"video_{i}_DIFF{DIFF}"),
            DIFF=DIFF,
            OFFSET=OFFSET,
            create_visualization=CREATE_VISUALIZATION,
            stroke_points_path=os.path.join(frame_dir, f"{i}.txt")
        )


if __name__ == "__main__":
    main2()
