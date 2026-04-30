"""
グリッドサーチ結果の詳細分析

予測個数、F1スコア、MAEなどを総合的に分析
"""

import json
import pandas as pd

# 結果を読み込み
with open('grid_search_results.json', 'r') as f:
    results = json.load(f)

# DataFrameに変換
data = []
for result in results:
    row = {
        'min_distance': result['params']['min_distance'],
        'percentile': result['params']['percentile'],
        'min_prominence': result['params']['min_prominence'],
        'tolerance': result['params']['tolerance'],
        'smoothing_window': result['params']['smoothing_window'],
        'precision': result['avg_precision'],
        'recall': result['avg_recall'],
        'f1': result['avg_f1'],
        'mae': result['avg_mae'],
        'pred_gt_ratio': result.get('avg_pred_gt_ratio', None)  # 新しいフィールド
    }
    data.append(row)

df = pd.DataFrame(data)

print("=" * 80)
print("グリッドサーチ結果の詳細分析")
print("=" * 80)
print()

# 基本統計
print("【基本統計】")
print(df[['precision', 'recall', 'f1', 'mae']].describe())
print()

# 元のevaluate_with_frame.pyのパラメータ
original_params = {
    'min_distance': 10,
    'percentile': 80,
    'min_prominence': 0.3,
    'tolerance': 5,
    'smoothing_window': 5
}

print("=" * 80)
print("【元のパラメータ (evaluate_with_frame.py)】")
print("=" * 80)
print(f"min_distance: {original_params['min_distance']}")
print(f"percentile: {original_params['percentile']}")
print(f"min_prominence: {original_params['min_prominence']}")
print(f"tolerance: {original_params['tolerance']}")
print(f"smoothing_window: {original_params['smoothing_window']}")
print()

# 元のパラメータに最も近い結果を探す
original_result = df[
    (df['min_distance'] == original_params['min_distance']) &
    (df['percentile'] == original_params['percentile']) &
    (df['min_prominence'] == original_params['min_prominence']) &
    (df['tolerance'] == original_params['tolerance']) &
    (df['smoothing_window'] == original_params['smoothing_window'])
]

if len(original_result) > 0:
    print("【元のパラメータの結果】")
    print(f"Precision: {original_result['precision'].values[0]:.4f}")
    print(f"Recall: {original_result['recall'].values[0]:.4f}")
    print(f"F1: {original_result['f1'].values[0]:.4f}")
    print(f"MAE: {original_result['mae'].values[0]:.2f}")
    print()

    # ランキング
    f1_rank = (df['f1'] > original_result['f1'].values[0]).sum() + 1
    mae_rank = (df['mae'] < original_result['mae'].values[0]).sum() + 1
    print(f"F1スコアランキング: {f1_rank} / {len(df)}")
    print(f"MAEランキング: {mae_rank} / {len(df)}")
    print()

print("=" * 80)
print("【Top 10 - F1スコア順】")
print("=" * 80)
top_f1 = df.nlargest(10, 'f1')
for i, (idx, row) in enumerate(top_f1.iterrows(), 1):
    print(f"\n{i}. F1={row['f1']:.4f}, Precision={row['precision']:.4f}, Recall={row['recall']:.4f}, MAE={row['mae']:.2f}")
    print(f"   min_dist={row['min_distance']}, perc={row['percentile']}, prom={row['min_prominence']}, tol={row['tolerance']}, smooth={row['smoothing_window']}")

    # Precision/Recallから予測数と正解数の比率を推定
    if row['precision'] > 0 and row['recall'] > 0:
        # Precision = TP / (TP + FP) = TP / 予測数
        # Recall = TP / (TP + FN) = TP / 正解数
        # 予測数/正解数 = Recall / Precision
        ratio = row['recall'] / row['precision']
        print(f"   推定: 予測数/正解数 ≈ {ratio:.2f}倍")

print("\n" + "=" * 80)
print("【Top 10 - MAE順】")
print("=" * 80)
top_mae = df.nsmallest(10, 'mae')
for i, (idx, row) in enumerate(top_mae.iterrows(), 1):
    print(f"\n{i}. MAE={row['mae']:.2f}, F1={row['f1']:.4f}, Precision={row['precision']:.4f}, Recall={row['recall']:.4f}")
    print(f"   min_dist={row['min_distance']}, perc={row['percentile']}, prom={row['min_prominence']}, tol={row['tolerance']}, smooth={row['smoothing_window']}")

    if row['precision'] > 0 and row['recall'] > 0:
        ratio = row['recall'] / row['precision']
        print(f"   推定: 予測数/正解数 ≈ {ratio:.2f}倍")

print("\n" + "=" * 80)
print("【バランスの良いパラメータ（Precision ≥ 0.5, Recall ≥ 0.3）】")
print("=" * 80)
balanced = df[(df['precision'] >= 0.5) & (df['recall'] >= 0.3)].sort_values('f1', ascending=False)

if len(balanced) > 0:
    print(f"\n該当: {len(balanced)}件")
    for i, (idx, row) in enumerate(balanced.head(10).iterrows(), 1):
        print(f"\n{i}. F1={row['f1']:.4f}, Precision={row['precision']:.4f}, Recall={row['recall']:.4f}, MAE={row['mae']:.2f}")
        print(f"   min_dist={row['min_distance']}, perc={row['percentile']}, prom={row['min_prominence']}, tol={row['tolerance']}, smooth={row['smoothing_window']}")

        if row['precision'] > 0 and row['recall'] > 0:
            ratio = row['recall'] / row['precision']
            print(f"   推定: 予測数/正解数 ≈ {ratio:.2f}倍")
else:
    print("該当なし")

print("\n" + "=" * 80)
print("【予測数が適切なパラメータ（予測/正解比 0.8-1.2倍）】")
print("=" * 80)

# pred_gt_ratioフィールドを使用（既にグリッドサーチで計算済み）
# 比率が0.8-1.2の範囲内
good_ratio = df[(df['pred_gt_ratio'] >= 0.8) & (df['pred_gt_ratio'] <= 1.2)].sort_values('f1', ascending=False)

if len(good_ratio) > 0:
    print(f"\n該当: {len(good_ratio)}件")
    for i, (idx, row) in enumerate(good_ratio.head(10).iterrows(), 1):
        print(f"\n{i}. F1={row['f1']:.4f}, Precision={row['precision']:.4f}, Recall={row['recall']:.4f}, MAE={row['mae']:.2f}")
        print(f"   min_dist={row['min_distance']}, perc={row['percentile']}, prom={row['min_prominence']}, tol={row['tolerance']}, smooth={row['smoothing_window']}")
        print(f"   予測数/正解数 ≈ {row['pred_gt_ratio']:.2f}倍")
else:
    print("該当なし")

print("\n" + "=" * 80)
print("【推奨パラメータ（予測個数適切 & MAE最小）】")
print("=" * 80)

# 予測個数が適切（0.8-1.2倍）
good_count = df[(df['pred_gt_ratio'] >= 0.8) & (df['pred_gt_ratio'] <= 1.2)]

if len(good_count) > 0:
    print(f"\n予測個数が適切な範囲（0.8-1.2倍）のパラメータセット: {len(good_count)}件")

    # その中でMAE最小のトップ10
    best_by_mae = good_count.nsmallest(10, 'mae')

    for i, (idx, row) in enumerate(best_by_mae.iterrows(), 1):
        print(f"\n{i}. MAE={row['mae']:.2f}, F1={row['f1']:.4f}, Precision={row['precision']:.4f}, Recall={row['recall']:.4f}")
        print(f"   予測数/正解数 = {row['pred_gt_ratio']:.2f}倍")
        print(f"   min_dist={row['min_distance']}, perc={row['percentile']}, prom={row['min_prominence']}, tol={row['tolerance']}, smooth={row['smoothing_window']}")

    # ベストパラメータ（1位）を強調表示
    best = best_by_mae.iloc[0]
    print("\n" + "=" * 80)
    print("【最推奨パラメータ】")
    print("=" * 80)
    print(f"\nMAE: {best['mae']:.2f}")
    print(f"F1スコア: {best['f1']:.4f}")
    print(f"Precision: {best['precision']:.4f}")
    print(f"Recall: {best['recall']:.4f}")
    print(f"予測数/正解数: {best['pred_gt_ratio']:.2f}倍")
    print(f"\nパラメータ:")
    print(f"  MIN_DISTANCE = {int(best['min_distance'])}")
    print(f"  ADAPTIVE_THRESHOLD_PERCENTILE = {int(best['percentile'])}")
    print(f"  MIN_PROMINENCE = {best['min_prominence']}")
    print(f"  TOLERANCE = {int(best['tolerance'])}")
    print(f"  SMOOTHING_WINDOW = {int(best['smoothing_window'])}")
else:
    print("\n予測個数が適切な範囲（0.8-1.2倍）のパラメータセットが見つかりませんでした。")
    print("範囲を広げて再検索することをお勧めします。")

print("\n" + "=" * 80)
print("【分析結果のまとめ】")
print("=" * 80)
print(f"\n総パラメータセット数: {len(df)}")
print(f"F1スコアの範囲: {df['f1'].min():.4f} ~ {df['f1'].max():.4f}")
print(f"MAEの範囲: {df['mae'].min():.2f} ~ {df['mae'].max():.2f}")
print(f"Precisionの範囲: {df['precision'].min():.4f} ~ {df['precision'].max():.4f}")
print(f"Recallの範囲: {df['recall'].min():.4f} ~ {df['recall'].max():.4f}")
print()

# 予測数の問題を分析
print("【予測数の問題分析】")
high_recall_low_precision = df[(df['recall'] > 0.3) & (df['precision'] < 0.1)]
print(f"高Recall（>0.3）× 低Precision（<0.1）= 過検出: {len(high_recall_low_precision)}件")

low_recall_high_precision = df[(df['recall'] < 0.1) & (df['precision'] > 0.3)]
print(f"低Recall（<0.1）× 高Precision（>0.3）= 過少検出: {len(low_recall_high_precision)}件")

balanced_detection = df[(df['recall'] > 0.3) & (df['precision'] > 0.3)]
print(f"バランス良好（Recall>0.3 & Precision>0.3）: {len(balanced_detection)}件")
