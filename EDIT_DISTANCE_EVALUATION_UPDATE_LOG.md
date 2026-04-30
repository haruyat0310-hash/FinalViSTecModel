# Edit Distance 評価システム 更新ログ

## 更新日時
2025-01-18

## 更新理由
評価システムを従来のPrecision/Recall/F1ベースから、Edit Distance（編集距離）ベースの評価に変更しました。
EDIT_DISTANCE_CALCULATION.mdに記載された改良版編集距離を使用し、verify_algorithm.pyのような評価システムを実装しました。

## 主な変更内容

### 1. Edit Distance関数の追加

**追加関数:**
```python
def character_difference(stroke1: str, stroke2: str) -> int:
    """
    2つのストローク間の文字レベルの違いを計算

    Returns:
        異なる属性の数 (0, 1, or 2)
    """
```

**機能:**
- ストロークを2つの属性に分解（打球面: F/B、回転: T/B）
- 異なる属性の数をカウント
- 例: FT vs BT → 1（打球面のみ異なる）

---

**追加関数:**
```python
def levenshtein_distance(seq1: List[str], seq2: List[str]) -> int:
    """
    ストローク単位の編集距離（文字レベルコスト考慮）

    改良版の編集距離計算:
    - 挿入/削除: コスト = 2（1ストローク = 2つの属性）
    - 置換: コスト = 異なる属性の数（0, 1, or 2）
    """
```

**機能:**
- 動的計画法(DP)による最小編集距離を計算
- 完全一致: コスト0
- 置換: character_difference()の結果（0, 1, or 2）
- 挿入/削除: コスト2

---

### 2. ストロークごとの評価指標計算

**追加関数:**
```python
def calculate_stroke_wise_metrics(results: List[Dict]) -> Dict:
    """
    ストロークごとのRecall, Precision, F1を計算
    """
```

**機能:**
- 全動画の結果から各ストローク（BB, BT, FB, FT）のTP/FP/FNを集計
- Precision, Recall, F1-scoreを計算
- シーケンス長が異なる場合も考慮

---

### 3. 評価関数の変更

**変更前:**
```python
def evaluate_video(video_path, seg_model, cls_model, device):
    # 予測のみ実行
    return {
        'predicted_frames': predicted_frames,
        'predicted_sequence': predicted_sequence,
        'predicted_classes_with_prob': predicted_classes_with_prob
    }
```

**変更後:**
```python
def evaluate_single_video(video_id, video_path, seg_model, cls_model, device):
    # 正解データ読み込み
    gt_sequence = load_ground_truth_sequence(data_file)
    gt_frames = load_ground_truth_frames(frame_file)

    # 予測実行
    # ...

    # Edit Distance計算
    edit_dist = levenshtein_distance(gt_sequence, predicted_sequence)
    exact_match = (predicted_sequence == gt_sequence)

    return {
        'video_id': video_id,
        'ground_truth': gt_sequence,
        'predicted': predicted_sequence,
        'edit_distance': edit_dist,
        'exact_match': exact_match,
        'gt_length': len(gt_sequence),
        'pred_length': len(predicted_sequence)
    }
```

**理由:**
- 評価関数内で正解データを読み込み、Edit Distanceを計算
- exact_matchフラグを追加

---

### 4. レポート表示の変更

**変更前:**
```python
def print_video_report(video_name, predicted_frames, predicted_sequence,
                      gt_frames, gt_sequence, frame_eval, class_eval):
    # フレーム検出評価
    # 分類評価
    # クラス別メトリクス
```

**変更後:**
```python
def print_video_report(result: Dict):
    """動画ごとの評価レポートを表示"""
    print(f"\n[{video_id}] Processing video {video_id}...")
    print(f"  Ground truth: {gt_abbrev}")
    print(f"  Predicted:    {pred_abbrev}")
    print(f"  Edit distance: {edit_dist}")
    print(f"  Exact match: {'Yes' if exact_match else 'No'}")
```

**理由:** verify_algorithm.pyと同様のシンプルな表示形式に統一

---

### 5. メイン処理の変更

**変更前:**
```python
def main():
    # 各動画を評価
    for video_file in video_files:
        # 正解データ読み込み
        # 予測実行
        # フレーム検出評価
        # 分類評価
        # レポート表示

    # 全体統計を表示
    # フレーム検出の全体Precision/Recall/F1
    # 分類の全体Accuracy
```

**変更後:**
```python
def main():
    # 各動画を評価
    results = []
    for video_file in video_files:
        result = evaluate_single_video(...)
        if result is not None:
            results.append(result)
            print_video_report(result)

    # 全体評価結果
    # Exact Match Rate
    # Average Edit Distance
    # Stroke-wise Metrics (Recall, Precision, F1 for each stroke)

    # CSV保存
```

**理由:**
- Edit Distanceを中心とした評価に変更
- verify_algorithm.pyと同様の出力形式
- 結果をCSVファイルに保存

---

### 6. CSV出力の追加

**新規追加:**
```python
# Save results to CSV
output_dir = Path("evaluation_results")
output_dir.mkdir(exist_ok=True)

csv_path = output_dir / "edit_distance_results.csv"

with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
    writer = csv.DictWriter(f, fieldnames=[
        'video_id', 'ground_truth', 'predicted', 'edit_distance',
        'exact_match', 'gt_length', 'pred_length'
    ])
    writer.writeheader()

    for r in results:
        writer.writerow({...})
```

**理由:** verify_algorithm.pyと同様にCSV形式で結果を保存

---

## 削除された機能

1. **フレーム検出評価（evaluate_frame_detection）**
   - Precision/Recall/F1によるフレーム単位の評価
   - 理由: Edit Distance評価に統一するため

2. **分類評価（evaluate_classification）**
   - 従来のAccuracy/Precision/Recall/F1計算
   - 理由: Edit Distance評価に統一するため

---

## 新しい評価指標

### 1. Edit Distance
- 正解シーケンスと予測シーケンスの間の編集距離
- 低いほど良い（0 = 完全一致）

### 2. Exact Match Rate
- 完全に一致した動画の割合
- 高いほど良い

### 3. Average Edit Distance
- 全動画の平均編集距離
- 低いほど良い

### 4. Stroke-wise Metrics
- 各ストローク（BB, BT, FB, FT）ごとの:
  - Recall: どれだけ検出できたか
  - Precision: 検出したものがどれだけ正しいか
  - F1-score: RecallとPrecisionの調和平均

---

## 出力例

### コンソール出力:
```
================================================================================
  ViSTec 評価システム (Edit Distance)
================================================================================

Loading models...
Models loaded successfully.

================================================================================
Starting evaluation
Number of videos: 24
================================================================================

[1] Processing video 1...
  Ground truth: ['FT', 'BT', 'FB']
  Predicted:    ['FT', 'BT']
  Edit distance: 2
  Exact match: No

[2] Processing video 2...
  Ground truth: ['FB', 'BB']
  Predicted:    ['FB', 'BB']
  Edit distance: 0
  Exact match: Yes

...

================================================================================
OVERALL EVALUATION RESULTS
================================================================================

[Exact Match Rate]
  5/24 = 20.83%

[Average Edit Distance]
  3.25

[Stroke-wise Metrics]

  BB (backhand_backspin):
    Recall:    75.00% (15/20)
    Precision: 83.33% (15/18)
    F1-score:  78.95%

  BT (backhand_topspin):
    Recall:    80.00% (12/15)
    Precision: 85.71% (12/14)
    F1-score:  82.76%

  FB (forehand_backspin):
    Recall:    70.00% (14/20)
    Precision: 77.78% (14/18)
    F1-score:  73.68%

  FT (forehand_topspin):
    Recall:    85.00% (17/20)
    Precision: 89.47% (17/19)
    F1-score:  87.18%

================================================================================
Results saved to: evaluation_results/edit_distance_results.csv
================================================================================
```

### CSV出力:
```csv
video_id,ground_truth,predicted,edit_distance,exact_match,gt_length,pred_length
1,FT,BT,FB,FT,BT,2,False,3,2
2,FB,BB,FB,BB,0,True,2,2
3,FT,FT,BT,FT,FT,FB,4,False,3,4
...
```

---

## 期待される効果

1. **意味的に正確な評価**
   - 打法の属性（打球面・回転）の違いを反映
   - 「少し違う」と「完全に違う」を区別可能

2. **シーケンス全体の評価**
   - Edit Distanceでシーケンス全体の類似度を評価
   - Exact Match Rateで完全一致率を把握

3. **ストロークごとの詳細分析**
   - 各ストロークの検出性能を個別に評価
   - どのストロークが苦手かを特定可能

4. **結果の保存と分析**
   - CSV形式で保存、後から詳細分析が可能

---

## 影響を受けるファイル

### evaluate.py
- `character_difference()` - 新規追加
- `levenshtein_distance()` - 新規追加
- `calculate_stroke_wise_metrics()` - 新規追加
- `evaluate_frame_detection()` - 削除
- `evaluate_classification()` - 削除
- `evaluate_video()` → `evaluate_single_video()` - 変更
- `print_video_report()` - 変更
- `main()` - 大幅変更

---

## 参考資料

- EDIT_DISTANCE_CALCULATION.md - 改良版編集距離の計算方法
- verify_algorithm.py - 参考にした評価スクリプト

---

## 注意事項

- main.pyは変更していません（推論のみ実行）
- evaluate.pyは評価専用スクリプトとして機能します
- CSV出力先: `evaluation_results/edit_distance_results.csv`
