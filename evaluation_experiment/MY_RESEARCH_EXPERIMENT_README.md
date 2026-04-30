# 評価実験ドキュメント

## 概要

`algorithm`フォルダで確立したアルゴリズムを使用して、3人の評価データ（ryoma, tatuya, tomoya）に対する本実験を実行します。

---

## データ構成

### データの場所
```
C:\Users\haruy\TableTennis\videos\videos for evalution\
├── ryoma\
│   ├── videos\  (動画ファイル .mp4)
│   ├── data\    (正解ストロークシーケンス .txt)
│   └── frame\   (正解フレーム番号 .txt)
├── tatuya\
│   ├── videos\
│   ├── data\
│   └── frame\
└── tomoya\
    ├── videos\
    ├── data\
    └── frame\
```

### データフォーマット

**data/*.txt**: 正解ストロークシーケンス
```
forehand_topspin
backhand_backspin
...
```

**frame/*.txt**: 正解フレーム番号（各ストロークの打球点）
```
150
267
...
```

**videos/*.mp4**: 評価用動画ファイル

---

## アルゴリズム

### 使用モデル
- **YOLO**: `C:\Users\haruy\TableTennisResearch\basic\model\sideview.pt`
- **LSTM**: `C:\Users\haruy\TableTennisResearch\LSTMmodel2\NEWLSTM_AGAIN_cross_validation_results42\fold_4\best_model.h5`

### パラメータ
| パラメータ | 値 | 説明 |
|-----------|---|------|
| **LSTM_INPUT_TYPE** | 66 | LSTM入力特徴量の次元数 |
| **DIFF** | 13 → 1 | セグメント最小長（適応的に低下） |
| **OFFSET** | 10 | 抽出ポイントのオフセット |
| **FRAME_THRESHOLD** | 30 | タイミング一致判定の閾値（フレーム） |

### アルゴリズムフロー

1. **前処理**
   - YOLO で人物検出
   - MediaPipe で骨格検出
   - Kalman Filter でノイズ除去
   - LSTM でフレームごとのストローク分類

2. **抽出（Extraction）**
   - クラス変更点（change_points）を検出
   - **適応的DIFF低下**: DIFF=13から開始し、抽出されるまでDIFF=1まで下げる
   - DIFFフィルタ: セグメント長がDIFF以上のストロークのみ抽出
   - OFFSET=10: フレーム `start + 10` を抽出ポイントとする
   - 連続ストロークフィルタ: 間に'none'がない連続ストロークを除外

3. **評価（Evaluation）**
   - Improved Edit Distance（ストローク種類 + タイミング統合評価）
   - Stroke-wise Metrics（30フレーム以内 + ストローク種類一致）
   - Frame Timing Metrics（Recall, Precision, F1）

詳細は [`algorithm/algorithm.md`](../algorithm/algorithm.md) を参照。

---

## 評価指標

### 1. Improved Edit Distance（メイン指標）

ストロークの種類とフレームタイミングを統合評価する編集距離。

#### ルール
- **挿入/削除**: コスト = 2
- **置換（タイミング30フレーム以内）**:
  - 完全一致: コスト = 0
  - 属性1つ違い: コスト = 1（例: FT → BT）
  - 属性2つ違い: コスト = 2（例: FT → BB）
- **置換（タイミング30フレーム以上）**: コスト = 4（削除+挿入相当）
- **時系列制約**: `pred_frame > gt_frame` の場合、コスト = 999（マッチング不可）

#### 計算例
```
予測: FB@98,  FT@190
正解: FB@100, BT@150, FT@200

FB@98  ↔ FB@100  (タイミング2フレーム差, ストローク一致) → コスト0
BT@150 → 削除 → コスト2
FT@190 ↔ FT@200  (タイミング10フレーム差, ストローク一致) → コスト0

編集距離 = 2
```

詳細は [`algorithm/EDIT_DISTANCE_CALCULATION.md`](../algorithm/EDIT_DISTANCE_CALCULATION.md) を参照。

---

### 2. Stroke-wise Metrics（Sequence + Timing）

各ストローク種類ごとの評価。**30フレーム以内 + ストローク種類一致**でTrue Positive。

#### 計算方法
```python
def calculate_stroke_wise_metrics_with_timing(results, FRAME_THRESHOLD=30):
    """
    各ストローク種類について:
    - TP: 予測と正解が30フレーム以内かつストローク種類一致
    - FP: 予測が正解にマッチしない
    - FN: 正解が予測にマッチしない

    Recall = TP / (TP + FN)
    Precision = TP / (TP + FP)
    F1 = 2 * Recall * Precision / (Recall + Precision)
    """
```

#### 出力例
```
BB (backhand_backspin):
  Recall:    95.00% (19/20)
  Precision: 90.48% (19/21)
  F1-score:  92.68%
```

---

### 3. Frame Timing Metrics

フレームタイミングの精度評価。

#### 計算方法
- **Recall**: 正解ストロークのうち、30フレーム以内に予測があるものの割合
- **Precision**: 予測ストロークのうち、30フレーム以内に正解があるものの割合
- **F1**: Recall と Precision の調和平均

---

### 4. Exact Match Rate

シーケンスが完全一致した動画の割合。

- **Sequence Only**: ストローク種類のみ一致
- **Sequence + Timing**: ストローク種類一致 + Frame F1 = 100%

---

### 5. 混同行列（Confusion Matrix）

正解ストロークが何と予測されたか（または検出されなかったか）を示す。

#### 行列の構造
- **行**: 正解ストローク（BB, BT, FB, FT）
- **列**: 予測ストローク（BB, BT, FB, FT, miss）
- **miss**: 検出されなかった正解ストローク

#### 正規化
各行を100%で正規化（正解ストロークごとの予測割合）。

#### 例
```
        BB    BT    FB    FT   miss
BB    100.0   0.0   0.0   0.0   0.0
BT      9.1  45.5   9.1  18.2  18.2
FB     50.0   0.0  40.0   0.0  10.0
FT     12.5  12.5   0.0  12.5  62.5
```

- BB: 100%正しく予測
- BT: 45.5%正しく予測、18.2%見逃し
- FB: 40%正しく予測、50%がBBと誤分類
- FT: 12.5%正しく予測、62.5%見逃し

---

## 実験スクリプト

### 1. データ確認スクリプト

**ファイル**: `check_data.py`

#### 機能
- 各人（ryoma, tatuya, tomoya）のフォルダ存在確認
- data, frame, videos フォルダの存在確認
- 各フォルダ内のファイル数確認
- データ整合性チェック（data, frame, videos で揃っているか）

#### 実行方法
```bash
cd C:\Users\haruy\TableTennisResearch\Evaluation_experiment
python check_data.py
```

#### 出力例
```
============================================================
Checking data for: ryoma
============================================================
  ✓ Person directory exists: C:\Users\haruy\TableTennis\videos\videos for evalution\ryoma
  ✓ videos/ exists: 24 .mp4 files
  ✓ data/ exists: 24 .txt files
  ✓ frame/ exists: 24 .txt files

  Data consistency check:
    data/ files:   24
    frame/ files:  24
    videos/ files: 24
    Complete sets: 24
```

---

### 2. 実験メインスクリプト

**ファイル**: `run_experiment.py`

#### 機能
1. **各人ごとの評価**:
   - 動画ごとに予測実行
   - 評価指標計算
   - CSVファイル出力
   - 混同行列作成

2. **全体評価**:
   - 3人合計の評価指標
   - 全体の混同行列

3. **グラフ生成**:
   - 混同行列ヒートマップ（各人 + 全体 = 4枚）
   - Stroke-wise F1比較グラフ
   - Overall metrics比較グラフ

#### 実行方法
```bash
cd C:\Users\haruy\TableTennisResearch\Evaluation_experiment
python run_experiment.py
```

#### 処理フロー
```
1. モデルロード（YOLO, LSTM）
2. for each person in [ryoma, tatuya, tomoya]:
     a. 全動画を評価
     b. 評価結果サマリー表示
     c. CSVファイル保存
     d. 混同行列CSV保存
     e. 混同行列プロット保存
3. 全体評価（3人合計）
     a. 評価結果サマリー表示
     b. 混同行列CSV保存
     c. 混同行列プロット保存
4. 比較グラフ生成
     a. Stroke-wise F1比較
     b. Overall metrics比較
```

---

## 出力ファイル

### 出力ディレクトリ
```
Evaluation_experiment/
└── experiment_results/
    ├── ryoma_results.csv
    ├── ryoma_confusion_matrix.csv
    ├── ryoma_confusion_matrix.png
    ├── tatuya_results.csv
    ├── tatuya_confusion_matrix.csv
    ├── tatuya_confusion_matrix.png
    ├── tomoya_results.csv
    ├── tomoya_confusion_matrix.csv
    ├── tomoya_confusion_matrix.png
    ├── overall_confusion_matrix.csv
    ├── overall_confusion_matrix.png
    ├── stroke_wise_f1_comparison.png
    └── overall_metrics_comparison.png
```

---

### 1. 動画別結果CSV（各人）

**ファイル名**: `{person}_results.csv`

#### カラム
| カラム名 | 説明 |
|---------|------|
| video_id | 動画ID |
| ground_truth | 正解ストロークシーケンス（略称） |
| predicted | 予測ストロークシーケンス（略称） |
| used_diff | 実際に使用したDIFF値 |
| improved_edit_distance | 改良版編集距離（Seq+Timing） |
| exact_match | シーケンス完全一致（True/False） |
| frame_recall | フレームタイミングRecall (%) |
| frame_precision | フレームタイミングPrecision (%) |
| frame_f1 | フレームタイミングF1 (%) |
| exact_match_with_frame | シーケンス+タイミング完全一致（True/False） |
| gt_length | 正解ストローク数 |
| pred_length | 予測ストローク数 |

#### 例
```csv
video_id,ground_truth,predicted,used_diff,improved_edit_distance,exact_match,frame_recall,frame_precision,frame_f1,exact_match_with_frame,gt_length,pred_length
1,FB,BB,13,1,False,100.0,100.0,100.0,False,1,1
2,FB,FB,13,0,True,100.0,100.0,100.0,True,1,1
...
```

---

### 2. 混同行列CSV

**ファイル名**: `{person}_confusion_matrix.csv`, `overall_confusion_matrix.csv`

#### フォーマット
```csv
,BB,BT,FB,FT,miss
BB,6,0,0,0,0
BT,1,5,1,2,2
FB,5,0,4,0,1
FT,1,1,0,1,5
```

- 行: 正解ストローク
- 列: 予測ストローク（miss = 検出されなかった）

---

### 3. 混同行列ヒートマップ

**ファイル名**: `{person}_confusion_matrix.png`, `overall_confusion_matrix.png`

#### 特徴
- 各行を100%で正規化（正解ストロークごとの予測割合）
- カラーマップ: RdYlGn_r（赤→黄→緑、逆順）
- アノテーション: 各セルにパーセンテージ表示
- サイズ: 10×8インチ、300 DPI

---

### 4. Stroke-wise F1比較グラフ

**ファイル名**: `stroke_wise_f1_comparison.png`

#### 特徴
- 各ストローク（BB, BT, FB, FT）のF1スコアを4人分（ryoma, tatuya, tomoya, ALL）比較
- バーグラフ（横軸: ストローク種類、縦軸: F1スコア %）
- 各人ごとに異なる色

---

### 5. Overall Metrics比較グラフ

**ファイル名**: `overall_metrics_comparison.png`

#### 特徴
- 3つのメトリクスを4人分比較:
  1. **Avg Edit Distance (Sequence + Timing)**
  2. **Exact Match Rate (Sequence + Timing) %**
  3. **Avg Frame Timing F1-score %**
- 3つのサブプロット（横並び）
- バーグラフ

---

## コンソール出力

### 各人の評価結果

```
================================================================================
Evaluating: RYOMA
Number of videos: 24
================================================================================

[1/24] Processing video 1...
  Ground truth: ['FB']
  Predicted:    ['BB']
  Used DIFF:    13
  Edit distance (Seq+Timing): 1
  Exact match: No
  Frame F1: 100.0%

...

================================================================================
SUMMARY: RYOMA
================================================================================

[DIFF Usage Statistics]
  DIFF=13: 20 videos (83.3%)
  DIFF=10: 3 videos (12.5%)
  DIFF=5: 1 videos (4.2%)

[Exact Match Rate (Sequence + Timing)]
  18/24 = 75.00%

[Average Edit Distance (Sequence + Timing)]
  1.25

[Average Frame Timing Metrics]
  Recall:    95.5%
  Precision: 92.3%
  F1-score:  93.8%

[Stroke-wise Metrics (Sequence + Timing)]

  BB (backhand_backspin):
    Recall:    95.00% (19/20)
    Precision: 90.48% (19/21)
    F1-score:  92.68%

  BT (backhand_topspin):
    Recall:    88.24% (15/17)
    Precision: 93.75% (15/16)
    F1-score:  90.91%

  FB (forehand_backspin):
    Recall:    92.31% (12/13)
    Precision: 85.71% (12/14)
    F1-score:  88.89%

  FT (forehand_topspin):
    Recall:    90.00% (18/20)
    Precision: 94.74% (18/19)
    F1-score:  92.31%

Results saved to: experiment_results/ryoma_results.csv
Confusion matrix saved to: experiment_results/ryoma_confusion_matrix.png
```

### 全体評価結果

```
================================================================================
OVERALL EVALUATION (ALL PERSONS)
================================================================================

[DIFF Usage Statistics]
  DIFF=13: 60 videos (83.3%)
  DIFF=10: 9 videos (12.5%)
  DIFF=5: 3 videos (4.2%)

[Exact Match Rate (Sequence + Timing)]
  54/72 = 75.00%

[Average Edit Distance (Sequence + Timing)]
  1.32

[Average Frame Timing Metrics]
  Recall:    94.8%
  Precision: 91.7%
  F1-score:  93.2%

[Stroke-wise Metrics (Sequence + Timing)]

  BB (backhand_backspin):
    Recall:    93.33% (56/60)
    Precision: 89.47% (56/63)
    F1-score:  91.36%

  BT (backhand_topspin):
    Recall:    86.67% (45/52)
    Precision: 92.31% (45/49)
    F1-score:  89.41%

  FB (forehand_backspin):
    Recall:    90.48% (38/42)
    Precision: 84.44% (38/45)
    F1-score:  87.36%

  FT (forehand_topspin):
    Recall:    88.89% (56/63)
    Precision: 93.33% (56/60)
    F1-score:  91.06%

Overall confusion matrix saved to: experiment_results/overall_confusion_matrix.png

Generating comparison plots...
Stroke-wise F1 comparison saved to: experiment_results/stroke_wise_f1_comparison.png
Overall metrics comparison saved to: experiment_results/overall_metrics_comparison.png

================================================================================
All results saved to: experiment_results/
================================================================================
```

---

## トラブルシューティング

### エラー: "PermissionError: [Errno 13] Permission denied"

**原因**: CSVファイルやPNGファイルが別のプログラム（Excel、画像ビューアなど）で開かれている。

**解決策**: ファイルを閉じてから再実行。

---

### エラー: "FileNotFoundError: [Errno 2] No such file or directory"

**原因**: データディレクトリまたはモデルファイルのパスが間違っている。

**解決策**:
1. `check_data.py` を実行してデータの存在を確認
2. モデルファイルのパスを確認:
   - YOLO: `C:\Users\haruy\TableTennisResearch\basic\model\sideview.pt`
   - LSTM: `C:\Users\haruy\TableTennisResearch\LSTMmodel2\NEWLSTM_AGAIN_cross_validation_results42\fold_4\best_model.h5`

---

### 抽出失敗（DIFF=1でも抽出されない）

**原因**: 動画に有効なストロークセグメントがない、またはLSTM予測が全て'none'。

**対処**: 評価は続行され、編集距離は全削除コスト（`len(ground_truth) * 2`）として計算される。

---

## 参考資料

- **アルゴリズム詳細**: [`algorithm/algorithm.md`](../algorithm/algorithm.md)
- **編集距離計算**: [`algorithm/EDIT_DISTANCE_CALCULATION.md`](../algorithm/EDIT_DISTANCE_CALCULATION.md)
- **変更履歴**: [`algorithm/Changes_algorithm.md`](../algorithm/Changes_algorithm.md)
- **評価ユーティリティ**: [`algorithm/evaluation_utils.py`](../algorithm/evaluation_utils.py)
- **アルゴリズム検証**: [`algorithm/verify_algorithm.py`](../algorithm/verify_algorithm.py)
- **混同行列分析**: [`algorithm/analyze_stroke_confusion.py`](../algorithm/analyze_stroke_confusion.py)

---

## 実験実施手順

### 1. データ確認
```bash
cd C:\Users\haruy\TableTennisResearch\Evaluation_experiment
python check_data.py
```

### 2. 実験実行
```bash
python run_experiment.py
```

### 3. 結果確認
```
experiment_results/
├── ryoma_results.csv           # 各人の動画別結果
├── tatuya_results.csv
├── tomoya_results.csv
├── ryoma_confusion_matrix.png  # 混同行列ヒートマップ
├── tatuya_confusion_matrix.png
├── tomoya_confusion_matrix.png
├── overall_confusion_matrix.png
├── stroke_wise_f1_comparison.png    # 比較グラフ
└── overall_metrics_comparison.png
```

---

## 変更履歴

- 2025-11-24: 初版作成（ryoma, tatuya, tomoya評価実験）
