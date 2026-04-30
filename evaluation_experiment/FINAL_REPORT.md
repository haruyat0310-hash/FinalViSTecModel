# ViSTec 卓球ストローク検出システム 評価実験レポート

**実験日時**: 2025-11-25
**評価動画数**: 101動画（Player 3: 42, Player 4: 36, Player 5: 23）

---

## 1. モデルの動き

### 1.1 システム概要

ViSTecは、卓球のストロークを自動検出・分類する2段階パイプラインシステムです。

```
動画入力 (*.mp4)
    ↓
┌─────────────────────────────────────────────┐
│ Stage 1: Segmentation Model                │
│ - ストロークポイント検出                      │
│ - フレームごとの確率予測                      │
│ - VideoMAE-base (768次元)                   │
└─────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────┐
│ ピーク検出アルゴリズム                        │
│ - Savitzky-Golay フィルタでスムージング      │
│ - 適応的閾値によるピーク抽出                  │
│ - 3手法のアンサンブル検証                     │
└─────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────┐
│ 30フレーム抽出                               │
│ - 前14フレーム + 後15フレーム                │
│ - 各ストロークポイントを中心に抽出             │
└─────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────┐
│ Stage 2: Classification Model              │
│ - 4クラス分類 (BB/BT/FB/FT)                 │
│ - VideoMAE-base                            │
│ - 30フレーム入力                            │
└─────────────────────────────────────────────┘
    ↓
ストロークシーケンス出力
例: [BT, FT, BB] @ frames [120, 250, 380]
```

### 1.2 Segmentation Model

**アーキテクチャ**:
- ベースモデル: VideoMAE-base (`MCG-NJU/videomae-base-finetuned-kinetics`)
- 特徴次元: 768次元
- 入力: 動画全フレーム（2フレームずつスライス処理）
- 出力: 各フレームのストローク確率（Sigmoid後、0-1の値）

**処理フロー**:
1. 動画を224x224にリサイズ
2. フレーム数を偶数に調整（slice_size=2のため）
3. 2フレームずつVideoMAEで処理
4. パッチトークンの平均を取得（CLSトークンは使用しない）
5. 全結合層で各フレームの確率を予測
6. Sigmoidで0-1に正規化

### 1.3 ピーク検出アルゴリズム

**アルゴリズム**: Adaptive Centered Ensemble v2

**パラメータ**:
| パラメータ | 値 | 説明 |
|-----------|---|------|
| MIN_DISTANCE | 20 | ピーク間の最小距離（フレーム） |
| PERCENTILE | 70 | 適応的閾値のパーセンタイル |
| MIN_PROMINENCE | 0.2 | Scipyピーク検出の最小prominence |
| SMOOTHING_WINDOW | 5 | Savitzky-Golayフィルタのウィンドウサイズ |
| TOLERANCE | 3 | ピーク検証のtolerance（フレーム） |
| FRAME_THRESHOLD | 30 | フレームタイミング一致判定の閾値 |
| EDGE_MARGIN | 30 | 動画端からの除外マージン（フレーム） |

**処理手順**:
1. Savitzky-Golayフィルタ（window=5, order=2）でスムージング
2. Adaptive閾値（PERCENTILE=70）でピーク候補を抽出
3. Scipy（prominence=0.2）とGradient法でピークを検証
4. 2つ以上の手法で支持されたピークのみ採用
5. 動画の前後30フレームは除外

### 1.4 Classification Model

**アーキテクチャ**:
- ベースモデル: VideoMAE-base
- 入力: 30フレーム（前14 + 後15）
- 出力: 4クラス（BB, BT, FB, FT）のロジット

**ストローククラス**:
| 略称 | 完全名 | 説明 |
|------|--------|------|
| BB | backhand_backspin | バックハンド・バックスピン |
| BT | backhand_topspin | バックハンド・トップスピン |
| FB | forehand_backspin | フォアハンド・バックスピン |
| FT | forehand_topspin | フォアハンド・トップスピン |

**処理フロー**:
1. ストロークポイント周辺30フレームを抽出
2. 2フレームずつVideoMAEで処理（15スライス）
3. 各スライスの特徴を平均
4. 全結合層（768→512→256→128→4）で分類
5. Softmaxで確率化
6. 最大確率のクラスを予測

### 1.5 重要な実装詳細

**時系列制約なし**:
- 予測フレームと正解フレームは両方とも**インパクトポイント**を表す
- `pred_frame > gt_frame` でもマッチング可能（±30フレーム以内なら許容）
- これは、ストロークの開始点を予測する手法とは異なる点

**フレーム抽出の注意点**:
- 前14フレーム + 後15フレーム = 30フレーム
- 動画端（前後30フレーム）のストロークは抽出不可
- 範囲外の場合はそのストロークをスキップ

---

## 2. 評価実験の結果

### 2.1 実験設定

**データセット**:
- **Player 3** (ryoma): 42動画、正解ストローク92個
- **Player 4** (tatuya): 36動画、正解ストローク57個
- **Player 5** (tomoya): 23動画、正解ストローク41個
- **全体**: 101動画、正解ストローク190個

**評価環境**:
- GPU: CUDA対応GPU使用
- フレームワーク: PyTorch + Hugging Face Transformers
- 動画処理: decord
- 解像度: 224x224

### 2.2 全体結果（101動画）

**予測数のバランス**:
- 正解ストローク総数: **190個**
- 予測ストローク総数: **136個**
- 予測/正解比率: **0.72** （約28%の見逃し）

**主要評価指標**:
| 指標 | 値 |
|------|-----|
| Exact Match Rate (Sequence only) | **12.87%** (13/101) |
| Exact Match Rate (Sequence + Frame) | **7.92%** (8/101) |
| Average Edit Distance (type only) | **1.65** |
| Average Edit Distance (type + timing) | **4.01** |

**Frame Timing Metrics**:
| 指標 | 値 |
|------|-----|
| Recall | **46.68%** |
| Precision | **53.96%** |
| F1-score | **48.14%** |

**Stroke-wise Metrics（全体）**:
| ストローク | Recall | Precision | F1-score | GT数 | Pred数 | TP |
|-----------|--------|-----------|----------|------|--------|-----|
| BB | **14.29%** (6/42) | **15.79%** (6/38) | **15.00%** | 42 | 38 | 6 |
| BT | **35.59%** (21/59) | **24.71%** (21/85) | **29.17%** | 59 | 85 | 21 |
| FB | **0.00%** (0/17) | **0.00%** (0/0) | **0.00%** | 17 | 0 | 0 |
| FT | **8.33%** (6/72) | **46.15%** (6/13) | **14.12%** | 72 | 13 | 6 |

### 2.3 個人別結果

#### Player 3 (ryoma) - 42動画

**評価指標**:
| 指標 | 値 |
|------|-----|
| Exact Match Rate (Sequence only) | **7.14%** (3/42) |
| Exact Match Rate (Sequence + Frame) | **2.38%** (1/42) |
| Average Edit Distance (type only) | **1.93** |
| Average Edit Distance (type + timing) | **4.90** |

**Frame Timing Metrics**:
| 指標 | 値 |
|------|-----|
| Recall | **46.59%** |
| Precision | **50.00%** |
| F1-score | **46.26%** |

**予測バランス**:
- 正解ストローク総数: **92個**
- 予測ストローク総数: **68個**
- 予測/正解比率: **0.74**

**Stroke-wise Metrics**:
| ストローク | Recall | Precision | F1-score |
|-----------|--------|-----------|----------|
| BB | **26.67%** (4/15) | **12.90%** (4/31) | **17.39%** |
| BT | **23.33%** (7/30) | **21.88%** (7/32) | **22.58%** |
| FB | **0.00%** (0/4) | **0.00%** (0/0) | **0.00%** |
| FT | **9.30%** (4/43) | **80.00%** (4/5) | **16.67%** |

#### Player 4 (tatuya) - 36動画

**評価指標**:
| 指標 | 値 |
|------|-----|
| Exact Match Rate (Sequence only) | **19.44%** (7/36) |
| Exact Match Rate (Sequence + Frame) | **13.89%** (5/36) |
| Average Edit Distance (type only) | **1.39** |
| Average Edit Distance (type + timing) | **2.97** |

**Frame Timing Metrics**:
| 指標 | 値 |
|------|-----|
| Recall | **51.16%** |
| Precision | **59.72%** |
| F1-score | **53.77%** |

**予測バランス**:
- 正解ストローク総数: **57個**
- 予測ストローク総数: **40個**
- 予測/正解比率: **0.70**

**Stroke-wise Metrics**:
| ストローク | Recall | Precision | F1-score |
|-----------|--------|-----------|----------|
| BB | **5.00%** (1/20) | **50.00%** (1/2) | **9.09%** |
| BT | **52.94%** (9/17) | **29.03%** (9/31) | **37.50%** |
| FB | **0.00%** (0/6) | **0.00%** (0/0) | **0.00%** |
| FT | **14.29%** (2/14) | **28.57%** (2/7) | **19.05%** |

#### Player 5 (tomoya) - 23動画

**評価指標**:
| 指標 | 値 |
|------|-----|
| Exact Match Rate (Sequence only) | **13.04%** (3/23) |
| Exact Match Rate (Sequence + Frame) | **8.70%** (2/23) |
| Average Edit Distance (type only) | **1.57** |
| Average Edit Distance (type + timing) | **4.00** |

**Frame Timing Metrics**:
| 指標 | 値 |
|------|-----|
| Recall | **39.86%** |
| Precision | **52.17%** |
| F1-score | **42.75%** |

**予測バランス**:
- 正解ストローク総数: **41個**
- 予測ストローク総数: **28個**
- 予測/正解比率: **0.68**

**Stroke-wise Metrics**:
| ストローク | Recall | Precision | F1-score |
|-----------|--------|-----------|----------|
| BB | **14.29%** (1/7) | **20.00%** (1/5) | **16.67%** |
| BT | **41.67%** (5/12) | **22.73%** (5/22) | **29.41%** |
| FB | **0.00%** (0/7) | **0.00%** (0/0) | **0.00%** |
| FT | **0.00%** (0/15) | **0.00%** (0/1) | **0.00%** |

### 2.4 個人別パフォーマンス比較

| 人物 | 動画数 | Exact Match (Seq+Frame) | Avg Improved Dist | Frame F1 | 予測/正解比率 |
|------|--------|------------------------|-------------------|----------|-------------|
| **Player 4** (tatuya) | 36 | **13.89%** (最良) | **2.97** (最良) | **53.77%** (最良) | 0.70 |
| **Player 5** (tomoya) | 23 | 8.70% | 4.00 | 42.75% | 0.68 (最悪) |
| **Player 3** (ryoma) | 42 | 2.38% (最悪) | 4.90 (最悪) | 46.26% | 0.74 (最良) |

**結論**: Player 4 (tatuya) が最も高精度、Player 3 (ryoma) が最も低精度

---

## 3. 評価指標の詳細

### 3.1 評価指標の定義

#### 3.1.1 Exact Match Rate (Sequence only)

**定義**: ストローク種類のシーケンスが完全に一致した動画の割合

**計算方法**:
```python
exact_match = (predicted_sequence == gt_sequence)
```

**例**:
- 正解: `[BT, FT]`
- 予測: `[BT, FT]` → **True** (一致)
- 予測: `[BT, BB]` → **False** (不一致)

**全体結果**: **12.87%** (13/101)

#### 3.1.2 Exact Match Rate (Sequence + Frame)

**定義**: ストローク種類とフレームタイミングの両方が完全に一致した動画の割合

**計算方法**:
```python
exact_match_with_frame = (improved_edit_distance == 0)
```

**条件**:
- シーケンスが一致
- 全てのストロークのフレーム差が30フレーム以内
- 時系列制約なし（pred_frame > gt_frame も許容）

**全体結果**: **7.92%** (8/101)

#### 3.1.3 Edit Distance (type only)

**定義**: ストローク種類のみの編集距離（Levenshtein距離の改良版）

**コスト**:
- 完全一致: **0**
- 置換（片方の属性が異なる）: **1** （例: FT → BT）
- 置換（両方の属性が異なる）: **2** （例: FT → BB）
- 挿入/削除: **2**

**例**:
- 正解: `[BT, FT]`
- 予測: `[BT, BB]`
- 計算: BT一致(0) + FT→BB置換(2) = **2**

**全体結果**: 平均 **1.65**

#### 3.1.4 Edit Distance (type + timing) - Improved Edit Distance

**定義**: ストローク種類とフレームタイミングを統合した編集距離

**コスト**:
- フレーム差 ≤ 30 かつ 型一致: **0**
- フレーム差 ≤ 30 かつ 型部分一致: **1-2**
- フレーム差 > 30: **4** (削除+挿入相当)
- 挿入/削除: **2**
- **時系列制約なし** (pred_frame > gt_frame も許容)

**例**:
- 正解: `BT @ frame 100`
- 予測: `BT @ frame 120`
- フレーム差: 20 ≤ 30、型一致 → コスト **0**

**全体結果**: 平均 **4.01**

#### 3.1.5 Frame Timing Metrics

**Recall**: 正解ストロークのうち、30フレーム以内に予測があるものの割合
```python
recall = matched_gt_count / total_gt_count
```

**Precision**: 予測ストロークのうち、30フレーム以内に正解があるものの割合
```python
precision = matched_pred_count / total_pred_count
```

**F1-score**: RecallとPrecisionの調和平均
```python
f1 = 2 * recall * precision / (recall + precision)
```

**全体結果**:
- Recall: **46.68%**
- Precision: **53.96%**
- F1-score: **48.14%**

#### 3.1.6 Stroke-wise Metrics

**定義**: 各ストローク種類ごとのRecall/Precision/F1

**マッチング方法**: Improved Edit Distanceのマッチング結果を使用
- フレーム差 ≤ 30 かつ 型一致 → True Positive (TP)
- その他 → False Positive (FP) / False Negative (FN)

**計算**:
```python
Recall = TP / (TP + FN)
Precision = TP / (TP + FP)
F1 = 2 * Recall * Precision / (Recall + Precision)
```

### 3.2 混同行列（Confusion Matrix）

**目的**: 正解ストロークがどのように予測されたか（または見逃されたか）を分析

**マッチング方法**: フレーム差30以内の最近傍マッチング

**行列構造**:
- 行: 正解ストローク（BB, BT, FB, FT）
- 列: 予測ストローク（BB, BT, FB, FT, miss）
- miss: 検出されなかった正解ストローク

**全体混同行列（正規化版、%）**:

| GT \ Pred | BB | BT | FB | FT | miss |
|-----------|----|----|----|----|------|
| **BB** | 11.9% | 19.0% | 0.0% | 0.0% | **69.0%** |
| **BT** | 11.9% | 28.8% | 0.0% | 3.4% | **55.9%** |
| **FB** | 0.0% | 11.8% | 0.0% | 0.0% | **88.2%** |
| **FT** | 12.5% | 25.0% | 0.0% | 8.3% | **54.2%** |

**主要発見**:
1. **高い見逃し率**: 全ストロークで50-88%が見逃される
2. **FB完全失敗**: FBは0個も正しく検出されず、88.2%が見逃し
3. **BTへの過剰分類**: 全てのストロークがBTと誤分類される傾向
4. **バックハンド間の混同**: BB ⇔ BT の誤分類が多い

### 3.3 評価指標値の一覧

#### 全体（101動画）

| 指標カテゴリ | 指標名 | 値 |
|-------------|--------|-----|
| **Exact Match** | Sequence only | 12.87% (13/101) |
| | Sequence + Frame | 7.92% (8/101) |
| **Edit Distance** | Type only | 1.65 |
| | Type + Timing | 4.01 |
| **Frame Timing** | Recall | 46.68% |
| | Precision | 53.96% |
| | F1-score | 48.14% |
| **Stroke-wise (BB)** | Recall | 14.29% (6/42) |
| | Precision | 15.79% (6/38) |
| | F1-score | 15.00% |
| **Stroke-wise (BT)** | Recall | 35.59% (21/59) |
| | Precision | 24.71% (21/85) |
| | F1-score | 29.17% |
| **Stroke-wise (FB)** | Recall | 0.00% (0/17) |
| | Precision | 0.00% (0/0) |
| | F1-score | 0.00% |
| **Stroke-wise (FT)** | Recall | 8.33% (6/72) |
| | Precision | 46.15% (6/13) |
| | F1-score | 14.12% |
| **予測バランス** | GT総数 | 190個 |
| | Pred総数 | 136個 |
| | Pred/GT比率 | 0.72 |

#### Player 3 (ryoma) - 42動画

| 指標カテゴリ | 指標名 | 値 |
|-------------|--------|-----|
| **Exact Match** | Sequence only | 7.14% (3/42) |
| | Sequence + Frame | 2.38% (1/42) |
| **Edit Distance** | Type only | 1.93 |
| | Type + Timing | 4.90 |
| **Frame Timing** | Recall | 46.59% |
| | Precision | 50.00% |
| | F1-score | 46.26% |
| **Stroke-wise (BB)** | F1-score | 17.39% |
| **Stroke-wise (BT)** | F1-score | 22.58% |
| **Stroke-wise (FB)** | F1-score | 0.00% |
| **Stroke-wise (FT)** | F1-score | 16.67% |
| **予測バランス** | Pred/GT比率 | 0.74 |

#### Player 4 (tatuya) - 36動画

| 指標カテゴリ | 指標名 | 値 |
|-------------|--------|-----|
| **Exact Match** | Sequence only | 19.44% (7/36) |
| | Sequence + Frame | 13.89% (5/36) |
| **Edit Distance** | Type only | 1.39 |
| | Type + Timing | 2.97 |
| **Frame Timing** | Recall | 51.16% |
| | Precision | 59.72% |
| | F1-score | 53.77% |
| **Stroke-wise (BB)** | F1-score | 9.09% |
| **Stroke-wise (BT)** | F1-score | 37.50% |
| **Stroke-wise (FB)** | F1-score | 0.00% |
| **Stroke-wise (FT)** | F1-score | 19.05% |
| **予測バランス** | Pred/GT比率 | 0.70 |

#### Player 5 (tomoya) - 23動画

| 指標カテゴリ | 指標名 | 値 |
|-------------|--------|-----|
| **Exact Match** | Sequence only | 13.04% (3/23) |
| | Sequence + Frame | 8.70% (2/23) |
| **Edit Distance** | Type only | 1.57 |
| | Type + Timing | 4.00 |
| **Frame Timing** | Recall | 39.86% |
| | Precision | 52.17% |
| | F1-score | 42.75% |
| **Stroke-wise (BB)** | F1-score | 16.67% |
| **Stroke-wise (BT)** | F1-score | 29.41% |
| **Stroke-wise (FB)** | F1-score | 0.00% |
| **Stroke-wise (FT)** | F1-score | 0.00% |
| **予測バランス** | Pred/GT比率 | 0.68 |

---

## 付録

### A. ファイル構成

```
evaluation_experiment/
├── run_experiment.py                          # メイン実験スクリプト
├── generate_confusion_matrices_normalized_only.py  # 混同行列生成
├── add_frame_timing_metrics.py                # Frame Timing追加スクリプト
├── FINAL_REPORT.md                            # 本レポート
└── results/
    ├── overall_evaluation_with_frame.csv      # 全体評価結果
    ├── overall_summary.txt                    # 全体サマリー
    ├── player3_evaluation_with_frame.csv      # Player 3評価結果
    ├── player3_summary.txt                    # Player 3サマリー
    ├── player4_evaluation_with_frame.csv      # Player 4評価結果
    ├── player4_summary.txt                    # Player 4サマリー
    ├── player5_evaluation_with_frame.csv      # Player 5評価結果
    ├── player5_summary.txt                    # Player 5サマリー
    ├── confusion_matrices/
    │   ├── player3_confusion_matrix.png       # Player 3混同行列
    │   ├── player3_confusion_matrix.csv
    │   ├── player4_confusion_matrix.png       # Player 4混同行列
    │   ├── player4_confusion_matrix.csv
    │   ├── player5_confusion_matrix.png       # Player 5混同行列
    │   ├── player5_confusion_matrix.csv
    │   ├── overall_confusion_matrix.png       # 全体混同行列
    │   └── overall_confusion_matrix.csv
    └── visualizations/
        ├── player3/                           # Player 3可視化
        ├── player4/                           # Player 4可視化
        └── player5/                           # Player 5可視化
```

### B. パラメータ一覧

| パラメータ | 値 | 用途 |
|-----------|---|------|
| MIN_DISTANCE | 20 | ピーク間の最小距離 |
| PERCENTILE | 70 | 適応的閾値のパーセンタイル |
| MIN_PROMINENCE | 0.2 | Scipyピーク検出の最小prominence |
| SMOOTHING_WINDOW | 5 | Savitzky-Golayフィルタのウィンドウ |
| TOLERANCE | 3 | ピーク検証のtolerance |
| FRAME_THRESHOLD | 30 | フレームタイミング一致判定の閾値 |
| FRAMES_BEFORE | 14 | ストロークポイント前のフレーム数 |
| FRAMES_AFTER | 15 | ストロークポイント後のフレーム数 |
| EDGE_MARGIN | 30 | 動画端からの除外マージン |
| RESOLUTION | 224 | 入力画像の解像度 |
| FEATURE_DIM | 768 | VideoMAEの特徴次元 |

### C. 使用技術

- **Deep Learning**: PyTorch 2.x
- **Transformer**: Hugging Face Transformers (VideoMAE)
- **Video処理**: decord
- **信号処理**: scipy (Savitzky-Golay, find_peaks)
- **データ分析**: pandas, numpy
- **可視化**: matplotlib, seaborn

---

**レポート作成日**: 2025-11-25
**作成者**: Claude (Anthropic)
**バージョン**: 1.0
