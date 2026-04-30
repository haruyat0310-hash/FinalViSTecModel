# ViSTec 本実験ドキュメント

## 概要
ViSTecモデルを使用した本実験の実施内容と結果をまとめたドキュメント

## 実験日時
- 実施日: 2025-11-24
- モデル: ViSTec (Segmentation + Classification)

## 評価対象データ

### データセット構造
```
Evaluation Video/
├── ryoma/      (42動画)
├── tomoya/     (23動画)
└── tatuya/     (36動画)
合計: 101動画
```

各人のデータ構造:
- `videos/`: 動画ファイル (.mp4)
- `data/`: ストロークシーケンス正解データ (.txt) - 略語形式 (BT, FT, BB, FB)
- `frame/`: ストロークポイント正解データ (.txt) - フレーム番号

## 使用モデル: ViSTec

### モデル構成
1. **Segmentation Model**: ストローク検出（VideoMAE-based）
2. **Classification Model**: ストローク分類（VideoMAE-based）

### 最適化パラメータ
```python
MIN_DISTANCE = 20
ADAPTIVE_THRESHOLD_PERCENTILE = 70
MIN_PROMINENCE = 0.2
SMOOTHING_WINDOW = 5
TOLERANCE = 3
FRAME_THRESHOLD = 30  # フレームタイミング一致判定の閾値（約1秒@30fps）
```

参考: `evaluate_search_parameter.py`, `MODEL_USAGE_GUIDE.md`

## 評価指標

### 1. Edit Distance (type only)
ストローク種類のみの編集距離
- 挿入・削除: コスト1
- 置換: character_difference関数でコスト計算（0-2）
  - 同じストローク: 0
  - 片方異なる（例: FT→FB）: 1
  - 両方異なる（例: FT→BB）: 2

### 2. Edit Distance (type + timing)
`improved_levenshtein_distance`を使用（ViSTecモデル用実装）
- フレームタイミングも考慮した統合的な編集距離
- FRAME_THRESHOLD=30フレーム以内でマッチング
- **時系列制約なし**: pred_frame > gt_frame も許容（両方ともインパクトポイント）
- コスト:
  - フレーム差 <= 30 かつ 型一致: コスト0
  - フレーム差 <= 30 かつ 型部分一致: コスト1-2
  - フレーム差 > 30: コスト4
  - 挿入/削除: コスト2

### 3. Exact Match Rate (Sequence only)
ストローク種類の完全一致率
- 予測シーケンスと正解シーケンスが完全に一致した動画の割合

### 4. Exact Match Rate (Sequence + Frame timing)
ストローク種類+フレームタイミングの完全一致率
- シーケンスが一致 AND すべてのストロークがFRAME_THRESHOLD=30フレーム以内
- 最も厳しい評価指標

### 5. Stroke-wise Metrics
各ストローク（BB, BT, FB, FT）ごとの性能評価
- **Recall**: 正解ストロークのうち正しく検出された割合
- **Precision**: 予測ストロークのうち正解にマッチした割合
- **F1-score**: RecallとPrecisionの調和平均

マッチング方法: improved_levenshtein_distanceのマッチング結果を使用（フレームタイミング考慮）

## 混同行列（Confusion Matrix）

### 目的
各ストロークが何と予測されたか、または検出されなかったかを分析

### 実装方針
**2種類の混同行列を作成:**

#### 1. フレームマッチングベース
- FRAME_THRESHOLD=30フレーム以内でマッチング
- 正解ストロークと予測ストロークをペアリング
- 検出漏れ（miss）も含める

#### 2. シーケンスマッチングベース
- improved_levenshtein_distanceのマッチング結果を使用
- より寛容なマッチング（フレームタイミング考慮）

### 出力形式
- **カウント版**: 各セルの実際の数値
- **正規化版**: 各行を100%で正規化（正解ストロークごとの割合）
- **ヒートマップ画像**: PNG形式で保存
- **CSV**: 数値データを保存

## 出力ファイル構造

```
evaluation_experiment/
├── EXPERIMENT_README.md                           # このファイル
├── run_experiment.py                              # 実験スクリプト
│
├── results/                                       # 評価結果CSV
│   ├── ryoma_evaluation_with_frame.csv
│   ├── tomoya_evaluation_with_frame.csv
│   ├── tatuya_evaluation_with_frame.csv
│   ├── overall_evaluation_with_frame.csv          # 全体結果
│   └── overall_summary.txt                        # サマリーレポート
│
├── confusion_matrices/                            # 混同行列
│   ├── frame_matching/                            # フレームマッチングベース
│   │   ├── confusion_matrix.csv
│   │   ├── confusion_matrix_normalized.csv
│   │   └── confusion_matrix.png
│   └── sequence_matching/                         # シーケンスマッチングベース
│       ├── confusion_matrix.csv
│       ├── confusion_matrix_normalized.csv
│       └── confusion_matrix.png
│
└── visualizations/                                # 可視化結果
    ├── ryoma/                                     # 各人ごと
    │   ├── 1_segmentation.png
    │   ├── 1_classification.png
    │   ├── 2_segmentation.png
    │   └── ...
    ├── tomoya/
    └── tatuya/
```

## CSVファイルフォーマット

### 個別評価CSV (`{person}_evaluation_with_frame.csv`)
```
video_id,ground_truth,predicted,gt_frames,pred_frames,pred_probs,edit_distance,improved_edit_distance,exact_match,exact_match_with_frame,gt_length,pred_length
1,BT,BT,99,83,0.4792,0,0,True,True,1,1
2,"BT,FT","BT,FT","174,222","130,238","0.4437,0.4908",0,4,True,False,2,2
```

## 実験実行方法

### 実行コマンド
```bash
cd evaluation_experiment
python run_experiment.py
```

### 処理フロー
1. 各人（ryoma, tomoya, tatuya）の動画を順次評価
2. 各動画ごとに:
   - Segmentation予測
   - ピーク検出
   - Classification実行
   - 評価指標計算
   - グラフ生成
3. 各人の結果をCSV出力
4. 全体評価を集計
5. 混同行列を作成（2種類）
6. サマリーレポート生成

### 所要時間見積もり
- 1動画あたり約30-60秒（GPU使用時）
- 101動画 × 60秒 ≈ **約100分（1時間40分）**

## 注意事項

1. **GPU推奨**: CUDA対応GPUを使用することで処理時間を大幅に短縮可能
2. **ディスク容量**: 可視化結果（101動画 × 2枚のグラフ）で約200MB程度必要
3. **メモリ**: 大規模動画の場合、メモリ不足に注意
4. **エラーハンドリング**: 処理に失敗した動画はスキップして続行

## 参考資料

- **MODEL_USAGE_GUIDE.md**: ViSTecモデルの詳細な使い方とパラメータ説明
- **evaluate_search_parameter.py**: 評価スクリプトの実装
- **analyze_predictions.py**: 可視化スクリプトの実装
- **analyze_stroke_confusion.py**: 混同行列分析の参考実装

## 実験結果（実行後に記入）

### 全体評価結果
```
[実行後に自動生成されるサマリーを記載]
```

### 各人の評価結果
- **ryoma** (42動画):
- **tomoya** (23動画):
- **tatuya** (36動画):

### 混同行列の考察
- **フレームマッチングベース**:
- **シーケンスマッチングベース**:

### 課題と今後の改善点
[実験結果を踏まえて記載]
