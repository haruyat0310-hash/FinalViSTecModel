# ViSTec - 卓球ストローク分類システム

[![GitHub](https://img.shields.io/badge/GitHub-FinalViSTecModel-181717?logo=github)](https://github.com/haruyat0310-hash/FinalViSTecModel)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Hruno%2FViSTec-yellow)](https://huggingface.co/Hruno/ViSTec)

## 概要

ViSTec（Video Modeling for Sports Technique Recognition and Tactical Analysis）は、卓球の動画からストローク技術を認識・分類するシステムです。

## システムの流れ

```
動画入力
  ↓
Segmentation Module でストロークポイントを検出
  ↓
検出されたポイントを中心に30フレーム分を抽出
  ↓
Classification Module でストローク技術を分類
  ↓
ストロークシーケンスを出力
```

## モジュール構成

### 1. Stroke Segmentation Module
- **目的**: ボールがラケットに当たったタイミング（ストロークポイント）を検出
- **モデル**: `seg/best_model_segmentation.pth`
- **トレーニングコード**: `seg/train13_2.py`
- **ピーク検出手法**: 適応的閾値中心アンサンブル（`seg/adaptive_centered_ensemble.py`）

### 2. Stroke Classification Module
- **目的**: 検出されたストロークの技術を分類
- **モデル**: `cls/best_model_classification.pth`
- **トレーニングコード**: `cls/train_cls.py`
- **分類クラス**:
  - backhand_backspin
  - backhand_topspin
  - forehand_backspin
  - forehand_topspin

## 処理の詳細

### 動画入力処理
- 入力動画は30フレーム以上の任意の長さ
- 奇数フレームの場合は最後のフレームを複製して偶数フレームにする
- 内部処理では2フレームごとにスライスして処理

### ストロークポイント検出
- Segmentation Moduleは各フレームのストローク確率を出力
- **適応的閾値中心アンサンブル**を使用してピークを検出:
  1. 適応的閾値で候補を検出（percentile=80, min_distance=10）
  2. scipy、勾配ベース、谷の深さの3手法で検証
  3. 2つ以上の手法でサポートされたピークを採用（tolerance=5フレーム）

### 30フレーム抽出
- 検出されたストロークポイントを中心に30フレーム分を抽出
  - **前14フレーム + ストロークポイント(1フレーム) + 後15フレーム = 30フレーム**
- **制約**: 動画の最初や最後で30フレーム確保できない場合はスキップ
  - 最初と最後にはストロークがないと仮定

### ストローク分類
- 抽出した30フレームをClassification Moduleに入力
- 4クラスの確率を出力し、最も高い確率のクラスを採用

### 出力
- 出力フォルダ `results/` を作成
- 動画ファイル名と同じ名前のテキストファイルに結果を保存
  - 例: `test_play2.mp4` → `results/test_play2.txt`
- 出力形式:
  ```
  Frame 45: forehand_backspin (0.95)
  Frame 89: backhand_topspin (0.87)
  Frame 132: forehand_topspin (0.92)

  Sequence: forehand_backspin → backhand_topspin → forehand_topspin
  ```

## 使用方法

### セットアップ

```bash
pip install -r requirements.txt
```

モデルファイルは [Hugging Face (Hruno/ViSTec)](https://huggingface.co/Hruno/ViSTec) からダウンロードして、以下の場所に配置してください。

```
ViSTec/
├── seg/
│   └── best_model_segmentation.pth
└── cls/
    └── best_model_classification.pth
```

```bash
# huggingface_hub を使ってダウンロードする場合
python3 -c "
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id='Hruno/ViSTec', filename='seg/best_model_segmentation.pth', local_dir='.')
hf_hub_download(repo_id='Hruno/ViSTec', filename='cls/best_model_classification.pth', local_dir='.')
"
```

### 実行

`main.py` の `Config` クラス内で動画パスを指定してから実行します。

```python
# main.py
class Config:
    VIDEO_PATH = "your_video.mp4"  # ここで動画パスを指定
```

```bash
python main.py
```

### 評価

`evaluate_with_frame.py` を使用して、正解データ付きの動画セットに対してシステム全体を評価できます。評価指標はEdit Distance（ストローク種類のみ / 種類+フレームタイミング）を使用します。

```bash
python evaluate_with_frame.py
```

評価用データは以下の構造で配置します（`Evaluation Video/` 参照）:

```
<person>/
├── videos/   # 入力動画 (.mp4)
├── data/     # 正解ストロークシーケンス (.txt)  例: BT FT BB
└── frame/    # 正解ストロークポイント (.txt)     例: フレーム番号
```

## フォルダ構成

```
ViSTec/
├── main.py                              # メインスクリプト（推論）
├── evaluate.py                          # 評価スクリプト（シーケンス精度）
├── evaluate_with_frame.py               # 評価スクリプト（フレームタイミング込み）
├── evaluate_search_parameter.py         # ピーク検出パラメータ探索
├── grid_search_peak_detection.py        # グリッドサーチ実装
├── analyze_predictions.py               # 予測結果の分析
├── verify_algorithm.py                  # アルゴリズム検証
├── requirements.txt
├── README.md
├── seg/
│   ├── train13_2.py                     # Segmentationモデルのトレーニングコード
│   ├── best_model_segmentation.pth      # 学習済みSegmentationモデル
│   └── adaptive_centered_ensemble.py    # ピーク検出実装
├── cls/
│   ├── train_cls.py                     # Classificationモデルのトレーニングコード
│   └── best_model_classification.pth    # 学習済みClassificationモデル
├── evaluation_experiment/               # 実験スクリプト・結果
│   ├── run_experiment.py
│   ├── results/                         # 実験結果CSV・サマリー
│   └── ...
└── results/                             # 推論出力フォルダ（自動作成）
```

## モデル詳細

### Segmentation Model
- **ベースモデル**: VideoMAE (MCG-NJU/videomae-base-finetuned-kinetics)
- **入力**: 2フレームスライス（30フレーム動画を15スライスに分割）
- **出力**: 各フレームのストローク確率（0-1）
- **ファインチューニング**: Encoderの最後4層
- **ヘッド**: 4段階の全結合層（768→512→256→128→2）

### Classification Model
- **ベースモデル**: VideoMAE (MCG-NJU/videomae-base-finetuned-kinetics)
- **入力**: 30フレーム（2フレームスライス×15）
- **出力**: 4クラスの確率分布
- **ファインチューニング**: Encoderの最後4層
- **ヘッド**: 4段階の全結合層（768→512→256→128→4）

## 実装のポイント

1. **動画読み込み**: decordを使用して効率的に読み込み
2. **フレーム調整**: 奇数フレームは偶数に調整
3. **ピーク検出**: 適応的閾値中心アンサンブルで高精度検出
4. **30フレーム抽出**: 前14 + 中心1 + 後15の合計30フレーム
5. **境界処理**: 最初・最後付近のストロークポイントはスキップ
6. **確率出力**: 各ストロークの分類確率も出力して精度を確認可能

## リポジトリ

| 場所 | URL | 内容 |
|------|-----|------|
| GitHub | https://github.com/haruyat0310-hash/FinalViSTecModel | コード・評価スクリプト・ドキュメント |
| Hugging Face | https://huggingface.co/Hruno/ViSTec | 学習済みモデル（seg / cls） |

## 参考論文

ViSTec: Video Modeling for Sports Technique Recognition and Tactical Analysis
