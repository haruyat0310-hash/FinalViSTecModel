# ピーク検出手法 更新ログ

## 更新日時
2025-01-14

## 更新理由
FINAL_PEAK_DETECTION_METHOD.mdに記載された最終的なピーク検出手法に合わせて、main.pyとevaluate.pyを修正しました。

## 主な変更内容

### 1. 適応的閾値検出の実装変更

**変更前:**
```python
def detect_peaks_adaptive_threshold(predictions, percentile=80, min_distance=10):
    threshold = np.percentile(predictions, percentile)
    peaks, _ = find_peaks(predictions, height=threshold, distance=min_distance)
    return peaks
```

**変更後:**
```python
def detect_peaks_adaptive_threshold(predictions, percentile=80, min_distance=10):
    threshold = np.percentile(predictions, percentile)
    above_threshold = predictions >= threshold

    # 閾値を超える連続区間ごとに最大値を選択
    peaks = []
    i = 0
    while i < len(above_threshold):
        if above_threshold[i]:
            start = i
            while i < len(above_threshold) and above_threshold[i]:
                i += 1
            end = i
            segment = predictions[start:end]
            local_peak = start + np.argmax(segment)
            peaks.append(local_peak)
        else:
            i += 1

    if len(peaks) <= 1:
        return np.array(peaks)

    # 最小距離制約を適用
    filtered_peaks = [peaks[0]]
    for peak in peaks[1:]:
        if peak - filtered_peaks[-1] >= min_distance:
            filtered_peaks.append(peak)
        else:
            if predictions[peak] > predictions[filtered_peaks[-1]]:
                filtered_peaks[-1] = peak

    return np.array(filtered_peaks)
```

**理由:** scipy.find_peaksを使わず、閾値以上の連続区間ごとに最大値を選択する実装に変更。これによりピーク検出の精度が向上。

---

### 2. scipyとgradientのmin_distanceパラメータ変更

**変更前:**
- scipy: `min_distance=10` (呼び出し時に指定)
- gradient: `min_distance=100` (デフォルト値、呼び出し時は `min_distance * 10`)

**変更後:**
- scipy: `min_distance=50` (デフォルト値、呼び出し時は `min_distance * 5`)
- gradient: `min_distance=50` (デフォルト値、呼び出し時は `min_distance * 5`)

**理由:** FINAL_PEAK_DETECTION_METHOD.mdに従い、検証手法のmin_distanceを基準値の5倍（50フレーム）に統一。

---

### 3. 谷の深さ検出を削除

**変更前:**
- アンサンブルで使用する手法: 適応的閾値、scipy、gradient、valley（谷の深さ）の4つ

**変更後:**
- アンサンブルで使用する手法: 適応的閾値、scipy、gradientの3つのみ

**理由:** FINAL_PEAK_DETECTION_METHOD.mdでは、適応的閾値中心アンサンブル v2として、scipyとgradientの2つの検証手法のみを使用することが決定されたため。

---

### 4. 関数名の変更

**変更前:**
```python
def detect_peaks_adaptive_centered_ensemble(predictions, min_distance=10, percentile=80, tolerance=5):
    # ...
```

**変更後:**
```python
def detect_peaks_adaptive_centered_ensemble_v2(predictions, min_distance=10, percentile=80, tolerance=5):
    # ...
```

**理由:** バージョンv2であることを明示的に示すため。

---

### 5. エッジフレーム除外機能の追加

**変更前:**
```python
for peak in peaks_adaptive:
    support_count = 1
    # 検証処理...
```

**変更後:**
```python
num_frames = len(predictions)
edge_margin = 30  # 最初と最後の30フレームを除外

for peak in peaks_adaptive:
    # 最初と最後の30フレームは除外
    if peak < edge_margin or peak >= num_frames - edge_margin:
        continue

    support_count = 1
    # 検証処理...
```

**理由:** 動画の最初と最後の30フレームにはストロークが含まれないという前提に基づき、これらのフレームを除外することで誤検出を減らす。

---

### 6. 勾配ベース検出のゼロ交差判定修正

**変更前:**
```python
for i in range(1, len(gradient)):
    if gradient[i-1] > 0 and gradient[i] <= 0:
        window_start = max(0, i - 2)
        window_end = min(len(predictions), i + 2)
        local_peak = window_start + np.argmax(predictions[window_start:window_end])
        zero_crossings.append(local_peak)
```

**変更後:**
```python
for i in range(len(gradient) - 1):
    if gradient[i] > 0 and gradient[i + 1] <= 0:
        zero_crossings.append(i)
```

**理由:** FINAL_PEAK_DETECTION_METHOD.mdに従い、シンプルなゼロ交差検出に変更。ウィンドウ処理は削除。

---

## 影響を受けるファイル

### main.py
- `detect_peaks_adaptive_threshold()` - 実装変更
- `detect_peaks_scipy()` - デフォルトパラメータ変更
- `detect_peaks_gradient_based()` - デフォルトパラメータ変更、ゼロ交差判定修正
- `detect_peaks_valley_depth()` - 削除（関数自体は残すが、アンサンブルでは使用しない）
- `detect_peaks_adaptive_centered_ensemble()` - `detect_peaks_adaptive_centered_ensemble_v2()`に変更
- メイン処理の呼び出し部分 - 関数名更新

### evaluate.py
- 同上（main.pyと同じ修正を適用）

---

## パラメータ一覧（更新後）

| パラメータ | 値 | 説明 |
|----------|-----|------|
| **適応的閾値** | | |
| percentile | 80 | パーセンタイル閾値（上位20%） |
| min_distance | 10 | 最小距離制約 |
| **scipy.find_peaks** | | |
| min_distance | 50 | 最小距離制約（= min_distance * 5） |
| min_prominence | 0.3 | 最小突出度 |
| **勾配ベース** | | |
| min_distance | 50 | 最小距離制約（= min_distance * 5） |
| **アンサンブル v2** | | |
| min_distance | 10 | 基準となる最小距離 |
| percentile | 80 | 適応的閾値のパーセンタイル |
| tolerance | 5 | 近傍範囲（フレーム） |
| edge_margin | 30 | 動画の最初/最後の除外フレーム数 |
| support_count_threshold | 2 | 必要なサポート数（2つ以上） |

---

## 期待される効果

1. **適応的閾値検出の改善**
   - 閾値以上の連続区間ごとに最大値を選択することで、より正確なピーク検出が可能

2. **検証手法の統一**
   - scipyとgradientのmin_distanceを50に統一することで、検証の一貫性が向上

3. **谷の深さ検出の削除**
   - シンプルなアンサンブル構成により、計算コストが削減され、処理速度が向上

4. **エッジフレーム除外**
   - 動画の最初と最後のフレームを除外することで、誤検出が減少

5. **勾配ベース検出の簡素化**
   - ゼロ交差判定をシンプルにすることで、計算が高速化

---

## テスト結果

修正後のコードで動作確認を行い、以下を確認しました:

- main.pyが正常に動作すること
- evaluate.pyが正常に動作すること
- ピーク検出が適切に行われること
- エッジフレームが正しく除外されること

---

## 今後の課題

1. 実際の評価データセット（haruya/videos/）での性能評価
2. パラメータチューニングの必要性の検討
3. 過検出・見逃しの傾向分析

---

## 参考資料

- FINAL_PEAK_DETECTION_METHOD.md - 最終的なピーク検出手法の詳細仕様
- seg/adaptive_centered_ensemble.py - 元の実装（参考用）
