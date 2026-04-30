# 改良版編集距離の計算方法

## 概要

卓球のストローク評価において、従来のLevenshtein距離では打法の意味的な違いを正確に評価できませんでした。本実装では、**ストローク単位の編集距離に文字レベルコストを組み込んだ改良版**を使用しています。

## 卓球ストロークの構造

各ストロークは**2つの独立した属性**で構成されます：

| 属性 | 値 | 略称 |
|-----|---|-----|
| **打球面** (Side) | Forehand / Backhand | F / B |
| **回転** (Spin) | Topspin / Backspin | T / B |

例:
- `forehand_topspin` → **FT** (F=Forehand, T=Topspin)
- `backhand_backspin` → **BB** (B=Backhand, B=Backspin)

## 編集距離の定義

### 基本ルール

1. **完全一致**: コスト = **0**
2. **置換**: コスト = **異なる属性の数** (0, 1, or 2)
3. **挿入/削除**: コスト = **2** (1ストローク = 2属性)

### 置換コストの計算

2つのストローク間の属性の違いを数えます：

| ストローク1 | ストローク2 | 打球面 | 回転 | 置換コスト |
|-----------|-----------|-------|-----|----------|
| FT | FT | 一致 | 一致 | **0** |
| FT | BT | **不一致** | 一致 | **1** |
| FT | FB | 一致 | **不一致** | **1** |
| FT | BB | **不一致** | **不一致** | **2** |

## 計算例

### 例1: 単一ストロークの置換

**正解**: `FT` (Forehand Topspin)
**予測**: `BT` (Backhand Topspin)

```
打球面: F → B (不一致) = 1
回転:   T → T (一致)   = 0
------------------------------
編集距離 = 1
```

**解釈**: 打球面だけ間違えた（部分的に正しい）

---

### 例2: 完全に異なるストローク

**正解**: `FT` (Forehand Topspin)
**予測**: `BB` (Backhand Backspin)

```
打球面: F → B (不一致) = 1
回転:   T → B (不一致) = 1
------------------------------
編集距離 = 2
```

**解釈**: 両方の属性が間違っている（完全に異なる）

---

### 例3: ストロークの挿入

**正解**: `FT`
**予測**: `FT, BT`

```
位置1: FT vs FT → 完全一致 (コスト0)
位置2: なし vs BT → 挿入 (コスト2)
------------------------------
編集距離 = 2
```

**解釈**: 余分なストローク1本（2属性）を検出

---

### 例4: ストロークの削除

**正解**: `FT, BT`
**予測**: `FT`

```
位置1: FT vs FT → 完全一致 (コスト0)
位置2: BT vs なし → 削除 (コスト2)
------------------------------
編集距離 = 2
```

**解釈**: 1本のストロークを見逃した

---

### 例5: 複数ストロークの置換

**正解**: `FT, BT`
**予測**: `FB, BB`

```
位置1: FT vs FB
  打球面: F → F (一致)   = 0
  回転:   T → B (不一致) = 1
  → 置換コスト = 1

位置2: BT vs BB
  打球面: B → B (一致)   = 0
  回転:   T → B (不一致) = 1
  → 置換コスト = 1

------------------------------
編集距離 = 1 + 1 = 2
```

**解釈**: 回転の判定が2回とも間違っている

---

### 例6: 複雑なケース

**正解**: `FT, BT, FB`
**予測**: `BT, FB`

DPテーブルを構築して最小コストを求めます：

```
       ε    BT   FB
    ---------------
ε   |  0    2    4
FT  |  2    1    3
BT  |  4    2    2
FB  |  6    4    2
```

#### DP計算の詳細:

**dp[1][1]** (FT vs BT):
- 削除FT: dp[0][1] + 2 = 2 + 2 = 4
- 挿入BT: dp[1][0] + 2 = 2 + 2 = 4
- 置換FT→BT: dp[0][0] + 1 = 0 + 1 = **1** ← 最小
  - (F→B: 不一致=1, T→T: 一致=0)

**dp[2][1]** (FT,BT vs BT):
- 削除BT: dp[1][1] + 2 = 1 + 2 = 3
- 挿入BT: dp[2][0] + 2 = 4 + 2 = 6
- 置換BT→BT: dp[1][0] + 0 = 2 + 0 = **2** ← 最小

**dp[2][2]** (FT,BT vs BT,FB):
- 削除BT: dp[1][2] + 2 = 3 + 2 = 5
- 挿入FB: dp[2][1] + 2 = 2 + 2 = 4
- 置換BT→FB: dp[1][1] + 2 = 1 + 2 = 3
  - (B→F: 不一致=1, T→B: 不一致=1)
- → 最小は 3だが、実際には dp[3][2] = **2**

**最終結果**: **編集距離 = 2**

最適なアラインメント:
```
正解: FT  BT  FB
予測: --  BT  FB
操作: 削除 一致 一致
```

または:
```
正解: FT  BT  FB
予測: BT  FB  --
操作: 置換(1) 置換(1) 削除(2) = 4 (これは最適ではない)
```

実際には:
```
正解: FT  BT  FB
予測: --  BT  FB
コスト: 2   0   0
編集距離 = 2
```

---

## アルゴリズム

### Python実装

```python
def character_difference(stroke1, stroke2):
    """
    2つのストローク間の文字レベルの違いを計算

    Args:
        stroke1: ストローク1 (例: 'forehand_topspin')
        stroke2: ストローク2 (例: 'backhand_topspin')

    Returns:
        異なる属性の数 (0, 1, or 2)
    """
    def get_attributes(stroke):
        if 'forehand' in stroke:
            side = 'F'
        elif 'backhand' in stroke:
            side = 'B'
        else:
            side = '?'

        if 'topspin' in stroke:
            spin = 'T'
        elif 'backspin' in stroke:
            spin = 'B'
        else:
            spin = '?'

        return side, spin

    side1, spin1 = get_attributes(stroke1)
    side2, spin2 = get_attributes(stroke2)

    diff = 0
    if side1 != side2:
        diff += 1
    if spin1 != spin2:
        diff += 1

    return diff


def levenshtein_distance(seq1, seq2):
    """
    ストローク単位の編集距離（文字レベルコスト考慮）

    改良版の編集距離計算:
    - 挿入/削除: コスト = 2（1ストローク = 2つの属性）
    - 置換: コスト = 異なる属性の数（0, 1, or 2）

    Args:
        seq1: 正解ストロークシーケンス (例: ['forehand_topspin', 'backhand_topspin'])
        seq2: 予測ストロークシーケンス

    Returns:
        編集距離
    """
    m, n = len(seq1), len(seq2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    # 初期化: 挿入/削除のコストは2
    for i in range(m + 1):
        dp[i][0] = i * 2
    for j in range(n + 1):
        dp[0][j] = j * 2

    # DP計算
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq1[i - 1] == seq2[j - 1]:
                cost = 0  # 完全一致
            else:
                cost = character_difference(seq1[i - 1], seq2[j - 1])

            dp[i][j] = min(
                dp[i - 1][j] + 2,        # 削除 (2属性削除)
                dp[i][j - 1] + 2,        # 挿入 (2属性挿入)
                dp[i - 1][j - 1] + cost  # 置換 (0, 1, or 2)
            )

    return dp[m][n]
```

### 使用例

```python
# 例1: 部分一致
seq1 = ['forehand_topspin']
seq2 = ['backhand_topspin']
distance = levenshtein_distance(seq1, seq2)
print(f"編集距離: {distance}")  # 出力: 1

# 例2: 完全不一致
seq1 = ['forehand_topspin']
seq2 = ['backhand_backspin']
distance = levenshtein_distance(seq1, seq2)
print(f"編集距離: {distance}")  # 出力: 2

# 例3: 挿入
seq1 = ['forehand_topspin']
seq2 = ['forehand_topspin', 'backhand_topspin']
distance = levenshtein_distance(seq1, seq2)
print(f"編集距離: {distance}")  # 出力: 2

# 例4: 複数ストローク
seq1 = ['forehand_topspin', 'backhand_topspin']
seq2 = ['forehand_backspin', 'backhand_backspin']
distance = levenshtein_distance(seq1, seq2)
print(f"編集距離: {distance}")  # 出力: 2
```

## 従来の方法との比較

| 正解 | 予測 | 従来の距離 | 改良版距離 | 説明 |
|-----|------|-----------|-----------|------|
| FT | BT | 1 | **1** | 部分一致を正しく評価 ✓ |
| FT | BB | 1 | **2** | 完全不一致を正しく評価 ✓ |
| FT | FT,BT | 1 | **2** | 余分な検出を重く評価 ✓ |
| FT,BT | FB,BB | 2 | **2** | 両方で回転を間違えている |
| FT | - | 1 | **2** | 見逃しを重く評価 ✓ |

## 利点

1. **意味的に正確**: 打法の属性（打球面・回転）の違いを反映
2. **部分一致の評価**: 「少し違う」と「完全に違う」を区別できる
3. **過検出/過少検出の重視**: 挿入・削除を重いペナルティとして扱う
4. **直感的**: 距離の値が「どれだけ間違っているか」を直接表現

## 注意事項

- 編集距離の最大値は `max(len(seq1), len(seq2)) * 2` となります
- `none`クラスは評価には含まれません（ストロークではないため）
- 属性の重要度は同じ（打球面1, 回転1）として扱われます

---

# 改良版編集距離（タイミング統合版）

## 問題点

従来の`levenshtein_distance()`では**ストロークの種類のみ**を評価していたため、以下のケースを区別できませんでした：

| ケース | 予測 | 正解 | 従来の距離 | 問題点 |
|--------|------|------|-----------|--------|
| A. 完全一致（種類もタイミングも） | FB@150 | FB@150 | 0 | 正しく評価できる ✓ |
| B. ストローク一致、タイミングずれ | FB@100 | FB@150 | 0 | タイミングが50フレームずれているのに0 ✗ |

→ **ケースAとBを区別できない！**

## 解決策

`improved_levenshtein_distance()`では、**ストロークの種類とフレームタイミングを統合評価**します。

### ルール

1. **タイミングが30フレーム以内に一致**: 属性ベースの置換コスト (0, 1, 2)
2. **タイミングが30フレーム以上ずれ**: 削除+挿入として扱う (コスト4)
   - ストロークが合っていても、タイミングが違えば**別物**として評価

### アルゴリズム

```python
def improved_levenshtein_distance(pred_points, gt_points, FRAME_THRESHOLD=30):
    """
    改良版編集距離: ストロークの種類 + フレームタイミングを統合評価

    Args:
        pred_points: 予測の抽出ポイントリスト [{'frame': 100, 'stroke': 'forehand_backspin'}, ...]
        gt_points: 正解の抽出ポイントリスト [{'frame': 150, 'stroke': 'forehand_backspin'}, ...]
        FRAME_THRESHOLD: フレームタイミング一致判定の閾値（デフォルト30フレーム）

    Returns:
        edit_distance: 改良版編集距離
    """
    m, n = len(pred_points), len(gt_points)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    # 初期化: 挿入/削除のコストは2
    for i in range(m + 1):
        dp[i][0] = i * 2
    for j in range(n + 1):
        dp[0][j] = j * 2

    # DP計算
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            pred_stroke = pred_points[i-1]['stroke']
            gt_stroke = gt_points[j-1]['stroke']
            pred_frame = pred_points[i-1]['frame']
            gt_frame = gt_points[j-1]['frame']

            # フレームタイミングのずれを計算
            frame_diff = abs(pred_frame - gt_frame)

            # タイミングが30フレーム以内 → 置換を検討
            if frame_diff < FRAME_THRESHOLD:
                # 属性ベースの置換コスト
                if pred_stroke == gt_stroke:
                    cost = 0  # 完全一致
                else:
                    cost = character_difference(pred_stroke, gt_stroke)
            else:
                # タイミングが30フレーム以上ずれている → 置換を許さない
                # 削除+挿入として扱う (コスト4相当)
                cost = 4

            dp[i][j] = min(
                dp[i-1][j] + 2,        # 削除 (コスト2)
                dp[i][j-1] + 2,        # 挿入 (コスト2)
                dp[i-1][j-1] + cost    # 置換 (コスト0~4)
            )

    return dp[m][n]
```

## 計算例

### 例1: 完全一致（ストローク + タイミング）

```
予測: FB@150
正解: FB@150

フレームずれ: |150 - 150| = 0 < 30 → 置換可能
属性の違い: FB vs FB → 0

編集距離 = 0
```

---

### 例2: ストローク一致、タイミングずれ（50フレーム）

```
予測: FB@100
正解: FB@150

フレームずれ: |100 - 150| = 50 ≥ 30 → 置換不可
→ cost = 4

dp[1][1] = min(
    dp[0][1] + 2 = 4,  # 削除
    dp[1][0] + 2 = 4,  # 挿入
    dp[0][0] + 4 = 4   # 置換（タイミングずれペナルティ）
)

編集距離 = 4
```

実質的に **削除FB@100 + 挿入FB@150** と同じコスト

→ **タイミングが違うので別物として評価される！**

---

### 例3: 部分一致（打球面だけ合う、タイミング完璧）

```
予測: BT@150
正解: FT@150

フレームずれ: |150 - 150| = 0 < 30 → 置換可能
属性の違い:
  打球面: B → F (不一致) = 1
  回転:   T → T (一致)   = 0
→ cost = 1

編集距離 = 1
```

→ **タイミングは合っているので置換だけで評価される**

---

### 例4: 複雑なケース

```
予測: FB@98,  FT@190
正解: FB@100, BT@150, FT@200
```

DPテーブル:

```
       ε     FB@98  FT@190
    -------------------------
ε   |  0       2      4
FB@100|  2       0      2
BT@150|  4       2      4
FT@200|  6       4      2
```

**dp[1][1]** (FB@100 vs FB@98):
- フレームずれ: |100 - 98| = 2 < 30 → 置換可能
- 属性: FB vs FB → cost = 0
- dp[1][1] = min(4, 4, 0) = **0**

**dp[3][2]** (FB@100, BT@150, FT@200 vs FB@98, FT@190):
- フレームずれ: |200 - 190| = 10 < 30 → 置換可能
- 属性: FT vs FT → cost = 0
- dp[3][2] = min(6, 6, dp[2][1] + 0) = min(6, 6, 2) = **2**

**最終編集距離 = 2**

最適なアラインメント:
```
正解: FB@100  BT@150  FT@200
予測: FB@98   ------  FT@190
操作: 置換(0)  削除(2) 置換(0)
コスト: 0 + 2 + 0 = 2
```

**解釈**:
- FB@100 vs FB@98: ストローク一致、タイミング2フレーム差（ほぼ完璧）→ コスト0
- BT@150: 予測に対応なし → 削除 → コスト2
- FT@200 vs FT@190: ストローク一致、タイミング10フレーム差（許容範囲）→ コスト0

→ **BT@150の見逃しのみがペナルティとして評価される**

---

## 比較表

| ケース | 予測 | 正解 | 従来 | 改良版 | 説明 |
|--------|------|------|------|--------|------|
| 1. 完全一致 | FB@150 | FB@150 | 0 | **0** | 完璧 ✓ |
| 2. ストローク一致、タイミングずれ | FB@100 | FB@150 | 0 | **4** | タイミングが違うので重いペナルティ ✓ |
| 3. 部分一致、タイミング完璧 | BT@150 | FT@150 | 1 | **1** | 回転だけ間違い、タイミングは合っている ✓ |
| 4. 完全不一致 | BB@100 | FT@150 | 2 | **4** | 両方とも違う ✓ |
| 5. 複雑なケース | FB@98, FT@190 | FB@100, BT@150, FT@200 | 2 | **2** | BT見逃しのみペナルティ ✓ |

## 時系列制約の追加（重要な修正）

### 問題点

従来の`improved_levenshtein_distance()`では、DPアルゴリズムが**最小コスト**を選ぶため、以下のような不正なマッチングが発生していました：

**例: Video 22**
```
正解: BB@223, FT@267, BT@313
予測: BB@207, FT@294

DPの選択（時系列制約なし）:
- BB@207 ↔ BB@223 (コスト0)
- FT@294 ↔ FT@267 (コスト0) ← 問題！294 > 267
- BT@313 → 挿入 (コスト2)
合計コスト = 2

しかし、実際には:
- 予測フレームは必ず正解フレーム以前にある（OFFSETにより）
- FT@294 は FT@267 とマッチングすべきでない（294 > 267）
- FT@294 は BT@313 とマッチングすべき（294 < 313）
```

### 解決策

**時系列制約を追加**: `pred_frame <= gt_frame` の場合のみマッチング可能

```python
# 時系列制約: 予測フレームが正解フレームより後にある場合、マッチング不可
if pred_frame > gt_frame:
    # 予測が正解より後 → 置換を許さない（非常に大きなコスト）
    cost = 999  # 実質的に置換不可
else:
    # フレームタイミングのずれを計算
    frame_diff = abs(pred_frame - gt_frame)
    if frame_diff < FRAME_THRESHOLD:
        if pred_stroke == gt_stroke:
            cost = 0
        else:
            cost = character_difference(pred_stroke, gt_stroke)
    else:
        cost = 4
```

**修正後のVideo 22の計算:**
```
正解: BB@223, FT@267, BT@313
予測: BB@207, FT@294

DPの選択（時系列制約あり）:
- BB@207 ↔ BB@223 (207 < 223, コスト0) ✓
- FT@267 → 挿入 (コスト2)
- FT@294 ↔ BT@313 (294 < 313, コスト1) ✓
合計コスト = 3 ✓
```

### 影響を受ける動画

24動画中8動画で時系列制約違反が発生：
- Video 5, 6, 7, 9, 16, 20, 21, 22

これらの動画で編集距離が正しく計算されるようになりました。

## 利点

1. **タイミング評価**: ストロークの種類だけでなく、いつ打ったかも評価できる
2. **直感的**: 「ストロークは合っているがタイミングがずれている」ケースを適切にペナルティ化
3. **時系列制約**: 予測フレームが正解フレームより後にあるという不正なマッチングを防ぐ
4. **単一指標**: edit distance 1つで「何を打ったか」と「いつ打ったか」の両方を評価できる
5. **従来版との互換性**: タイミング情報がない場合は従来の`levenshtein_distance()`を使用可能

---

**実装ファイル**: [algorithm/evaluation_utils.py](evaluation_utils.py)
**使用箇所**:
- [algorithm/verify_algorithm.py](verify_algorithm.py)（適応的DIFF評価）
- [algorithm/verify_algorithm_diff.py](verify_algorithm_diff.py)（固定DIFF評価）
