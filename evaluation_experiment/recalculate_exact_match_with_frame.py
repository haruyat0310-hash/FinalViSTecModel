"""
exact_match_with_frameを再計算するスクリプト
improved_edit_distance == 0 の場合のみTrueに修正
"""

import pandas as pd
from pathlib import Path

RESULTS_DIR = Path("evaluation_experiment/results")
CSV_FILES = [
    "ryoma_evaluation_with_frame.csv",
    "tomoya_evaluation_with_frame.csv",
    "tatuya_evaluation_with_frame.csv",
    "overall_evaluation_with_frame.csv"
]

def recalculate_exact_match_with_frame(csv_path: Path):
    """exact_match_with_frameを再計算"""
    df = pd.read_csv(csv_path)

    print(f"Processing {csv_path.name}...")
    print(f"  Before: exact_match_with_frame=True count = {df['exact_match_with_frame'].sum()}")

    # improved_edit_distance == 0 の場合のみTrue
    df['exact_match_with_frame'] = (df['improved_edit_distance'] == 0)

    print(f"  After:  exact_match_with_frame=True count = {df['exact_match_with_frame'].sum()}")
    print()

    # 保存
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')

def main():
    print("=" * 80)
    print("Recalculating exact_match_with_frame")
    print("=" * 80)
    print()

    for csv_file in CSV_FILES:
        csv_path = RESULTS_DIR / csv_file
        if csv_path.exists():
            recalculate_exact_match_with_frame(csv_path)
        else:
            print(f"Warning: {csv_path} not found")

    print("=" * 80)
    print("Done!")
    print("=" * 80)

if __name__ == "__main__":
    main()
