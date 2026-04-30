"""
Frame Timing Metricsを含むサマリーレポートを再生成するスクリプト
"""
import pandas as pd
from pathlib import Path


def generate_person_summary(person: str):
    """個人別のサマリーレポートを生成"""
    csv_path = Path("results") / f"{person}_evaluation_with_frame.csv"
    summary_path = Path("results") / f"{person}_summary_with_frame_timing.txt"

    if not csv_path.exists():
        print(f"Warning: {csv_path} not found, skipping {person}...")
        return

    df = pd.read_csv(csv_path)

    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write(f"{person.upper()} 評価サマリーレポート (with Frame Timing Metrics)\n")
        f.write("=" * 80 + "\n")
        f.write(f"評価動画数: {len(df)}動画\n")
        f.write("\n")

        # 評価指標
        exact_matches = df['exact_match'].sum()
        exact_match_rate = exact_matches / len(df)

        exact_matches_with_frame = df['exact_match_with_frame'].sum()
        exact_match_with_frame_rate = exact_matches_with_frame / len(df)

        avg_edit_distance = df['edit_distance'].mean()
        avg_improved_edit_distance = df['improved_edit_distance'].mean()

        f.write("=" * 80 + "\n")
        f.write("評価指標\n")
        f.write("=" * 80 + "\n")
        f.write(f"Exact Match Rate (Sequence only): {exact_match_rate:.2%} ({exact_matches}/{len(df)})\n")
        f.write(f"Exact Match Rate (Sequence + Frame): {exact_match_with_frame_rate:.2%} ({exact_matches_with_frame}/{len(df)})\n")
        f.write(f"Average Edit Distance (type only): {avg_edit_distance:.2f}\n")
        f.write(f"Average Edit Distance (type + timing): {avg_improved_edit_distance:.2f}\n")
        f.write("\n")

        # Frame Timing Metricsの平均
        avg_frame_recall = df['frame_timing_recall'].astype(float).mean()
        avg_frame_precision = df['frame_timing_precision'].astype(float).mean()
        avg_frame_f1 = df['frame_timing_f1'].astype(float).mean()

        f.write("=" * 80 + "\n")
        f.write("Frame Timing Metrics (Average)\n")
        f.write("=" * 80 + "\n")
        f.write(f"Recall:    {avg_frame_recall:.2%}\n")
        f.write(f"Precision: {avg_frame_precision:.2%}\n")
        f.write(f"F1-score:  {avg_frame_f1:.2%}\n")
        f.write("\n")

        # 予測数のバランス
        total_gt = df['gt_length'].sum()
        total_pred = df['pred_length'].sum()

        f.write("=" * 80 + "\n")
        f.write("予測バランス\n")
        f.write("=" * 80 + "\n")
        f.write(f"Total GT strokes:    {total_gt}\n")
        f.write(f"Total Pred strokes:  {total_pred}\n")
        f.write(f"Pred/GT ratio:       {total_pred/total_gt:.2f}\n")
        f.write("\n")

    print(f"Summary for {person} saved to {summary_path}")


def generate_overall_summary():
    """全体のサマリーレポートを生成"""
    csv_path = Path("results") / "overall_evaluation_with_frame.csv"
    summary_path = Path("results") / "overall_summary_with_frame_timing.txt"

    if not csv_path.exists():
        print(f"Warning: {csv_path} not found, skipping overall summary...")
        return

    df = pd.read_csv(csv_path)

    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("ViSTec 本実験サマリーレポート (with Frame Timing Metrics)\n")
        f.write("=" * 80 + "\n")
        f.write(f"評価動画数: {len(df)}動画\n")

        # 各人の動画数
        for person in ['ryoma', 'tomoya', 'tatuya']:
            person_count = (df['person'] == person).sum()
            f.write(f"  - {person}: {person_count}動画\n")

        f.write("\n")

        # 評価指標
        exact_matches = df['exact_match'].sum()
        exact_match_rate = exact_matches / len(df)

        exact_matches_with_frame = df['exact_match_with_frame'].sum()
        exact_match_with_frame_rate = exact_matches_with_frame / len(df)

        avg_edit_distance = df['edit_distance'].mean()
        avg_improved_edit_distance = df['improved_edit_distance'].mean()

        f.write("=" * 80 + "\n")
        f.write("評価指標\n")
        f.write("=" * 80 + "\n")
        f.write(f"Exact Match Rate (Sequence only): {exact_match_rate:.2%} ({exact_matches}/{len(df)})\n")
        f.write(f"Exact Match Rate (Sequence + Frame): {exact_match_with_frame_rate:.2%} ({exact_matches_with_frame}/{len(df)})\n")
        f.write(f"Average Edit Distance (type only): {avg_edit_distance:.2f}\n")
        f.write(f"Average Edit Distance (type + timing): {avg_improved_edit_distance:.2f}\n")
        f.write("\n")

        # Frame Timing Metricsの平均
        avg_frame_recall = df['frame_timing_recall'].astype(float).mean()
        avg_frame_precision = df['frame_timing_precision'].astype(float).mean()
        avg_frame_f1 = df['frame_timing_f1'].astype(float).mean()

        f.write("=" * 80 + "\n")
        f.write("Frame Timing Metrics (Average)\n")
        f.write("=" * 80 + "\n")
        f.write(f"Recall:    {avg_frame_recall:.2%}\n")
        f.write(f"Precision: {avg_frame_precision:.2%}\n")
        f.write(f"F1-score:  {avg_frame_f1:.2%}\n")
        f.write("\n")

        # 各人別のFrame Timing Metrics
        f.write("=" * 80 + "\n")
        f.write("各人別 Frame Timing Metrics\n")
        f.write("=" * 80 + "\n")

        for person in ['ryoma', 'tomoya', 'tatuya']:
            person_df = df[df['person'] == person]
            if len(person_df) > 0:
                person_recall = person_df['frame_timing_recall'].astype(float).mean()
                person_precision = person_df['frame_timing_precision'].astype(float).mean()
                person_f1 = person_df['frame_timing_f1'].astype(float).mean()

                f.write(f"{person}:\n")
                f.write(f"  Recall:    {person_recall:.2%}\n")
                f.write(f"  Precision: {person_precision:.2%}\n")
                f.write(f"  F1-score:  {person_f1:.2%}\n")
                f.write("\n")

    print(f"Overall summary saved to {summary_path}")


def main():
    print("=" * 80)
    print("Generating Summary Reports with Frame Timing Metrics")
    print("=" * 80)
    print()

    # 各人のサマリー生成
    for person in ['ryoma', 'tomoya', 'tatuya']:
        generate_person_summary(person)

    # 全体サマリー生成
    generate_overall_summary()

    print()
    print("=" * 80)
    print("Done!")
    print("=" * 80)


if __name__ == "__main__":
    main()
