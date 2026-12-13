import argparse
import pandas as pd
import re
from pathlib import Path
from sklearn.model_selection import train_test_split


def main():
    project_root = Path(__file__).resolve().parents[2]
    default_csv = project_root / "data/CLaMM/ICDAR2017_CLaMM_Training/@ICDAR2017_CLaMM_Training.csv"
    parser = argparse.ArgumentParser(description="Create a reproducible stratified CLaMM split.")
    parser.add_argument("--csv", type=Path, default=default_csv)
    parser.add_argument("--output-dir", type=Path, default=Path.cwd())
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between 0 and 1")
    if not args.csv.is_file():
        parser.error(f"Training CSV not found: {args.csv}")

    df = pd.read_csv(args.csv, sep=';')

    def extract_manuscript_id(filename):
        match = re.match(r'^([A-Za-z0-9]+_MS[0-9]+|[A-Za-z0-9]+_[A-Za-z0-9]+_[0-9]+)', filename)
        if match:
            return match.group(1)
        return filename.split('.')[0]

    df['MANUSCRIPT_ID'] = df['FILENAME'].apply(extract_manuscript_id)

    train_df, val_df = train_test_split(
        df,
        test_size=args.val_fraction,
        stratify=df['DATE_TYPE'],
        random_state=args.seed,
    )

    print(f"Total dataset: {len(df)}")
    print(f"Training subset: {len(train_df)}")
    print(f"Validation subset: {len(val_df)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(args.output_dir / "train_split.csv", index=False)
    val_df.to_csv(args.output_dir / "val_split.csv", index=False)


if __name__ == "__main__":
    main()
