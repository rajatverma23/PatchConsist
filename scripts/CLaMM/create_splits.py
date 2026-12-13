import os
import sys
import csv
import json
import random
import argparse
from collections import defaultdict
from datetime import datetime

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

CLAMM_ROOT = os.path.join(PROJECT_ROOT, "data", "CLaMM")
CLAMM_TRAIN_DIR = os.path.join(CLAMM_ROOT, "ICDAR2017_CLaMM_Training")
CLAMM_TEST3_DIR = os.path.join(CLAMM_ROOT, "ICDAR2017_CLaMM_task1_task3")
CLAMM_TEST4_DIR = os.path.join(CLAMM_ROOT, "ICDAR2017_CLaMM_task2_task4")
TRAIN_CSV = os.path.join(CLAMM_TRAIN_DIR, "@ICDAR2017_CLaMM_Training.csv")
TEST3_CSV = os.path.join(CLAMM_TEST3_DIR, "@ICDAR2017_CLaMM_task1_task3.csv")
TEST4_CSV = os.path.join(CLAMM_TEST4_DIR, "@ICDAR2017_CLaMM_task2_task4.csv")
SPLITS_DIR = os.path.join(CLAMM_ROOT, "splits")

CENTURY_NAMES = {
    1: "7th-8th century",
    2: "8th-9th century",
    3: "9th-10th century",
    4: "10th-11th century",
    5: "11th-12th century",
    6: "12th-13th century",
    7: "13th century",
    8: "13th-14th century",
    9: "14th century",
    10: "14th-15th century",
    11: "15th century",
    12: "15th-16th century",
    13: "16th century",
    14: "16th-17th century",
    15: "17th century",
}


def load_train_csv():
    rows = []
    with open(TRAIN_CSV, newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            rows.append({
                "filename": row["FILENAME"],
                "date_type": int(row["DATE_TYPE"]),
                "script_type": int(row["SCRIPT_TYPE"]),
                "image_path": os.path.join(CLAMM_TRAIN_DIR, row["FILENAME"]),
            })
    return rows


def load_test_csv(csv_path, img_dir):
    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            rows.append({
                "filename": row["FILE_NAME"],
                "date_type": int(row["DATE_ICDAR"]),
                "script_type": int(row["Script_type_ICDAR2017"]),
                "image_path": os.path.join(img_dir, row["FILE_NAME"]),
            })
    return rows


def stratified_split(items_by_class, seed, val_frac=0.50):
    rng = random.Random(seed)
    train, val = [], []
    for date_type in sorted(items_by_class):
        items = list(items_by_class[date_type])
        rng.shuffle(items)
        val_count = max(1, min(round(len(items) * val_frac), len(items) - 1))
        train.extend(items[:len(items) - val_count])
        val.extend(items[len(items) - val_count:])
    return train, val


def make_split(train_rows, test3_rows, test4_rows, seed, val_frac=0.50):
    by_class = defaultdict(list)
    for row in train_rows:
        by_class[row["date_type"]].append(row)

    train, val = stratified_split(by_class, seed, val_frac)

    all_classes = sorted(by_class.keys())
    per_class_train = {dt: sum(1 for r in train if r["date_type"] == dt) for dt in all_classes}
    per_class_val = {dt: sum(1 for r in val if r["date_type"] == dt) for dt in all_classes}
    per_class_test3 = defaultdict(int)
    for r in test3_rows:
        per_class_test3[r["date_type"]] += 1
    per_class_test4 = defaultdict(int)
    for r in test4_rows:
        per_class_test4[r["date_type"]] += 1

    return {
        "seed": seed,
        "val_frac": val_frac,
        "train": train,
        "val": val,
        "test3": test3_rows,
        "test4": test4_rows,
        "stats": {
            "train_total": len(train),
            "val_total": len(val),
            "test3_total": len(test3_rows),
            "test4_total": len(test4_rows),
            "train_per_class": per_class_train,
            "val_per_class": per_class_val,
            "test3_per_class": dict(per_class_test3),
            "test4_per_class": dict(per_class_test4),
        },
    }


def print_summary(split_data):
    stats = split_data["stats"]
    seed = split_data["seed"]
    val_frac = split_data["val_frac"]

    print(f"\n{'='*70}")
    print(f"  CLaMM Split Summary — seed={seed}  val_frac={val_frac:.2f}")
    print(f"{'='*70}")
    print(f"\n  {'DATE_TYPE':<6} {'Century':<25} {'Train':>7} {'Val':>7} {'Test3':>7} {'Test4':>7}")
    print(f"  {'-'*60}")
    all_classes = sorted(
        set(stats.get("train_per_class", {}).keys()) |
        set(stats.get("val_per_class", {}).keys()) |
        set(stats.get("test3_per_class", {}).keys()) |
        set(stats.get("test4_per_class", {}).keys()),
        key=int,
    )
    for dt in all_classes:
        name = CENTURY_NAMES.get(int(dt), f"DATE_{dt}")
        tr = stats["train_per_class"].get(dt, 0)
        vl = stats["val_per_class"].get(dt, 0)
        t3 = stats.get("test3_per_class", {}).get(dt, 0)
        t4 = stats.get("test4_per_class", {}).get(dt, 0)
        print(f"  {dt:<6} {name:<25} {tr:>7} {vl:>7} {t3:>7} {t4:>7}")
    print(f"  {'-'*60}")
    print(f"  {'TOTAL':<32} {stats['train_total']:>7} {stats['val_total']:>7} {stats['test3_total']:>7} {stats['test4_total']:>7}")
    print(f"{'='*70}\n")


def save_csv_summary(split_data, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    seed = split_data["seed"]
    val_frac = split_data["val_frac"]
    val_pct = int(round(val_frac * 100))
    csv_path = os.path.join(output_dir, f"clamm_split_seed{seed}_val{val_pct}_{timestamp}.csv")

    stats = split_data["stats"]
    all_classes = sorted(
        set(stats.get("train_per_class", {}).keys()) |
        set(stats.get("test3_per_class", {}).keys()) |
        set(stats.get("test4_per_class", {}).keys()),
        key=int,
    )

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["date_type", "century_name", "train", "val", "test3", "test4"])
        writer.writeheader()
        for dt in all_classes:
            writer.writerow({
                "date_type": dt,
                "century_name": CENTURY_NAMES.get(int(dt), f"DATE_{dt}"),
                "train": stats["train_per_class"].get(dt, 0),
                "val": stats["val_per_class"].get(dt, 0),
                "test3": stats.get("test3_per_class", {}).get(dt, 0),
                "test4": stats.get("test4_per_class", {}).get(dt, 0),
            })
    print(f"Saved CSV summary to {csv_path}")
    return csv_path


def main():
    parser = argparse.ArgumentParser(description="Create CLaMM train/val splits from the training CSV.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--val-frac", type=float, default=0.50,
                        help="Fraction of each class's training samples assigned to validation (default: 0.50). "
                             "Must be in [0.05, 0.95]. Applied per-class (stratified).")
    parser.add_argument("--output", type=str, default=SPLITS_DIR,
                        help="Directory to write the split JSON (default: data/CLaMM/splits/).")
    args = parser.parse_args()

    if not (0.05 <= args.val_frac <= 0.95):
        print(f"Error: --val-frac must be between 0.05 and 0.95, got {args.val_frac}")
        sys.exit(1)

    for path, name in [(TRAIN_CSV, "Training CSV"), (TEST3_CSV, "Task 3 CSV"), (TEST4_CSV, "Task 4 CSV")]:
        if not os.path.exists(path):
            print(f"Error: {name} not found at {path}")
            sys.exit(1)

    print("Loading CSVs...")
    train_rows = load_train_csv()
    test3_rows = load_test_csv(TEST3_CSV, CLAMM_TEST3_DIR)
    test4_rows = load_test_csv(TEST4_CSV, CLAMM_TEST4_DIR)
    print(f"  Loaded {len(train_rows)} training, {len(test3_rows)} test3, {len(test4_rows)} test4 rows.")

    split_data = make_split(train_rows, test3_rows, test4_rows, args.seed, args.val_frac)

    print_summary(split_data)

    val_pct = int(round(args.val_frac * 100))
    os.makedirs(args.output, exist_ok=True)
    out_path = os.path.join(args.output, f"split_seed{args.seed}_val{val_pct}.json")
    with open(out_path, "w") as f:
        json.dump(split_data, f, indent=2)
    print(f"Saved split JSON to {out_path}")

    logs_dir = os.path.join(PROJECT_ROOT, "logs-results")
    save_csv_summary(split_data, logs_dir)


if __name__ == "__main__":
    main()
