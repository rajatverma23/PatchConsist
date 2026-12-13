"""Renders the FixMatch-vs-PatchConsist-dual-gate utilization table across
GBM-9, ICDAR2017-CLaMM, and DTD from each dataset's train_patchconsist.py
summary pickle ('utilization' key)."""

import argparse
import os
import pickle
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

parser = argparse.ArgumentParser(
    description="Render the FixMatch-vs-PatchConsist-dual-gate utilization table "
                 "across GBM-9, ICDAR2017-CLaMM, and DTD.")
parser.add_argument("--gbm9_summary", type=str,
                     default=os.path.join(PROJECT_ROOT, "data", "patchconsist_summary.pkl"))
parser.add_argument("--clamm_summary", type=str,
                     default=os.path.join(PROJECT_ROOT, "data", "clamm_patchconsist_summary.pkl"))
parser.add_argument("--dtd_summary", type=str,
                     default=os.path.join(PROJECT_ROOT, "data", "dtd_patchconsist_summary.pkl"))
args = parser.parse_args()

DATASETS = [
    ("GBM-9", args.gbm9_summary),
    ("ICDAR2017-CLaMM", args.clamm_summary),
    ("DTD", args.dtd_summary),
]


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


rows = []
for name, path in DATASETS:
    if not os.path.exists(path):
        rows.append((name, None))
        continue
    summary = load(path)
    util = summary.get("utilization")
    tau = summary.get("best_params", {}).get("tau")
    rows.append((name, {**util, "tau": tau} if util else None))

print(f'{"Dataset":<20}{"tau":>6}{"FixMatch used":>16}{"FixMatch %":>12}'
      f'{"Dual used":>12}{"Dual %":>10}{"Rej. by Ω":>12}{"Rej. %":>10}{"FixMatch rej. %":>18}')
for name, u in rows:
    if u is None:
        print(f"{name:<20}  (no summary/utilization data found)")
        continue
    fixmatch_rejected_pct = (u["pct_diff"] / u["pct_confidence"] * 100) if u["pct_confidence"] > 0 else 0.0
    print(
        f'{name:<20}{u["tau"]:>6.2f}{u["confidence_only"]:>16}{u["pct_confidence"]:>12.2f}'
        f'{u["dual"]:>12}{u["pct_dual"]:>10.2f}{u["diff"]:>12}{u["pct_diff"]:>10.2f}'
        f'{fixmatch_rejected_pct:>18.2f}'
    )

print()
print("| Gate | " + " | ".join(f"{name} Images Used | {name} Rate (%)" for name, _ in rows) + " |")
print("|---|" + "---|" * (2 * len(rows)))


def fmt_row(label, key_used, key_rate, is_pct_only=False):
    cells = []
    for _, u in rows:
        if u is None:
            cells.append("– | –")
            continue
        used = "–" if is_pct_only else u[key_used]
        rate = u[key_rate] if not callable(key_rate) else key_rate(u)
        cells.append(f"{used} | {rate:.2f}")
    return f"| {label} | " + " | ".join(cells) + " |"


print(fmt_row("FixMatch (conf ≥ τ)", "confidence_only", "pct_confidence"))
print(fmt_row("PatchConsist dual gate", "dual", "pct_dual"))
print(fmt_row("Rejected by Ω", "diff", "pct_diff"))
print(fmt_row(
    "FixMatch rejected (%)", None,
    lambda u: (u["pct_diff"] / u["pct_confidence"] * 100) if u["pct_confidence"] > 0 else 0.0,
    is_pct_only=True,
))