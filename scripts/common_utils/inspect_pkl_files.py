
import argparse
import pickle
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PKL_PATH = PROJECT_ROOT / "data/dtd_patchconsist_summary.pkl"


def main():
    parser = argparse.ArgumentParser(description="Inspect a PatchConsist summary pickle.")
    parser.add_argument("--path", type=Path, default=DEFAULT_PKL_PATH)
    args = parser.parse_args()
    with args.path.open("rb") as handle:
        d = pickle.load(handle)

    print("Top-level keys:", list(d.keys()))
    print()

    if "results" in d and "config" in d:
        print("config:", d["config"])
        print()
        print("gates:", d["gates"])
        print()
        print("winner:", d["winner"])
        print()

        rows = []
        for value in d["results"].values():
            calib = value.get("calib_cls", {})
            rows.append((
                value["head_config"], value["selector"], value["images_used"],
                value["acc_cls"], value["acc_ensembled"],
                calib.get("ece"), calib.get("mce"),
            ))
        rows.sort(key=lambda row: -row[3])

        print(f'{"head_config":<26}{"selector":<15}{"n_img":>7}{"acc_cls":>9}{"acc_ens":>9}{"ece":>7}{"mce":>7}')
        for hc, sel, n, acc_cls, acc_ens, ece, mce in rows:
            print(f"{hc:<26}{sel:<15}{n:>7}{acc_cls:>9.2f}{acc_ens:>9.2f}{ece:>7.2f}{mce:>7.2f}")
    else:
        print("split:", d.get("split"))
        print()
        print("best_params:", d.get("best_params"))
        print()
        print("test_acc:", d.get("test_acc"))
        print()

        per_class_acc = d.get("per_class_acc", {})
        print(f"per_class_acc ({len(per_class_acc)} classes):")
        for cls, acc in sorted(per_class_acc.items(), key=lambda item: -item[1]):
            print(f"  {cls:<16}{acc:>7.2f}")
        print()

        cm = d.get("cm")
        if cm is not None:
            classes = list(per_class_acc.keys())
            print(f"cm: {len(cm)}x{len(cm[0]) if cm else 0} confusion matrix")
            if classes and len(classes) == len(cm):
                header = "".join(f"{c[:4]:>5}" for c in classes)
                print(f'{"":<16}{header}')
                for cls, row in zip(classes, cm):
                    row_str = "".join(f"{value:>5}" for value in row)
                    print(f"{cls:<16}{row_str}")
            else:
                for row in cm:
                    print(row)


if __name__ == "__main__":
    main()
