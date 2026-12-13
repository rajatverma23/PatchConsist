import os
import sys
import json
import shutil
import argparse

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs", "DTD")


def list_runs():
    if not os.path.exists(RUNS_DIR):
        print("No runs folder found yet. Run training scripts to create runs.")
        return

    subdirs = sorted(os.listdir(RUNS_DIR))
    dtd_runs = []

    for d in subdirs:
        if not d.startswith("dtd_"):
            continue
        dir_path = os.path.join(RUNS_DIR, d)
        if not os.path.isdir(dir_path):
            continue

        metrics_file = os.path.join(dir_path, "metrics.json")
        config_file = os.path.join(dir_path, "config.json")

        if os.path.exists(metrics_file):
            try:
                with open(metrics_file, "r") as f:
                    metrics = json.load(f)
                config = {}
                if os.path.exists(config_file):
                    with open(config_file, "r") as f:
                        config = json.load(f)

                dtd_runs.append({
                    "name": d,
                    "model": metrics.get("model") or config.get("model") or "N/A",
                    "split": metrics.get("split") or config.get("split"),
                    "gold_fraction": metrics.get("gold_fraction"),
                    "task": config.get("task") or metrics.get("task") or "N/A",
                    "best_val_acc": metrics.get("best_val_accuracy"),
                    "test_acc": metrics.get("final_test_accuracy") or 0.0,
                    "timestamp": metrics.get("timestamp") or d[-15:],
                })
            except Exception as e:
                print(f"Error reading metrics for run {d}: {e}")

    if not dtd_runs:
        print("No valid DTD runs with metrics.json found.")
        return

    header = f"{'Run Name':<55} | {'Model':<12} | {'Task/Approach':<35} | {'Split':<6} | {'Gold %':<8} | {'Test Acc %':<10}"
    print("\n" + "=" * len(header))
    print("DTD EXPERIMENT RUNS")
    print(header)
    print("-" * len(header))

    task_labels = {
        "skyline_fully_supervised": "Skyline (100% Supervised)",
        "semi_supervised_self_training": "Self-Training",
        "semi_supervised_fixmatch": "FixMatch",
        "semi_supervised_flexmatch": "FlexMatch",
        "semi_supervised_freematch": "FreeMatch",
        "semi_supervised_softmatch": "SoftMatch",
        "semi_supervised_meanteacher": "Mean Teacher",
        "weak_supervision_kmeans": "KMeans Weak Supervision",
        "patch_consistency_ssl": "Patch-Global Consistency SSL",
    }

    for r in dtd_runs:
        gold_pct = f"{r['gold_fraction'] * 100:.0f}%" if r["gold_fraction"] is not None else "100%"
        split_str = str(r["split"]) if r["split"] is not None else "N/A"
        task_str = task_labels.get(r["task"], r["task"])
        print(f"{r['name']:<55} | {r['model']:<12} | {task_str:<35} | {split_str:<6} | {gold_pct:<8} | {r['test_acc']:.2f}%")

    print("=" * len(header) + "\n")


def delete_run(run_name):
    run_path = os.path.join(RUNS_DIR, run_name)
    if not os.path.exists(run_path):
        print(f"Error: Run folder '{run_name}' does not exist under {RUNS_DIR}.")
        return

    confirm = input(f"Are you sure you want to permanently delete run '{run_name}' and all its weights/logs? (y/N): ")
    if confirm.lower() == "y":
        try:
            shutil.rmtree(run_path)
            print(f"Successfully deleted run '{run_name}'.")
        except Exception as e:
            print(f"Error deleting directory: {e}")
    else:
        print("Deletion cancelled.")


def plot_curves():
    if not os.path.exists(RUNS_DIR):
        print("No runs folder found.")
        return

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Error: matplotlib is required to plot curves.")
        return

    subdirs = sorted(os.listdir(RUNS_DIR))
    curve_data = {}
    skyline_accuracies = []

    for d in subdirs:
        if not d.startswith("dtd_"):
            continue
        dir_path = os.path.join(RUNS_DIR, d)
        if not os.path.isdir(dir_path):
            continue

        metrics_file = os.path.join(dir_path, "metrics.json")
        config_file = os.path.join(dir_path, "config.json")

        if not os.path.exists(metrics_file):
            continue

        try:
            with open(metrics_file, "r") as f:
                metrics = json.load(f)
            config = {}
            if os.path.exists(config_file):
                with open(config_file, "r") as f:
                    config = json.load(f)

            task = config.get("task") or metrics.get("task")
            test_acc = metrics.get("final_test_accuracy")
            gold_frac = metrics.get("gold_fraction")

            if not task or test_acc is None:
                continue

            if "skyline" in task:
                skyline_accuracies.append(test_acc)
            else:
                if task not in curve_data:
                    curve_data[task] = {}
                if gold_frac not in curve_data[task]:
                    curve_data[task][gold_frac] = []
                curve_data[task][gold_frac].append(test_acc)
        except Exception:
            pass

    if not curve_data and not skyline_accuracies:
        print("No DTD training run data found to plot. Run some experiments first.")
        return

    colors = {
        "weak_supervision_kmeans": "#d97706",
        "semi_supervised_self_training": "#3b82f6",
        "semi_supervised_fixmatch": "#a855f7",
        "semi_supervised_flexmatch": "#f59e0b",
        "semi_supervised_freematch": "#ec4899",
        "semi_supervised_softmatch": "#14b8a6",
        "semi_supervised_meanteacher": "#6366f1",
        "patch_consistency_ssl": "#f43f5e",
    }
    labels = {
        "weak_supervision_kmeans": "KMeans Weak Supervision",
        "semi_supervised_self_training": "Self-Training",
        "semi_supervised_fixmatch": "FixMatch",
        "semi_supervised_flexmatch": "FlexMatch",
        "semi_supervised_freematch": "FreeMatch",
        "semi_supervised_softmatch": "SoftMatch",
        "semi_supervised_meanteacher": "Mean Teacher",
        "patch_consistency_ssl": "Patch-Global Consistency",
    }

    plt.figure(figsize=(10, 6))

    for task, points in curve_data.items():
        fractions = sorted(f for f in points.keys() if f is not None)
        accs = [sum(points[f]) / len(points[f]) for f in fractions]
        x_vals = [f * 100 for f in fractions]

        color = colors.get(task, "#6b7280")
        lbl = labels.get(task, task)
        plt.plot(x_vals, accs, marker="o", linewidth=2.5, color=color, label=lbl)
        for x, y in zip(x_vals, accs):
            plt.annotate(f"{y:.1f}%", (x, y), textcoords="offset points",
                         xytext=(0, 6), ha="center", fontsize=8, color=color, weight="bold")

    if skyline_accuracies:
        skyline_avg = sum(skyline_accuracies) / len(skyline_accuracies)
        plt.axhline(y=skyline_avg, color="#10b981", linestyle="--", linewidth=2,
                    label=f"Fully Supervised Skyline ({skyline_avg:.1f}%)")
        plt.text(50, skyline_avg - 4, f"Skyline = {skyline_avg:.1f}%",
                 color="#10b981", fontsize=10, weight="bold", ha="right")

    plt.title("DTD Sample Efficiency Curve (47 Texture Classes)", fontsize=13, weight="bold", pad=15)
    plt.xlabel("Percentage of Gold Labels Available in Training (%)", fontsize=11, labelpad=10)
    plt.ylabel("Test Set Accuracy (%)", fontsize=11, labelpad=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", frameon=True, fontsize=9)
    plt.ylim(0, 105)
    plt.xlim(-2, 102)

    plot_path = os.path.join(PROJECT_ROOT, "data/dtd_sample_efficiency_curve.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved DTD sample efficiency curve to {plot_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CLI to manage DTD training runs and plot sample efficiency curves.")
    subparsers = parser.add_subparsers(dest="command", help="Management commands.")

    subparsers.add_parser("list", help="List all completed DTD training runs.")

    del_parser = subparsers.add_parser("delete", help="Delete a specific training run.")
    del_parser.add_argument("run_name", type=str, help="Name of the run folder to delete.")

    subparsers.add_parser("plot", help="Plot accuracy vs. gold fraction curves for all DTD runs.")

    args = parser.parse_args()

    if args.command == "list":
        list_runs()
    elif args.command == "delete":
        delete_run(args.run_name)
    elif args.command == "plot":
        plot_curves()
    else:
        parser.print_help()
