import os
import sys
import json
import shutil
import argparse
import datetime

# Setup paths
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import PROJECT_ROOT
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")

def list_runs():
    if not os.path.exists(RUNS_DIR):
        print("No runs folder found yet. Run training scripts to create runs.")
        return
        
    subdirs = sorted(os.listdir(RUNS_DIR))
    runs = []
    
    for d in subdirs:
        dir_path = os.path.join(RUNS_DIR, d)
        if not os.path.isdir(dir_path):
            continue
            
        metrics_file = os.path.join(dir_path, "metrics.json")
        config_file = os.path.join(dir_path, "config.json")
        
        if os.path.exists(metrics_file):
            try:
                with open(metrics_file, "r") as f:
                    metrics = json.load(f)
                
                # Fetch config if available
                config = {}
                if os.path.exists(config_file):
                    with open(config_file, "r") as f:
                        config = json.load(f)
                        
                runs.append({
                    "name": d,
                    "model": metrics.get("model") or config.get("model") or "N/A",
                    "gold_fraction": metrics.get("gold_fraction"),
                    "task": config.get("task") or metrics.get("task") or "N/A",
                    "best_val_acc": metrics.get("best_val_accuracy"),
                    "test_acc": metrics.get("final_test_accuracy") or 0.0,
                    "timestamp": metrics.get("timestamp") or d[-15:]
                })
            except Exception as e:
                print(f"Error reading metrics for run {d}: {e}")
                
    if not runs:
        print("No valid runs with metrics.json found.")
        return

    # Print Table
    header = f"{'Run Name':<45} | {'Model':<12} | {'Task/Approach':<30} | {'Gold %':<8} | {'Test Acc %':<10}"
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for r in runs:
        gold_pct = f"{r['gold_fraction']*100:.0f}%" if r["gold_fraction"] is not None else "100%"
        task_label = r["task"].replace("skyline_fully_supervised", "Skyline (100% Supervised)")
        task_label = task_label.replace("weak_supervision_cage", "CAGE Weak Supervision")
        task_label = task_label.replace("semi_supervised_self_training", "Self-Training Baseline")
        task_label = task_label.replace("semi_supervised_fixmatch", "FixMatch Semi-Supervised")
        
        print(f"{r['name']:<45} | {r['model']:<12} | {task_label:<30} | {gold_pct:<8} | {r['test_acc']:.2f}%")
    print("=" * len(header) + "\n")

def delete_run(run_name):
    run_path = os.path.join(RUNS_DIR, run_name)
    if not os.path.exists(run_path):
        print(f"Error: Run folder '{run_name}' does not exist under {RUNS_DIR}.")
        return
        
    confirm = input(f"Are you sure you want to permanently delete run '{run_name}' and all its weights/logs? (y/N): ")
    if confirm.lower() == 'y':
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
        print("Error: matplotlib is required to plot curves. Install it or check your environment.")
        return

    subdirs = sorted(os.listdir(RUNS_DIR))
    
    # Structure: task -> {gold_fraction -> list of accuracies}
    curve_data = {}
    
    # Skyline supervised (100% labels) baseline
    skyline_accuracies = []

    for d in subdirs:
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
            except Exception as e:
                pass
                
    if not curve_data and not skyline_accuracies:
        print("No training run data found to plot. Run some experiments first.")
        return

    plt.figure(figsize=(9, 6))
    
    # Plot lines for each task
    colors = {
        "weak_supervision_cage": "#d97706", # amber
        "semi_supervised_self_training": "#3b82f6", # blue
        "semi_supervised_fixmatch": "#a855f7" # purple
    }
    labels = {
        "weak_supervision_cage": "CAGE Weak Supervision",
        "semi_supervised_self_training": "Self-Training Baseline",
        "semi_supervised_fixmatch": "FixMatch Semi-Supervised"
    }

    # Plot CAGE and self-training lines
    for task, points in curve_data.items():
        fractions = sorted(points.keys())
        # Average accuracies if multiple seeds run
        accs = [sum(points[f]) / len(points[f]) for f in fractions]
        
        # Convert fractions to percentages for x-axis
        x_vals = [f * 100 for f in fractions]
        
        color = colors.get(task, "#6b7280")
        lbl = labels.get(task, task)
        
        plt.plot(x_vals, accs, marker='o', linewidth=2.5, color=color, label=lbl)
        for x, y in zip(x_vals, accs):
            plt.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 6), ha='center', fontsize=9, color=color, weight='bold')

    # Plot skyline line/boundary if exists
    if skyline_accuracies:
        skyline_avg = sum(skyline_accuracies) / len(skyline_accuracies)
        plt.axhline(y=skyline_avg, color="#10b981", linestyle="--", linewidth=2, label=f"Fully Supervised Skyline ({skyline_avg:.1f}%)")
        plt.text(50, skyline_avg - 3, f"Skyline = {skyline_avg:.1f}%", color="#10b981", fontsize=10, weight='bold', ha='right')

    plt.title("Sample Efficiency Curve (Paleography Manuscript Dating)", fontsize=13, weight='bold', pad=15)
    plt.xlabel("Percentage of Gold Labels Available in Training (%)", fontsize=11, labelpad=10)
    plt.ylabel("Test Set Accuracy (%)", fontsize=11, labelpad=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", frameon=True, fontsize=10)
    plt.ylim(0, 105)
    plt.xlim(-2, 102)

    # Save output plot
    plot_path = os.path.join(PROJECT_ROOT, "data/sample_efficiency_curve.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\nSuccessfully generated sample efficiency curve plot and saved to:\n[sample_efficiency_curve.png](file://{plot_path})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CLI to manage training runs and plot sample efficiency curves.")
    subparsers = parser.add_subparsers(dest="command", help="Management commands.")
    
    subparsers.add_parser("list", help="List all completed training runs.")
    
    del_parser = subparsers.add_parser("delete", help="Delete a specific training run.")
    del_parser.add_argument("run_name", type=str, help="Name of the run folder to delete.")
    
    subparsers.add_parser("plot", help="Plot accuracy vs. gold fraction curves.")
    
    args = parser.parse_args()
    
    if args.command == "list":
        list_runs()
    elif args.command == "delete":
        delete_run(args.run_name)
    elif args.command == "plot":
        plot_curves()
    else:
        parser.print_help()
