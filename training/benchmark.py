#!/usr/bin/env python3
"""
Benchmarking script to train and compare multiple models.

Usage:
    python benchmark.py --models efficientnet_b3 convnextv2 virchow2 \
                       --output_dir results/benchmark_run1
"""

import os
import sys
import argparse
import json
import subprocess
from datetime import datetime
from typing import List, Dict
import pandas as pd


def run_training(
    model: str,
    config: str,
    output_dir: str,
    seed: int = 42,
) -> Dict:
    """
    Run training for a single model.
    
    Args:
        model: Model name
        config: Base config path
        output_dir: Output directory for this model
        seed: Random seed
        
    Returns:
        Results dictionary
    """
    print(f"\n{'='*60}")
    print(f"Training: {model}")
    print(f"{'='*60}")
    
    cmd = [
        sys.executable, "train.py",
        "--model", model,
        "--config", config,
        "--output_dir", output_dir,
        "--seed", str(seed),
    ]
    
    # Run training
    result = subprocess.run(cmd, capture_output=False)
    
    # Load results
    results_file = os.path.join(output_dir, model + "_*", "final_results.json")
    import glob
    results_files = glob.glob(results_file)
    
    if results_files:
        with open(results_files[0], "r") as f:
            return json.load(f)
    
    return {"model": model, "error": "Training failed"}


def create_benchmark_report(results: List[Dict], output_dir: str):
    """
    Create comparison report from benchmark results.
    
    Args:
        results: List of result dicts from each model
        output_dir: Output directory for report
    """
    # Extract metrics for comparison
    rows = []
    for r in results:
        if "error" in r:
            continue
        
        test_metrics = r.get("test_metrics", {})
        row = {
            "model": r.get("model", "unknown"),
            "best_epoch": r.get("best_epoch", 0),
            "accuracy": test_metrics.get("accuracy", 0),
            "f1_macro": test_metrics.get("f1_macro", 0),
            "f1_weighted": test_metrics.get("f1_weighted", 0),
            "f1_PNI": test_metrics.get("f1_PNI", 0),
            "f1_tumor": test_metrics.get("f1_tumor", 0),
            "f1_nerve": test_metrics.get("f1_nerve", 0),
            "f1_benign": test_metrics.get("f1_benign", 0),
            "precision_PNI": test_metrics.get("precision_PNI", 0),
            "recall_PNI": test_metrics.get("recall_PNI", 0),
            "auc_macro": test_metrics.get("auc_macro", 0),
        }
        rows.append(row)
    
    if not rows:
        print("No successful training runs to compare")
        return
    
    # Create DataFrame
    df = pd.DataFrame(rows)
    
    # Sort by F1 macro (descending)
    df = df.sort_values("f1_macro", ascending=False)
    
    # Save to CSV
    csv_path = os.path.join(output_dir, "benchmark_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")
    
    # Print summary
    print("\n" + "="*80)
    print("BENCHMARK RESULTS SUMMARY")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80)
    
    # Create markdown report
    md_path = os.path.join(output_dir, "benchmark_report.md")
    with open(md_path, "w") as f:
        f.write("# PNI Classification Benchmark Results\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## Overall Metrics\n\n")
        f.write("| Model | Accuracy | F1 Macro | F1 Weighted | AUC Macro |\n")
        f.write("|-------|----------|----------|-------------|----------|\n")
        for _, row in df.iterrows():
            f.write(f"| {row['model']} | {row['accuracy']:.4f} | {row['f1_macro']:.4f} | ")
            f.write(f"{row['f1_weighted']:.4f} | {row['auc_macro']:.4f} |\n")
        
        f.write("\n## Per-Class F1 Scores\n\n")
        f.write("| Model | PNI | Tumor | Nerve | Benign |\n")
        f.write("|-------|-----|-------|-------|--------|\n")
        for _, row in df.iterrows():
            f.write(f"| {row['model']} | {row['f1_PNI']:.4f} | {row['f1_tumor']:.4f} | ")
            f.write(f"{row['f1_nerve']:.4f} | {row['f1_benign']:.4f} |\n")
        
        f.write("\n## PNI Class Performance (Most Important)\n\n")
        f.write("| Model | Precision | Recall | F1 |\n")
        f.write("|-------|-----------|--------|----|\n")
        for _, row in df.iterrows():
            f.write(f"| {row['model']} | {row['precision_PNI']:.4f} | ")
            f.write(f"{row['recall_PNI']:.4f} | {row['f1_PNI']:.4f} |\n")
        
        f.write("\n## Best Model\n\n")
        best = df.iloc[0]
        f.write(f"**{best['model']}** achieved the best F1 Macro score of {best['f1_macro']:.4f}\n")
    
    print(f"Report saved to: {md_path}")
    
    # Create visualization
    try:
        create_comparison_plots(df, output_dir)
    except Exception as e:
        print(f"Could not create plots: {e}")


def create_comparison_plots(df: pd.DataFrame, output_dir: str):
    """Create comparison visualizations."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Plot 1: Overall metrics comparison
    metrics = ["accuracy", "f1_macro", "f1_weighted", "auc_macro"]
    df_melted = df.melt(id_vars=["model"], value_vars=metrics, 
                        var_name="metric", value_name="score")
    
    sns.barplot(data=df_melted, x="model", y="score", hue="metric", ax=axes[0])
    axes[0].set_title("Overall Metrics Comparison")
    axes[0].set_ylabel("Score")
    axes[0].legend(title="Metric", loc="lower right")
    axes[0].tick_params(axis='x', rotation=45)
    
    # Plot 2: Per-class F1 scores
    class_metrics = ["f1_PNI", "f1_tumor", "f1_nerve", "f1_benign"]
    df_class = df.melt(id_vars=["model"], value_vars=class_metrics,
                       var_name="class", value_name="f1_score")
    df_class["class"] = df_class["class"].str.replace("f1_", "")
    
    sns.barplot(data=df_class, x="model", y="f1_score", hue="class", ax=axes[1])
    axes[1].set_title("Per-Class F1 Scores")
    axes[1].set_ylabel("F1 Score")
    axes[1].legend(title="Class", loc="lower right")
    axes[1].tick_params(axis='x', rotation=45)
    
    # Plot 3: PNI class performance
    pni_metrics = df[["model", "precision_PNI", "recall_PNI", "f1_PNI"]]
    pni_melted = pni_metrics.melt(id_vars=["model"], var_name="metric", value_name="score")
    pni_melted["metric"] = pni_melted["metric"].str.replace("_PNI", "")
    
    sns.barplot(data=pni_melted, x="model", y="score", hue="metric", ax=axes[2])
    axes[2].set_title("PNI Class Performance")
    axes[2].set_ylabel("Score")
    axes[2].legend(title="Metric", loc="lower right")
    axes[2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, "benchmark_comparison.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    print(f"Comparison plot saved to: {plot_path}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark multiple models")
    parser.add_argument("--models", nargs="+", 
                        default=["efficientnet_b3", "convnextv2", "virchow2"],
                        help="Models to benchmark")
    parser.add_argument("--config", type=str, default="configs/base_config.yaml",
                        help="Base configuration file")
    parser.add_argument("--output_dir", type=str, default="benchmark_results",
                        help="Output directory for benchmark results")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"benchmark_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Benchmark output directory: {output_dir}")
    print(f"Models to benchmark: {args.models}")
    
    # Save benchmark config
    benchmark_config = {
        "models": args.models,
        "config": args.config,
        "seed": args.seed,
        "timestamp": timestamp,
    }
    
    with open(os.path.join(output_dir, "benchmark_config.json"), "w") as f:
        json.dump(benchmark_config, f, indent=2)
    
    # Run training for each model
    all_results = []
    
    for model in args.models:
        model_output_dir = os.path.join(output_dir, "models")
        
        try:
            results = run_training(
                model=model,
                config=args.config,
                output_dir=model_output_dir,
                seed=args.seed,
            )
            all_results.append(results)
        except Exception as e:
            print(f"Error training {model}: {e}")
            all_results.append({"model": model, "error": str(e)})
    
    # Save all results
    with open(os.path.join(output_dir, "all_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)
    
    # Create benchmark report
    create_benchmark_report(all_results, output_dir)
    
    print(f"\nBenchmark complete! Results in: {output_dir}")


if __name__ == "__main__":
    main()
