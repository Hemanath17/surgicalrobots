"""
Summary script to compare performance (Mean Success Rate) across:
- DEX (baseline)
- DEX-BD-WB (DEX-BlackDROPS-WhiteBox)
- DEX-BD-WB-MW (DEX-BlackDROPS-WhiteBox-MetaWorld)

For all three tasks: NeedlePick, PegTransfer, GauzeRetrieve
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import math

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import numpy as np
except ImportError:
    np = None

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
except ImportError:
    plt = None

try:
    import seaborn as sns
except ImportError:
    sns = None

import csv


def load_csv(path: str) -> Optional[list]:
    """Load CSV rows as list of dicts. Returns None if file missing."""
    if not os.path.exists(path):
        return None
    rows = []
    if pd is not None:
        try:
            df = pd.read_csv(path)
            rows = df.to_dict(orient='records')
            return rows
        except Exception:
            pass
    try:
        with open(path, 'r', newline='') as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(r)
        return rows
    except Exception:
        return None


def to_float(v, default: float = math.nan) -> float:
    try:
        return float(v)
    except Exception:
        return default


def extract_sr(rows: Optional[list], key_sr: str = 'episode_sr') -> List[float]:
    """Extract success rate values from CSV rows."""
    if not rows:
        return []
    srs = []
    for r in rows:
        sr = to_float(r.get(key_sr, math.nan))
        if not math.isnan(sr):
            srs.append(sr)
    return srs


def find_logs(root: str, task_folder: str, method_folder: str, seeds: List[int]) -> List[str]:
    """Find all eval.csv files for a given method and task across multiple seeds."""
    eval_files = []
    
    # Check multiple possible locations
    possible_roots = [
        os.path.join(root, 'output_logs'),
        os.path.join(root, 'DEX', 'output_logs'),
        os.path.join(os.path.dirname(root), 'output_logs'),
    ]
    
    for output_logs_root in possible_roots:
        output_logs_root = os.path.abspath(output_logs_root)
        base_dir = os.path.join(output_logs_root, task_folder, method_folder)
        
        if os.path.exists(base_dir):
            for seed in seeds:
                seed_dir = os.path.join(base_dir, f'seed{seed}')
                eval_file = os.path.join(seed_dir, 'eval.csv')
                if os.path.exists(eval_file):
                    eval_files.append(eval_file)
    
    return eval_files


def calculate_mean_sr(eval_files: List[str]) -> Tuple[float, int]:
    """Calculate mean SR across all evaluation files."""
    if not eval_files:
        return math.nan, 0
    
    all_srs = []
    for eval_file in eval_files:
        rows = load_csv(eval_file)
        srs = extract_sr(rows)
        all_srs.extend(srs)
    
    if not all_srs:
        return math.nan, 0
    
    if np is not None:
        mean_sr = float(np.mean(all_srs))
    else:
        mean_sr = sum(all_srs) / len(all_srs)
    
    return mean_sr, len(eval_files)


def create_visualization(results: Dict, save_path: str = 'Plots/summary_MW.png'):
    """Create a bar chart visualization of the results using seaborn."""
    if plt is None:
        print("Warning: matplotlib not available, skipping visualization")
        return
    
    if sns is None:
        print("Warning: seaborn not available, using basic matplotlib")
        # Fallback to basic matplotlib if seaborn not available
        return
    
    # Set seaborn style
    sns.set_style("whitegrid")
    sns.set_palette("husl")
    plt.rcParams['figure.facecolor'] = 'white'
    
    tasks = ['NeedlePick', 'PegTransfer', 'Gauzeretrieve']
    methods = ['DEX', 'DEX-BD-WB', 'DEX-BD-WB-MW']
    method_labels = ['DEX', 'DEX-BD-WB', 'DEX-BD-WB-MW']
    
    # Prepare data for seaborn
    data = []
    for task in tasks:
        for method in methods:
            sr = results[task][method]['mean_sr']
            if not math.isnan(sr):
                data.append({
                    'Task': task,
                    'Method': method_labels[methods.index(method)],
                    'Success Rate': sr
                })
    
    if not data:
        print("Warning: No data to visualize")
        return
    
    # Create DataFrame
    df = pd.DataFrame(data) if pd is not None else None
    
    if df is None:
        print("Warning: pandas not available, using basic visualization")
        return
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.patch.set_facecolor('white')
    
    # Create grouped bar plot using seaborn
    bar_plot = sns.barplot(
        data=df,
        x='Task',
        y='Success Rate',
        hue='Method',
        ax=ax,
        palette=['#1f77b4', '#ff7f0e', '#2ca02c'],  # Blue, Orange, Green
        alpha=0.85,
        edgecolor='white',
        linewidth=2.0,
        errwidth=0  # No error bars for now
    )
    
    # Add value labels on bars (multiply by 100 to show as percentage)
    for container in ax.containers:
        labels = [f'{val*100:.1f}%' for val in container.datavalues]
        ax.bar_label(container, labels=labels, label_type='edge', 
                    fontsize=10, fontweight='bold', padding=3)
    
    # Customize plot
    ax.set_xlabel('Task', fontsize=13, fontweight='bold', labelpad=10)
    ax.set_ylabel('Mean Success Rate', fontsize=13, fontweight='bold', labelpad=10)
    ax.set_title('Performance Comparison: DEX vs DEX-BD-WB vs DEX-BD-WB-MW', 
                fontsize=15, fontweight='bold', pad=20)
    
    # Format y-axis as percentage
    ax.set_ylim([0, 1.0])
    ax.set_yticks(np.arange(0, 1.1, 0.1))
    ax.set_yticklabels([f'{i:.0%}' for i in np.arange(0, 1.1, 0.1)], fontsize=11)
    
    # Customize legend
    ax.legend(title='Method', title_fontsize=12, fontsize=11, 
             loc='upper left', framealpha=0.95, edgecolor='gray')
    
    # Enhanced grid styling
    ax.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.8)
    ax.set_axisbelow(True)
    
    # Add horizontal reference lines
    ax.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5, linewidth=1.5, zorder=0)
    ax.axhline(y=0.75, color='lightgray', linestyle=':', alpha=0.3, linewidth=1, zorder=0)
    
    # Remove top and right spines for cleaner look
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)
    
    # Rotate x-axis labels if needed
    plt.setp(ax.get_xticklabels(), fontsize=11, fontweight='medium')
    
    plt.tight_layout()
    
    # Save figure
    save_dir = os.path.dirname(save_path) if os.path.dirname(save_path) else '.'
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"\nVisualization saved to: {save_path}")
    plt.close()


def main():
    import argparse
    ap = argparse.ArgumentParser(description='Generate performance summary for DEX, DEX-BD-WB, and DEX-BD-WB-MW')
    ap.add_argument('--root', type=str, default=None, help='Root directory (auto-detected if not specified)')
    ap.add_argument('--save', type=str, default='Plots/summary_MW.png', help='Output image filename')
    ap.add_argument('--no-plot', action='store_true', help='Skip generating visualization')
    args = ap.parse_args()
    
    # Configuration
    if args.root:
        root = args.root
    else:
        root = os.getcwd()
        if 'DEX' in root and os.path.basename(root) == 'DEX':
            # If we're in DEX folder, go up one level
            root = os.path.dirname(root)
    
    # Task and method mappings
    task_mapping = {
        'NeedlePick-v0': 'NeedlePick',
        'PegTransfer-v0': 'PegTransfer',
        'GauzeRetrieve-v0': 'Gauzeretrieve'
    }
    
    method_mapping = {
        'DEX': 'DEX',
        'DEX-BD-WB': 'DEX_BD_WB',
        'DEX-BD-WB-MW': 'metaworld'
    }
    
    tasks = ['NeedlePick', 'PegTransfer', 'Gauzeretrieve']
    methods = ['DEX', 'DEX-BD-WB', 'DEX-BD-WB-MW']
    
    # Default seeds to check (adjust based on availability)
    default_seeds = {
        'DEX': [1, 2, 3],
        'DEX-BD-WB': [1, 2, 3],
        'DEX-BD-WB-MW': [1, 2]  # Meta-World typically has fewer seeds
    }
    
    print("=" * 80)
    print("PERFORMANCE SUMMARY: DEX vs DEX-BD-WB vs DEX-BD-WB-MW")
    print("=" * 80)
    print("\nMean Success Rate (SR) Comparison\n")
    
    # Store results
    results = {}
    
    # Calculate mean SR for each task and method
    for task in tasks:
        results[task] = {}
        for method in methods:
            method_folder = method_mapping[method]
            seeds = default_seeds.get(method, [1, 2, 3])
            
            eval_files = find_logs(root, task, method_folder, seeds)
            mean_sr, num_files = calculate_mean_sr(eval_files)
            
            results[task][method] = {
                'mean_sr': mean_sr,
                'num_files': num_files,
                'seeds_found': len(eval_files)
            }
    
    # Print results table
    print(f"{'Task':<20} {'DEX':<15} {'DEX-BD-WB':<15} {'DEX-BD-WB-MW':<15}")
    print("-" * 80)
    
    for task in tasks:
        row = f"{task:<20}"
        for method in methods:
            data = results[task][method]
            if not math.isnan(data['mean_sr']):
                sr_str = f"{data['mean_sr']:.2%}"
                if data['num_files'] > 0:
                    sr_str += f" ({data['num_files']} seeds)"
                row += f"{sr_str:<15}"
            else:
                row += f"{'N/A':<15}"
        print(row)
    
    # Detailed breakdown
    print("\n" + "=" * 80)
    print("DETAILED BREAKDOWN")
    print("=" * 80)
    
    for task in tasks:
        print(f"\n{task}:")
        print("-" * 80)
        for method in methods:
            data = results[task][method]
            if not math.isnan(data['mean_sr']):
                print(f"  {method:<20} Mean SR: {data['mean_sr']:.4f} ({data['mean_sr']*100:.2f}%)")
                print(f"    {'':<20} Seeds found: {data['seeds_found']} files")
            else:
                print(f"  {method:<20} No data found")
    
    # Improvement analysis
    print("\n" + "=" * 80)
    print("IMPROVEMENT ANALYSIS")
    print("=" * 80)
    
    for task in tasks:
        print(f"\n{task}:")
        print("-" * 80)
        dex_sr = results[task]['DEX']['mean_sr']
        wb_sr = results[task]['DEX-BD-WB']['mean_sr']
        mw_sr = results[task]['DEX-BD-WB-MW']['mean_sr']
        
        if not math.isnan(dex_sr):
            print(f"  DEX Baseline: {dex_sr:.2%}")
            
            if not math.isnan(wb_sr):
                wb_improvement = wb_sr - dex_sr
                wb_pct = (wb_improvement / dex_sr * 100) if dex_sr > 0 else 0
                print(f"  DEX-BD-WB:    {wb_sr:.2%} ({wb_improvement:+.2%}, {wb_pct:+.1f}% vs DEX)")
            
            if not math.isnan(mw_sr):
                mw_improvement = mw_sr - dex_sr
                mw_pct = (mw_improvement / dex_sr * 100) if dex_sr > 0 else 0
                print(f"  DEX-BD-WB-MW: {mw_sr:.2%} ({mw_improvement:+.2%}, {mw_pct:+.1f}% vs DEX)")
                
                if not math.isnan(wb_sr):
                    mw_vs_wb = mw_sr - wb_sr
                    mw_vs_wb_pct = (mw_vs_wb / wb_sr * 100) if wb_sr > 0 else 0
                    print(f"                ({mw_vs_wb:+.2%}, {mw_vs_wb_pct:+.1f}% vs DEX-BD-WB)")
    
    print("\n" + "=" * 80)
    print("Summary complete!")
    print("=" * 80)
    
    # Generate visualization
    if not args.no_plot and plt is not None:
        create_visualization(results, args.save)
    elif args.no_plot:
        print("\nVisualization skipped (--no-plot flag)")
    elif plt is None:
        print("\nVisualization skipped (matplotlib not available)")


if __name__ == '__main__':
    main()

