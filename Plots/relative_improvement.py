"""
Relative Improvement Over Baseline Visualization

This script generates visualizations showing the relative improvement of
DEX-BlackDROPS and DEX-BlackDROPS-WhiteBox over the DEX baseline across all tasks.

The relative improvement is calculated as:
    Improvement (%) = ((Method_Value - Baseline_Value) / Baseline_Value) * 100

Metrics Visualized:
1. Mean Success Rate Improvement
2. Max Success Rate Improvement
3. Final Success Rate Improvement

The visualization shows:
- Positive values: Improvement over baseline (green/upward bars)
- Negative values: Degradation from baseline (red/downward bars)
- Zero line: Baseline performance reference

Data Source:
- Reads eval.csv files from exp_local/<task>/<method>/d<demo>/s<seed>[_blackdrops]/
- Uses seed 3 for NeedlePick DEX-BlackDROPS-WhiteBox (as specified)
- Uses latest available seeds for other methods/tasks

Usage:
    python Plots/relative_improvement.py [--root ./exp_local] [--demo 100] [--seed <seed>] [--save output.png]

Output:
    Saves high-resolution PNG images showing relative improvement percentages
    for each task and metric.
"""

import argparse
import os
import sys
from typing import Tuple, Optional, Dict, List
import math

try:
    import pandas as pd
except ImportError:
    pd = None

import csv
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def load_csv(path: str) -> Optional[list]:
    """Load CSV rows as list of dicts. Returns None if file missing."""
    if not os.path.exists(path):
        return None
    rows = []
    # Prefer pandas if available for robustness
    if pd is not None:
        try:
            df = pd.read_csv(path)
            rows = df.to_dict(orient='records')
            return rows
        except Exception:
            pass
    # Fallback to csv module
    try:
        with open(path, 'r', newline='') as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(r)
        return rows
    except Exception:
        return None


def to_float(v, default: float = math.nan) -> float:
    """Convert value to float, return default if conversion fails."""
    try:
        return float(v)
    except Exception:
        return default


def extract_series(rows: Optional[list], key_episode: str = 'episode', 
                   key_reward: str = 'episode_reward', 
                   key_sr: str = 'episode_sr') -> Tuple[list, list, list]:
    """Extract episode, reward, success rate lists from CSV rows."""
    if not rows:
        return [], [], []
    episodes, rewards, srs = [], [], []
    for r in rows:
        episodes.append(to_float(r.get(key_episode, math.nan)))
        rewards.append(to_float(r.get(key_reward, math.nan)))
        srs.append(to_float(r.get(key_sr, math.nan)))
    return episodes, rewards, srs


def find_available_seed(root: str, task: str, demo: int, method: str) -> Optional[int]:
    """Find available seed for a given method."""
    if method == 'DEX':
        base_dir = os.path.join(root, task, 'DEX', f'd{demo}')
        pattern = 's'
        suffix = ''
    elif method == 'DEX-BlackDROPS':
        base_dir = os.path.join(root, task, 'DEX-BlackDROPS', f'd{demo}')
        pattern = 's'
        suffix = '_blackdrops'
    elif method == 'DEX-BlackDROPS-WhiteBox':
        base_dir = os.path.join(root, task, 'DEX-BlackDROPS-WhiteBox', f'd{demo}')
        pattern = 's'
        suffix = '_blackdrops'
    else:
        return None
    
    if not os.path.exists(base_dir):
        return None
    
    seeds = []
    for item in os.listdir(base_dir):
        if item.startswith(pattern) and item.endswith(suffix):
            try:
                seed_str = item[len(pattern):].replace(suffix, '')
                seed_num = int(seed_str)
                eval_path = os.path.join(base_dir, item, 'eval.csv')
                if os.path.exists(eval_path):
                    seeds.append(seed_num)
            except ValueError:
                continue
    
    if not seeds:
        return None
    
    return max(seeds)


def calculate_statistics(srs: List[float]) -> Dict[str, float]:
    """Calculate summary statistics from success rate list."""
    if not srs or len(srs) == 0:
        return {'mean': 0.0, 'max': 0.0, 'final': 0.0}
    
    # Filter out NaN values
    valid_srs = [sr for sr in srs if not math.isnan(sr)]
    if not valid_srs:
        return {'mean': 0.0, 'max': 0.0, 'final': 0.0}
    
    mean_sr = sum(valid_srs) / len(valid_srs)
    max_sr = max(valid_srs)
    
    # Final SR: average of last 10% of episodes
    final_count = max(1, int(len(valid_srs) * 0.1))
    final_sr = sum(valid_srs[-final_count:]) / final_count
    
    return {
        'mean': mean_sr,
        'max': max_sr,
        'final': final_sr
    }


def load_task_data(root: str, task: str, demo: int, 
                   seed: Optional[int] = None,
                   whitebox_seed: Optional[int] = None) -> Dict[str, Dict[str, float]]:
    """
    Load evaluation data for all three methods for a given task.
    
    Args:
        root: Root directory for experiments
        task: Task name
        demo: Number of demos
        seed: Optional seed to use for DEX and DEX-BlackDROPS
        whitebox_seed: Optional seed to use for DEX-BlackDROPS-WhiteBox (overrides seed)
    """
    methods = ['DEX', 'DEX-BlackDROPS', 'DEX-BlackDROPS-WhiteBox']
    results = {}
    
    for method in methods:
        # Find available seed
        available_seed = find_available_seed(root, task, demo, method)
        if available_seed is None:
            results[method] = {'mean': 0.0, 'max': 0.0, 'final': 0.0}
            continue
        
        # Determine which seed to use
        if method == 'DEX-BlackDROPS-WhiteBox' and whitebox_seed is not None:
            use_seed = whitebox_seed if whitebox_seed <= available_seed else available_seed
        elif seed is not None:
            use_seed = seed if seed <= available_seed else available_seed
        else:
            use_seed = available_seed
        
        # Build path
        if method == 'DEX':
            eval_path = os.path.join(root, task, 'DEX', f'd{demo}', f's{use_seed}', 'eval.csv')
        elif method == 'DEX-BlackDROPS':
            eval_path = os.path.join(root, task, 'DEX-BlackDROPS', f'd{demo}', 
                                   f's{use_seed}_blackdrops', 'eval.csv')
        else:  # DEX-BlackDROPS-WhiteBox
            eval_path = os.path.join(root, task, 'DEX-BlackDROPS-WhiteBox', f'd{demo}', 
                                   f's{use_seed}_blackdrops', 'eval.csv')
        
        # Load and process data
        eval_data = load_csv(eval_path)
        _, _, srs = extract_series(eval_data)
        results[method] = calculate_statistics(srs)
    
    return results


def calculate_improvement(baseline_value: float, method_value: float) -> float:
    """
    Calculate relative improvement percentage.
    
    Args:
        baseline_value: Baseline (DEX) value
        method_value: Method (DEX-BlackDROPS or DEX-BlackDROPS-WhiteBox) value
    
    Returns:
        Improvement percentage (positive = improvement, negative = degradation)
    """
    if baseline_value == 0:
        return 0.0
    return ((method_value - baseline_value) / baseline_value) * 100


def main():
    """Main function to generate relative improvement visualization."""
    ap = argparse.ArgumentParser(
        description='Generate relative improvement over baseline visualization'
    )
    ap.add_argument('--root', type=str, default='./exp_local', 
                   help='Experiments root directory')
    ap.add_argument('--demo', type=int, default=100, 
                   help='Number of demos used (directory component)')
    ap.add_argument('--seed', type=int, default=None, 
                   help='Seed to use for DEX and DEX-BlackDROPS (if not specified, uses latest)')
    ap.add_argument('--whitebox-seed', type=int, default=3, 
                   help='Seed to use for DEX-BlackDROPS-WhiteBox (default: 3 for NeedlePick)')
    ap.add_argument('--save', type=str, default='relative_improvement.png', 
                   help='Output plot filename')
    ap.add_argument('--show', action='store_true', 
                   help='Show plot interactively')
    
    args = ap.parse_args()
    
    # Define all tasks
    tasks = ['NeedlePick-v0', 'PegTransfer-v0', 'GauzeRetrieve-v0']
    task_labels = ['NeedlePick', 'PegTransfer', 'GauzeRetrieve']
    
    # Set seaborn style for better quality plots
    sns.set_style("whitegrid")
    sns.set_palette("husl")
    plt.rcParams['figure.dpi'] = 100
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10
    plt.rcParams['figure.titlesize'] = 14
    
    # Define methods to compare (excluding baseline DEX)
    methods = ['DEX-BlackDROPS', 'DEX-BlackDROPS-WhiteBox']
    method_labels = ['DEX-BlackDROPS', 'DEX-BlackDROPS-WhiteBox']
    colors = ['#F24236', '#06A77D']  # Red/Orange, Green
    
    # Load data for all tasks
    all_data = {}
    for task in tasks:
        print(f'Loading data for {task}...')
        # Use seed 3 for NeedlePick WhiteBox, otherwise use default
        whitebox_seed = args.whitebox_seed if task == 'NeedlePick-v0' else args.seed
        all_data[task] = load_task_data(args.root, task, args.demo, args.seed, whitebox_seed)
    
    # Calculate improvements
    metrics = ['mean', 'max', 'final']
    metric_labels = ['Mean Success Rate', 'Max Success Rate', 'Final Success Rate']
    
    # Prepare improvement data
    improvement_data = {}
    for task in tasks:
        improvement_data[task] = {}
        baseline_stats = all_data[task]['DEX']
        for method in methods:
            improvement_data[task][method] = {}
            method_stats = all_data[task][method]
            for metric in metrics:
                improvement_data[task][method][metric] = calculate_improvement(
                    baseline_stats[metric], method_stats[metric]
                )
    
    # Create figure with 3 subplots (one for each metric)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.patch.set_facecolor('white')
    
    # Set up bar positions
    x = np.arange(len(task_labels))  # Task positions
    width = 0.35  # Width of bars
    spacing = 0.05  # Spacing between groups
    
    # Plot each metric
    for metric_idx, (metric, metric_label) in enumerate(zip(metrics, metric_labels)):
        ax = axes[metric_idx]
        
        # Collect improvement data for this metric
        method_improvements = []
        for method in methods:
            method_data = []
            for task in tasks:
                method_data.append(improvement_data[task][method][metric])
            method_improvements.append(method_data)
        
        # Create bars for each method
        for i, (method, method_label, color) in enumerate(zip(methods, method_labels, colors)):
            offset = (i - 0.5) * (width + spacing)  # Center bars around x positions
            bars = ax.bar(x + offset, method_improvements[i], width, 
                         label=method_label, color=color, alpha=0.85, 
                         edgecolor='white', linewidth=2.0)
            
            # Add value labels on top/bottom of bars
            for j, (bar, value) in enumerate(zip(bars, method_improvements[i])):
                height = bar.get_height()
                if height >= 0:
                    # Positive improvement - label on top
                    ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                           f'+{value:.1f}%',
                           ha='center', va='bottom', 
                           fontsize=10, fontweight='bold',
                           color='black')
                else:
                    # Negative improvement - label on bottom
                    ax.text(bar.get_x() + bar.get_width()/2., height - 2,
                           f'{value:.1f}%',
                           ha='center', va='top', 
                           fontsize=10, fontweight='bold',
                           color='black')
        
        # Customize subplot
        ax.set_ylabel('Improvement (%)', fontsize=12, fontweight='bold', labelpad=10)
        ax.set_title(metric_label, fontsize=13, fontweight='bold', pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(task_labels, fontsize=11, rotation=0, ha='center', fontweight='medium')
        
        # Set y-axis limits with some padding
        max_abs_value = max([abs(v) for method_data in method_improvements for v in method_data])
        y_max = max_abs_value * 1.3 if max_abs_value > 0 else 20
        y_min = -y_max * 0.3 if max_abs_value > 0 else -10
        ax.set_ylim(y_min, y_max)
        
        # Add zero line for reference
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5, alpha=0.8, zorder=0)
        
        # Enhanced grid styling
        ax.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.8)
        ax.set_axisbelow(True)
        
        # Remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.2)
        ax.spines['bottom'].set_linewidth(1.2)
        
        # Add legend only on first subplot
        if metric_idx == 0:
            ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
    
    # Add overall title
    seed_info = f"Seed: {args.seed}" if args.seed else "Latest seeds"
    whitebox_info = f"WhiteBox Seed: {args.whitebox_seed} (NeedlePick)"
    fig.suptitle(f'Relative Improvement Over DEX Baseline (d{args.demo})\n{seed_info} | {whitebox_info}', 
                 fontsize=16, fontweight='bold', y=0.98, 
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='#f0f0f0', alpha=0.8))
    
    # Adjust layout
    plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=2.0, w_pad=2.0)
    
    # Save/show
    if os.path.isabs(args.save):
        out_path = args.save
    else:
        # Save in the same directory as this script (Plots folder)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        out_path = os.path.join(script_dir, os.path.basename(args.save))
    
    # Ensure output directory exists
    output_dir = os.path.dirname(out_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f'\nPlot saved to: {out_path}')
    
    # Print improvement statistics table
    print('\n' + '='*90)
    print('RELATIVE IMPROVEMENT STATISTICS (%)')
    print('='*90)
    print(f"{'Task':<20} {'Method':<30} {'Mean SR':<15} {'Max SR':<15} {'Final SR':<15}")
    print('-'*90)
    
    for task, task_label in zip(tasks, task_labels):
        for method, method_label in zip(methods, method_labels):
            improvements = improvement_data[task][method]
            print(f'{task_label:<20} {method_label:<30} '
                  f'{improvements["mean"]:>13.2f}%  '
                  f'{improvements["max"]:>13.2f}%  '
                  f'{improvements["final"]:>13.2f}%')
        print('-'*90)
    
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()

