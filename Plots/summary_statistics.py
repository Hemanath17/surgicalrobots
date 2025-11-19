"""
Summary Statistics Bar Chart Visualization

This script generates a comprehensive bar chart comparing performance statistics
across all three tasks (NeedlePick-v0, PegTransfer-v0, GauzeRetrieve-v0) and
all three models (DEX, DEX-BlackDROPS, DEX-BlackDROPS-WhiteBox).

Metrics Visualized:
1. Mean Success Rate: Average success rate across all evaluation episodes
2. Max Success Rate: Maximum success rate achieved during training
3. Final Success Rate: Average success rate of the last 10% of episodes (convergence performance)

The visualization uses grouped bar charts where:
- X-axis: Tasks (NeedlePick-v0, PegTransfer-v0, GauzeRetrieve-v0)
- Y-axis: Success Rate (0.0 to 1.0, displayed as percentage)
- Groups: Three bars per task representing DEX, DEX-BlackDROPS, DEX-BlackDROPS-WhiteBox
- Colors: Blue (DEX), Orange (DEX-BlackDROPS), Green (DEX-BlackDROPS-WhiteBox)

Data Source:
- Reads eval.csv files from exp_local/<task>/<method>/d<demo>/s<seed>[_blackdrops]/
- Automatically detects available seeds for each method
- Uses latest available seed for each method if not specified

Usage:
    python Plots/summary_statistics.py [--root ./exp_local] [--demo 100] [--seed <seed>] [--save output.png]

Output:
    Saves a high-resolution PNG image to the Plots folder with three subplots
    showing Mean SR, Max SR, and Final SR comparisons.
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
    """
    Find available seed for a given method (DEX, DEX-BlackDROPS, or DEX-BlackDROPS-WhiteBox).
    
    Args:
        root: Root directory for experiments
        task: Task name (e.g., 'NeedlePick-v0')
        demo: Number of demos used
        method: Method name ('DEX', 'DEX-BlackDROPS', or 'DEX-BlackDROPS-WhiteBox')
    
    Returns:
        Latest available seed number, or None if not found
    """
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
    
    return max(seeds)  # Return latest available seed


def calculate_statistics(srs: List[float]) -> Dict[str, float]:
    """
    Calculate summary statistics from success rate list.
    
    Args:
        srs: List of success rates
    
    Returns:
        Dictionary with 'mean', 'max', and 'final' success rates
    """
    if not srs or len(srs) == 0:
        return {'mean': 0.0, 'max': 0.0, 'final': 0.0}
    
    # Filter out NaN values
    valid_srs = [sr for sr in srs if not math.isnan(sr)]
    if not valid_srs:
        return {'mean': 0.0, 'max': 0.0, 'final': 0.0}
    
    mean_sr = sum(valid_srs) / len(valid_srs)
    max_sr = max(valid_srs)
    
    # Final SR: average of last 10% of episodes (or last 3 if fewer than 30 episodes)
    final_count = max(1, int(len(valid_srs) * 0.1))
    final_sr = sum(valid_srs[-final_count:]) / final_count
    
    return {
        'mean': mean_sr,
        'max': max_sr,
        'final': final_sr
    }


def load_task_data(root: str, task: str, demo: int, seed: Optional[int] = None) -> Dict[str, Dict[str, float]]:
    """
    Load evaluation data for all three methods for a given task.
    
    Args:
        root: Root directory for experiments
        task: Task name
        demo: Number of demos
        seed: Optional seed to use (if None, uses latest available)
    
    Returns:
        Dictionary with method names as keys and statistics as values
    """
    methods = ['DEX', 'DEX-BlackDROPS', 'DEX-BlackDROPS-WhiteBox']
    results = {}
    
    for method in methods:
        # Find available seed
        available_seed = find_available_seed(root, task, demo, method)
        if available_seed is None:
            results[method] = {'mean': 0.0, 'max': 0.0, 'final': 0.0}
            continue
        
        # Use specified seed if available, otherwise use latest
        use_seed = seed if (seed is not None and seed <= available_seed) else available_seed
        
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


def main():
    """Main function to generate summary statistics bar chart."""
    ap = argparse.ArgumentParser(
        description='Generate summary statistics bar chart for all tasks and methods'
    )
    ap.add_argument('--root', type=str, default='./exp_local', 
                   help='Experiments root directory')
    ap.add_argument('--demo', type=int, default=100, 
                   help='Number of demos used (directory component)')
    ap.add_argument('--seed', type=int, default=None, 
                   help='Seed to use for all methods (if not specified, uses latest available)')
    ap.add_argument('--save', type=str, default='summary_statistics.png', 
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
    
    # Define methods in order: DEX > DEX-BlackDROPS > DEX-BlackDROPS-WhiteBox
    methods = ['DEX', 'DEX-BlackDROPS', 'DEX-BlackDROPS-WhiteBox']
    method_labels = ['DEX', 'DEX-BlackDROPS', 'DEX-BlackDROPS-WhiteBox']
    # Professional color palette: Blue, Orange, Green
    colors = ['#2E86AB', '#F24236', '#06A77D']  # Modern, vibrant colors
    
    # Load data for all tasks
    all_data = {}
    for task in tasks:
        print(f'Loading data for {task}...')
        all_data[task] = load_task_data(args.root, task, args.demo, args.seed)
    
    # Prepare data for plotting
    metrics = ['mean', 'max', 'final']
    metric_labels = ['Mean Success Rate', 'Max Success Rate', 'Final Success Rate']
    
    # Generate separate visualization for each task
    script_dir = os.path.dirname(os.path.abspath(__file__))
    seed_info = f"Seed: {args.seed}" if args.seed else "Latest seeds"
    
    for task, task_label in zip(tasks, task_labels):
        # Create figure with 3 subplots (one for each metric) for this task
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.patch.set_facecolor('white')
        
        # Set up bar positions (3 methods per metric)
        x = np.arange(len(methods))  # Method positions
        width = 0.65  # Width of bars
        
        # Plot each metric
        for metric_idx, (metric, metric_label) in enumerate(zip(metrics, metric_labels)):
            ax = axes[metric_idx]
            
            # Collect data for this metric and task
            method_values = []
            for method in methods:
                method_values.append(all_data[task][method][metric])
            
            # Create bars with seaborn styling
            bars = ax.bar(x, method_values, width, 
                         color=colors, alpha=0.85, 
                         edgecolor='white', linewidth=2.0,
                         capsize=0)
            
            # Add value labels on top of bars with better styling
            for bar, value in zip(bars, method_values):
                height = bar.get_height()
                # Use black text without background box
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.03,
                       f'{value:.1%}',
                       ha='center', va='bottom', 
                       fontsize=12, fontweight='bold',
                       color='black')
            
            # Customize subplot with seaborn styling
            ax.set_ylabel('Success Rate', fontsize=12, fontweight='bold', labelpad=10)
            ax.set_title(metric_label, fontsize=13, fontweight='bold', pad=15)
            ax.set_xticks(x)
            ax.set_xticklabels(method_labels, fontsize=11, rotation=0, ha='center', fontweight='medium')
            ax.set_ylim(0, 1.2)  # Leave room for value labels
            ax.set_yticks(np.arange(0, 1.3, 0.2))
            ax.set_yticklabels([f'{i:.0%}' for i in np.arange(0, 1.3, 0.2)], fontsize=10)
            
            # Enhanced grid styling
            ax.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.8)
            ax.set_axisbelow(True)
            
            # Add horizontal line at 100% for reference
            ax.axhline(y=1.0, color='#666666', linestyle='--', linewidth=1.5, alpha=0.6, zorder=0)
            
            # Remove top and right spines for cleaner look
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_linewidth(1.2)
            ax.spines['bottom'].set_linewidth(1.2)
        
        # Add overall title for this task with better styling
        fig.suptitle(f'{task_label} - Performance Summary Statistics (d{args.demo})\n{seed_info}', 
                     fontsize=16, fontweight='bold', y=0.98, 
                     bbox=dict(boxstyle='round,pad=0.5', facecolor='#f0f0f0', alpha=0.8))
        
        # Adjust layout with better spacing
        plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=2.0, w_pad=2.0)
        
        # Save this task's visualization
        task_filename = f'summary_statistics_{task_label.lower()}.png'
        if os.path.isabs(args.save):
            out_path = os.path.join(os.path.dirname(args.save), task_filename)
        else:
            out_path = os.path.join(script_dir, task_filename)
        
        # Ensure output directory exists
        output_dir = os.path.dirname(out_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
        print(f'Plot saved to: {out_path}')
        plt.close()  # Close figure to free memory
    
    # Print summary statistics table
    print('\n' + '='*80)
    print('SUMMARY STATISTICS TABLE')
    print('='*80)
    print(f"{'Task':<20} {'Method':<25} {'Mean SR':<12} {'Max SR':<12} {'Final SR':<12}")
    print('-'*80)
    
    for task, task_label in zip(tasks, task_labels):
        for method, method_label in zip(methods, method_labels):
            stats = all_data[task][method]
            print(f'{task_label:<20} {method_label:<25} '
                  f'{stats["mean"]:>10.2%}  {stats["max"]:>10.2%}  {stats["final"]:>10.2%}')
        print('-'*80)
    
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()

