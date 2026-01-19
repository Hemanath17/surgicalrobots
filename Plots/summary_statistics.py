"""
Summary Statistics Bar Chart Visualization

This script generates a comprehensive bar chart comparing performance statistics
across all three tasks (NeedlePick-v0, PegTransfer-v0, GauzeRetrieve-v0) and
all five models (DEX, DEX-BlackDROPS, meta_dex, DEX-BlackDROPS-WhiteBox, metaworld).

Metrics Visualized:
1. Mean Success Rate: Average success rate across all evaluation episodes

The visualization uses bar charts where:
- X-axis: Methods (DEX, DEX-BlackDROPS, meta_dex, DEX-BlackDROPS-WhiteBox, metaworld)
- Y-axis: Success Rate (0.0 to 1.0, displayed as percentage)
- Colors: Blue (DEX), Red (DEX-BlackDROPS), Black (meta_dex), Green (DEX-BlackDROPS-WhiteBox), Orange (metaworld)

Data Source:
- Reads eval.csv files from output_logs/<task>/<method>/seed<seed>/eval.csv
- DEX uses seeds 1, 2, 3
- Other methods use seeds 100, 101, 102
- Averages across specified seeds for each method

Usage:
    python Plots/summary_statistics.py [--root .] [--demo 100] [--save output.png]

Output:
    Saves a high-resolution PNG image to the Plots folder for each task
    showing Mean Success Rate comparisons.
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


def get_task_folder_name(task: str) -> str:
    """Map task name to output_logs folder name."""
    task_mapping = {
        'NeedlePick-v0': 'NeedlePick',
        'PegTransfer-v0': 'PegTransfer',
        'GauzeRetrieve-v0': 'Gauzeretrieve'
    }
    return task_mapping.get(task, task.replace('-v0', ''))


def get_method_folder_name(method: str) -> str:
    """Map method name to output_logs folder name."""
    method_mapping = {
        'DEX': 'DEX',
        'DEX-BlackDROPS': 'DEX_BD',
        'meta_dex': 'meta_dex',
        'DEX-BlackDROPS-WhiteBox': 'DEX_BD_WB',
        'metaworld': 'metaworld'
    }
    return method_mapping.get(method, method)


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


def load_task_data(root: str, task: str, demo: int) -> Dict[str, Dict[str, float]]:
    """
    Load evaluation data for all five methods for a given task, averaging across specified seeds.
    
    Args:
        root: Root directory (should be DEX folder containing output_logs)
        task: Task name
        demo: Number of demos (kept for compatibility, not used with output_logs)
    
    Returns:
        Dictionary with method names as keys and statistics as values (averaged across seeds)
    """
    methods = ['DEX', 'DEX-BlackDROPS', 'meta_dex', 'DEX-BlackDROPS-WhiteBox', 'metaworld']
    results = {}
    task_folder = get_task_folder_name(task)
    output_logs_root = os.path.join(root, 'output_logs')
    
    for method in methods:
        # Define seeds to use: DEX uses 1,2,3; others use 100,101,102
        if method == 'DEX':
            seeds_to_use = [1, 2, 3]
        else:
            seeds_to_use = [100, 101, 102]
        
        method_folder = get_method_folder_name(method)
        
        # Load data from all seeds and collect statistics
        all_stats = []
        for use_seed in seeds_to_use:
            eval_path = os.path.join(output_logs_root, task_folder, method_folder, f'seed{use_seed}', 'eval.csv')
            eval_data = load_csv(eval_path)
            if eval_data:
                _, _, srs = extract_series(eval_data)
                stats = calculate_statistics(srs)
                all_stats.append(stats)
        
        if not all_stats:
            results[method] = {'mean': 0.0, 'max': 0.0, 'final': 0.0}
            continue
        
        # Average statistics across all seeds
        avg_stats = {
            'mean': sum(s['mean'] for s in all_stats) / len(all_stats),
            'max': sum(s['max'] for s in all_stats) / len(all_stats),
            'final': sum(s['final'] for s in all_stats) / len(all_stats)
        }
        results[method] = avg_stats
    
    return results


def main():
    """Main function to generate summary statistics bar chart."""
    ap = argparse.ArgumentParser(
        description='Generate summary statistics bar chart for all tasks and methods'
    )
    ap.add_argument('--root', type=str, default='.', 
                   help='Root directory (should be DEX folder containing output_logs)')
    ap.add_argument('--demo', type=int, default=100, 
                   help='Number of demos used (directory component, kept for compatibility)')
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
    plt.rcParams['figure.dpi'] = 100
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10
    plt.rcParams['figure.titlesize'] = 14
    
    # Define methods in order: DEX, DEX-BlackDROPS, meta_dex, DEX-BlackDROPS-WhiteBox, metaworld
    methods = ['DEX', 'DEX-BlackDROPS', 'meta_dex', 'DEX-BlackDROPS-WhiteBox', 'metaworld']
    method_labels = ['DEX', 'DEX-BLACKDROPS', 'META_DEX', 'DEX-BLACKDROPS-WHITEBOX', 'METAWORLD']
    # Color palette: Blue, Red, Black, Green, Orange
    colors = ['#2E86AB', '#F24236', '#000000', '#06A77D', '#FF8C00']
    
    # Load data for all tasks
    all_data = {}
    for task in tasks:
        print(f'Loading data for {task}...')
        all_data[task] = load_task_data(args.root, task, args.demo)
    
    # Generate separate visualization for each task
    script_dir = os.path.dirname(os.path.abspath(__file__))
    seed_info = "DEX: seeds 1,2,3 | Others: seeds 100,101,102"
    
    for task, task_label in zip(tasks, task_labels):
        # Create figure with single subplot for Mean SR
        fig, ax = plt.subplots(1, 1, figsize=(12, 7))
        fig.patch.set_facecolor('white')
        
        # Set up bar positions (5 methods)
        x = np.arange(len(methods))  # Method positions
        width = 0.7  # Width of bars
        
        # Collect data for Mean SR and task
        method_values = []
        for method in methods:
            method_values.append(all_data[task][method]['mean'])
        
        # Create bars with seaborn styling
        bars = ax.bar(x, method_values, width, 
                     color=colors, alpha=0.85, 
                     edgecolor='white', linewidth=2.0,
                     capsize=0)
        
        # Add value labels on top of bars with better styling
        max_value = max(method_values) if method_values else 1.0
        y_max = max(1.0, max_value * 1.25)  # Ensure enough room for labels
        
        for i, (bar, value, method) in enumerate(zip(bars, method_values, methods)):
            height = bar.get_height()
            
            # Check if this is meta_dex (black bar) by method name
            is_meta_dex = method == 'meta_dex'
            
            # Position label above the bar with consistent spacing
            label_offset = max(0.02, y_max * 0.02)  # At least 2% of y_max or 0.02
            label_y = height + label_offset
            
            # For meta_dex (black bar), use white text on white background box for visibility
            # For others, use black text
            if is_meta_dex:
                # White text on white background box for maximum visibility on black bar
                ax.text(bar.get_x() + bar.get_width()/2., label_y,
                       f'{value:.1%}',
                       ha='center', va='bottom', 
                       fontsize=12, fontweight='bold',
                       color='black',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='black', linewidth=1.5, alpha=0.95))
            else:
                # Black text for other bars
                ax.text(bar.get_x() + bar.get_width()/2., label_y,
                       f'{value:.1%}',
                       ha='center', va='bottom', 
                       fontsize=12, fontweight='bold',
                       color='black')
        
        # Customize subplot with seaborn styling
        ax.set_ylabel('Mean Success Rate', fontsize=13, fontweight='bold', labelpad=10)
        ax.set_title('Mean Success Rate Comparison', fontsize=14, fontweight='bold', pad=15)
        ax.set_xticks(x)
        ax.set_xticklabels(method_labels, fontsize=10, rotation=15, ha='right', fontweight='medium')
        ax.set_ylim(0, y_max)  # Dynamic ylim based on max value
        # Set y-ticks dynamically based on y_max
        y_tick_step = 0.2 if y_max <= 1.2 else 0.25
        y_ticks = np.arange(0, y_max + y_tick_step, y_tick_step)
        ax.set_yticks(y_ticks)
        ax.set_yticklabels([f'{i:.0%}' for i in y_ticks], fontsize=10)
        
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
        fig.suptitle(f'{task_label} - Mean Success Rate Comparison\n{seed_info}', 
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
    print('\n' + '='*90)
    print('SUMMARY STATISTICS TABLE')
    print('='*90)
    print(f"{'Task':<20} {'Method':<30} {'Mean SR':<12}")
    print('-'*90)
    
    for task, task_label in zip(tasks, task_labels):
        for method, method_label in zip(methods, method_labels):
            stats = all_data[task][method]
            print(f'{task_label:<20} {method_label:<30} '
                  f'{stats["mean"]:>10.2%}')
        print('-'*90)
    
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()

