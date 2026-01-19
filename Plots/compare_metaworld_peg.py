"""
Compare learning curves for PegTransfer-v0 task: DEX vs DEX+BD+WB+MW (Meta-World).

This script reads the CSV logs produced by training and generates
plots to visualize which agent learns better over time for PegTransfer-v0.

Default locations:
  - DEX:                    output_logs/PegTransfer/DEX/seed<seed>/
  - DEX+BD+WB+MW:           output_logs/PegTransfer/metaworld/seed<seed>/

It plots:
  1) Evaluation Episode Reward vs Episode
  2) Evaluation Success Rate vs Episode
"""

import argparse
import os
import sys
from typing import Tuple, Optional, List
import math

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import numpy as np
except ImportError:
    np = None

import csv
import matplotlib.pyplot as plt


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


def extract_series(rows: Optional[list], key_episode: str = 'episode', key_reward: str = 'episode_reward', key_sr: str = 'episode_sr') -> Tuple[list, list, list]:
    """Extract episode, reward, success rate lists from CSV rows."""
    if not rows:
        return [], [], []
    episodes, rewards, srs = [], [], []
    for r in rows:
        episodes.append(to_float(r.get(key_episode, math.nan)))
        rewards.append(to_float(r.get(key_reward, math.nan)))
        srs.append(to_float(r.get(key_sr, math.nan)))
    return episodes, rewards, srs


def find_all_available_seeds(root: str, task: str, method: str) -> list:
    """Find all available seeds for a given method."""
    task_folder = 'PegTransfer'
    
    # Check multiple possible locations for output_logs
    possible_roots = [
        os.path.join(root, 'output_logs'),
        os.path.join(root, 'DEX', 'output_logs'),
        os.path.join(os.path.dirname(root), 'output_logs'),
    ]
    
    seeds = []
    
    # Map method names to output_logs folder names
    method_folder_map = {
        'DEX': 'DEX',
        'DEX+BD+WB+MW': 'metaworld'
    }
    
    if method in method_folder_map:
        for output_logs_root in possible_roots:
            output_logs_root = os.path.abspath(output_logs_root)
            base_dir = os.path.join(output_logs_root, task_folder, method_folder_map[method])
            if os.path.exists(base_dir):
                for item in os.listdir(base_dir):
                    if item.startswith('seed'):
                        try:
                            seed_num = int(item[4:])
                            if seed_num not in seeds:  # Avoid duplicates
                                eval_path = os.path.join(base_dir, item, 'eval.csv')
                                train_path = os.path.join(base_dir, item, 'train.csv')
                                if os.path.exists(eval_path) or os.path.exists(train_path):
                                    seeds.append(seed_num)
                        except ValueError:
                            continue
    
    return sorted(seeds)


def build_path(root: str, task: str, method: str, seed: int) -> Optional[str]:
    """Build path for a specific method and seed."""
    task_folder = 'PegTransfer'
    
    # Check multiple possible locations for output_logs
    possible_roots = [
        os.path.join(root, 'output_logs'),
        os.path.join(root, 'DEX', 'output_logs'),
        os.path.join(os.path.dirname(root), 'output_logs'),
    ]
    
    method_folder_map = {
        'DEX': 'DEX',
        'DEX+BD+WB+MW': 'metaworld'
    }
    
    if method in method_folder_map:
        for output_logs_root in possible_roots:
            output_logs_root = os.path.abspath(output_logs_root)
            output_logs_dir = os.path.join(output_logs_root, task_folder, method_folder_map[method], f'seed{seed}')
            if os.path.exists(os.path.join(output_logs_dir, 'eval.csv')) or os.path.exists(os.path.join(output_logs_dir, 'train.csv')):
                return output_logs_dir
    
    return None


def interpolate_to_common_episodes(episodes_list: List[List[float]], values_list: List[List[float]]) -> Tuple[List[float], List[List[float]]]:
    """Interpolate all series to common episode points."""
    if not episodes_list or not values_list:
        return [], []
    
    # Find all unique episode points
    all_episodes = set()
    for eps in episodes_list:
        for ep in eps:
            if not math.isnan(ep):
                all_episodes.add(ep)
    
    if not all_episodes:
        return [], []
    
    common_episodes = sorted(all_episodes)
    interpolated_values = []
    
    for eps, vals in zip(episodes_list, values_list):
        interp_vals = []
        valid_eps = [e for e in eps if not math.isnan(e)]
        valid_vals = [v for e, v in zip(eps, vals) if not math.isnan(e)]
        
        if not valid_eps:
            interp_vals = [math.nan] * len(common_episodes)
        else:
            for target_ep in common_episodes:
                if target_ep <= valid_eps[0]:
                    interp_vals.append(valid_vals[0])
                elif target_ep >= valid_eps[-1]:
                    interp_vals.append(valid_vals[-1])
                else:
                    for i in range(len(valid_eps) - 1):
                        if valid_eps[i] <= target_ep <= valid_eps[i + 1]:
                            t = (target_ep - valid_eps[i]) / (valid_eps[i + 1] - valid_eps[i])
                            interp_vals.append(valid_vals[i] * (1 - t) + valid_vals[i + 1] * t)
                            break
                    else:
                        interp_vals.append(valid_vals[-1])
        
        interpolated_values.append(interp_vals)
    
    return common_episodes, interpolated_values


def compute_mean_std(values_list: List[List[float]]) -> Tuple[List[float], List[float]]:
    """Compute mean and std across multiple series."""
    if not values_list:
        return [], []
    
    min_len = min(len(v) for v in values_list)
    if min_len == 0:
        return [], []
    
    truncated = [v[:min_len] for v in values_list]
    
    if np is not None:
        mean_vals = np.mean(truncated, axis=0).tolist()
        std_vals = np.std(truncated, axis=0, ddof=1).tolist()
    else:
        mean_vals = []
        std_vals = []
        for i in range(min_len):
            col_vals = [v[i] for v in truncated if not math.isnan(v[i])]
            if col_vals:
                mean_vals.append(sum(col_vals) / len(col_vals))
                if len(col_vals) > 1:
                    variance = sum((x - mean_vals[-1]) ** 2 for x in col_vals) / (len(col_vals) - 1)
                    std_vals.append(math.sqrt(variance))
                else:
                    std_vals.append(0.0)
            else:
                mean_vals.append(math.nan)
                std_vals.append(math.nan)
    
    return mean_vals, std_vals


def main():
    TASK = 'PegTransfer-v0'
    
    ap = argparse.ArgumentParser(description=f'Compare DEX vs DEX+BD+WB+MW learning curves for {TASK}')
    ap.add_argument('--root', type=str, default='.', help='Root directory (should contain output_logs/)')
    ap.add_argument('--dex-seeds', nargs='+', type=int, default=None, help='List of seeds for DEX to average')
    ap.add_argument('--mw-seeds', nargs='+', type=int, default=None, help='List of seeds for DEX+BD+WB+MW to average')
    ap.add_argument('--save', type=str, default='compare_metaworld_peg.png', help='Output plot filename')
    ap.add_argument('--show', action='store_true', help='Show plot interactively')

    args = ap.parse_args()

    # Find all available seeds
    all_dex_seeds = find_all_available_seeds(args.root, TASK, 'DEX')
    all_mw_seeds = find_all_available_seeds(args.root, TASK, 'DEX+BD+WB+MW')
    
    # Determine which seeds to use
    if args.dex_seeds:
        dex_seeds = [s for s in args.dex_seeds if s in all_dex_seeds]
    else:
        dex_seeds = [s for s in [1, 2, 3] if s in all_dex_seeds]
        if not dex_seeds:
            dex_seeds = all_dex_seeds[:3] if len(all_dex_seeds) > 0 else []
    
    if args.mw_seeds:
        mw_seeds = [s for s in args.mw_seeds if s in all_mw_seeds]
    else:
        mw_seeds = [s for s in [1, 2] if s in all_mw_seeds]
        if not mw_seeds:
            mw_seeds = all_mw_seeds[:2] if len(all_mw_seeds) > 0 else []
    
    print(f'Using seeds - DEX: {dex_seeds}, DEX+BD+WB+MW: {mw_seeds}')
    
    # Load data from all seeds for each method
    dex_episodes_list, dex_rewards_list, dex_sr_list = [], [], []
    mw_episodes_list, mw_rewards_list, mw_sr_list = [], [], []
    
    # Load DEX data
    for seed in dex_seeds:
        dex_dir = build_path(args.root, TASK, 'DEX', seed)
        if dex_dir:
            eval_path = os.path.join(dex_dir, 'eval.csv')
            eval_data = load_csv(eval_path)
            if eval_data:
                ep, rw, sr = extract_series(eval_data)
                if ep and rw and sr:
                    dex_episodes_list.append(ep)
                    dex_rewards_list.append(rw)
                    dex_sr_list.append(sr)
    
    # Load DEX+BD+WB+MW data
    for seed in mw_seeds:
        mw_dir = build_path(args.root, TASK, 'DEX+BD+WB+MW', seed)
        if mw_dir:
            eval_path = os.path.join(mw_dir, 'eval.csv')
            eval_data = load_csv(eval_path)
            if eval_data:
                ep, rw, sr = extract_series(eval_data)
                if ep and rw and sr:
                    mw_episodes_list.append(ep)
                    mw_rewards_list.append(rw)
                    mw_sr_list.append(sr)

    if not (dex_episodes_list or mw_episodes_list):
        print('No eval.csv found for any agent.')
        sys.exit(1)

    # Interpolate and compute averages
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Eval Episode Reward vs Episode
    ax = axes[0]
    
    if dex_episodes_list:
        common_ep, interp_rewards = interpolate_to_common_episodes(dex_episodes_list, dex_rewards_list)
        if common_ep and interp_rewards:
            mean_rw, std_rw = compute_mean_std(interp_rewards)
            ax.plot(common_ep, mean_rw, label='DEX', color='tab:blue', linewidth=2)
            if len(interp_rewards) > 1:
                ax.fill_between(common_ep, 
                               [m - s for m, s in zip(mean_rw, std_rw)],
                               [m + s for m, s in zip(mean_rw, std_rw)],
                               color='tab:blue', alpha=0.2)
    
    if mw_episodes_list:
        common_ep, interp_rewards = interpolate_to_common_episodes(mw_episodes_list, mw_rewards_list)
        if common_ep and interp_rewards:
            mean_rw, std_rw = compute_mean_std(interp_rewards)
            ax.plot(common_ep, mean_rw, label='DEX+BD+WB+MW', color='tab:green', linewidth=2)
            if len(interp_rewards) > 1:
                ax.fill_between(common_ep, 
                               [m - s for m, s in zip(mean_rw, std_rw)],
                               [m + s for m, s in zip(mean_rw, std_rw)],
                               color='tab:green', alpha=0.2)
    
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Evaluation Episode Reward', fontsize=12)
    ax.set_title(f'{TASK}: Reward Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)

    # Right: Eval Success Rate vs Episode
    ax = axes[1]
    
    if dex_episodes_list:
        common_ep, interp_srs = interpolate_to_common_episodes(dex_episodes_list, dex_sr_list)
        if common_ep and interp_srs:
            mean_sr, std_sr = compute_mean_std(interp_srs)
            ax.plot(common_ep, mean_sr, label='DEX', color='tab:blue', linewidth=2)
            if len(interp_srs) > 1:
                ax.fill_between(common_ep, 
                               [m - s for m, s in zip(mean_sr, std_sr)],
                               [m + s for m, s in zip(mean_sr, std_sr)],
                               color='tab:blue', alpha=0.2)
    
    if mw_episodes_list:
        common_ep, interp_srs = interpolate_to_common_episodes(mw_episodes_list, mw_sr_list)
        if common_ep and interp_srs:
            mean_sr, std_sr = compute_mean_std(interp_srs)
            ax.plot(common_ep, mean_sr, label='DEX+BD+WB+MW', color='tab:green', linewidth=2)
            if len(interp_srs) > 1:
                ax.fill_between(common_ep, 
                               [m - s for m, s in zip(mean_sr, std_sr)],
                               [m + s for m, s in zip(mean_sr, std_sr)],
                               color='tab:green', alpha=0.2)
    
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Evaluation Success Rate', fontsize=12)
    ax.set_title(f'{TASK}: Success Rate Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.1])

    plt.tight_layout()
    
    if args.save:
        plt.savefig(args.save, dpi=150, bbox_inches='tight')
        print(f'Plot saved to {args.save}')
    
    if args.show:
        plt.show()
    else:
        plt.close()


if __name__ == '__main__':
    main()

