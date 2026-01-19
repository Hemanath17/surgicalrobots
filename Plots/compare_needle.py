"""
Compare learning curves for NeedlePick-v0 task: DEX vs DEX-BlackDROPS vs DEX-BlackDROPS-WhiteBox.

This script reads the CSV logs produced by training and generates
plots to visualize which agent learns better over time for NeedlePick-v0.

Default locations:
  - DEX:                    exp_local/NeedlePick-v0/DEX/d<demo>/s<seed>/
  - DEX-BlackDROPS:         exp_local/NeedlePick-v0/DEX-BlackDROPS/d<demo>/s<seed>_blackdrops/
  - DEX-BlackDROPS-WhiteBox: exp_local/NeedlePick-v0/DEX-BlackDROPS-WhiteBox/d<demo>/s<seed>_blackdrops/

It plots:
  1) Evaluation Episode Reward vs Episode
  2) Evaluation Success Rate vs Episode
Optionally (if found), it also overlays smoothed training rewards.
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


def moving_average(values: list, window: int = 5) -> list:
    if not values or window <= 1:
        return values
    out = []
    acc = 0.0
    q = []
    for v in values:
        q.append(v)
        acc += v
        if len(q) > window:
            acc -= q.pop(0)
        out.append(acc / len(q))
    return out


def get_task_folder_name(task: str) -> str:
    """Map task name to output_logs folder name."""
    task_mapping = {
        'NeedlePick-v0': 'NeedlePick',
        'PegTransfer-v0': 'PegTransfer',
        'GauzeRetrieve-v0': 'Gauzeretrieve'
    }
    return task_mapping.get(task, task.replace('-v0', ''))


def find_latest_whitebox_seed(root: str, task: str, demo: int) -> Optional[int]:
    """Find the latest available seed for DEX-BlackDROPS-WhiteBox training from output_logs/."""
    # Map task name to folder name
    task_folder = get_task_folder_name(task)
    
    # Check output_logs/ first (new location)
    output_logs_root = os.path.join(os.path.dirname(root), 'output_logs') if 'exp_local' in root else os.path.join(root, '..', 'output_logs')
    output_logs_root = os.path.abspath(output_logs_root)
    whitebox_base = os.path.join(output_logs_root, task_folder, 'DEX_BD_WB')
    
    seeds = []
    if os.path.exists(whitebox_base):
        for item in os.listdir(whitebox_base):
            if item.startswith('seed'):
                try:
                    seed_num = int(item[4:])  # Remove 'seed' prefix
                    # Check if eval.csv exists (indicates training completed or in progress)
                    eval_path = os.path.join(whitebox_base, item, 'eval.csv')
                    train_path = os.path.join(whitebox_base, item, 'train.csv')
                    # Accept if either eval.csv or train.csv exists (training might be in progress)
                    if os.path.exists(eval_path) or os.path.exists(train_path):
                        seeds.append(seed_num)
                except ValueError:
                    continue
    
    # Fallback to old exp_local location if output_logs not found
    if not seeds:
        old_whitebox_base = os.path.join(root, task, 'DEX-BlackDROPS-WhiteBox', f'd{demo}')
        if os.path.exists(old_whitebox_base):
            for item in os.listdir(old_whitebox_base):
                if item.startswith('s') and item.endswith('_blackdrops'):
                    try:
                        seed_num = int(item[1:].replace('_blackdrops', ''))
                        eval_path = os.path.join(old_whitebox_base, item, 'eval.csv')
                        if os.path.exists(eval_path):
                            seeds.append(seed_num)
                    except ValueError:
                        continue
    
    if not seeds:
        return None
    
    return max(seeds)


def find_all_available_seeds(root: str, task: str, demo: int, method: str) -> list:
    """Find all available seeds for a given method. Checks output_logs/ first, then exp_local/."""
    task_folder = get_task_folder_name(task)
    # Resolve output_logs path: check if root is exp_local or current directory
    root_abs = os.path.abspath(root)
    if 'exp_local' in root:
        # If root contains exp_local, output_logs is in parent directory
        output_logs_root = os.path.join(os.path.dirname(root_abs), 'output_logs')
    else:
        # If root is current directory (.), output_logs is in the same directory
        output_logs_root = os.path.join(root_abs, 'output_logs')
    output_logs_root = os.path.abspath(output_logs_root)
    
    seeds = []
    
    # Map method names to output_logs folder names
    method_folder_map = {
        'DEX': 'DEX',
        'DEX-BlackDROPS': 'DEX_BD',
        'DEX-BlackDROPS-WhiteBox': 'DEX_BD_WB',
        'meta_dex': 'meta_dex',
        'metaworld': 'metaworld'
    }
    
    # Check output_logs/ first for all methods
    if method in method_folder_map:
        base_dir = os.path.join(output_logs_root, task_folder, method_folder_map[method])
        if os.path.exists(base_dir):
            for item in os.listdir(base_dir):
                if item.startswith('seed'):
                    try:
                        seed_num = int(item[4:])  # Remove 'seed' prefix
                        eval_path = os.path.join(base_dir, item, 'eval.csv')
                        train_path = os.path.join(base_dir, item, 'train.csv')
                        if os.path.exists(eval_path) or os.path.exists(train_path):
                            seeds.append(seed_num)
                    except ValueError:
                        continue
    
    # Fallback to old exp_local location if no seeds found in output_logs
    if not seeds:
        if method == 'DEX-BlackDROPS-WhiteBox':
            old_base_dir = os.path.join(root, task, 'DEX-BlackDROPS-WhiteBox', f'd{demo}')
            if os.path.exists(old_base_dir):
                for item in os.listdir(old_base_dir):
                    if item.startswith('s') and item.endswith('_blackdrops'):
                        try:
                            seed_num = int(item[1:].replace('_blackdrops', ''))
                            eval_path = os.path.join(old_base_dir, item, 'eval.csv')
                            if os.path.exists(eval_path):
                                seeds.append(seed_num)
                        except ValueError:
                            continue
        elif method == 'DEX':
            base_dir = os.path.join(root, task, 'DEX', f'd{demo}')
            if os.path.exists(base_dir):
                for item in os.listdir(base_dir):
                    if item.startswith('s'):
                        # Check alternate suffix first
                        if item.endswith('_blackdrops'):
                            try:
                                seed_str = item[1:].replace('_blackdrops', '')
                                seed_num = int(seed_str)
                                eval_path = os.path.join(base_dir, item, 'eval.csv')
                                if os.path.exists(eval_path):
                                    seeds.append(seed_num)
                            except ValueError:
                                continue
                        # Check primary suffix
                        elif not item.endswith('_blackdrops'):
                            try:
                                seed_str = item[1:]
                                seed_num = int(seed_str)
                                eval_path = os.path.join(base_dir, item, 'eval.csv')
                                if os.path.exists(eval_path):
                                    seeds.append(seed_num)
                            except ValueError:
                                continue
        elif method == 'DEX-BlackDROPS':
            base_dir = os.path.join(root, task, 'DEX-BlackDROPS', f'd{demo}')
            if os.path.exists(base_dir):
                for item in os.listdir(base_dir):
                    if item.startswith('s') and item.endswith('_blackdrops'):
                        try:
                            seed_str = item[1:].replace('_blackdrops', '')
                            seed_num = int(seed_str)
                            eval_path = os.path.join(base_dir, item, 'eval.csv')
                            if os.path.exists(eval_path):
                                seeds.append(seed_num)
                        except ValueError:
                            continue
    
    return sorted(seeds)

def find_available_seed(root: str, task: str, demo: int, method: str) -> Optional[int]:
    """Find available seed for a given method (DEX, DEX-BlackDROPS, or DEX-BlackDROPS-WhiteBox)."""
    # For WhiteBox, check output_logs/ first
    if method == 'DEX-BlackDROPS-WhiteBox':
        task_folder = get_task_folder_name(task)
        output_logs_root = os.path.join(os.path.dirname(root), 'output_logs') if 'exp_local' in root else os.path.join(root, '..', 'output_logs')
        output_logs_root = os.path.abspath(output_logs_root)
        base_dir = os.path.join(output_logs_root, task_folder, 'DEX_BD_WB')
        pattern = 'seed'
        suffix = ''
        alt_suffix = None
        
        if os.path.exists(base_dir):
            seeds = []
            for item in os.listdir(base_dir):
                if item.startswith(pattern):
                    try:
                        seed_num = int(item[len(pattern):])  # Remove 'seed' prefix
                        eval_path = os.path.join(base_dir, item, 'eval.csv')
                        train_path = os.path.join(base_dir, item, 'train.csv')
                        # Accept if either eval.csv or train.csv exists
                        if os.path.exists(eval_path) or os.path.exists(train_path):
                            seeds.append(seed_num)
                    except ValueError:
                        continue
            if seeds:
                return max(seeds)
        
        # Fallback to old exp_local location
        base_dir = os.path.join(root, task, 'DEX-BlackDROPS-WhiteBox', f'd{demo}')
        pattern = 's'
        suffix = '_blackdrops'
        alt_suffix = None
    elif method == 'DEX':
        base_dir = os.path.join(root, task, 'DEX', f'd{demo}')
        pattern = 's'
        suffix = ''
        alt_suffix = '_blackdrops'
    elif method == 'DEX-BlackDROPS':
        base_dir = os.path.join(root, task, 'DEX-BlackDROPS', f'd{demo}')
        pattern = 's'
        suffix = '_blackdrops'
        alt_suffix = None
    else:
        return None
    
    if not os.path.exists(base_dir):
        return None
    
    seeds = []
    for item in os.listdir(base_dir):
        if item.startswith(pattern):
            # Check alternate suffix first (more specific, for DEX with _blackdrops)
            if alt_suffix and item.endswith(alt_suffix):
                try:
                    seed_str = item[len(pattern):].replace(alt_suffix, '')
                    seed_num_alt = int(seed_str)
                    eval_path = os.path.join(base_dir, item, 'eval.csv')
                    if os.path.exists(eval_path):
                        seeds.append(seed_num_alt)
                except ValueError:
                    continue
            # Check primary suffix (only if alt didn't match)
            elif item.endswith(suffix):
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


def build_path(root: str, task: str, demo: int, method: str, seed: int) -> Optional[str]:
    """Build path for a specific method and seed. Checks output_logs/ first, then exp_local/."""
    task_folder = get_task_folder_name(task)
    # Resolve output_logs path: check if root is exp_local or current directory
    root_abs = os.path.abspath(root)
    if 'exp_local' in root:
        # If root contains exp_local, output_logs is in parent directory
        output_logs_root = os.path.join(os.path.dirname(root_abs), 'output_logs')
    else:
        # If root is current directory (.), output_logs is in the same directory
        output_logs_root = os.path.join(root_abs, 'output_logs')
    output_logs_root = os.path.abspath(output_logs_root)
    
    # Map method names to output_logs folder names
    method_folder_map = {
        'DEX': 'DEX',
        'DEX-BlackDROPS': 'DEX_BD',
        'DEX-BlackDROPS-WhiteBox': 'DEX_BD_WB',
        'meta_dex': 'meta_dex',
        'metaworld': 'metaworld'
    }
    
    # Check output_logs/ first for all methods
    if method in method_folder_map:
        output_logs_dir = os.path.join(output_logs_root, task_folder, method_folder_map[method], f'seed{seed}')
        if os.path.exists(os.path.join(output_logs_dir, 'eval.csv')) or os.path.exists(os.path.join(output_logs_dir, 'train.csv')):
            return output_logs_dir
    
    # Fallback to old exp_local location (only for DEX, DEX-BlackDROPS, DEX-BlackDROPS-WhiteBox)
    if method == 'DEX':
        exp_local_dir = os.path.join(root, task, 'DEX', f'd{demo}', f's{seed}')
        alt_exp_local_dir = os.path.join(root, task, 'DEX', f'd{demo}', f's{seed}_blackdrops')
        if os.path.exists(os.path.join(exp_local_dir, 'eval.csv')):
            return exp_local_dir
        elif os.path.exists(os.path.join(alt_exp_local_dir, 'eval.csv')):
            return alt_exp_local_dir
    elif method == 'DEX-BlackDROPS':
        exp_local_dir = os.path.join(root, task, 'DEX-BlackDROPS', f'd{demo}', f's{seed}_blackdrops')
        if os.path.exists(os.path.join(exp_local_dir, 'eval.csv')):
            return exp_local_dir
    elif method == 'DEX-BlackDROPS-WhiteBox':
        old_exp_local_dir = os.path.join(root, task, 'DEX-BlackDROPS-WhiteBox', f'd{demo}', f's{seed}_blackdrops')
        if os.path.exists(os.path.join(old_exp_local_dir, 'eval.csv')):
            return old_exp_local_dir
    # meta_dex and metaworld only exist in output_logs, already checked above
    
    return None


def interpolate_to_common_episodes(episodes_list: List[List[float]], values_list: List[List[float]]) -> Tuple[List[float], List[List[float]]]:
    """Interpolate all series to a common episode grid."""
    if not episodes_list or not values_list:
        return [], []
    
    # Find the common episode range
    all_episodes = []
    for eps in episodes_list:
        if eps:
            all_episodes.extend(eps)
    
    if not all_episodes:
        return [], []
    
    min_ep = min(all_episodes)
    max_ep = max(all_episodes)
    
    # Create common episode grid (every 200 episodes, matching eval frequency)
    common_episodes = []
    ep = min_ep
    while ep <= max_ep:
        common_episodes.append(ep)
        ep += 200
    
    # Interpolate each series to common grid
    interpolated_values = []
    for episodes, values in zip(episodes_list, values_list):
        if not episodes or not values:
            continue
        
        # Remove NaN values
        valid_eps = [e for e, v in zip(episodes, values) if not math.isnan(e) and not math.isnan(v)]
        valid_vals = [v for e, v in zip(episodes, values) if not math.isnan(e) and not math.isnan(v)]
        
        if not valid_eps:
            continue
        
        # Interpolate
        if np is not None:
            interp_vals = np.interp(common_episodes, valid_eps, valid_vals)
        else:
            # Simple linear interpolation without numpy
            interp_vals = []
            for target_ep in common_episodes:
                if target_ep <= valid_eps[0]:
                    interp_vals.append(valid_vals[0])
                elif target_ep >= valid_eps[-1]:
                    interp_vals.append(valid_vals[-1])
                else:
                    # Find surrounding points
                    for i in range(len(valid_eps) - 1):
                        if valid_eps[i] <= target_ep <= valid_eps[i + 1]:
                            # Linear interpolation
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
    
    # Find minimum length
    min_len = min(len(v) for v in values_list)
    if min_len == 0:
        return [], []
    
    # Truncate all to same length
    truncated = [v[:min_len] for v in values_list]
    
    # Compute mean and std
    if np is not None:
        mean_vals = np.mean(truncated, axis=0).tolist()
        std_vals = np.std(truncated, axis=0, ddof=1).tolist()  # Sample std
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
    TASK = 'NeedlePick-v0'
    
    ap = argparse.ArgumentParser(description=f'Compare DEX vs DEX-BlackDROPS vs DEX-BlackDROPS-WhiteBox learning curves for {TASK}')
    ap.add_argument('--root', type=str, default='./exp_local', help='Experiments root directory')
    ap.add_argument('--demo', type=int, default=100, help='Number of demos used (directory component)')
    ap.add_argument('--seed', type=int, default=None, help='Seed (directory component). If not specified, uses latest available seed for each method')
    ap.add_argument('--dex-seed', type=int, default=None, help='Specific seed for DEX. If not specified, uses seed 1 for DEX')
    ap.add_argument('--hybrid-seed', type=int, default=None, help='Specific seed for DEX-BlackDROPS. If not specified, uses seed 1')
    ap.add_argument('--whitebox-seed', type=int, default=None, help='Specific seed for DEX-BlackDROPS-WhiteBox. If not specified, uses latest available')
    ap.add_argument('--dex-seeds', nargs='+', type=int, default=None, help='List of seeds for DEX to average')
    ap.add_argument('--hybrid-seeds', nargs='+', type=int, default=None, help='List of seeds for DEX-BlackDROPS to average')
    ap.add_argument('--whitebox-seeds', nargs='+', type=int, default=None, help='List of seeds for DEX-BlackDROPS-WhiteBox to average')
    ap.add_argument('--save', type=str, default='compare_needle.png', help='Output plot filename')
    ap.add_argument('--show', action='store_true', help='Show plot interactively')

    args = ap.parse_args()

    # Find all available seeds for each method
    all_dex_seeds = find_all_available_seeds(args.root, TASK, args.demo, 'DEX')
    all_hybrid_seeds = find_all_available_seeds(args.root, TASK, args.demo, 'DEX-BlackDROPS')
    all_whitebox_seeds = find_all_available_seeds(args.root, TASK, args.demo, 'DEX-BlackDROPS-WhiteBox')
    
    # Find all available seeds for meta_dex and metaworld
    all_meta_dex_seeds = find_all_available_seeds(args.root, TASK, args.demo, 'meta_dex')
    all_metaworld_seeds = find_all_available_seeds(args.root, TASK, args.demo, 'metaworld')
    
    # Use seeds 1,2,3 for DEX and seeds 100,101,102 for others
    dex_seeds = [s for s in all_dex_seeds if s in [1, 2, 3]]
    hybrid_seeds = [s for s in all_hybrid_seeds if s in [100, 101, 102]]
    whitebox_seeds = [s for s in all_whitebox_seeds if s in [100, 101, 102]]
    meta_dex_seeds = [s for s in all_meta_dex_seeds if s in [100, 101, 102]]
    metaworld_seeds = [s for s in all_metaworld_seeds if s in [100, 101, 102]]
    
    print(f'Using seeds - DEX: {dex_seeds}, DEX-BlackDROPS: {hybrid_seeds}, DEX-BlackDROPS-WhiteBox: {whitebox_seeds}, meta_dex: {meta_dex_seeds}, metaworld: {metaworld_seeds}')
    
    # Load data from all seeds for each method
    dex_episodes_list, dex_rewards_list, dex_sr_list = [], [], []
    hybrid_episodes_list, hybrid_rewards_list, hybrid_sr_list = [], [], []
    whitebox_episodes_list, whitebox_rewards_list, whitebox_sr_list = [], [], []
    meta_dex_episodes_list, meta_dex_rewards_list, meta_dex_sr_list = [], [], []
    metaworld_episodes_list, metaworld_rewards_list, metaworld_sr_list = [], [], []
    
    # Load DEX data
    for seed in dex_seeds:
        dex_dir = build_path(args.root, TASK, args.demo, 'DEX', seed)
        if dex_dir:
            eval_path = os.path.join(dex_dir, 'eval.csv')
            eval_data = load_csv(eval_path)
            if eval_data:
                ep, rw, sr = extract_series(eval_data)
                if ep and rw and sr:
                    dex_episodes_list.append(ep)
                    dex_rewards_list.append(rw)
                    dex_sr_list.append(sr)
    
    # Load DEX-BlackDROPS data
    for seed in hybrid_seeds:
        hybrid_dir = build_path(args.root, TASK, args.demo, 'DEX-BlackDROPS', seed)
        if hybrid_dir:
            eval_path = os.path.join(hybrid_dir, 'eval.csv')
            eval_data = load_csv(eval_path)
            if eval_data:
                ep, rw, sr = extract_series(eval_data)
                if ep and rw and sr:
                    hybrid_episodes_list.append(ep)
                    hybrid_rewards_list.append(rw)
                    hybrid_sr_list.append(sr)
    
    # Load DEX-BlackDROPS-WhiteBox data
    for seed in whitebox_seeds:
        whitebox_dir = build_path(args.root, TASK, args.demo, 'DEX-BlackDROPS-WhiteBox', seed)
        if whitebox_dir:
            eval_path = os.path.join(whitebox_dir, 'eval.csv')
            eval_data = load_csv(eval_path)
            if eval_data:
                ep, rw, sr = extract_series(eval_data)
                if ep and rw and sr:
                    whitebox_episodes_list.append(ep)
                    whitebox_rewards_list.append(rw)
                    whitebox_sr_list.append(sr)
    
    # Load meta_dex data
    for seed in meta_dex_seeds:
        meta_dex_dir = build_path(args.root, TASK, args.demo, 'meta_dex', seed)
        if meta_dex_dir:
            eval_path = os.path.join(meta_dex_dir, 'eval.csv')
            eval_data = load_csv(eval_path)
            if eval_data:
                ep, rw, sr = extract_series(eval_data)
                if ep and rw and sr:
                    meta_dex_episodes_list.append(ep)
                    meta_dex_rewards_list.append(rw)
                    meta_dex_sr_list.append(sr)
    
    # Load metaworld data
    for seed in metaworld_seeds:
        metaworld_dir = build_path(args.root, TASK, args.demo, 'metaworld', seed)
        if metaworld_dir:
            eval_path = os.path.join(metaworld_dir, 'eval.csv')
            eval_data = load_csv(eval_path)
            if eval_data:
                ep, rw, sr = extract_series(eval_data)
                if ep and rw and sr:
                    metaworld_episodes_list.append(ep)
                    metaworld_rewards_list.append(rw)
                    metaworld_sr_list.append(sr)

    if not (dex_episodes_list or hybrid_episodes_list or whitebox_episodes_list or meta_dex_episodes_list or metaworld_episodes_list):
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
            ax.plot(common_ep, mean_rw, label='DEX', color='#2E86AB', linewidth=2)
            if len(interp_rewards) > 1:
                ax.fill_between(common_ep, 
                               [m - s for m, s in zip(mean_rw, std_rw)],
                               [m + s for m, s in zip(mean_rw, std_rw)],
                               color='#2E86AB', alpha=0.2)
    
    if hybrid_episodes_list:
        common_ep, interp_rewards = interpolate_to_common_episodes(hybrid_episodes_list, hybrid_rewards_list)
        if common_ep and interp_rewards:
            mean_rw, std_rw = compute_mean_std(interp_rewards)
            ax.plot(common_ep, mean_rw, label='DEX-BlackDROPS', color='#F24236', linewidth=2)
            if len(interp_rewards) > 1:
                ax.fill_between(common_ep,
                               [m - s for m, s in zip(mean_rw, std_rw)],
                               [m + s for m, s in zip(mean_rw, std_rw)],
                               color='#F24236', alpha=0.2)
    
    if whitebox_episodes_list:
        common_ep, interp_rewards = interpolate_to_common_episodes(whitebox_episodes_list, whitebox_rewards_list)
        if common_ep and interp_rewards:
            mean_rw, std_rw = compute_mean_std(interp_rewards)
            ax.plot(common_ep, mean_rw, label='DEX-BlackDROPS-WhiteBox', color='#06A77D', linewidth=2)
            if len(interp_rewards) > 1:
                ax.fill_between(common_ep,
                               [m - s for m, s in zip(mean_rw, std_rw)],
                               [m + s for m, s in zip(mean_rw, std_rw)],
                               color='#06A77D', alpha=0.2)
    
    if meta_dex_episodes_list:
        common_ep, interp_rewards = interpolate_to_common_episodes(meta_dex_episodes_list, meta_dex_rewards_list)
        if common_ep and interp_rewards:
            mean_rw, std_rw = compute_mean_std(interp_rewards)
            ax.plot(common_ep, mean_rw, label='meta_dex', color='#000000', linewidth=2)
            if len(interp_rewards) > 1:
                ax.fill_between(common_ep,
                               [m - s for m, s in zip(mean_rw, std_rw)],
                               [m + s for m, s in zip(mean_rw, std_rw)],
                               color='#000000', alpha=0.2)
    
    if metaworld_episodes_list:
        common_ep, interp_rewards = interpolate_to_common_episodes(metaworld_episodes_list, metaworld_rewards_list)
        if common_ep and interp_rewards:
            mean_rw, std_rw = compute_mean_std(interp_rewards)
            ax.plot(common_ep, mean_rw, label='metaworld', color='#FF8C00', linewidth=2)
            if len(interp_rewards) > 1:
                ax.fill_between(common_ep,
                               [m - s for m, s in zip(mean_rw, std_rw)],
                               [m + s for m, s in zip(mean_rw, std_rw)],
                               color='#FF8C00', alpha=0.2)
    
    ax.set_title('Episode Reward vs Episode (Eval)')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Episode Reward')
    ax.set_xlim(0, 2000)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    # Right: Eval Success Rate vs Episode
    ax = axes[1]
    
    if dex_episodes_list:
        common_ep, interp_sr = interpolate_to_common_episodes(dex_episodes_list, dex_sr_list)
        if common_ep and interp_sr:
            mean_sr, std_sr = compute_mean_std(interp_sr)
            ax.plot(common_ep, mean_sr, label='DEX', color='#2E86AB', linewidth=2)
            if len(interp_sr) > 1:
                ax.fill_between(common_ep,
                               [max(0, m - s) for m, s in zip(mean_sr, std_sr)],
                               [min(1, m + s) for m, s in zip(mean_sr, std_sr)],
                               color='#2E86AB', alpha=0.2)
    
    if hybrid_episodes_list:
        common_ep, interp_sr = interpolate_to_common_episodes(hybrid_episodes_list, hybrid_sr_list)
        if common_ep and interp_sr:
            mean_sr, std_sr = compute_mean_std(interp_sr)
            ax.plot(common_ep, mean_sr, label='DEX-BlackDROPS', color='#F24236', linewidth=2)
            if len(interp_sr) > 1:
                ax.fill_between(common_ep,
                               [max(0, m - s) for m, s in zip(mean_sr, std_sr)],
                               [min(1, m + s) for m, s in zip(mean_sr, std_sr)],
                               color='#F24236', alpha=0.2)
    
    if whitebox_episodes_list:
        common_ep, interp_sr = interpolate_to_common_episodes(whitebox_episodes_list, whitebox_sr_list)
        if common_ep and interp_sr:
            mean_sr, std_sr = compute_mean_std(interp_sr)
            ax.plot(common_ep, mean_sr, label='DEX-BlackDROPS-WhiteBox', color='#06A77D', linewidth=2)
            if len(interp_sr) > 1:
                ax.fill_between(common_ep,
                               [max(0, m - s) for m, s in zip(mean_sr, std_sr)],
                               [min(1, m + s) for m, s in zip(mean_sr, std_sr)],
                               color='#06A77D', alpha=0.2)
    
    if meta_dex_episodes_list:
        common_ep, interp_sr = interpolate_to_common_episodes(meta_dex_episodes_list, meta_dex_sr_list)
        if common_ep and interp_sr:
            mean_sr, std_sr = compute_mean_std(interp_sr)
            ax.plot(common_ep, mean_sr, label='meta_dex', color='#000000', linewidth=2)
            if len(interp_sr) > 1:
                ax.fill_between(common_ep,
                               [max(0, m - s) for m, s in zip(mean_sr, std_sr)],
                               [min(1, m + s) for m, s in zip(mean_sr, std_sr)],
                               color='#000000', alpha=0.2)
    
    if metaworld_episodes_list:
        common_ep, interp_sr = interpolate_to_common_episodes(metaworld_episodes_list, metaworld_sr_list)
        if common_ep and interp_sr:
            mean_sr, std_sr = compute_mean_std(interp_sr)
            ax.plot(common_ep, mean_sr, label='metaworld', color='#FF8C00', linewidth=2)
            if len(interp_sr) > 1:
                ax.fill_between(common_ep,
                               [max(0, m - s) for m, s in zip(mean_sr, std_sr)],
                               [min(1, m + s) for m, s in zip(mean_sr, std_sr)],
                               color='#FF8C00', alpha=0.2)
    
    ax.set_title('Success Rate vs Episode (Eval)')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Success Rate')
    ax.set_xlim(0, 2000)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    # Determine title with seed info
    seed_info = f'DEX: seeds {dex_seeds} | Others: seeds 100,101,102'
    fig.suptitle(f'Learning Comparison: {TASK} (d{args.demo})\n{seed_info}', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])

    # Save/show
    out_path = os.path.abspath(args.save)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'Plot saved to: {out_path}')
    
    # Print summary statistics
    print('\n=== Summary Statistics (Averaged) ===')
    if dex_sr_list:
        all_sr = [sr for sr_list in dex_sr_list for sr in sr_list]
        if all_sr:
            print(f'DEX ({len(dex_seeds)} seeds):                    Mean SR = {sum(all_sr)/len(all_sr):.2%}, Max SR = {max(all_sr):.2%}')
    if hybrid_sr_list:
        all_sr = [sr for sr_list in hybrid_sr_list for sr in sr_list]
        if all_sr:
            print(f'DEX-BlackDROPS ({len(hybrid_seeds)} seeds):         Mean SR = {sum(all_sr)/len(all_sr):.2%}, Max SR = {max(all_sr):.2%}')
    if whitebox_sr_list:
        all_sr = [sr for sr_list in whitebox_sr_list for sr in sr_list]
        if all_sr:
            print(f'DEX-BlackDROPS-WhiteBox ({len(whitebox_seeds)} seeds): Mean SR = {sum(all_sr)/len(all_sr):.2%}, Max SR = {max(all_sr):.2%}')
    if meta_dex_sr_list:
        all_sr = [sr for sr_list in meta_dex_sr_list for sr in sr_list]
        if all_sr:
            print(f'meta_dex ({len(meta_dex_seeds)} seeds):              Mean SR = {sum(all_sr)/len(all_sr):.2%}, Max SR = {max(all_sr):.2%}')
    if metaworld_sr_list:
        all_sr = [sr for sr_list in metaworld_sr_list for sr in sr_list]
        if all_sr:
            print(f'metaworld ({len(metaworld_seeds)} seeds):            Mean SR = {sum(all_sr)/len(all_sr):.2%}, Max SR = {max(all_sr):.2%}')
    
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()

