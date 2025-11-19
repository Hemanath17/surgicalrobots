"""
Reference comparison script for DEX vs DEX-BlackDROPS vs DEX-BlackDROPS-WhiteBox.

This script reads the CSV logs produced by training and generates
plots to visualize which agent learns better over time.

Default locations (can be overridden by CLI args):
  - DEX:                    exp_local/<task>/DEX/d<demo>/s<seed>/
  - DEX-BlackDROPS:         exp_local/<task>/DEX-BlackDROPS/d<demo>/s<seed>_blackdrops/
  - DEX-BlackDROPS-WhiteBox: exp_local/<task>/DEX-BlackDROPS-WhiteBox/d<demo>/s<seed>_blackdrops/

It plots:
  1) Evaluation Episode Reward vs Episode
  2) Evaluation Success Rate vs Episode
Optionally (if found), it also overlays smoothed training rewards.
"""

import argparse
import os
import sys
from typing import Tuple, Optional

import math

try:
    import pandas as pd
except ImportError:
    pd = None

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


def find_latest_whitebox_seed(root: str, task: str, demo: int) -> Optional[int]:
    """Find the latest available seed for DEX-BlackDROPS-WhiteBox training."""
    whitebox_base = os.path.join(root, task, 'DEX-BlackDROPS-WhiteBox', f'd{demo}')
    if not os.path.exists(whitebox_base):
        return None
    
    seeds = []
    for item in os.listdir(whitebox_base):
        if item.startswith('s') and item.endswith('_blackdrops'):
            try:
                seed_num = int(item[1:].replace('_blackdrops', ''))
                # Check if eval.csv exists (indicates training completed)
                eval_path = os.path.join(whitebox_base, item, 'eval.csv')
                if os.path.exists(eval_path):
                    seeds.append(seed_num)
            except ValueError:
                continue
    
    if not seeds:
        return None
    
    return max(seeds)


def find_available_seed(root: str, task: str, demo: int, method: str) -> Optional[int]:
    """Find available seed for a given method (DEX, DEX-BlackDROPS, or DEX-BlackDROPS-WhiteBox)."""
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


def build_paths(root: str, task: str, demo: int, dex_seed: int, hybrid_seed: int, whitebox_seed: int) -> Tuple[str, str, str]:
    """Build paths for DEX, DEX-BlackDROPS, and DEX-BlackDROPS-WhiteBox with individual seeds."""
    dex_dir = os.path.join(root, task, 'DEX', f'd{demo}', f's{dex_seed}')
    hybrid_dir = os.path.join(root, task, 'DEX-BlackDROPS', f'd{demo}', f's{hybrid_seed}_blackdrops')
    whitebox_dir = os.path.join(root, task, 'DEX-BlackDROPS-WhiteBox', f'd{demo}', f's{whitebox_seed}_blackdrops')
    return dex_dir, hybrid_dir, whitebox_dir


def main():
    ap = argparse.ArgumentParser(description='Compare DEX vs DEX-BlackDROPS vs DEX-BlackDROPS-WhiteBox learning curves')
    ap.add_argument('--root', type=str, default='./exp_local', help='Experiments root directory')
    ap.add_argument('--task', type=str, default='NeedlePick-v0', help='Task name')
    ap.add_argument('--demo', type=int, default=100, help='Number of demos used (directory component)')
    ap.add_argument('--seed', type=int, default=None, help='Seed (directory component). If not specified, uses latest WhiteBox seed')
    ap.add_argument('--save', type=str, default='compare_whitebox_plot.png', help='Output plot filename')
    ap.add_argument('--show', action='store_true', help='Show plot interactively')

    args = ap.parse_args()

    # Auto-detect available seeds for each method
    dex_seed = find_available_seed(args.root, args.task, args.demo, 'DEX')
    hybrid_seed = find_available_seed(args.root, args.task, args.demo, 'DEX-BlackDROPS')
    whitebox_seed = find_latest_whitebox_seed(args.root, args.task, args.demo)
    
    # If seed is specified, use it for all methods (if available)
    if args.seed is not None:
        # Check if specified seed exists for each method
        if dex_seed is not None and args.seed <= dex_seed:
            dex_seed = args.seed
        if hybrid_seed is not None and args.seed <= hybrid_seed:
            hybrid_seed = args.seed
        if whitebox_seed is not None and args.seed <= whitebox_seed:
            whitebox_seed = args.seed
    else:
        # Use latest available for each method
        if dex_seed is None:
            dex_seed = 1
        if hybrid_seed is None:
            hybrid_seed = 1
        if whitebox_seed is None:
            whitebox_seed = 1
    
    print(f'Using seeds - DEX: {dex_seed}, DEX-BlackDROPS: {hybrid_seed}, DEX-BlackDROPS-WhiteBox: {whitebox_seed} (latest)')
    
    dex_dir, hybrid_dir, whitebox_dir = build_paths(args.root, args.task, args.demo, dex_seed, hybrid_seed, whitebox_seed)

    # DEX paths
    dex_eval_path = os.path.join(dex_dir, 'eval.csv')
    dex_train_path = os.path.join(dex_dir, 'train.csv')
    
    # DEX-BlackDROPS paths
    hyb_eval_path = os.path.join(hybrid_dir, 'eval.csv')
    hyb_train_path = os.path.join(hybrid_dir, 'train.csv')
    
    # DEX-BlackDROPS-WhiteBox paths
    wb_eval_path = os.path.join(whitebox_dir, 'eval.csv')
    wb_train_path = os.path.join(whitebox_dir, 'train.csv')

    # Load CSV files
    dex_eval = load_csv(dex_eval_path)
    dex_train = load_csv(dex_train_path)
    hyb_eval = load_csv(hyb_eval_path)
    hyb_train = load_csv(hyb_train_path)
    wb_eval = load_csv(wb_eval_path)
    wb_train = load_csv(wb_train_path)

    if (dex_eval is None and hyb_eval is None and wb_eval is None):
        print('No eval.csv found for any agent. Checked:')
        print('  ', dex_eval_path)
        print('  ', hyb_eval_path)
        print('  ', wb_eval_path)
        sys.exit(1)

    # Extract eval series
    d_ep, d_rw, d_sr = extract_series(dex_eval)
    h_ep, h_rw, h_sr = extract_series(hyb_eval)
    w_ep, w_rw, w_sr = extract_series(wb_eval)

    # Extract (optional) training reward curves (smoothed)
    d_tr_ep, d_tr_rw, _ = extract_series(dex_train)
    h_tr_ep, h_tr_rw, _ = extract_series(hyb_train)
    w_tr_ep, w_tr_rw, _ = extract_series(wb_train)
    d_tr_rw_sm = moving_average(d_tr_rw, window=7)
    h_tr_rw_sm = moving_average(h_tr_rw, window=7)
    w_tr_rw_sm = moving_average(w_tr_rw, window=7)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Eval Episode Reward vs Episode
    ax = axes[0]
    if d_ep:
        ax.plot(d_ep, d_rw, label='DEX (eval reward)', color='tab:blue', linewidth=2)
    if h_ep:
        ax.plot(h_ep, h_rw, label='DEX-BlackDROPS (eval reward)', color='tab:orange', linewidth=2)
    if w_ep:
        ax.plot(w_ep, w_rw, label='DEX-BlackDROPS-WhiteBox (eval reward)', color='tab:green', linewidth=2)
    
    # Optional training overlays (lighter) - REMOVED: user requested no MA lines for rewards
    # if d_tr_ep and d_tr_rw_sm:
    #     ax.plot(d_tr_ep, d_tr_rw_sm, label='DEX (train reward MA)', color='tab:blue', alpha=0.3, linestyle='--')
    # if h_tr_ep and h_tr_rw_sm:
    #     ax.plot(h_tr_ep, h_tr_rw_sm, label='DEX-BlackDROPS (train reward MA)', color='tab:orange', alpha=0.3, linestyle='--')
    # if w_tr_ep and w_tr_rw_sm:
    #     ax.plot(w_tr_ep, w_tr_rw_sm, label='DEX-BlackDROPS-WhiteBox (train reward MA)', color='tab:green', alpha=0.3, linestyle='--')
    
    ax.set_title('Episode Reward vs Episode (Eval)')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Episode Reward')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    # Right: Eval Success Rate vs Episode
    ax = axes[1]
    if d_ep:
        ax.plot(d_ep, d_sr, label='DEX (eval SR)', color='tab:blue', linewidth=2)
    if h_ep:
        ax.plot(h_ep, h_sr, label='DEX-BlackDROPS (eval SR)', color='tab:orange', linewidth=2)
    if w_ep:
        ax.plot(w_ep, w_sr, label='DEX-BlackDROPS-WhiteBox (eval SR)', color='tab:green', linewidth=2)
    
    ax.set_title('Success Rate vs Episode (Eval)')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Success Rate')
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    # Determine title with seed info
    seed_info = f'DEX:s{dex_seed}, BlackDROPS:s{hybrid_seed}, WhiteBox:s{whitebox_seed}'
    fig.suptitle(f'Learning Comparison: {args.task} (d{args.demo})\nSeeds: {seed_info}', fontsize=13, fontweight='bold')
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])

    # Save/show - ensure it's saved in Plots folder (same directory as this script)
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
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'Plot saved to: {out_path}')
    
    # Print summary statistics
    print('\n=== Summary Statistics ===')
    if d_sr:
        print(f'DEX:                    Mean SR = {sum(d_sr)/len(d_sr):.2%}, Max SR = {max(d_sr):.2%}')
    if h_sr:
        print(f'DEX-BlackDROPS:         Mean SR = {sum(h_sr)/len(h_sr):.2%}, Max SR = {max(h_sr):.2%}')
    if w_sr:
        print(f'DEX-BlackDROPS-WhiteBox: Mean SR = {sum(w_sr)/len(w_sr):.2%}, Max SR = {max(w_sr):.2%}')
    
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()

