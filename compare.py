"""
Compare learning curves of vanilla DEX vs DEX-BlackDROPS.

This script reads the CSV logs produced by training and generates
plots to visualize which agent learns better over time.

Default locations (can be overridden by CLI args):
  - DEX:           exp_local/<task>/DEX/d<demo>/s<seed>/
  - DEX-BlackDROPS:exp_local/<task>/DEX-BlackDROPS/d<demo>/s<seed>_blackdrops/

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


def build_paths(root: str, task: str, demo: int, seed: int) -> Tuple[str, str]:
    dex_dir = os.path.join(root, task, 'DEX', f'd{demo}', f's{seed}')
    hybrid_dir = os.path.join(root, task, 'DEX-BlackDROPS', f'd{demo}', f's{seed}_blackdrops')
    return dex_dir, hybrid_dir


def main():
    ap = argparse.ArgumentParser(description='Compare DEX vs DEX-BlackDROPS learning curves')
    ap.add_argument('--root', type=str, default='./exp_local', help='Experiments root directory')
    ap.add_argument('--task', type=str, default='NeedlePick-v0', help='Task name')
    ap.add_argument('--demo', type=int, default=100, help='Number of demos used (directory component)')
    ap.add_argument('--seed', type=int, default=1, help='Seed (directory component)')
    ap.add_argument('--save', type=str, default='compare_plot.png', help='Output plot filename')
    ap.add_argument('--show', action='store_true', help='Show plot interactively')

    args = ap.parse_args()

    dex_dir, hybrid_dir = build_paths(args.root, args.task, args.demo, args.seed)

    dex_eval_path = os.path.join(dex_dir, 'eval.csv')
    dex_train_path = os.path.join(dex_dir, 'train.csv')
    hyb_eval_path = os.path.join(hybrid_dir, 'eval.csv')
    hyb_train_path = os.path.join(hybrid_dir, 'train.csv')

    dex_eval = load_csv(dex_eval_path)
    dex_train = load_csv(dex_train_path)
    hyb_eval = load_csv(hyb_eval_path)
    hyb_train = load_csv(hyb_train_path)

    if (dex_eval is None and hyb_eval is None):
        print('No eval.csv found for either agent. Checked:')
        print('  ', dex_eval_path)
        print('  ', hyb_eval_path)
        sys.exit(1)

    # Extract eval series
    d_ep, d_rw, d_sr = extract_series(dex_eval)
    h_ep, h_rw, h_sr = extract_series(hyb_eval)

    # Extract (optional) training reward curves (smoothed)
    d_tr_ep, d_tr_rw, _ = extract_series(dex_train)
    h_tr_ep, h_tr_rw, _ = extract_series(hyb_train)
    d_tr_rw_sm = moving_average(d_tr_rw, window=7)
    h_tr_rw_sm = moving_average(h_tr_rw, window=7)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: Eval Episode Reward vs Episode
    ax = axes[0]
    if d_ep:
        ax.plot(d_ep, d_rw, label='DEX (eval reward)', color='tab:blue')
    if h_ep:
        ax.plot(h_ep, h_rw, label='DEX-BlackDROPS (eval reward)', color='tab:orange')
    # Optional training overlays (lighter)
    if d_tr_ep and d_tr_rw_sm:
        ax.plot(d_tr_ep, d_tr_rw_sm, label='DEX (train reward MA)', color='tab:blue', alpha=0.3, linestyle='--')
    if h_tr_ep and h_tr_rw_sm:
        ax.plot(h_tr_ep, h_tr_rw_sm, label='DEX-BlackDROPS (train reward MA)', color='tab:orange', alpha=0.3, linestyle='--')
    ax.set_title('Episode Reward vs Episode (Eval)')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Episode Reward')
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Right: Eval Success Rate vs Episode
    ax = axes[1]
    if d_ep:
        ax.plot(d_ep, d_sr, label='DEX (eval SR)', color='tab:blue')
    if h_ep:
        ax.plot(h_ep, h_sr, label='DEX-BlackDROPS (eval SR)', color='tab:orange')
    ax.set_title('Success Rate vs Episode (Eval)')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Success Rate')
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.suptitle(f'Learning Comparison: {args.task} (d{args.demo}, s{args.seed})', fontsize=13)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])

    # Save/show
    out_path = os.path.abspath(args.save)
    plt.savefig(out_path, dpi=150)
    print(f'Plot saved to: {out_path}')
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()


