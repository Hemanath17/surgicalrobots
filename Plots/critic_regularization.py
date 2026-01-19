"""
Critic Regularization Visualization (Figure 4 style replication).

This script visualizes the effect of critic regularization by comparing
the default DEX agent (full actor+critic regularization) against the
DEX_BD_WB variant, following the styling of Figure 4 in
https://arxiv.org/pdf/2302.09772.

Key variants:
    - DEX: full actor + critic regularization (default DEX ablation).
    - DEX_BD_WB: DEX + BlackDROPS + WhiteBox extension.

Metrics:
    - IQM (Interquartile Mean) of evaluation success rates, computed
      from seed 1 for both variants (configurable).

Usage:
    python Plots/critic_regularization.py \
        --task NeedlePick-v0 \
        --demo 100 \
        --dex-seed 1 \
        --dex-bd-wb-seed 3 \
        --save critic_regularization.png

By default the script reads both variants from `output_logs/<Task>/...`
and falls back to `exp_local` only if needed. You can override the paths
explicitly via the --*-path arguments.
"""

import argparse
import math
import os
from typing import Dict, List, Optional

import csv
import matplotlib.pyplot as plt

try:
    import pandas as pd
except ImportError:
    pd = None


def load_csv(path: str) -> Optional[List[dict]]:
    """Load CSV rows as list of dicts. Returns None if file missing."""
    if not os.path.exists(path):
        return None

    rows: List[dict] = []

    if pd is not None:
        try:
            df = pd.read_csv(path)
            return df.to_dict(orient="records")
        except Exception:
            pass

    try:
        with open(path, "r", newline="") as fp:
            reader = csv.DictReader(fp)
            for row in reader:
                rows.append(row)
        return rows
    except Exception:
        return None


def to_float(value, default: float = math.nan) -> float:
    try:
        return float(value)
    except Exception:
        return default


def extract_success_rates(rows: Optional[List[dict]]) -> List[float]:
    """Return success-rate list from eval.csv rows."""
    if not rows:
        return []
    success = []
    for row in rows:
        success.append(to_float(row.get("episode_sr", math.nan)))
    return [sr for sr in success if not math.isnan(sr)]


def compute_iqm(values: List[float], tail_fraction: float = 0.25) -> float:
    """
    Compute interquartile mean (IQM) for stability, following RL
    score reporting best-practice (Agarwal et al., 2021).
    """
    if not values:
        return 0.0

    sorted_vals = sorted(values)
    n = len(sorted_vals)
    lower = int(math.floor(tail_fraction * n))
    upper = int(math.ceil((1.0 - tail_fraction) * n))
    trimmed = sorted_vals[lower:upper] or sorted_vals
    return sum(trimmed) / len(trimmed)


def get_task_output_name(task: str) -> str:
    """Map SurRoL task id to folder name used in output_logs."""
    mapping = {
        "NeedlePick-v0": "NeedlePick",
        "PegTransfer-v0": "PegTransfer",
        "GauzeRetrieve-v0": "Gauzeretrieve",
    }
    return mapping.get(task, task.replace("-v0", ""))


def build_default_paths(
    task: str,
    demo: int,
    seeds: Dict[str, int],
    exp_root: str,
    wb_root: str,
) -> Dict[str, str]:
    """
    Construct default directories for each variant based on the repo
    layout. Allows overriding later via CLI.
    """
    variant_paths: Dict[str, str] = {}
    task_dir = task
    task_out = get_task_output_name(task)

    dex_output = os.path.join(
        wb_root, task_out, "DEX", f"seed{seeds['DEX']}"
    )
    dex_exp = os.path.join(
        exp_root, task_dir, "DEX", f"d{demo}", f"s{seeds['DEX']}"
    )
    variant_paths["DEX"] = dex_output if os.path.exists(dex_output) else dex_exp
    variant_paths["DEX_BD_WB"] = os.path.join(
        wb_root,
        task_out,
        "DEX_BD_WB",
        f"seed{seeds['DEX_BD_WB']}",
    )
    return variant_paths


def override_paths(
    defaults: Dict[str, str],
    overrides: Dict[str, Optional[str]],
) -> Dict[str, str]:
    """Apply user-provided overrides on top of defaults."""
    final_paths = defaults.copy()
    for key, override in overrides.items():
        if override:
            final_paths[key] = os.path.abspath(override)
    return final_paths


def ensure_eval_csv(path: str) -> str:
    eval_path = os.path.join(path, "eval.csv")
    if not os.path.exists(eval_path):
        raise FileNotFoundError(f"Missing eval.csv at {eval_path}")
    return eval_path


def compute_variant_iqm(eval_path: str) -> float:
    rows = load_csv(eval_path)
    success = extract_success_rates(rows)
    return compute_iqm(success)


def plot_variants(
    iqm_values: Dict[str, float],
    save_path: str,
    task_label: str,
):
    """Draw Figure-4-style bar plot with annotations."""
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "figure.dpi": 120,
        }
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))

    variants = ["DEX", "DEX_BD_WB"]
    labels = ["DEX", "DEX$_{BD+WB}$"]
    colors = ["#2ca02c", "#9467bd"]

    heights = [iqm_values.get(v, 0.0) for v in variants]
    bars = ax.bar(
        range(len(variants)),
        heights,
        color=colors,
        edgecolor="black",
        linewidth=1.2,
        width=0.65,
    )

    ax.set_ylabel("IQM Success Rate")
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(range(len(variants)))
    ax.set_xticklabels(labels, fontsize=12)
    ax.grid(axis="y", alpha=0.3, linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(
        f"Critic Regularization vs DEX_BD_WB ({task_label})",
        fontweight="bold",
    )

    for bar, value in zip(bars, heights):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + 0.02,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Saved plot to: {save_path}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Critic regularization comparison plot (Figure 4 style)."
    )
    ap.add_argument("--task", type=str, default="NeedlePick-v0")
    ap.add_argument("--demo", type=int, default=100)
    ap.add_argument("--exp-root", type=str, default="./exp_local")
    ap.add_argument("--wb-root", type=str, default="./output_logs")
    ap.add_argument("--dex-seed", type=int, default=1)
    ap.add_argument("--dex-bd-wb-seed", type=int, default=1)

    ap.add_argument("--dex-path", type=str, default=None)
    ap.add_argument("--dex-bd-wb-path", type=str, default=None)

    ap.add_argument(
        "--save",
        type=str,
        default="Plots/critic_regularization.png",
        help="Output figure path.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    seeds = {
        "DEX": args.dex_seed,
        "DEX_BD_WB": args.dex_bd_wb_seed,
    }

    defaults = build_default_paths(
        task=args.task,
        demo=args.demo,
        seeds=seeds,
        exp_root=os.path.abspath(args.exp_root),
        wb_root=os.path.abspath(args.wb_root),
    )
    overrides = {
        "DEX": args.dex_path,
        "DEX_BD_WB": args.dex_bd_wb_path,
    }
    variant_dirs = override_paths(defaults, overrides)

    iqm_values: Dict[str, float] = {}
    for variant, directory in variant_dirs.items():
        try:
            eval_csv = ensure_eval_csv(directory)
        except FileNotFoundError as exc:
            print(f"[WARN] {exc}")
            iqm_values[variant] = 0.0
            continue

        iqm_values[variant] = compute_variant_iqm(eval_csv)
        print(f"{variant}: IQM={iqm_values[variant]:.3f} (seed {seeds[variant]})")

    save_path = os.path.abspath(args.save)
    plot_variants(iqm_values, save_path, task_label=args.task)


if __name__ == "__main__":
    main()

