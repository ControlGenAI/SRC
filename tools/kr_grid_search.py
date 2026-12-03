"""
K x R Grid Search for the SRC Quality-Compute (FID vs. NFE) Frontier.

Sweeps a grid of (K, R) inference operating points using `run_inference.sh`
(and optionally ADM evaluation via `run_fid_eval.sh`), computes the deterministic
clean frontier (prefix-min descending branch + plateau band within `plateau_ratio`
of global best FID), and writes:
  - <out_dir>/results.json
  - <out_dir>/frontier.csv
  - <out_dir>/frontier.png

Usage:
  python tools/kr_grid_search.py --config configs/src_b/inference_src.yaml --preset quick
  python tools/kr_grid_search.py --config configs/src_b/inference_src.yaml --preset full
  python tools/kr_grid_search.py --config configs/src_b/inference_src.yaml --cells "0,0 0,1 1,1 2,1 3,2 4,2"
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml


# Paper's 28-cell K x R grid (K in 0..6, R in 0..6)
FULL_GRID = [
    (0, 0),
    (0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1),
    (0, 2), (0, 3), (0, 4), (0, 5), (0, 6),
    (1, 2), (1, 3), (2, 2), (2, 3), (3, 2), (3, 3),
    (4, 2), (4, 3), (4, 4), (4, 5), (4, 6),
    (5, 2), (5, 3), (6, 2), (6, 3),
]

# Fast 7-point frontier sweep spanning NFE 50 -> 650
QUICK_GRID = [
    (0, 0),  # NFE 50
    (0, 1),  # NFE 100
    (1, 1),  # NFE 150
    (2, 1),  # NFE 200
    (2, 2),  # NFE 350
    (3, 2),  # NFE 450
    (4, 2),  # NFE 550
    (5, 2),  # NFE 650
]


def compute_nfe(num_steps: int, k: int, r: int) -> int:
    if r == 0:
        return num_steps
    return num_steps * (r * (k + 1) + 1)


def compute_clean_frontier(records, plateau_ratio: float = 1.3):
    """Deterministic two-stage clean frontier filter:
    1. Take the best (minimum-FID) cell at each distinct NFE.
    2. Descending branch (NFE <= NFE_best): running prefix-minimum.
    3. Ascending branch (NFE > NFE_best): keep points within `plateau_ratio * best_fid`.
    """
    valid = [r for r in records if r.get("fid") is not None]
    if not valid:
        return []

    by_nfe = {}
    for rec in valid:
        nfe = rec["nfe"]
        if nfe not in by_nfe or rec["fid"] < by_nfe[nfe]["fid"]:
            by_nfe[nfe] = rec

    ordered = [by_nfe[nfe] for nfe in sorted(by_nfe)]
    best_rec = min(ordered, key=lambda r: r["fid"])
    best_nfe = best_rec["nfe"]
    best_fid = best_rec["fid"]

    frontier = []
    running_min = float("inf")
    for rec in ordered:
        if rec["nfe"] <= best_nfe:
            if rec["fid"] < running_min:
                running_min = rec["fid"]
                frontier.append(rec)
        else:
            if rec["fid"] <= plateau_ratio * best_fid:
                frontier.append(rec)
    return frontier


def parse_adm_fid(metrics_txt: Path):
    if not metrics_txt.exists():
        return None
    text = metrics_txt.read_text()
    m = re.search(r"FID:\s*([0-9]+(?:\.[0-9]+)?)", text)
    return float(m.group(1)) if m else None


def plot_frontier(records, frontier, out_png: Path):
    valid = [r for r in records if r.get("fid") is not None]
    if not valid:
        return

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=160)
    ax.scatter(
        [r["nfe"] for r in valid],
        [r["fid"] for r in valid],
        color="#9aa5b1",
        alpha=0.65,
        s=36,
        label="All evaluated (K, R) cells",
        zorder=2,
    )
    if frontier:
        ax.plot(
            [r["nfe"] for r in frontier],
            [r["fid"] for r in frontier],
            color="#2b6cb0",
            linewidth=2.2,
            marker="o",
            markersize=6,
            label="Clean SRC frontier",
            zorder=3,
        )
        for r in frontier:
            ax.annotate(
                f"K{r['K']}R{r['R']}",
                (r["nfe"], r["fid"]),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8,
                color="#1a365d",
            )

    ax.set_xlabel("NFE per sample")
    ax.set_ylabel("FID (lower is better)")
    ax.set_title("SRC K x R Quality-Compute Frontier")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def parse_cells_arg(cells_str: str):
    cells = []
    for token in cells_str.strip().split():
        k_str, r_str = token.split(",")
        cells.append((int(k_str), int(r_str)))
    return cells


def main():
    parser = argparse.ArgumentParser(description="Sweep SRC (K, R) operating points and compute FID frontier.")
    parser.add_argument("--config", type=str, required=True, help="Base SRC inference YAML config")
    parser.add_argument("--ckpt_path", type=str, default=None, help="Optional checkpoint override")
    parser.add_argument("--preset", type=str, default="quick", choices=["quick", "full"])
    parser.add_argument("--cells", type=str, default=None, help='Custom space-separated K,R pairs, e.g. "0,0 1,1 4,2"')
    parser.add_argument("--fid_num", type=int, default=10000, help="Number of samples per cell")
    parser.add_argument("--num_steps", type=int, default=None, help="Override main Euler steps T")
    parser.add_argument("--use_adm", action="store_true", help="Also run OpenAI ADM evaluator via run_fid_eval.sh")
    parser.add_argument("--out_dir", type=str, default="output/kr_grid_search", help="Output directory")
    parser.add_argument("--plateau_ratio", type=float, default=1.3, help="Plateau filter threshold vs global-best FID")
    parser.add_argument("--dry_run", action="store_true", help="Print planned commands without executing")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load(open(repo_root / args.config if not os.path.isabs(args.config) else args.config))
    num_steps = args.num_steps if args.num_steps is not None else int(cfg["sample"]["num_sampling_steps"])

    cells = parse_cells_arg(args.cells) if args.cells else (FULL_GRID if args.preset == "full" else QUICK_GRID)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for k, r in cells:
        nfe = compute_nfe(num_steps, k, r)
        cell_dir = out_dir / f"samples_k{k}_r{r}_nfe{nfe}"
        cmd = [
            "bash",
            str(repo_root / "run_inference.sh"),
            args.config,
            "--K", str(k),
            "--R", str(r),
            "--fid_num", str(args.fid_num),
            "--num_steps", str(num_steps),
            "--out_dir", str(cell_dir),
        ]
        if args.ckpt_path is not None:
            cmd += ["--ckpt_path", args.ckpt_path]

        print(f"[K={k}, R={r}, NFE={nfe}] {' '.join(cmd)}")
        if args.dry_run:
            records.append({"K": k, "R": r, "nfe": nfe, "fid": None, "sample_dir": str(cell_dir)})
            continue

        subprocess.run(cmd, cwd=repo_root, check=True)

        fid_val = None
        if args.use_adm:
            subprocess.run(
                ["bash", str(repo_root / "run_fid_eval.sh"), str(cell_dir), str(args.fid_num)],
                cwd=repo_root,
                check=True,
            )
            fid_val = parse_adm_fid(cell_dir / f"samples_{args.fid_num}_metrics.txt")

        if fid_val is None:
            fid_txt = cell_dir / "fid.txt"
            if fid_txt.exists():
                fid_val = float(fid_txt.read_text().strip())

        records.append({"K": k, "R": r, "nfe": nfe, "fid": fid_val, "sample_dir": str(cell_dir)})

        # Persist incremental results after every cell
        with open(out_dir / "results.json", "w") as f:
            json.dump(records, f, indent=2)

    if args.dry_run:
        print(f"Dry run complete: {len(cells)} cells planned.")
        return

    frontier = compute_clean_frontier(records, plateau_ratio=args.plateau_ratio)

    with open(out_dir / "results.json", "w") as f:
        json.dump({"all_cells": records, "clean_frontier": frontier}, f, indent=2)

    with open(out_dir / "frontier.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["nfe", "K", "R", "fid", "sample_dir"])
        writer.writeheader()
        for row in frontier:
            writer.writerow(row)

    plot_frontier(records, frontier, out_dir / "frontier.png")

    print("\n=== Clean SRC Quality-Compute Frontier ===")
    print(f"{'NFE':>6}  {'K':>3}  {'R':>3}  {'FID':>8}")
    for row in frontier:
        print(f"{row['nfe']:>6}  {row['K']:>3}  {row['R']:>3}  {row['fid']:>8.3f}")
    print(f"\nSaved results to {out_dir / 'results.json'}, {out_dir / 'frontier.csv'}, and {out_dir / 'frontier.png'}")


if __name__ == "__main__":
    main()
