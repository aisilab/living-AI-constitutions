"""One-at-a-time (OAT) sensitivity analysis of the robustness threshold.

For every fixed parameter of `living_constitution_abm.py` we set a low and a
high value (all other parameters at their defaults) and recompute the
robustness threshold per attack mode: the largest bad-actor fraction whose
pass rate (effective_alignment >= integrity_tolerance) is >= 95%.

All settings reuse the same seed stream (common random numbers), so
differences between settings are not seed noise.

Usage:
    python sensitivity_oat.py --reps 30 --workers 8
"""

from __future__ import annotations

import argparse
import dataclasses
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from living_constitution_abm import Params, robustness_thresholds, run_sweep

# parameter -> (low, high); defaults are taken from Params.
RANGES: dict[str, tuple] = {
    "p_review": (0.02, 0.10),
    "p_genuine_dissent": (0.05, 0.30),
    "q_citizen": (0.5, 0.9),
    "fp_citizen": (0.0, 0.15),
    "p_propose": (0.01, 0.04),
    "p_propose_harmful_honest": (0.0, 0.15),
    "p_propose_harmful_bad": (0.5, 1.0),
    "q_delib": (0.70, 0.95),
    "q_gate": (0.75, 0.97),
    "q_delib_bad": (0.75, 1.0),
    "n_delib": (15, 100),
    "review_capacity": (10, 40),
    "review_period": (5, 20),
    "core_share": (0.0, 0.4),
}

MODES = ("capture", "mixed", "dilution")


def _settings() -> list[tuple[str, str, object]]:
    out = [("baseline", "default", None)]
    for name, (lo, hi) in RANGES.items():
        out.append((name, "low", lo))
        out.append((name, "high", hi))
    return out


def _run_one(args) -> pd.DataFrame:
    name, level, value, reps, grid = args
    base = Params()
    if name != "baseline":
        base = dataclasses.replace(base, **{name: value})
    df = run_sweep(base, reps, grid)
    df["oat_param"] = name
    df["oat_level"] = level
    df["oat_value"] = value if value is not None else np.nan
    return df


def plot_tornado(thr: pd.DataFrame, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    base = thr[thr.oat_param == "baseline"].set_index("attack_mode")["threshold"]
    sub = thr[thr.oat_param != "baseline"]
    wide = sub.pivot_table(index=["oat_param", "attack_mode"], columns="oat_level",
                           values="threshold").reset_index()
    wide["swing"] = (wide["high"] - wide["low"]).abs()
    order = wide.groupby("oat_param")["swing"].sum().sort_values().index.tolist()

    defaults = dataclasses.asdict(Params())
    labels = [f"{p}  ({RANGES[p][0]:g} | {defaults[p]:g} | {RANGES[p][1]:g})" for p in order]

    ink, muted, grid_c = "#222222", "#6b6b6b", "#e5e5e5"
    low_c, high_c = "#9ec5f0", "#1f5fa8"  # one hue, light = low value, dark = high value

    fig, axes = plt.subplots(1, len(MODES), figsize=(12, 0.36 * len(order) + 1.6),
                             sharey=True, constrained_layout=True)
    y = np.arange(len(order))
    for ax, mode in zip(axes, MODES):
        w = wide[wide.attack_mode == mode].set_index("oat_param").reindex(order)
        b = base[mode]
        ax.axvline(b, color=muted, linestyle="--", linewidth=1, zorder=1)
        for yi, (lo, hi) in enumerate(zip(w["low"], w["high"])):
            ax.plot([min(lo, hi, b), max(lo, hi, b)], [yi, yi], color=grid_c, linewidth=2, zorder=1)
        ax.scatter(w["low"], y, s=46, color=low_c, edgecolor="white", linewidth=1.2, zorder=3,
                   label="low value")
        ax.scatter(w["high"], y, s=46, color=high_c, edgecolor="white", linewidth=1.2, zorder=3,
                   label="high value")
        ax.set_title(f"{mode}  (baseline {b:.2f})", color=ink, fontsize=11)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xlabel("robustness threshold\n(bad-actor fraction, pass rate ≥ 95%)", color=ink)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=grid_c, linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9, color=ink)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("One-at-a-time sensitivity of the robustness threshold  "
                 "(label: low | default | high)", fontsize=11, color=ink)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results_oat.csv")
    ap.add_argument("--thr-out", default="oat_thresholds.csv")
    ap.add_argument("--plot", default="figs/sensitivity_tornado.png")
    ap.add_argument("--plot-only", action="store_true", help="re-plot from --thr-out")
    args = ap.parse_args()

    if not args.plot_only:
        grid = np.linspace(0.0, 1.0, 21)
        jobs = [(n, lvl, v, args.reps, grid) for n, lvl, v in _settings()]
        with Pool(args.workers) as pool:
            dfs = pool.map(_run_one, jobs)
        df = pd.concat(dfs, ignore_index=True)
        df.to_csv(args.out, index=False)
        print(f"wrote {args.out} ({len(df)} rows)")

        rows = []
        for (name, level), sub in df.groupby(["oat_param", "oat_level"], sort=False):
            for mode, t in robustness_thresholds(sub).items():
                rows.append({"oat_param": name, "oat_level": level,
                             "oat_value": sub["oat_value"].iloc[0],
                             "attack_mode": mode, "threshold": t})
        thr = pd.DataFrame(rows)
        thr.to_csv(args.thr_out, index=False)
        print(f"wrote {args.thr_out}")
    else:
        thr = pd.read_csv(args.thr_out)

    print(thr.pivot_table(index=["oat_param", "oat_level"], columns="attack_mode",
                          values="threshold").to_string())
    Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
    plot_tornado(thr, Path(args.plot))
    print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()
