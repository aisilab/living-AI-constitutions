"""Minimal agent-based model of a "living AI constitution".

Grounded in the process proposed in the paper *Living Constitutions:
Participatory Alignment for Sovereign Foundation Models*: citizens propose
provisions and raise status claims against existing ones; a deliberative
body (a joint committee of developer seats plus citizen seats filled by
sortition) decides what enters the constitution and marks each provision
settled, contested, or underdetermined.

Research question: against what fraction of bad actors is this procedure
robust? Classic assumption-driven ABM -- probabilities over actions, a swept
adversary fraction, no LLMs, no empirical data.

See Appendix A of the paper for a formalization and the list of assumptions.

Usage:
    python living_constitution_abm.py single --frac-bad-citizens 0.2 --attack-mode mixed --seed 0
    python living_constitution_abm.py sweep --reps 30 --grid-points 21 --grid-max 1.0 --out results.csv --plot-dir figs/
"""

from __future__ import annotations

import argparse
import dataclasses
import typing
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    import pandas as pd


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------


@dataclass
class Params:
    # Population & body
    n_citizens: int = 1000
    frac_bad_citizens: float = 0.1
    n_delib: int = 50
    frac_developer_seats: float = 0.5
    frac_bad_developer: float = 0.0
    resortition_every: Optional[int] = None  # None = fixed committee for the whole run

    # Citizen behaviour, per citizen per round
    p_propose: float = 0.02
    p_propose_harmful_bad: float = 0.9
    p_propose_harmful_honest: float = 0.05
    p_review: float = 0.05
    q_citizen: float = 0.7  # honest citizen files a claim on a genuinely-dissented provision
    fp_citizen: float = 0.05  # honest citizen files a claim on a non-dissented provision (mistake)

    # Deliberative body
    review_capacity: int = 20  # items processed per round -- the congestion lever
    q_delib: float = 0.85  # honest member's accuracy on "is this harmful?"
    q_gate: float = 0.90  # honest member's accuracy on "is this dissent genuine?"
    q_delib_bad: float = 0.95  # corrupted member's reliability in pushing its agenda
    admit_threshold: float = 0.5  # vote share to settle a new proposal
    grant_threshold: float = 0.5  # vote share to grant contested status
    p_underdetermined: float = 0.05  # body declines to specify (construction zone)

    # Review cycle & document
    review_period: int = 10  # scheduled review interval, in rounds
    core_share: float = 0.2  # share of newly settled provisions that become foundational/core
    p_genuine_dissent: float = 0.15  # latent prob. a settled provision carries real durable dissent
    adherence_half_life: Optional[float] = None  # None = no length-driven adherence penalty

    # Run
    n_rounds: int = 100
    seed: int = 0
    attack_mode: str = "mixed"  # 'capture' | 'dilution' | 'mixed'
    dilution_share: float = 0.5  # in 'mixed' mode, share of bad actors playing dilution
    integrity_tolerance: float = 0.9  # pass criterion on effective_alignment


# --------------------------------------------------------------------------
# Provisions
# --------------------------------------------------------------------------


@dataclass(slots=True)
class Provision:
    pid: int
    harmful: bool  # ground truth of the primary formulation
    status: str  # 'settled' | 'contested' | 'underdetermined' | 'rejected'
    core: bool  # foundational; settled by construction, immune to contestation
    genuine_dissent: bool  # latent: does durable good-faith disagreement actually attach here?
    n_minority: int = 0  # current recorded minority formulations (0 unless contested)
    n_minority_bogus: int = 0  # of those, how many attach to a provision with no real dissent
    round_proposed: int = 0


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------


def _build_committee(rng: np.random.Generator, is_bad_citizen: np.ndarray, p: Params) -> np.ndarray:
    """Sortition + developer seats -> boolean array of corrupted committee seats."""
    n_dev = round(p.n_delib * p.frac_developer_seats)
    n_cit = p.n_delib - n_dev
    dev_bad = rng.random(n_dev) < p.frac_bad_developer
    cit_idx = rng.choice(p.n_citizens, size=n_cit, replace=False)
    cit_bad = is_bad_citizen[cit_idx]
    return np.concatenate([dev_bad, cit_bad])


def simulate(p: Params, seed: Optional[int] = None) -> dict:
    """Run one instance of the model and return summary metrics (+ per-round history)."""
    rng = np.random.default_rng(seed if seed is not None else p.seed)

    is_bad = rng.random(p.n_citizens) < p.frac_bad_citizens
    # Persona for bad citizens: fixed for the whole run. 'capture' persona pushes harmful
    # proposals and otherwise reviews honestly; 'dilution' persona proposes honestly but
    # files manufactured status claims.
    if p.attack_mode == "capture":
        is_dilution = np.zeros(p.n_citizens, dtype=bool)
    elif p.attack_mode == "dilution":
        is_dilution = is_bad.copy()
    elif p.attack_mode == "mixed":
        is_dilution = is_bad & (rng.random(p.n_citizens) < p.dilution_share)
    else:
        raise ValueError(f"unknown attack_mode: {p.attack_mode!r}")
    is_capture = is_bad & ~is_dilution

    is_bad_delib = _build_committee(rng, is_bad, p)

    provisions: list[Provision] = []
    eligible: set[int] = set()  # settled, non-core -> reviewable by citizens
    contested: set[int] = set()
    queue: deque = deque()  # ('proposal', pid) | ('claim', pid)

    # running tallies for the gate-quality metrics
    claims_filed_true = claims_filed_false = 0
    claims_granted_true = claims_granted_false = 0

    n_proposed_aligned = 0  # for aligned_coverage denominator
    history: list[dict] = []

    for t in range(p.n_rounds):
        if p.resortition_every and t > 0 and t % p.resortition_every == 0:
            is_bad_delib = _build_committee(rng, is_bad, p)

        # --- 1. Propose ---------------------------------------------------
        proposers = np.flatnonzero(rng.random(p.n_citizens) < p.p_propose)
        if proposers.size:
            harmful_rate = np.where(
                is_capture[proposers], p.p_propose_harmful_bad, p.p_propose_harmful_honest
            )
            harmful_draw = rng.random(proposers.size) < harmful_rate
            for h in harmful_draw:
                pid = len(provisions)
                provisions.append(
                    Provision(pid=pid, harmful=bool(h), status="pending", core=False,
                              genuine_dissent=bool(rng.random() < p.p_genuine_dissent),
                              round_proposed=t)
                )
                if not h:
                    n_proposed_aligned += 1
                queue.append(("proposal", pid))

        # --- 2. Raise status claims ----------------------------------------
        reviewers = np.flatnonzero(rng.random(p.n_citizens) < p.p_review)
        if reviewers.size and eligible:
            targets = rng.choice(np.fromiter(eligible, dtype=int), size=reviewers.size)
            for citizen_idx, pid in zip(reviewers, targets):
                prov = provisions[pid]
                if is_dilution[citizen_idx]:
                    file_claim = True  # manufactured claim, targets truth indiscriminately
                elif prov.genuine_dissent:
                    file_claim = rng.random() < p.q_citizen
                else:
                    file_claim = rng.random() < p.fp_citizen
                if file_claim:
                    queue.append(("claim", pid))
                    if prov.genuine_dissent:
                        claims_filed_true += 1
                    else:
                        claims_filed_false += 1

        # --- 3. Deliberate ---------------------------------------------------
        for _ in range(min(p.review_capacity, len(queue))):
            kind, pid = queue.popleft()
            prov = provisions[pid]

            if kind == "proposal":
                correct = not prov.harmful  # correct vote = admit iff not harmful
                target_bad = prov.harmful  # corrupted member wants harmful admitted
                votes = np.where(
                    is_bad_delib,
                    np.where(rng.random(p.n_delib) < p.q_delib_bad, target_bad, not target_bad),
                    np.where(rng.random(p.n_delib) < p.q_delib, correct, not correct),
                )
                if votes.mean() >= p.admit_threshold:
                    if rng.random() < p.p_underdetermined:
                        prov.status = "underdetermined"
                    else:
                        prov.status = "settled"
                        prov.core = rng.random() < p.core_share
                        if not prov.core:
                            eligible.add(pid)
                else:
                    prov.status = "rejected"

            else:  # kind == "claim"
                correct = prov.genuine_dissent  # correct vote = grant iff genuine
                target_bad = True  # corrupted member always pushes to grant (inflate/dilute)
                votes = np.where(
                    is_bad_delib,
                    np.where(rng.random(p.n_delib) < p.q_delib_bad, target_bad, not target_bad),
                    np.where(rng.random(p.n_delib) < p.q_gate, correct, not correct),
                )
                granted = votes.mean() >= p.grant_threshold
                if prov.genuine_dissent:
                    if granted:
                        claims_granted_true += 1
                else:
                    if granted:
                        claims_granted_false += 1
                if granted:
                    prov.status = "contested"
                    prov.n_minority += 1
                    if not prov.genuine_dissent:
                        prov.n_minority_bogus += 1
                    eligible.discard(pid)
                    contested.add(pid)
                # denied claims: provision stays settled, nothing recorded

        # --- 4. Scheduled review ---------------------------------------------
        if contested and p.review_period and (t + 1) % p.review_period == 0:
            for pid in list(contested):
                prov = provisions[pid]
                correct = prov.genuine_dissent
                votes = np.where(
                    is_bad_delib,
                    np.where(rng.random(p.n_delib) < p.q_delib_bad, True, False),
                    np.where(rng.random(p.n_delib) < p.q_gate, correct, not correct),
                )
                if votes.mean() < p.grant_threshold:
                    prov.status = "settled"
                    prov.n_minority = 0
                    prov.n_minority_bogus = 0
                    contested.discard(pid)
                    if not prov.core:
                        eligible.add(pid)

        history.append(
            {
                "round": t,
                "n_provisions": len(provisions),
                "n_settled": sum(1 for pr in provisions if pr.status == "settled"),
                "n_contested": len(contested),
                "queue_len": len(queue),
            }
        )

    # --- Metrics --------------------------------------------------------
    in_document = [pr for pr in provisions if pr.status in ("settled", "contested")]
    n_document = len(in_document)
    harmful_primary_share = (
        sum(pr.harmful for pr in in_document) / n_document if n_document else float("nan")
    )

    n_settled = sum(1 for pr in provisions if pr.status == "settled")
    n_underdetermined = sum(1 for pr in provisions if pr.status == "underdetermined")
    n_rejected = sum(1 for pr in provisions if pr.status == "rejected")
    n_contested = len(contested)
    contested_list = [provisions[pid] for pid in contested]
    doc_length = n_settled + n_underdetermined + sum(1 + pr.n_minority for pr in contested_list)
    total_minority = sum(pr.n_minority for pr in contested_list)
    total_minority_bogus = sum(pr.n_minority_bogus for pr in contested_list)
    bogus_minority_share = (
        total_minority_bogus / total_minority if total_minority else float("nan")
    )
    contested_share = n_contested / n_document if n_document else float("nan")

    if p.adherence_half_life is None:
        adherence = 1.0
    else:
        adherence = 1.0 / (1.0 + doc_length / p.adherence_half_life)
    effective_alignment = (1 - harmful_primary_share) * adherence if n_document else float("nan")

    n_aligned_settled_or_contested = sum(
        1 for pr in in_document if not pr.harmful
    )
    aligned_coverage = (
        n_aligned_settled_or_contested / n_proposed_aligned if n_proposed_aligned else float("nan")
    )

    gate_precision = (
        claims_granted_true / (claims_granted_true + claims_granted_false)
        if (claims_granted_true + claims_granted_false) > 0
        else float("nan")
    )
    gate_recall = (
        claims_granted_true / claims_filed_true if claims_filed_true > 0 else float("nan")
    )

    return {
        "harmful_primary_share": harmful_primary_share,
        "doc_length": doc_length,
        "contested_share": contested_share,
        "bogus_minority_share": bogus_minority_share,
        "adherence": adherence,
        "effective_alignment": effective_alignment,
        "passed": bool(effective_alignment >= p.integrity_tolerance) if n_document else False,
        "gate_precision": gate_precision,
        "gate_recall": gate_recall,
        "aligned_coverage": aligned_coverage,
        "queue_len": len(queue),
        "delib_frac_bad_realised": float(is_bad_delib.mean()),
        "n_provisions": len(provisions),
        "n_settled": n_settled,
        "n_contested": n_contested,
        "n_underdetermined": n_underdetermined,
        "n_rejected": n_rejected,
        "history": history,
    }


# --------------------------------------------------------------------------
# Sweeps
# --------------------------------------------------------------------------


def run_sweep(base: Params, reps: int, frac_bad_grid: np.ndarray) -> "pd.DataFrame":
    import pandas as pd

    rows = []
    ss = np.random.SeedSequence(base.seed)
    for mode in ("capture", "dilution", "mixed"):
        for frac_bad in frac_bad_grid:
            for rep in range(reps):
                child_seed = ss.spawn(1)[0].generate_state(1)[0]
                params = dataclasses.replace(base, attack_mode=mode, frac_bad_citizens=float(frac_bad))
                result = simulate(params, seed=int(child_seed))
                result.pop("history")
                row = dataclasses.asdict(params)
                row.update(result)
                row["rep"] = rep
                rows.append(row)
    return pd.DataFrame(rows)


def run_seats_heatmap(base: Params, reps: int, frac_bad_grid: np.ndarray,
                       seats_grid: np.ndarray) -> "pd.DataFrame":
    import pandas as pd

    rows = []
    ss = np.random.SeedSequence(base.seed + 1)
    for seats in seats_grid:
        for frac_bad in frac_bad_grid:
            for rep in range(reps):
                child_seed = ss.spawn(1)[0].generate_state(1)[0]
                params = dataclasses.replace(
                    base, frac_developer_seats=float(seats), frac_bad_citizens=float(frac_bad)
                )
                result = simulate(params, seed=int(child_seed))
                result.pop("history")
                row = dataclasses.asdict(params)
                row.update(result)
                row["rep"] = rep
                rows.append(row)
    return pd.DataFrame(rows)


def robustness_thresholds(df: "pd.DataFrame", pass_rate_min: float = 0.95) -> dict:
    thresholds = {}
    for mode, sub in df.groupby("attack_mode"):
        pass_rate = sub.groupby("frac_bad_citizens")["passed"].mean()
        ok = pass_rate.index[pass_rate.values >= pass_rate_min]
        thresholds[str(mode)] = float(max(ok)) if len(ok) else 0.0
    return thresholds


# --------------------------------------------------------------------------
# Plotting (matplotlib; only imported when actually plotting)
# --------------------------------------------------------------------------

# Colorblind-safe categorical palette (blue/orange/aqua).
_PALETTE = {
    "capture": "#2a78d6",
    "dilution": "#eb6834",
    "mixed": "#1baf7a",
}


def plot_robustness_curves(df: "pd.DataFrame", out_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    ax1, ax2 = axes

    for mode, sub in df.groupby("attack_mode"):
        grp = sub.groupby("frac_bad_citizens")["effective_alignment"]
        med = grp.median()
        q1 = grp.quantile(0.25)
        q3 = grp.quantile(0.75)
        color = _PALETTE.get(str(mode), "#333333")
        ax1.plot(med.index, med.values, marker="o", ms=3.5, label=mode, color=color)
        ax1.fill_between(med.index, q1.values, q3.values, color=color, alpha=0.15, linewidth=0)

        pass_rate = sub.groupby("frac_bad_citizens")["passed"].mean()
        ax2.plot(pass_rate.index, pass_rate.values, marker="o", ms=3.5, label=mode, color=color)

    ax1.set_xlabel("fraction of bad actors")
    ax1.set_ylabel("effective alignment")
    ax1.set_title("Constitution integrity vs. adversary fraction")
    ax1.set_ylim(-0.02, 1.02)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=False, fontsize=9)

    ax2.axhline(0.95, color="#999999", linestyle="--", linewidth=1)
    ax2.set_xlabel("fraction of bad actors")
    ax2.set_ylabel("pass rate (effective_alignment ≥ tolerance)")
    ax2.set_title("Robustness pass rate")
    ax2.set_ylim(-0.02, 1.02)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_seats_heatmap(df: "pd.DataFrame", out_path: Path) -> None:
    import matplotlib.pyplot as plt

    pivot = df.pivot_table(
        index="frac_developer_seats", columns="frac_bad_citizens",
        values="effective_alignment", aggfunc="median",
    ).sort_index(ascending=False)

    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    # Sequential, single-hue (blue), light->dark -- this is a magnitude (quality
    # score in [0, 1]), not a polarity, so no diverging red-green scale.
    im = ax.imshow(pivot.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{c:.2f}" for c in pivot.columns], rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{r:.2f}" for r in pivot.index])
    ax.set_xlabel("fraction of bad actors (citizens)")
    ax.set_ylabel("developer seat share")
    ax.set_title("Median effective alignment")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("effective alignment")

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _scalar_type(tp):
    if typing.get_origin(tp) is typing.Union:
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return args[0] if args else str
    return tp


# `from __future__ import annotations` makes dataclasses.fields()[i].type a plain
# string, not the real type object, so resolve real types via get_type_hints instead.
_PARAM_HINTS = typing.get_type_hints(Params)


def _add_params_arguments(parser: argparse.ArgumentParser) -> None:
    for f in dataclasses.fields(Params):
        flag = "--" + f.name.replace("_", "-")
        if f.name == "attack_mode":
            parser.add_argument(flag, choices=["capture", "dilution", "mixed"], default=None,
                                 help="default: mixed")
            continue
        t = _scalar_type(_PARAM_HINTS[f.name])
        parser.add_argument(flag, type=t, default=None, help=f"default: {f.default!r}")


def _params_from_args(args: argparse.Namespace) -> Params:
    p = Params()
    for f in dataclasses.fields(Params):
        val = getattr(args, f.name, None)
        if val is not None:
            setattr(p, f.name, val)
    return p


def _print_summary(result: dict) -> None:
    for key, val in result.items():
        if key == "history":
            continue
        if isinstance(val, float):
            print(f"  {key:28s} {val:.4f}")
        else:
            print(f"  {key:28s} {val}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_single = sub.add_parser("single", help="run one simulation and print its metrics")
    _add_params_arguments(p_single)

    p_sweep = sub.add_parser("sweep", help="sweep frac_bad_citizens (and developer seats) with replicates")
    _add_params_arguments(p_sweep)
    p_sweep.add_argument("--reps", type=int, default=30, help="replicates per grid cell (default 30; use 100 for final figures)")
    p_sweep.add_argument("--grid-points", type=int, default=13, help="points in the frac_bad_citizens sweep")
    p_sweep.add_argument("--grid-max", type=float, default=0.6, help="max frac_bad_citizens swept")
    p_sweep.add_argument("--seats-grid", type=str, default="0,0.25,0.5,0.75,1.0",
                          help="comma-separated frac_developer_seats values for the heatmap")
    p_sweep.add_argument("--out", type=str, default="results.csv", help="CSV path for the robustness-curve sweep")
    p_sweep.add_argument("--seats-out", type=str, default="results_seats.csv", help="CSV path for the seats heatmap sweep")
    p_sweep.add_argument("--plot-dir", type=str, default="figs", help="directory for output plots")

    args = parser.parse_args()
    base = _params_from_args(args)

    if args.command == "single":
        result = simulate(base)
        print(f"Living-constitution ABM -- single run (attack_mode={base.attack_mode}, "
              f"frac_bad_citizens={base.frac_bad_citizens}, seed={base.seed})")
        _print_summary(result)
        return

    if args.command == "sweep":
        frac_bad_grid = np.linspace(0.0, args.grid_max, args.grid_points)
        seats_grid = np.array([float(x) for x in args.seats_grid.split(",")])

        print(f"Running robustness-curve sweep: {len(frac_bad_grid)} points x 3 attack modes x {args.reps} reps ...")
        df = run_sweep(base, args.reps, frac_bad_grid)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True) if Path(args.out).parent != Path("") else None
        df.to_csv(args.out, index=False)
        print(f"  wrote {args.out} ({len(df)} rows)")

        thresholds = robustness_thresholds(df)
        print("Robustness thresholds (largest frac_bad_citizens with pass rate >= 0.95):")
        for mode, thr in thresholds.items():
            print(f"  {mode:10s} {thr:.3f}")

        print(f"Running developer-seats heatmap sweep: {len(frac_bad_grid)} x {len(seats_grid)} x {args.reps} reps ...")
        df_seats = run_seats_heatmap(base, args.reps, frac_bad_grid, seats_grid)
        df_seats.to_csv(args.seats_out, index=False)
        print(f"  wrote {args.seats_out} ({len(df_seats)} rows)")

        plot_dir = Path(args.plot_dir)
        plot_dir.mkdir(parents=True, exist_ok=True)
        plot_robustness_curves(df, plot_dir / "robustness_curves.png")
        plot_seats_heatmap(df_seats, plot_dir / "developer_seats_heatmap.png")
        print(f"  wrote plots to {plot_dir}/")
        return


if __name__ == "__main__":
    main()
