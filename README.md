# Living AI Constitutions: agent-based model

Code and simulation data for the paper **"Living Constitutions: Participatory Alignment for Sovereign Foundation Models"** (Stine Lyngsø Beltoft, Jonas Vistrup, Peter Schneider-Kamp, Lukas Galke Poech; IASEAI 2027).

The model simulates a process in which citizens propose and contest provisions of an AI constitution and a deliberative body decides on them. It asks what fraction of bad actors among the citizens the process tolerates. A formal description is in Appendix A of the paper.

**Scope.** This is an exploratory model. All probabilities are assumptions and are not derived from real-world data. The results are not predictions of how such a process would behave in practice.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

A single run:

```bash
python living_constitution_abm.py single --frac-bad-citizens 0.2 --attack-mode mixed --seed 0
```

Main experiments (robustness curves and developer-seat heatmap, Sections 5.1 and 5.2). The grid options are needed to match the paper:

```bash
python living_constitution_abm.py sweep --reps 30 --grid-points 21 --grid-max 1.0 \
    --out data/results.csv --seats-out data/results_seats.csv --plot-dir figs
```

Sensitivity analysis (Section 5.3; 54,810 runs, parallelized):

```bash
python sensitivity_oat.py --reps 30 --workers 8 \
    --out data/results_oat.csv.gz --thr-out data/oat_thresholds.csv --plot figs/sensitivity_tornado.png
```

These commands overwrite the files in `data/` and `figs/`. Seeds are fixed. Every model parameter can be set on the command line, see `python living_constitution_abm.py single --help`.

## Data

| File | Content |
|---|---|
| `data/results.csv` | All runs for the robustness curves (Fig. 2, Table 1) |
| `data/results_seats.csv` | All runs for the developer-seat experiment (Fig. 3, Table 2) |
| `data/results_oat.csv.gz` | All runs of the sensitivity analysis |
| `data/oat_thresholds.csv` | Robustness thresholds per parameter setting (Table 3) |

## Parameter names

| Paper | Code | Meaning |
|---|---|---|
| $N$ | `n_citizens` | Number of citizens |
| $R$ | `n_rounds` | Number of rounds |
| $\phi$ | `frac_bad_citizens` | Bad-actor fraction among citizens |
| $\sigma$ | `frac_developer_seats` | Developer seat share |
| $\delta$ | `dilution_share` | Share of bad actors playing dilution (mixed strategy) |
| $\theta$ | `admit_threshold`, `grant_threshold` | Vote threshold |
| $u$ | `p_underdetermined` | Probability that an admitted proposal is underdetermined |
| $\tau$ | `integrity_tolerance` | Effective alignment needed to pass |
| $K$ | `n_delib` | Committee size |
| $C$ | `review_capacity` | Items processed per round |
| $q_h$ | `q_delib` | Honest members' accuracy in judging harm |
| $q_d$ | `q_gate` | Honest members' accuracy in judging dissent |
| $q_b$ | `q_delib_bad` | Reliability of bad actors in the committee |
| $\pi$ | `p_propose` | Probability of proposing |
| $\eta_1$ | `p_propose_harmful_bad` | Probability that a capture actor's proposal is harmful |
| $\eta_0$ | `p_propose_harmful_honest` | Probability that any other proposal is harmful |
| $r$ | `p_review` | Probability of reviewing |
| $f_1$ | `q_citizen` | Claim rate on provisions with genuine dissent |
| $f_0$ | `fp_citizen` | Claim rate on provisions without genuine dissent |
| $\rho$ | `p_genuine_dissent` | Probability of genuine dissent |
| $\kappa$ | `core_share` | Share of settled provisions that become core |
| $T$ | `review_period` | Rounds between scheduled reviews |

The code also has options that the paper does not use: `resortition_every`, `frac_bad_developer`, and `adherence_half_life`.

## License

MIT, see [LICENSE](LICENSE).
