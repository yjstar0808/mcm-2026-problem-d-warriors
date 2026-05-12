# MCM/ICM 2026 — Problem D · An Integrated Decision Framework for Professional Sports Teams

> **2026 MCM/ICM submission · Team #2609874 · ICM Problem D** — *Managing Sports for Success*  
> Case study: **Golden State Warriors (NBA)**. Six coupled sub-models translating an owner's *competitive-vs-financial* utility into concrete operational decisions across roster construction, league expansion, dynamic ticket pricing, and key-player-injury response.

[![Contest](https://img.shields.io/badge/contest-MCM%2FICM%202026-blue.svg)](https://www.comap.org/contests/)
[![Problem](https://img.shields.io/badge/problem-D%20(Managing%20Sports%20for%20Success)-success.svg)](#)
[![Team](https://img.shields.io/badge/team-%232609874-orange.svg)](#)
[![Pages](https://img.shields.io/badge/paper-25%20pages-lightgrey.svg)](submission/2609874_MCM2026_ProblemD.pdf)

📄 **Submission paper**: [`submission/2609874_MCM2026_ProblemD.pdf`](submission/2609874_MCM2026_ProblemD.pdf)

---

## 1. What the problem asks

ICM Problem D asks teams to build a quantitative decision-support framework for a professional sports team owner / general manager, balancing **competitive performance** (winning games) and **financial value** (profit and franchise valuation) under league constraints — salary caps, draft / free agency / trade rules, scheduling, expansion shocks, and injury risk. The framework must support six concrete decisions:

1. Dynamic financial leverage adjustment under changing performance and economic conditions
2. Player acquisition strategy (draft / free agency / trade)
3. Adaptation to league expansion (new franchises)
4. One additional business decision (we chose **dynamic ticket pricing**)
5. Managerial response to a key player injury
6. A one- to two-page policy letter for ownership

We selected the **Golden State Warriors** as the representative franchise and built six coupled sub-models that jointly answer all six questions through a single master objective `Q`.

## 2. The framework at a glance

```mermaid
flowchart TB
    Q["<b>Master objective</b><br/>max Q(I) = w₁·Π(I) + w₂·V(I)<br/><i>Net Profit + Team Value</i>"]:::master

    subgraph ROSTER ["Roster decisions"]
        direction TB
        PCA["<b>PCA-based PVI</b><br/>13 per-minute features → 4 PCs"]:::roster
        MC["<b>Monte-Carlo draft / FA / trade</b><br/>E[ΔV], CVaR₁₀%, Pr(feasible)"]:::roster
        CVAR["<b>CVaR-aware ROI selection</b><br/>Optimal hybrid: 20–30% slack → FA"]:::roster
    end

    subgraph COMMERCIAL ["Commercial decisions"]
        direction TB
        RL["<b>RL ticket pricing</b><br/>Q-Learning · 41 home games<br/><b>$413.67M (+123.4%, 100% sell-out)</b>"]:::comm
        WFUNC["<b>Expansion W-function</b><br/>spatial × market × competition kernel<br/>Vegas 0.615 / Seattle 0.023"]:::comm
    end

    subgraph SHOCK ["Risk / shock response"]
        direction TB
        TP["<b>Injury TP-cascade</b><br/>PVI → TP → Win-rate → Revenue → V"]:::shock
        TRADE["<b>Trade-cost optimiser</b><br/>Curry-out: $14.24M trade restores Q"]:::shock
    end

    Q --> ROSTER
    Q --> COMMERCIAL
    Q --> SHOCK

    classDef master fill:#1F3864,stroke:#1F3864,color:#ffffff,stroke-width:2px
    classDef roster fill:#DCEAF7,stroke:#2F5496,color:#1F3864
    classDef comm   fill:#DAE9D6,stroke:#548235,color:#1F3864
    classDef shock  fill:#FBE4D5,stroke:#C55A11,color:#1F3864
```

| # | Module | Role | Headline result |
|---|---|---|---|
| 1 | Q-Model | Master strategic-utility optimiser | Closed-form `I*` derived (Prop. 4.1); valuation-leverage corollary justifies aggressive spending when `M_t > 1` |
| 2 | Player Acquisition | Compare draft / FA / trade under stochastic uncertainty | Free-agent E[ΔV] ≈ 230 units when slack > $20M; draft CVaR ≈ 100–110; **optimal hybrid: 20–30% slack → FA** |
| 3 | League Expansion (W-function) | Quantify spatial × market × competition shock from new franchises | Las Vegas `W_exp ≈ 0.615` vs Seattle `W_exp ≈ 0.023`; expansion → **6.5% league-wide salary inflation**, **3.8% GSW attendance decline** under high competitive pressure |
| 4 | RL Dynamic Ticket Pricing | Q-Learning agent with 41-game season state | **Total revenue $413.67M (+123.4% vs fixed pricing), 100% sell-out** |
| 5 | Injury Shock Response | Curry-out scenario → Team Performance Index → Win Rate → Revenue / Forbes valuation cascade | Early-season core injury triggers automatic leverage reduction; trade-cost optimiser finds **\$14.24M** trade restoring Q to 4318.81 (vs 4253.85 no-trade) |
| 0 | Player Pool | PCA-based 13-feature PVI on all 2023-24 NBA players (per-minute basis) | 4 retained components — scoring efficiency, shot tendency, foul-drawing, interior defense |

Full theoretical derivations, proofs (Prop. 4.1, Cor. 4.1), demand functions, and sensitivity results are in the [submission paper](submission/2609874_MCM2026_ProblemD.pdf).

## 3. Repository layout

```
mcm-2026-problem-d-warriors/
├── submission/
│   └── 2609874_MCM2026_ProblemD.pdf       # The 25-page submission
├── code/
│   ├── 00_player_pool/                     # NBA-wide PCA on 2023-24 player stats
│   ├── 01_q_model/                         # Master Q-model + integrated injury layer
│   ├── 02_player_acquisition/              # Draft/FA/Trade scoring + Monte-Carlo evaluation
│   ├── 03_expansion_w_function/            # W-function for league expansion impact
│   ├── 04_rl_ticket_pricing/               # Q-Learning dynamic pricing (v1 training + v2 final)
│   └── 05_injury_response/                 # Stand-alone injury-shock model
├── data/                                   # Cleaned GSW 2023-24 game & player data
├── docs/                                   # Design docs (Chinese) for the major modules
├── figures/                                # Curated headline figures referenced below
├── requirements.txt
├── LICENSE                                 # MIT (paper is © Team #2609874)
└── README.md                               # this file
```

Each `code/` sub-directory has its own design notes (mostly in Chinese — the team's working language). Section 4 below maps each module to the corresponding paper section.

## 4. Module-by-module guide

### Module 1 — Q-Model (master objective)  ·  `code/01_q_model/`

Two-layer hierarchy:

  * **Macro objective**: `Q(I) = w₁ Π(I) + w₂ V(I)`
  * **Coupling bridge**: total revenue `R_total(I) = R_gate + R_fixed + μ_brand · Σₖ αₖ Iₖ^γₖ` (Cobb–Douglas-style with brand amplification)
  * **Closed form**: `I*ₖ = ((w₁+w₂M)/w₁ · μ_brand · αₖ · γₖ)^(1/(1-γₖ))`

The valuation-multiplier `M(S_t) = μ_base + βₘ ln(mkt) + β_b(B_t-B̄) + β_w(W_t-0.5)` (eq. 4 of the paper) couples the optimiser to the team's state vector `S_t = (B_t, N_star, mkt, W_t)`.

Files:
  * `main.py` — driver
  * `models/main_model.py` — Revenue / Cost / Team-Value / Q calculation
  * `models/team_performance.py` — TP index aggregation
  * `models/win_rate.py` — TP → win-rate mapping
  * `agents/integrated_injury_model.py` — couples the Q-model with the injury layer

📚 Design note (Chinese): [`docs/q_model_architecture.md`](docs/q_model_architecture.md) · [original docx](docs/q_model_architecture.docx)

### Module 2 — Player Acquisition  ·  `code/02_player_acquisition/`

Three strategies evaluated under stochastic player development:

| Channel | Scoring rule | Use case |
|---|---|---|
| Draft-first | `Score_i = PVI_i / Cost_i` | Rebuilding teams with cost certainty |
| Free-agent-first | `Score_i = PVI_i − η_FA · Cost_i` | Short-term competitiveness |
| Trade-first | `Score_k = ΔV_k` (in − out value) | Over-cap rebalancing |

Monte-Carlo simulator with `N_sim` runs reports `E[ΔV]`, `Std(ΔV)`, `CVaR_10%`, `Pr(feasible)` per strategy as a function of budget slack and η.

<p align="center">
  <img src="figures/02_risk_return.png" width="49%"/>
  <img src="figures/02_feasibility.png" width="49%"/>
</p>

📚 Design note (Chinese): [`docs/task2a_player_acquisition.md`](docs/task2a_player_acquisition.md) · [original docx](docs/task2a_player_acquisition.docx)

### Module 3 — League Expansion (W-function)  ·  `code/03_expansion_w_function/`

Spatial-competitive kernel for each new franchise `j`:

```
w_j = exp(-d_j² / 2σ²)  ·  M_j^γ  ·  (1 + λ_exp π_j^est)
```

with σ = 300 mi, γ = 0.5, λ_exp = 0.5. Aggregate shock `W_exp = Σ w_j + h(ΔS)`.

Two transmission channels to the master model:

  1. **Marginal effects** (shift `Q` parameters): `A'₀ = A₀(1 − β_div W_exp)`, `C'_salary = C_salary(1 + η_sal W_exp)`, `E[Wins]' = E[Wins] − δ · W_exp`.
  2. **Level effects** (lump-sum media dilution): `R'_media = R_media · n/(n+k)` — excluded from optimiser to preserve correct marginal incentives.

Cournot-style game-theoretic analysis gives `Q*' = Q* · (n+k+1)/(n+1)` → **6.5% league-wide salary inflation** for `n=30, k=2`.

📚 Design note: [`code/03_expansion_w_function/expansion_design_doc_zh.docx`](code/03_expansion_w_function/expansion_design_doc_zh.docx)

### Module 4 — RL Dynamic Ticket Pricing  ·  `code/04_rl_ticket_pricing/`

Discretised Q-Learning agent prices each of 41 home games. Demand model `D(p) = A₀ · (1 + β_win · win_pct + β_opp · opp_popularity) · e^(-αp)` integrates a season-ticket-holder (STH) value-conversion term into the reward signal:

```
R_t = Revenue(p_t; A'₀, β_opp) − Cost
```

After 8000 training episodes the policy converges to **$413.67M total seasonal revenue** with a **100% sell-out** rate — a **+123.4%** uplift over fixed pricing.

<p align="center">
  <img src="figures/04_rl_pricing_results.png" width="48%"/>
  <img src="figures/04_rl_season_analysis.png" width="48%"/>
</p>

Sensitivity to the Curry star-effect parameter is tabulated in `code/04_rl_ticket_pricing/sensitivity_report.txt`:

<p align="center">
  <img src="figures/04_rl_sensitivity_1d.png" width="48%"/>
  <img src="figures/04_rl_sensitivity_2d.png" width="48%"/>
</p>

### Module 5 — Injury Shock & Dynamic Adjustment  ·  `code/05_injury_response/`

Three-step propagation chain:

  1. **Team Performance Index** `TP = Σ_i (min_i / Σmin) · PVI_i` with dynamic minutes-reallocation when a starter is out.
  2. **Win-rate projection** `W_t = f(TP)` (linear in the local regime).
  3. **Revenue & Forbes-valuation impact** — `R_sponsor` scales with a star-effect coefficient (Curry healthy = 1.0, injured = 0.6, grounded in the empirical 35–40% sponsorship decline observed in his 2019-20 absence and 53M follower social-media reach).

**Curry-out case study (single-season decision regime):**

| Metric | Healthy baseline | Curry-out, no trade | Curry-out, optimal trade |
|---|---:|---:|---:|
| Team Performance | 43.73 | 37.74 | 46.56 |
| Full-season win rate | 0.585 | 0.556 | 0.582 |
| Expected total wins | 48.0 | 45.6 | 47.7 |
| Trade cost ($M) | — | 0 | 14.24 |
| Revenue ($M) | 663.67 | 623.67 | 623.67 |
| Team Value ($M) | 8 800 | 8 568 | 8 776 |
| **Q** | **4 373.85** | **4 253.85** | **4 318.81** |

Numbers reproduced by `code/05_injury_response/main.py`. Sensitivity to (α, β) preference weights is tabulated in the paper §8 and the README of the module.

📚 Design note (Chinese): [`docs/task2b_injury_response.md`](docs/task2b_injury_response.md) · [original docx](docs/task2b_injury_response.docx)

### Module 0 — Player Pool & PCA  ·  `code/00_player_pool/`

NBA-wide pull (via `nba_api`) of all 2023-24 player season stats, normalised to per-minute, PCA-projected to 4 components representing **scoring efficiency / shot tendency / foul-drawing / interior defense**. Provides the PVI used everywhere downstream.

<p align="center">
  <img src="figures/00_pca_scatter.png" width="48%"/>
  <img src="figures/00_top30_players.png" width="48%"/>
</p>

## 5. Reproducing the headline results

```bash
pip install -r requirements.txt

# Module 4 — RL pricing (final v2)
python code/04_rl_ticket_pricing/main.py

# Module 5 — injury-response case study with the Curry scenario
python code/05_injury_response/main.py

# Module 2 — Monte-Carlo acquisition strategy comparison
python code/02_player_acquisition/mc_strategy_evaluation.py
```

Each module's own `README` / `README_zh.md` gives more granular invocation instructions and parameter explanations.

## 6. Author & team

**Lead modelling / code lead:** Jie Yuan (袁捷) · Wenzhou-Kean University

**Acknowledgements:** This work is the joint submission of MCM/ICM Team #2609874. The full team contributed to problem analysis, modelling discussion, and manuscript preparation; the code in this repository was primarily authored and integrated by Jie Yuan. The complete submission paper credits all team members in its title block.

## 7. Notes on this repository

  * The **submission paper** (`submission/2609874_MCM2026_ProblemD.pdf`) is the official team work, preserved exactly as submitted. It is the canonical reference for all theoretical derivations, parameter justifications, and discussion of limitations.
  * The **2026 MCM/ICM problem statements** are © 2026 COMAP and are not redistributed in this repository. The relevant problem is available from [comap.org](https://www.comap.org/contests/).
  * Some module-level design notes are in **Chinese** (the team's working language). They are preserved as-is; the top-level README and the submission paper are in English.
  * Several module READMEs were written during late-night coding sessions for internal team use and are correspondingly informal. They are kept here for honesty / provenance — feel free to read past the working-tone tone.

## 8. Contact

**Jie Yuan** (袁捷) · 📧 [yuanjie@kean.edu](mailto:yuanjie@kean.edu)

For requests for collaboration, replication assistance, or discussion of the modelling choices, please email.
