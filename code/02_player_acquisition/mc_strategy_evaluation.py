"""
mc_strategy_evaluation_real.py
==============================
Monte Carlo Strategy Evaluation (REAL DATA, based on your current project files)

Uses ONLY your existing datasets in task2_new:

- real data/team_roster_real.csv
- Draft/draft_得分.csv
- FA/FA_得分.csv
- Trade/trade_score.csv

Outputs:
- mc_outputs/metrics_summary.csv
- mc_outputs/simulations_long.csv
- figures (*.png)

Author: (you)
"""

from __future__ import annotations

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional

# ============================================================
# 0) PATH CONFIG (CHANGE THIS)
# ============================================================
BASE_DIR = "/Users/ASKSA/PycharmProjects/2026MCM/task2_new"  # <<< change to your task2_new path

TEAM_CSV  = os.path.join(BASE_DIR, "real data", "team_roster_real.csv")
DRAFT_CSV = os.path.join(BASE_DIR, "3种tragedy score函数构建", "Draft", "draft_得分.csv")
FA_CSV    = os.path.join(BASE_DIR, "3种tragedy score函数构建", "FA", "FA_得分.csv")
TRADE_CSV = os.path.join(BASE_DIR, "3种tragedy score函数构建", "Trade", "trade_score.csv")

OUT_DIR = os.path.join(BASE_DIR, "mc_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# 1) MONTE CARLO CONFIG
# ============================================================
N_SIM = 300
RANDOM_SEED = 42

ALPHA_CVAR = 0.10     # 10% tail CVaR
SIGMA_DEV = 0.15      # performance uncertainty (multiplicative)
BID_RANGE = 0.20      # FA bidding range ±20%
P_TRADE_AVAIL = 0.30  # each sim: only this fraction of trade packages is "available"

# Strategy selection (basic version)
TOPK_DRAFT = 3
TOPK_FA = 3
TOPK_TRADE = 2

# Trade scoring weights (used when recomputing ΔV under shocks)
LAMBDA_SALARY = 1.0
MU_STRUCTURE = 10.0

# Salary match (use your simplified CBA proxy)
USE_SALARY_MATCH = True
SALARY_MATCH_TOL = 0.20

# Roster constraints (hard)
ROSTER_SIZE_LIMIT = 15
MIN_G, MIN_F, MIN_C = 4, 4, 2

# Desired depth (soft targets) — can tune or set from your Task2 needs
D_POS_G, D_POS_F, D_POS_C = 4, 4, 2
W_G, W_F, W_C = 1.0, 1.0, 1.0

# Budget constraint (C1)
# You can set B_TASK1 explicitly.
# If you don't know B_task1 yet, a safe default is: current payroll + extra budget.
EXTRA_BUDGET_M = 10.0  # add 10M cap space as baseline
BUDGET_TIGHTEN_RATIO = 0.85  # condition analysis: tight budget = 85% baseline

# ============================================================
# 2) UTILS
# ============================================================
def to_num(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def norm_pos_gfc(x) -> str:
    s = str(x).upper().strip()
    return s if s in {"G","F","C"} else "UNK"

def cvar(x: np.ndarray, alpha: float) -> float:
    if len(x) == 0:
        return float("nan")
    v = np.sort(x)
    k = max(1, int(math.ceil(alpha * len(v))))
    return float(v[:k].mean())

def perf_shock(pv: float, rng: np.random.Generator, sigma: float) -> float:
    # lognormal-ish with mean ~ 1
    eps = rng.normal(loc=-0.5*sigma*sigma, scale=sigma)
    return float(pv * math.exp(eps))

def fa_bid_cost(base_salary_m: float, rng: np.random.Generator, bid_range: float) -> float:
    if not np.isfinite(base_salary_m):
        return float("nan")
    lo = base_salary_m * (1 - bid_range)
    hi = base_salary_m * (1 + bid_range)
    return float(rng.uniform(lo, hi))

def count_pos(df: pd.DataFrame) -> Dict[str,int]:
    c = df["pos_gfc"].value_counts().to_dict()
    return {"G": int(c.get("G",0)), "F": int(c.get("F",0)), "C": int(c.get("C",0))}

def feasible_hard(counts: Dict[str,int], roster_size: int) -> bool:
    if counts["G"] < MIN_G: return False
    if counts["F"] < MIN_F: return False
    if counts["C"] < MIN_C: return False
    if roster_size > ROSTER_SIZE_LIMIT: return False
    return True

def structure_penalty(counts: Dict[str,int]) -> float:
    short_g = max(0, D_POS_G - counts["G"])
    short_f = max(0, D_POS_F - counts["F"])
    short_c = max(0, D_POS_C - counts["C"])
    return float(W_G*short_g + W_F*short_f + W_C*short_c)

def salary_match_ok(s_out: float, s_in: float) -> bool:
    if not USE_SALARY_MATCH:
        return True
    eps = 1e-9
    return abs(s_in - s_out) / max(s_out, eps) <= SALARY_MATCH_TOL


# ============================================================
# 3) LOAD DATA (YOUR CURRENT FILES)
# ============================================================
def load_team() -> pd.DataFrame:
    team = pd.read_csv(TEAM_CSV)

    # standardize names
    if "player_name" not in team.columns:
        # your roster sometimes uses pid as player name
        if "pid" in team.columns:
            team = team.rename(columns={"pid": "player_name"})
        elif "PLAYER_NAME" in team.columns:
            team = team.rename(columns={"PLAYER_NAME": "player_name"})
        else:
            raise ValueError("[team_roster_real.csv] need player_name (or pid) column")

    if "v_performance" not in team.columns:
        if "V_performance" in team.columns:
            team = team.rename(columns={"V_performance": "v_performance"})
        elif "value_total" in team.columns:
            team = team.rename(columns={"value_total": "v_performance"})
        else:
            raise ValueError("[team_roster_real.csv] need v_performance (or value_total)")

    team = to_num(team, ["salary_next_m", "v_performance"])
    team["pos_gfc"] = team["pos_gfc"].apply(norm_pos_gfc)
    team["player_name"] = team["player_name"].astype(str).str.strip()

    # drop invalid
    team = team[team["salary_next_m"].notna() & team["v_performance"].notna()].copy()
    return team


def load_draft_scores() -> pd.DataFrame:
    df = pd.read_csv(DRAFT_CSV)

    # ---------- 1) rename common columns ----------
    rename_map = {}
    if "PLAYER_NAME" in df.columns and "player_name" not in df.columns:
        rename_map["PLAYER_NAME"] = "player_name"
    if "V_performance" in df.columns and "v_performance" not in df.columns:
        rename_map["V_performance"] = "v_performance"
    if "PV" in df.columns and "v_performance" not in df.columns:
        rename_map["PV"] = "v_performance"

    # cost
    if "salary" in df.columns and "cost_m" not in df.columns:
        rename_map["salary"] = "cost_m"
    if "salary_m" in df.columns and "cost_m" not in df.columns:
        rename_map["salary_m"] = "cost_m"
    if "Cost" in df.columns and "cost_m" not in df.columns:
        rename_map["Cost"] = "cost_m"
    if "cost" in df.columns and "cost_m" not in df.columns:
        rename_map["cost"] = "cost_m"

    # position
    if "pos" in df.columns and "pos_gfc" not in df.columns:
        rename_map["pos"] = "pos_gfc"
    if "POSITION" in df.columns and "pos_gfc" not in df.columns:
        rename_map["POSITION"] = "pos_gfc"

    df = df.rename(columns=rename_map)

    # ---------- 2) required checks ----------
    if "player_name" not in df.columns:
        raise ValueError("[draft_得分.csv] must contain player_name/PLAYER_NAME")
    if "v_performance" not in df.columns:
        raise ValueError("[draft_得分.csv] must contain v_performance (or PV/V_performance)")
    if "cost_m" not in df.columns:
        raise ValueError("[draft_得分.csv] must contain cost_m (rookie salary in million)")

    df = to_num(df, ["v_performance", "cost_m"])
    df["player_name"] = df["player_name"].astype(str).str.strip()

    if "pos_gfc" in df.columns:
        df["pos_gfc"] = df["pos_gfc"].apply(norm_pos_gfc)
    else:
        df["pos_gfc"] = "UNK"

    df = df.dropna(subset=["v_performance", "cost_m"]).copy()

    # ---------- 3) auto-detect score column ----------
    # Priority: exact names -> fuzzy candidates -> fallback formula
    score_candidates_priority = [
        "score", "Score", "SCORE",
        "draft_score", "Draft_Score", "DRAFT_SCORE",
        "score_i", "Score_i", "SCORE_I",
        "PV_over_Cost", "pv_over_cost", "value_per_cost",
        "ratio", "pv_cost_ratio"
    ]

    score_col = None
    for c in score_candidates_priority:
        if c in df.columns:
            score_col = c
            break

    # If still none: find numeric columns containing "score" or "ratio"
    if score_col is None:
        for c in df.columns:
            cl = str(c).lower()
            if ("score" in cl or "ratio" in cl) and c not in ["v_performance", "cost_m"]:
                score_col = c
                break

    # ---------- 4) build/rename score ----------
    if score_col is not None:
        df = df.rename(columns={score_col: "score"})
        df = to_num(df, ["score"])
        df = df.dropna(subset=["score"]).copy()
    else:
        # hard fallback: score = PV / Cost
        df["score"] = df["v_performance"] / (df["cost_m"] + 1e-9)

    return df
def load_fa_scores() -> pd.DataFrame:
    """
    Robust loader for FA_得分.csv

    It must output at least:
      player_name, pos_gfc, v_performance, cost_m, score

    Priority for v_performance:
      (1) from FA_得分.csv itself (auto-detect column names)
      (2) merge nba_2023_24_all_players_pca.csv (V_performance)
      (3) merge player_values.csv (V_performance)
      (4) fallback: if score & cost exist, synthesize v_performance to keep pipeline running
    """

    import os
    import re
    import numpy as np
    import pandas as pd
    from difflib import get_close_matches

    # ---- Paths (adjust if you already have global constants) ----
    FA_CSV = "/Users/ASKSA/PycharmProjects/2026MCM/task2_new/3种tragedy score函数构建/FA/FA_得分.csv"
    PCA_ALL_PLAYERS_CSV = "real data/nba_2023_24_all_players_pca.csv"
    PLAYER_VALUES_CSV = "player_value_model/outputs/player_values.csv"

    FUZZY_CUTOFF = 0.90

    # ---- tiny helpers (safe if you already defined them elsewhere) ----
    def _to_num(df: pd.DataFrame, cols):
        for c in cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        return df

    def normalize_name(name: str) -> str:
        if pd.isna(name):
            return ""
        s = str(name).upper().strip()
        s = re.sub(r"[.\-,'’`]", " ", s)
        s = re.sub(r"[^A-Z\s]", "", s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    def norm_pos_gfc(x: str) -> str:
        if pd.isna(x):
            return "UNK"
        s = str(x).upper().strip()
        # accept PG/SG/SF/PF/C or combos like G-F / F-C
        has_g = ("PG" in s) or ("SG" in s) or ("G" in s)
        has_f = ("SF" in s) or ("PF" in s) or ("F" in s)
        has_c = ("C" in s)
        if has_g:
            return "G"
        if has_f:
            return "F"
        if has_c:
            return "C"
        return "UNK"

    # ---- 1) load FA score file ----
    df = pd.read_csv(FA_CSV)

    # ---- 2) standardize common columns ----
    rename_map = {}

    # name
    if "PLAYER_NAME" in df.columns and "player_name" not in df.columns:
        rename_map["PLAYER_NAME"] = "player_name"
    if "name" in df.columns and "player_name" not in df.columns:
        rename_map["name"] = "player_name"
    if "Player" in df.columns and "player_name" not in df.columns:
        rename_map["Player"] = "player_name"

    # position
    if "pos" in df.columns and "pos_gfc" not in df.columns:
        rename_map["pos"] = "pos_gfc"
    if "POSITION" in df.columns and "pos_gfc" not in df.columns:
        rename_map["POSITION"] = "pos_gfc"
    if "position" in df.columns and "pos_gfc" not in df.columns:
        rename_map["position"] = "pos_gfc"
    if "pos_raw" in df.columns and "pos_gfc" not in df.columns:
        rename_map["pos_raw"] = "pos_gfc"

    # cost (million)
    if "salary_ask_m" in df.columns and "cost_m" not in df.columns:
        rename_map["salary_ask_m"] = "cost_m"
    if "salary_next_m" in df.columns and "cost_m" not in df.columns:
        rename_map["salary_next_m"] = "cost_m"
    if "cost" in df.columns and "cost_m" not in df.columns:
        rename_map["cost"] = "cost_m"
    if "Cost" in df.columns and "cost_m" not in df.columns:
        rename_map["Cost"] = "cost_m"
    if "salary_m" in df.columns and "cost_m" not in df.columns:
        rename_map["salary_m"] = "cost_m"

    # v_performance (may use many names)
    if "V_performance" in df.columns and "v_performance" not in df.columns:
        rename_map["V_performance"] = "v_performance"
    if "PV" in df.columns and "v_performance" not in df.columns:
        rename_map["PV"] = "v_performance"
    if "value_total" in df.columns and "v_performance" not in df.columns:
        rename_map["value_total"] = "v_performance"
    if "value_performance" in df.columns and "v_performance" not in df.columns:
        rename_map["value_performance"] = "v_performance"
    if "Value" in df.columns and "v_performance" not in df.columns:
        rename_map["Value"] = "v_performance"

    # score
    if "Score" in df.columns and "score" not in df.columns:
        rename_map["Score"] = "score"
    if "SCORE" in df.columns and "score" not in df.columns:
        rename_map["SCORE"] = "score"
    if "fa_score" in df.columns and "score" not in df.columns:
        rename_map["fa_score"] = "score"

    df = df.rename(columns=rename_map)

    # ---- 3) required: player_name at least ----
    if "player_name" not in df.columns:
        raise ValueError("[FA_得分.csv] must contain player_name/PLAYER_NAME (or name/Player)")

    df["player_name"] = df["player_name"].astype(str).str.strip()

    # position handling
    if "pos_gfc" in df.columns:
        df["pos_gfc"] = df["pos_gfc"].apply(norm_pos_gfc)
    else:
        df["pos_gfc"] = "UNK"

    # ---- 4) ensure cost_m exists (needed for evaluation) ----
    if "cost_m" not in df.columns:
        # If you didn't store cost in FA score file, we can't do ROI/cost.
        # You can still run but will be weaker; here we hard-stop.
        raise ValueError("[FA_得分.csv] must contain cost_m (salary ask in million), e.g., salary_ask_m")

    df = _to_num(df, ["cost_m", "score", "v_performance"])
    df = df.dropna(subset=["cost_m"]).copy()

    # ---- 5) auto-detect v_performance if missing ----
    def _try_merge_vperf_from_pca(out: pd.DataFrame) -> pd.DataFrame:
        if not os.path.exists(PCA_ALL_PLAYERS_CSV):
            return out
        pca = pd.read_csv(PCA_ALL_PLAYERS_CSV)

        # find name + vperf col in pca file
        if "PLAYER_NAME" not in pca.columns:
            return out
        vcol = None
        for cand in ["V_performance", "v_performance", "value_performance"]:
            if cand in pca.columns:
                vcol = cand
                break
        if vcol is None:
            return out

        pca = pca[["PLAYER_NAME", vcol]].copy()
        pca["NAME_KEY"] = pca["PLAYER_NAME"].apply(normalize_name)
        pca[vcol] = pd.to_numeric(pca[vcol], errors="coerce")
        pca = pca.dropna(subset=[vcol]).copy()

        out["NAME_KEY"] = out["player_name"].apply(normalize_name)
        out = out.merge(pca[["NAME_KEY", vcol]].rename(columns={vcol: "v_performance"}),
                        on="NAME_KEY", how="left")
        out = out.drop(columns=["NAME_KEY"], errors="ignore")
        return out

    def _try_merge_vperf_from_values(out: pd.DataFrame) -> pd.DataFrame:
        if not os.path.exists(PLAYER_VALUES_CSV):
            return out
        pv = pd.read_csv(PLAYER_VALUES_CSV)
        if "PLAYER_NAME" not in pv.columns:
            return out
        if "V_performance" not in pv.columns:
            return out

        pv = pv[["PLAYER_NAME", "V_performance"]].copy()
        pv["NAME_KEY"] = pv["PLAYER_NAME"].apply(normalize_name)
        pv["V_performance"] = pd.to_numeric(pv["V_performance"], errors="coerce")
        pv = pv.dropna(subset=["V_performance"]).copy()

        out["NAME_KEY"] = out["player_name"].apply(normalize_name)
        out = out.merge(pv[["NAME_KEY", "V_performance"]].rename(columns={"V_performance": "v_performance"}),
                        on="NAME_KEY", how="left")
        out = out.drop(columns=["NAME_KEY"], errors="ignore")
        return out

    if "v_performance" not in df.columns or df["v_performance"].isna().all():
        # Try merge from pca + player_values
        df = _try_merge_vperf_from_pca(df)
        if df["v_performance"].isna().all():
            df = _try_merge_vperf_from_values(df)

    # ---- 6) final fallback: synthesize v_performance to keep pipeline running ----
    if df["v_performance"].isna().all():
        # If score exists, approximate v_performance using score + eta*cost
        # (because FA score often is PV - eta*Cost)
        eta = 0.5  # conservative default, you can tune
        if "score" in df.columns and df["score"].notna().any():
            df["v_performance"] = df["score"] + eta * df["cost_m"]
        else:
            # ultimate fallback: use inverse cost ranking (not ideal but keeps pipeline alive)
            df["v_performance"] = 100.0 / (df["cost_m"] + 1e-6)

    # ---- 7) ensure score exists (if not, build a basic one) ----
    if "score" not in df.columns or df["score"].isna().all():
        # Basic FA-first score: score = PV - eta*Cost
        eta = 0.5
        df["score"] = df["v_performance"] - eta * df["cost_m"]

    df = _to_num(df, ["v_performance", "score"])
    df = df.dropna(subset=["v_performance", "score", "cost_m"]).copy()

    # only keep needed cols (you can keep extra if you want)
    keep = ["player_name", "pos_gfc", "v_performance", "cost_m", "score"]
    for c in keep:
        if c not in df.columns:
            df[c] = np.nan
    df = df[keep].copy()

    return df

def load_trade_scores() -> pd.DataFrame:
    df = pd.read_csv(TRADE_CSV)

    # expected columns (from your updated trade-first):
    # player_out, pos_out, pv_out, cost_out_m,
    # player_in, team_in, pos_in, pv_in, cost_in_m,
    # delta_v (or score)
    rename_map = {}
    if "deltaV" in df.columns and "delta_v" not in df.columns:
        rename_map["deltaV"] = "delta_v"
    if "Score" in df.columns and "delta_v" not in df.columns:
        rename_map["Score"] = "delta_v"
    df = df.rename(columns=rename_map)

    need = ["player_out","pos_out","pv_out","cost_out_m",
            "player_in","team_in","pos_in","pv_in","cost_in_m"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"[trade_score.csv] missing columns: {miss}")

    if "delta_v" not in df.columns:
        # if not provided, compute a baseline delta_v without structure penalty
        df["delta_v"] = df["pv_in"] - df["pv_out"] - LAMBDA_SALARY*(df["cost_in_m"] - df["cost_out_m"])

    df = to_num(df, ["pv_out","pv_in","cost_out_m","cost_in_m","delta_v"])
    df["player_out"] = df["player_out"].astype(str).str.strip()
    df["player_in"] = df["player_in"].astype(str).str.strip()
    df["pos_out"] = df["pos_out"].apply(norm_pos_gfc)
    df["pos_in"] = df["pos_in"].apply(norm_pos_gfc)
    df["team_in"] = df["team_in"].astype(str).str.strip()
    return df.dropna(subset=["pv_out","pv_in","cost_out_m","cost_in_m","delta_v"]).copy()


# ============================================================
# 4) APPLY ACTIONS + EVALUATE METRICS (one simulation)
# ============================================================
def evaluate_draft_first(team: pd.DataFrame, draft_df: pd.DataFrame,
                         rng: np.random.Generator, budget_B: float) -> Dict:
    picks = draft_df.sort_values("score", ascending=False).head(TOPK_DRAFT).copy()

    # stochastic PV + (draft cost assumed fixed, you can also add small noise if you want)
    pv_gained = 0.0
    cost_spent = 0.0
    pos_add = {"G":0,"F":0,"C":0}

    for _, r in picks.iterrows():
        pv = perf_shock(float(r["v_performance"]), rng, SIGMA_DEV)
        cost = float(r["cost_m"])
        pv_gained += pv
        cost_spent += cost
        p = r.get("pos_gfc","UNK")
        if p in pos_add: pos_add[p] += 1

    # roster update (add players)
    counts0 = count_pos(team)
    counts_after = counts0.copy()
    for p in ["G","F","C"]:
        counts_after[p] += pos_add[p]
    roster_size_after = len(team) + len(picks)

    # budget check
    payroll0 = float(team["salary_next_m"].sum())
    payroll_after = payroll0 + cost_spent

    feasible = feasible_hard(counts_after, roster_size_after) and (payroll_after <= budget_B)

    roi = pv_gained / (cost_spent + 1e-9)

    return dict(
        strategy="Draft-first",
        deltaV_total=pv_gained,
        deltaCost=cost_spent,
        roi=roi,
        feasible=int(feasible),
        payroll_after=payroll_after,
        nG=counts_after["G"], nF=counts_after["F"], nC=counts_after["C"],
        action_detail=";".join(picks["player_name"].astype(str).tolist())
    )


def evaluate_fa_first(team: pd.DataFrame, fa_df: pd.DataFrame,
                      rng: np.random.Generator, budget_B: float) -> Dict:
    chosen = fa_df.sort_values("score", ascending=False).head(TOPK_FA).copy()

    pv_gained = 0.0
    cost_spent = 0.0
    pos_add = {"G":0,"F":0,"C":0}
    signed = []

    for _, r in chosen.iterrows():
        pv = perf_shock(float(r["v_performance"]), rng, SIGMA_DEV)

        # FA cost is a bid range around "base salary"
        base_cost = float(r["cost_m"])
        cost = fa_bid_cost(base_cost, rng, BID_RANGE)

        pv_gained += pv
        cost_spent += cost
        signed.append(str(r["player_name"]))

        p = r.get("pos_gfc","UNK")
        if p in pos_add: pos_add[p] += 1

    counts0 = count_pos(team)
    counts_after = counts0.copy()
    for p in ["G","F","C"]:
        counts_after[p] += pos_add[p]
    roster_size_after = len(team) + len(chosen)

    payroll0 = float(team["salary_next_m"].sum())
    payroll_after = payroll0 + cost_spent

    feasible = feasible_hard(counts_after, roster_size_after) and (payroll_after <= budget_B)
    roi = pv_gained / (cost_spent + 1e-9)

    return dict(
        strategy="FA-first",
        deltaV_total=pv_gained,
        deltaCost=cost_spent,
        roi=roi,
        feasible=int(feasible),
        payroll_after=payroll_after,
        nG=counts_after["G"], nF=counts_after["F"], nC=counts_after["C"],
        action_detail=";".join(signed)
    )


def evaluate_trade_first(team: pd.DataFrame, trade_df: pd.DataFrame,
                         rng: np.random.Generator, budget_B: float) -> Dict:
    # trade availability uncertainty: only a fraction of packages is available each sim
    avail = trade_df.sample(frac=min(1.0, max(0.05, P_TRADE_AVAIL)), random_state=int(rng.integers(1e9))).copy()

    # start from current roster
    roster = team.copy()
    roster["player_name"] = roster["player_name"].astype(str)

    deltaV_total = 0.0
    deltaCost = 0.0
    trades = []

    for _ in range(TOPK_TRADE):
        # recompute each candidate trade's delta_v under shocks + structure penalty
        base_counts = count_pos(roster)
        base_size = len(roster)

        scored_rows = []
        for _, tr in avail.iterrows():
            out_name = str(tr["player_out"])
            in_name  = str(tr["player_in"])

            # must be able to trade out someone you have
            if out_name not in set(roster["player_name"].tolist()):
                continue

            # salary matching
            s_out = float(tr["cost_out_m"])
            s_in  = float(tr["cost_in_m"])
            if not salary_match_ok(s_out, s_in):
                continue

            # shocked PV for in/out (development uncertainty)
            pv_out = perf_shock(float(tr["pv_out"]), rng, SIGMA_DEV)
            pv_in  = perf_shock(float(tr["pv_in"]), rng, SIGMA_DEV)

            # roster counts after swap
            pos_out = norm_pos_gfc(tr["pos_out"])
            pos_in  = norm_pos_gfc(tr["pos_in"])
            counts_after = base_counts.copy()
            if pos_out in counts_after: counts_after[pos_out] -= 1
            if pos_in  in counts_after: counts_after[pos_in]  += 1

            # hard feasibility (size unchanged)
            if not feasible_hard(counts_after, base_size):
                continue

            # soft structure penalty
            pen = structure_penalty(counts_after)

            # ΔV formula
            d_pv = pv_in - pv_out
            d_cost = s_in - s_out
            d_v = d_pv - LAMBDA_SALARY * d_cost - MU_STRUCTURE * pen

            scored_rows.append((d_v, out_name, in_name, d_pv, d_cost, pen))

        if not scored_rows:
            break

        scored_rows.sort(key=lambda x: x[0], reverse=True)
        best = scored_rows[0]
        d_v, out_name, in_name, d_pv, d_cost, pen = best

        # apply this trade to roster
        roster = roster[roster["player_name"] != out_name].copy()

        # we need add the incoming player row (pos + salary + pv)
        # Use the trade table's info for that best trade (first matching row)
        tr_row = avail[(avail["player_out"] == out_name) & (avail["player_in"] == in_name)].iloc[0]
        new_row = {
            "player_name": in_name,
            "pos_gfc": norm_pos_gfc(tr_row["pos_in"]),
            "salary_next_m": float(tr_row["cost_in_m"]),
            "v_performance": float(tr_row["pv_in"]),
        }
        roster = pd.concat([roster, pd.DataFrame([new_row])], ignore_index=True)

        deltaV_total += float(d_pv)     # net PV gain
        deltaCost += float(d_cost)      # net cost change
        trades.append(f"{out_name} -> {in_name} (ΔV={d_v:.2f})")

        # remove this candidate to avoid repeating
        avail = avail[~((avail["player_out"] == out_name) & (avail["player_in"] == in_name))].copy()

    payroll_after = float(roster["salary_next_m"].sum())
    counts_after = count_pos(roster)
    roster_size_after = len(roster)

    feasible = feasible_hard(counts_after, roster_size_after) and (payroll_after <= budget_B)

    # ROI for trade: use net positive cost only (avoid sign confusion)
    roi = deltaV_total / (abs(deltaCost) + 1e-9)

    return dict(
        strategy="Trade-first",
        deltaV_total=deltaV_total,
        deltaCost=deltaCost,
        roi=roi,
        feasible=int(feasible),
        payroll_after=payroll_after,
        nG=counts_after["G"], nF=counts_after["F"], nC=counts_after["C"],
        action_detail="; ".join(trades) if trades else "(no trade executed)"
    )


# ============================================================
# 5) RUN MONTE CARLO (baseline + one condition)
# ============================================================
def run_mc(team: pd.DataFrame, draft_df: pd.DataFrame, fa_df: pd.DataFrame, trade_df: pd.DataFrame,
           budget_B: float, label: str) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []

    for s in range(N_SIM):
        # new RNG stream per sim (so each sim differs)
        sim_rng = np.random.default_rng(int(rng.integers(1e9)))

        rows.append({**evaluate_draft_first(team, draft_df, sim_rng, budget_B), "condition": label, "sim": s})
        rows.append({**evaluate_fa_first(team, fa_df, sim_rng, budget_B), "condition": label, "sim": s})
        rows.append({**evaluate_trade_first(team, trade_df, sim_rng, budget_B), "condition": label, "sim": s})

    return pd.DataFrame(rows)


def summarize(df_long: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (cond, strat), g in df_long.groupby(["condition","strategy"]):
        dv = g["deltaV_total"].to_numpy(dtype=float)
        feas = g["feasible"].to_numpy(dtype=int)

        out.append({
            "condition": cond,
            "strategy": strat,
            "N": len(g),
            "E[ΔV]": float(np.mean(dv)),
            "Std(ΔV)": float(np.std(dv, ddof=1)),
            "CVaR_10%(ΔV)": cvar(dv, ALPHA_CVAR),
            "Pr(feasible)": float(np.mean(feas)),
            "E[ΔCost]": float(np.mean(g["deltaCost"].to_numpy(dtype=float))),
            "E[ROI]": float(np.mean(g["roi"].to_numpy(dtype=float))),
        })
    return pd.DataFrame(out).sort_values(["condition","strategy"])


# ============================================================
# 6) PLOTS
# ============================================================
def plot_box_deltaV(df_long: pd.DataFrame, outpath: str):
    plt.figure()
    data = []
    labels = []
    for strat in ["Draft-first","FA-first","Trade-first"]:
        v = df_long[df_long["strategy"] == strat]["deltaV_total"].values
        data.append(v)
        labels.append(strat)
    plt.boxplot(data, labels=labels)
    plt.ylabel("ΔV_total (simulated)")
    plt.title("Monte Carlo: ΔV distribution by strategy")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def plot_risk_return(summary_df: pd.DataFrame, outpath: str, condition: str):
    d = summary_df[summary_df["condition"] == condition].copy()
    plt.figure()
    plt.scatter(d["Std(ΔV)"], d["E[ΔV]"])
    for _, r in d.iterrows():
        plt.text(r["Std(ΔV)"], r["E[ΔV]"], r["strategy"])
    plt.xlabel("Std(ΔV)")
    plt.ylabel("E[ΔV]")
    plt.title(f"Risk-Return (Condition: {condition})")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def plot_feasible_bar(summary_df: pd.DataFrame, outpath: str, condition: str):
    d = summary_df[summary_df["condition"] == condition].copy()
    plt.figure()
    plt.bar(d["strategy"], d["Pr(feasible)"])
    plt.ylim(0, 1)
    plt.ylabel("Pr(feasible)")
    plt.title(f"Feasibility Probability (Condition: {condition})")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def plot_condition_compare(summary_df: pd.DataFrame, outpath: str):
    # compare E[ΔV] under Baseline vs TightBudget
    d = summary_df.pivot(index="strategy", columns="condition", values="E[ΔV]").copy()
    plt.figure()
    d.plot(kind="bar")
    plt.ylabel("E[ΔV]")
    plt.title("Condition analysis: Baseline vs TightBudget (E[ΔV])")
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()


# ============================================================
# 7) MAIN
# ============================================================
def main():
    # ---- load ----
    team = load_team()
    draft_df = load_draft_scores()
    fa_df = load_fa_scores()
    trade_df = load_trade_scores()

    # ---- baseline budget (from roster payroll + extra space) ----
    payroll0 = float(team["salary_next_m"].sum())
    B_baseline = payroll0 + EXTRA_BUDGET_M
    B_tight = B_baseline * BUDGET_TIGHTEN_RATIO

    print("="*80)
    print("[INFO] Data loaded")
    print("team rows:", len(team), "| payroll0:", payroll0)
    print("draft candidates:", len(draft_df))
    print("fa candidates:", len(fa_df))
    print("trade packages:", len(trade_df))
    print("Budget baseline B:", B_baseline, "| tight B:", B_tight)
    print("="*80)

    # ---- run MC ----
    df_base = run_mc(team, draft_df, fa_df, trade_df, B_baseline, "Baseline")
    df_tight = run_mc(team, draft_df, fa_df, trade_df, B_tight, "TightBudget")

    df_long = pd.concat([df_base, df_tight], ignore_index=True)

    # ---- summarize ----
    summary_df = summarize(df_long)

    # ---- save ----
    long_path = os.path.join(OUT_DIR, "simulations_long.csv")
    sum_path = os.path.join(OUT_DIR, "metrics_summary.csv")
    df_long.to_csv(long_path, index=False)
    summary_df.to_csv(sum_path, index=False)

    # ---- plots ----
    plot_box_deltaV(df_base, os.path.join(OUT_DIR, "box_deltaV_baseline.png"))
    plot_risk_return(summary_df, os.path.join(OUT_DIR, "risk_return_baseline.png"), "Baseline")
    plot_feasible_bar(summary_df, os.path.join(OUT_DIR, "feasible_baseline.png"), "Baseline")
    plot_condition_compare(summary_df, os.path.join(OUT_DIR, "condition_compare_EdV.png"))

    print("[DONE] Saved:")
    print(" -", long_path)
    print(" -", sum_path)
    print(" - figures in", OUT_DIR)

    print("\n[Preview] metrics_summary.csv")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
