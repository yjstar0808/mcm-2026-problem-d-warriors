#
# 核心评分公式在代码里对应为：
#
# ΔV=(PVin−PVout)−λ(Costin−Costout)−μ⋅Penalty(structure)
#
# 其中：
# PV = v_performance
# Cost = salary_next_m
# Penalty(structure) 由阵容结构缺口决定（软惩罚），并且还设了硬约束（不可行的交易直接丢弃）
#
# import pandas as pd
import numpy as np

# =========================
# Config
# =========================
TEAM_CSV = "/Users/ASKSA/PycharmProjects/2026MCM/task2_new/real data/team_roster_real.csv"
LEAGUE_CSV = "/Users/ASKSA/PycharmProjects/2026MCM/task2_new/league_player_pool_real.csv"
OUT_CSV = "trade_score.csv"

# 1) tradable pool ratio
P_TRADE = 0.30  # e.g., 0.25~0.40

# 2) weights in ΔV
LAMBDA_SALARY = 1.0   # λ: salary pressure weight
MU_STRUCTURE = 10.0   # μ: roster structure penalty weight

# 3) roster constraints
ROSTER_SIZE_LIMIT = None  # set an int like 15 if you want enforce exact size
MIN_G = 4
MIN_F = 4
MIN_C = 2

# desired depth (soft targets) — use your Task2 needs if you have them
D_POS_G = 4
D_POS_F = 4
D_POS_C = 2

# soft penalty weights for shortages
W_G = 1.0
W_F = 1.0
W_C = 1.0

# 4) salary matching filter (optional but recommended)
USE_SALARY_MATCH = True
SALARY_MATCH_TOL = 0.20  # allow +/-20% difference in 1-for-1

# 5) pool / data cleaning
MIN_VALUE = None         # if you want filter weak players, set a number
MIN_SALARY_M = 0.0       # filter non-positive salaries
RANDOM_STATE = 42


# =========================
# Helpers
# =========================
def _to_num(df: pd.DataFrame, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def count_pos(roster_df: pd.DataFrame):
    """Count G/F/C in roster (pos_gfc must be in {G,F,C})."""
    c = roster_df["pos_gfc"].value_counts(dropna=False).to_dict()
    return {
        "G": int(c.get("G", 0)),
        "F": int(c.get("F", 0)),
        "C": int(c.get("C", 0)),
    }


def structure_penalty(counts_after: dict):
    """Soft shortage penalty."""
    short_g = max(0, D_POS_G - counts_after["G"])
    short_f = max(0, D_POS_F - counts_after["F"])
    short_c = max(0, D_POS_C - counts_after["C"])
    return W_G * short_g + W_F * short_f + W_C * short_c


def feasible_hard(counts_after: dict, roster_size_after: int):
    """Hard feasibility constraints."""
    if counts_after["G"] < MIN_G:
        return False
    if counts_after["F"] < MIN_F:
        return False
    if counts_after["C"] < MIN_C:
        return False
    if ROSTER_SIZE_LIMIT is not None and roster_size_after != ROSTER_SIZE_LIMIT:
        return False
    return True


def salary_match_ok(s_out: float, s_in: float):
    """Simple 1-for-1 salary matching."""
    if not USE_SALARY_MATCH:
        return True
    eps = 1e-9
    return abs(s_in - s_out) / max(s_out, eps) <= SALARY_MATCH_TOL


def _standardize_schema_team(team: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure team has: player_name, pos_gfc, salary_next_m, v_performance
    """
    team = team.copy()

    # support legacy 'pid' as name (if you used pid=PLAYER_NAME before)
    if "player_name" not in team.columns:
        if "pid" in team.columns:
            team = team.rename(columns={"pid": "player_name"})
        else:
            raise ValueError("[team] missing player_name (or pid)")

    # v_performance could be named value_total in legacy
    if "v_performance" not in team.columns:
        if "value_total" in team.columns:
            team = team.rename(columns={"value_total": "v_performance"})
        else:
            raise ValueError("[team] missing v_performance (or value_total)")

    need = ["player_name", "pos_gfc", "salary_next_m", "v_performance"]
    miss = [c for c in need if c not in team.columns]
    if miss:
        raise ValueError(f"[team] Missing columns: {miss}")

    # numeric cleaning
    team = _to_num(team, ["salary_next_m", "v_performance"])
    team["player_name"] = team["player_name"].astype(str).str.strip()
    team["pos_gfc"] = team["pos_gfc"].astype(str).str.upper().str.strip()

    return team


def _standardize_schema_league(league: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure league has: player_name, team, pos_gfc, salary_next_m, v_performance
    Supports legacy league schema with pid/value_total.
    """
    league = league.copy()

    if "player_name" not in league.columns:
        if "pid" in league.columns:
            league = league.rename(columns={"pid": "player_name"})
        else:
            raise ValueError("[league] missing player_name (or pid)")

    if "v_performance" not in league.columns:
        if "value_total" in league.columns:
            league = league.rename(columns={"value_total": "v_performance"})
        else:
            raise ValueError("[league] missing v_performance (or value_total)")

    if "team" not in league.columns:
        # some people store TEAM_ABBREVIATION instead
        if "TEAM_ABBREVIATION" in league.columns:
            league = league.rename(columns={"TEAM_ABBREVIATION": "team"})
        else:
            raise ValueError("[league] missing team (or TEAM_ABBREVIATION)")

    need = ["player_name", "team", "pos_gfc", "salary_next_m", "v_performance"]
    miss = [c for c in need if c not in league.columns]
    if miss:
        raise ValueError(f"[league] Missing columns: {miss}")

    league = _to_num(league, ["salary_next_m", "v_performance"])
    league["player_name"] = league["player_name"].astype(str).str.strip()
    league["team"] = league["team"].astype(str).str.strip()
    league["pos_gfc"] = league["pos_gfc"].astype(str).str.upper().str.strip()

    return league


# =========================
# Core
# =========================
def build_trade_first_packages():
    # ---- Load ----
    team_raw = pd.read_csv(TEAM_CSV)
    league_raw = pd.read_csv(LEAGUE_CSV)

    # ---- Standardize schemas (support both new + legacy) ----
    team = _standardize_schema_team(team_raw)
    league = _standardize_schema_league(league_raw)

    # ---- Filter invalid rows ----
    team = team[team["salary_next_m"].notna() & (team["salary_next_m"] > MIN_SALARY_M)].copy()
    league = league[league["salary_next_m"].notna() & (league["salary_next_m"] > MIN_SALARY_M)].copy()

    team = team[team["v_performance"].notna()].copy()
    league = league[league["v_performance"].notna()].copy()

    if MIN_VALUE is not None:
        team = team[team["v_performance"] >= MIN_VALUE].copy()
        league = league[league["v_performance"] >= MIN_VALUE].copy()

    # Avoid trading for your own roster players (match by player_name)
    team_names = set(team["player_name"].tolist())
    league = league[~league["player_name"].isin(team_names)].copy()

    # ---- 1) Build tradable subset ----
    if P_TRADE <= 0 or P_TRADE > 1:
        raise ValueError("P_TRADE must be in (0,1].")

    tradable = league.sample(frac=P_TRADE, random_state=RANDOM_STATE).copy()

    # ---- Base roster counts ----
    base_counts = count_pos(team)
    base_size = len(team)

    # ---- Enumerate 1-for-1 packages ----
    records = []
    team_rows = team.to_dict("records")
    tradable_rows = tradable.to_dict("records")

    for out_p in team_rows:
        name_out = out_p["player_name"]
        pos_out = out_p["pos_gfc"]
        pv_out = float(out_p["v_performance"])
        cost_out = float(out_p["salary_next_m"])

        # counts after removing OUT
        counts_minus_out = base_counts.copy()
        if pos_out in counts_minus_out:
            counts_minus_out[pos_out] -= 1

        for in_p in tradable_rows:
            name_in = in_p["player_name"]
            team_in = in_p["team"]
            pos_in = in_p["pos_gfc"]
            pv_in = float(in_p["v_performance"])
            cost_in = float(in_p["salary_next_m"])

            # salary matching filter
            if not salary_match_ok(cost_out, cost_in):
                continue

            # counts after adding IN
            counts_after = counts_minus_out.copy()
            if pos_in in counts_after:
                counts_after[pos_in] += 1
            roster_size_after = base_size

            # hard feasibility
            if not feasible_hard(counts_after, roster_size_after):
                continue

            # soft penalty
            pen = structure_penalty(counts_after)

            # ΔV
            delta_pv = pv_in - pv_out
            delta_cost = cost_in - cost_out
            delta_v = delta_pv - LAMBDA_SALARY * delta_cost - MU_STRUCTURE * pen

            records.append({
                "player_out": name_out,
                "pos_out": pos_out,
                "pv_out": pv_out,
                "cost_out_m": cost_out,

                "player_in": name_in,
                "team_in": team_in,
                "pos_in": pos_in,
                "pv_in": pv_in,
                "cost_in_m": cost_in,

                "delta_pv": delta_pv,
                "delta_cost_m": delta_cost,
                "penalty_structure": pen,
                "delta_v": delta_v,

                "nG_after": counts_after["G"],
                "nF_after": counts_after["F"],
                "nC_after": counts_after["C"],
            })

    # ---- Output ----
    if not records:
        print("No feasible trade packages found. Try:")
        print("- Increase P_TRADE")
        print("- Relax MIN_G/MIN_F/MIN_C or desired d_pos_*")
        print("- Disable salary matching or increase SALARY_MATCH_TOL")
        return

    df_out = pd.DataFrame(records).sort_values("delta_v", ascending=False).reset_index(drop=True)
    df_out.to_csv(OUT_CSV, index=False)

    # ---- Report ----
    print("=" * 90)
    print("[Trade-first] Done (UPDATED schema)")
    print(f"Team roster size: {base_size} | base counts: {base_counts}")
    print(f"League pool size: {len(league)} | tradable size: {len(tradable)} (P_TRADE={P_TRADE})")
    print(f"Salary match: {USE_SALARY_MATCH} (tol={SALARY_MATCH_TOL})")
    print(f"Hard mins: G>={MIN_G}, F>={MIN_F}, C>={MIN_C}")
    print(f"Soft targets: dG={D_POS_G}, dF={D_POS_F}, dC={D_POS_C} | mu={MU_STRUCTURE}")
    print(f"lambda={LAMBDA_SALARY}")
    print(f"Saved: {OUT_CSV} | packages: {len(df_out)}")

    print("\nTop 10 trade packages (by ΔV):")
    print(df_out.head(10)[[
        "player_out", "pos_out", "pv_out", "cost_out_m",
        "player_in", "team_in", "pos_in", "pv_in", "cost_in_m",
        "delta_pv", "delta_cost_m", "penalty_structure", "delta_v",
        "nG_after", "nF_after", "nC_after"
    ]].to_string(index=False))
    print("=" * 90)


if __name__ == "__main__":
    build_trade_first_packages()
