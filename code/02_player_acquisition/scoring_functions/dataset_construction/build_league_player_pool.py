import re
import pandas as pd
import numpy as np
from difflib import get_close_matches

# =========================
# Config
# =========================
PCA_CSV = "/Users/ASKSA/PycharmProjects/2026MCM/task2_new/real data/nba_2023_24_all_players_pca.csv"        # 你已有的带 V_performance 文件
SALARY_CSV = "/Users/ASKSA/PycharmProjects/2026MCM/task2_new/real data/espn_nba_salaries_2024_25.csv"
OUT_CSV = "league_player_pool_real.csv"

POOL_SIZE = 100          # 想全联盟就设 None
FUZZY_CUTOFF = 0.88      # 姓名模糊匹配阈值（越大越严格）

# 可选：过滤上场时间过少（避免噪声），如果你 PCA 文件里有 MIN_TOTAL
MIN_TOTAL_THRESHOLD = 200


# =========================
# Helpers
# =========================
def normalize_name(name: str) -> str:
    """规范化姓名：大写、去标点、去多余空格"""
    if pd.isna(name):
        return ""
    s = str(name).upper().strip()
    s = re.sub(r"[.\-,'’`]", " ", s)
    s = re.sub(r"[^A-Z\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_salary_to_million(x) -> float:
    """ESPN salary -> million USD"""
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none"}:
        return np.nan
    s = s.replace("$", "").replace(",", "")
    try:
        return float(s) / 1e6
    except:
        return np.nan


def pos_to_gfc(pos_raw: str) -> str:
    """ESPN position -> {G,F,C}"""
    if pd.isna(pos_raw):
        return "UNK"
    p = str(pos_raw).upper().strip()
    p = p.replace("GUARD", "G").replace("FORWARD", "F").replace("CENTER", "C")

    has_g = ("PG" in p) or ("SG" in p) or ("G" in p)
    has_f = ("SF" in p) or ("PF" in p) or ("F" in p)
    has_c = ("C" in p)

    # 单值输出：混合位优先G，其次F，再C
    if has_g:
        return "G"
    if has_f:
        return "F"
    if has_c:
        return "C"
    return "UNK"


# =========================
# Salary merge with fuzzy name match
# =========================
def merge_salary_and_position(pca_df: pd.DataFrame, salary_df: pd.DataFrame) -> pd.DataFrame:
    """
    用规范化姓名 + 模糊匹配，把 salary_next_m / pos_raw 合并到 pca_df
    """
    df_stats = pca_df.copy()
    df_sal = salary_df.copy()

    # name keys
    df_stats["NAME_KEY"] = df_stats["PLAYER_NAME"].apply(normalize_name)
    df_sal["NAME_KEY"] = df_sal["player_name"].apply(normalize_name)

    # salary to million
    df_sal["salary_next_m"] = df_sal["salary"].apply(parse_salary_to_million)

    # map for exact match
    sal_map = df_sal.set_index("NAME_KEY")[["salary_next_m", "position", "team"]].to_dict("index")
    sal_keys = list(sal_map.keys())

    # exact match
    df_stats["salary_next_m"] = df_stats["NAME_KEY"].map(lambda k: sal_map.get(k, {}).get("salary_next_m", np.nan))
    df_stats["pos_raw"] = df_stats["NAME_KEY"].map(lambda k: sal_map.get(k, {}).get("position", np.nan))
    df_stats["salary_team_raw"] = df_stats["NAME_KEY"].map(lambda k: sal_map.get(k, {}).get("team", np.nan))

    # fuzzy for missing
    missing_mask = df_stats["salary_next_m"].isna()
    missing_keys = df_stats.loc[missing_mask, "NAME_KEY"].unique().tolist()

    def best_match(key: str):
        if not key:
            return None
        m = get_close_matches(key, sal_keys, n=1, cutoff=FUZZY_CUTOFF)
        return m[0] if m else None

    best = {k: best_match(k) for k in missing_keys}

    for idx in df_stats.index[missing_mask]:
        k = df_stats.at[idx, "NAME_KEY"]
        mk = best.get(k)
        if mk is not None:
            df_stats.at[idx, "salary_next_m"] = sal_map[mk]["salary_next_m"]
            df_stats.at[idx, "pos_raw"] = sal_map[mk]["position"]
            df_stats.at[idx, "salary_team_raw"] = sal_map[mk]["team"]

    return df_stats


def impute_missing_salary(out_df: pd.DataFrame) -> pd.DataFrame:
    """
    对 salary_next_m 缺失做兜底插补：
    用 value_performance 的分位映射到已知薪资分布
    """
    out = out_df.copy()
    if not out["salary_next_m"].isna().any():
        return out

    known = out[out["salary_next_m"].notna()].copy()
    if len(known) < 10:
        out["salary_next_m"] = out["salary_next_m"].fillna(3.0)  # 兜底：普通轮换3m
        return out

    known = known.sort_values("value_performance").reset_index(drop=True)
    known["q"] = np.linspace(0, 1, len(known))

    def impute(v):
        q = (known["value_performance"] <= v).mean()
        j = (known["q"] - q).abs().idxmin()
        return float(known.loc[j, "salary_next_m"])

    out.loc[out["salary_next_m"].isna(), "salary_next_m"] = out.loc[out["salary_next_m"].isna(), "value_performance"].apply(impute)
    return out


# =========================
# Main
# =========================
def build_league_player_pool_real():
    # load
    pca_df = pd.read_csv(PCA_CSV)
    sal = pd.read_csv(SALARY_CSV)

    # required check
    required_pca = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION", "V_performance"]
    miss_pca = [c for c in required_pca if c not in pca_df.columns]
    if miss_pca:
        raise ValueError(f"[pca_df] 缺少列: {miss_pca}")

    required_sal = ["player_name", "position", "team", "salary"]
    miss_sal = [c for c in required_sal if c not in sal.columns]
    if miss_sal:
        raise ValueError(f"[salary] 缺少列: {miss_sal}")

    # optional filter by minutes if available
    if "MIN_TOTAL" in pca_df.columns:
        pca_df["MIN_TOTAL"] = pd.to_numeric(pca_df["MIN_TOTAL"], errors="coerce")
        pca_df = pca_df[pca_df["MIN_TOTAL"].notna() & (pca_df["MIN_TOTAL"] >= MIN_TOTAL_THRESHOLD)].copy()

    # rename V_performance -> value_performance
    pca_df["value_performance"] = pd.to_numeric(pca_df["V_performance"], errors="coerce")

    # merge salary + pos
    merged = merge_salary_and_position(pca_df, sal)

    # pos_gfc
    merged["pos_gfc"] = merged["pos_raw"].apply(pos_to_gfc)

    # build output
    out = pd.DataFrame({
        "pid": merged["PLAYER_ID"].astype(int),
        "team": merged["TEAM_ABBREVIATION"].astype(str),
        "pos_gfc": merged["pos_gfc"].fillna("UNK").astype(str),
        "pos_raw": merged["pos_raw"].fillna("UNK").astype(str),
        "value_performance": merged["value_performance"].astype(float),
        "salary_next_m": merged["salary_next_m"].astype(float),
    })

    # impute missing salary
    out = impute_missing_salary(out)

    # select pool size（按 value_performance 取前K）
    if POOL_SIZE is not None:
        out = out.sort_values("value_performance", ascending=False).head(POOL_SIZE).copy()

    # save
    out.to_csv(OUT_CSV, index=False)

    # report
    print(f"Saved: {OUT_CSV}")
    print("Rows:", len(out))
    print("\nPreview:")
    print(out.head(10).to_string(index=False))

    print("\nDiagnostics:")
    print("UNK pos_raw rate:", (out["pos_raw"] == "UNK").mean())
    print("Salary_next_m min/median/max:",
          out["salary_next_m"].min(), out["salary_next_m"].median(), out["salary_next_m"].max())


if __name__ == "__main__":
    build_league_player_pool_real()
