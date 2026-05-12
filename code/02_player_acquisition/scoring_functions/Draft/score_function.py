# 你要的函数是：
# Scorei=V_performance/Costi
import pandas as pd
import numpy as np
import re
from difflib import get_close_matches

# =========================
# Config
# =========================
ROOKIE_CSV = "/Users/ASKSA/PycharmProjects/2026MCM/task2_new/3种tragedy score函数构建/Draft/rookie_season_v_performance.csv"
SALARY_CSV = "/Users/ASKSA/PycharmProjects/2026MCM/task2_new/real data/espn_nba_salaries_2023_24.csv"
OUT_CSV = "draft_得分.csv"

FUZZY_CUTOFF = 0.9   # 姓名模糊匹配阈值


# =========================
# Helpers
# =========================
def normalize_name(name: str) -> str:
    """统一姓名格式，方便跨表 join"""
    if pd.isna(name):
        return ""
    s = str(name).upper().strip()
    s = re.sub(r"[.\-,'’`]", " ", s)
    s = re.sub(r"[^A-Z\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_salary_to_million(x) -> float:
    """'$4,500,000' -> 4.5"""
    if pd.isna(x):
        return np.nan
    s = str(x).replace("$", "").replace(",", "").strip()
    try:
        return float(s) / 1e6
    except:
        return np.nan


# =========================
# Main
# =========================
def build_draft_score():
    rookie = pd.read_csv(ROOKIE_CSV)
    salary = pd.read_csv(SALARY_CSV)

    # 必要字段检查
    for col in ["SEASON", "PLAYER_NAME", "V_performance"]:
        if col not in rookie.columns:
            raise ValueError(f"rookie 缺少列: {col}")

    for col in ["season", "player_name", "salary"]:
        if col not in salary.columns:
            raise ValueError(f"salary 缺少列: {col}")

    # 统一 key
    rookie["NAME_KEY"] = rookie["PLAYER_NAME"].apply(normalize_name)
    rookie["SEASON_KEY"] = rookie["SEASON"].astype(str)

    salary["NAME_KEY"] = salary["player_name"].apply(normalize_name)
    salary["SEASON_KEY"] = salary["season"].astype(str)
    salary["salary_m"] = salary["salary"].apply(parse_salary_to_million)

    # 构建 salary map
    sal_map = salary.set_index(["SEASON_KEY", "NAME_KEY"])["salary_m"].to_dict()

    # 先 exact join
    rookie["salary_m"] = rookie.apply(
        lambda r: sal_map.get((r["SEASON_KEY"], r["NAME_KEY"]), np.nan),
        axis=1
    )

    # fuzzy match for missing
    missing = rookie[rookie["salary_m"].isna()].copy()
    all_keys = salary[["SEASON_KEY", "NAME_KEY"]].values.tolist()

    def fuzzy_lookup(season_key, name_key):
        candidates = [k for k in all_keys if k[0] == season_key]
        names = [k[1] for k in candidates]
        match = get_close_matches(name_key, names, n=1, cutoff=FUZZY_CUTOFF)
        if match:
            idx = names.index(match[0])
            return sal_map.get((season_key, candidates[idx][1]), np.nan)
        return np.nan

    for idx, row in missing.iterrows():
        rookie.at[idx, "salary_m"] = fuzzy_lookup(
            row["SEASON_KEY"], row["NAME_KEY"]
        )

    # 删除仍然没薪资的（极少数）
    rookie = rookie[rookie["salary_m"].notna()].copy()

    # =========================
    # Draft Score
    # =========================
    rookie["draft_score"] = rookie["V_performance"] / rookie["salary_m"]

    # 排序
    rookie = rookie.sort_values("draft_score", ascending=False)

    # 输出核心字段
    out = rookie[[
        "SEASON", "PLAYER_NAME",
        "V_performance", "salary_m",
        "draft_score"
    ]].copy()

    out.to_csv(OUT_CSV, index=False)

    print(f"Saved: {OUT_CSV}")
    print("\nTop 10 Draft Picks by Score:")
    print(out.head(10).to_string(index=False))


if __name__ == "__main__":
    build_draft_score()
