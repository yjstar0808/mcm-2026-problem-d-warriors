import re
import numpy as np
import pandas as pd
from difflib import get_close_matches

# =========================
# Config
# =========================
PVI_CSV = "/Users/ASKSA/PycharmProjects/2026MCM/task2_new/3种tragedy score函数构建/Draft/rookie_season_v_performance.csv"
SALARY_CSV = "/Users/ASKSA/PycharmProjects/2026MCM/task2_new/real data/espn_nba_salaries_2023_24.csv"
OUT_CSV = "FA_得分.csv"

# 竞价区间参数：Cost ∈ [(1-α)salary, (1+β)salary]
ALPHA = 0.15   # 下浮 15%
BETA = 0.30    # 上浮 30%

# η：把成本惩罚到 PVI 尺度里（先用最基础版本：1）
ETA = 1.0

# 模糊匹配阈值（0~1，越大越严格）
FUZZY_CUTOFF = 0.90


# =========================
# Helpers
# =========================
def normalize_name(name: str) -> str:
    """规范化姓名：大写、去标点、去多余空格，提升跨源 join 稳定性。"""
    if pd.isna(name):
        return ""
    s = str(name).upper().strip()
    s = re.sub(r"[.\-,'’`]", " ", s)        # 去标点
    s = re.sub(r"[^A-Z\s]", "", s)          # 去非字母
    s = re.sub(r"\s+", " ", s).strip()      # 压缩空格
    return s


def parse_salary_to_million(x) -> float:
    """
    ESPN salary 常见格式：
      '$12,345,678' / '12,345,678' / 12345678 / NaN
    返回：million USD
    """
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


def season_key(x) -> str:
    """统一 season/SEASON 的字符串形式，避免 2023-24 vs 2023 差异导致 join 失败。"""
    if pd.isna(x):
        return ""
    return str(x).strip()


# =========================
# Core: build FA score with bidding range
# =========================
def build_free_agent_score():
    # ---- load ----
    pvi = pd.read_csv(PVI_CSV)
    sal = pd.read_csv(SALARY_CSV)

    # ---- required columns ----
    need_pvi = ["SEASON", "PLAYER_NAME", "V_performance"]
    need_sal = ["season", "player_name", "salary"]
    miss_pvi = [c for c in need_pvi if c not in pvi.columns]
    miss_sal = [c for c in need_sal if c not in sal.columns]
    if miss_pvi:
        raise ValueError(f"[PVI] 缺少列: {miss_pvi}")
    if miss_sal:
        raise ValueError(f"[SALARY] 缺少列: {miss_sal}")

    # ---- normalize keys ----
    pvi = pvi.copy()
    sal = sal.copy()

    pvi["SEASON_KEY"] = pvi["SEASON"].apply(season_key)
    pvi["NAME_KEY"] = pvi["PLAYER_NAME"].apply(normalize_name)
    pvi["PVI"] = pd.to_numeric(pvi["V_performance"], errors="coerce")

    sal["SEASON_KEY"] = sal["season"].apply(season_key)
    sal["NAME_KEY"] = sal["player_name"].apply(normalize_name)
    sal["salary_m"] = sal["salary"].apply(parse_salary_to_million)

    # 清理无效值
    pvi = pvi[pvi["PVI"].notna()].copy()
    sal = sal[sal["salary_m"].notna() & (sal["salary_m"] > 0)].copy()

    # ---- exact match map ----
    sal_map = sal.set_index(["SEASON_KEY", "NAME_KEY"])["salary_m"].to_dict()

    pvi["salary_m"] = pvi.apply(
        lambda r: sal_map.get((r["SEASON_KEY"], r["NAME_KEY"]), np.nan),
        axis=1
    )

    # ---- fuzzy fallback (within same season) ----
    missing_mask = pvi["salary_m"].isna()
    if missing_mask.any():
        # 为每个 season 准备该季的 salary name list
        season_to_names = {}
        season_to_map = {}
        for sk, g in sal.groupby("SEASON_KEY"):
            season_to_names[sk] = g["NAME_KEY"].tolist()
            season_to_map[sk] = dict(zip(g["NAME_KEY"], g["salary_m"]))

        def fuzzy_salary(season_k: str, name_k: str) -> float:
            if (not season_k) or (not name_k):
                return np.nan
            names = season_to_names.get(season_k, [])
            if not names:
                return np.nan
            m = get_close_matches(name_k, names, n=1, cutoff=FUZZY_CUTOFF)
            if not m:
                return np.nan
            return float(season_to_map[season_k][m[0]])

        idxs = pvi.index[missing_mask].tolist()
        for idx in idxs:
            sk = pvi.at[idx, "SEASON_KEY"]
            nk = pvi.at[idx, "NAME_KEY"]
            pvi.at[idx, "salary_m"] = fuzzy_salary(sk, nk)

    # 丢弃仍匹配不到 salary 的记录（也可改成插补）
    pvi = pvi[pvi["salary_m"].notna()].copy()

    # =========================
    # Bidding range cost
    # =========================
    pvi["cost_low_m"] = (1.0 - ALPHA) * pvi["salary_m"]
    pvi["cost_high_m"] = (1.0 + BETA) * pvi["salary_m"]
    pvi["cost_exp_m"] = 0.5 * (pvi["cost_low_m"] + pvi["cost_high_m"])

    # =========================
    # Score: PVI - eta * E[Cost]
    # =========================
    pvi["eta"] = ETA
    pvi["fa_score"] = pvi["PVI"] - pvi["eta"] * pvi["cost_exp_m"]

    # 输出字段（你可以再加 pos 等）
    out = pvi[[
        "SEASON", "PLAYER_NAME",
        "PVI",
        "salary_m",
        "cost_low_m", "cost_high_m", "cost_exp_m",
        "eta",
        "fa_score"
    ]].copy()

    out = out.sort_values(["SEASON", "fa_score"], ascending=[True, False])
    out.to_csv(OUT_CSV, index=False)

    print("=" * 70)
    print("[Free-Agent Score] Done")
    print(f"ALPHA={ALPHA}, BETA={BETA}, ETA={ETA}")
    print(f"Saved: {OUT_CSV} | Rows: {len(out)}")
    print("\nTop 10 (overall):")
    print(out.sort_values("fa_score", ascending=False).head(10).to_string(index=False))
    print("=" * 70)


if __name__ == "__main__":
    build_free_agent_score()
