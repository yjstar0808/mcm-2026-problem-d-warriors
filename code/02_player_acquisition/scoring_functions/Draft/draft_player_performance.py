"""
rookie_performance_model.py
===========================
新秀赛季竞技价值模型 (V_performance_rookie_season)

方法: PCA主成分分析降维（模仿你原先逐场比赛版本的思想）
输入: rookie-season 级别数据（每行=球员×赛季），使用 per-minute 统计作为 PCA 输入
输出: 每位新秀每个赛季的综合竞技价值得分 V_performance (0-100)

核心对齐点（与旧版 performance_model.py 一致）:
1) 选择用于PCA的变量（13个per-minute指标）
2) Z-score 标准化
3) PCA 降维（默认保留4个主成分）
4) 使用 explained_variance_ratio 做方差加权 -> Perf_Score_raw
5) 将 Perf_Score_raw min-max 归一化到 0-100 -> V_performance

注意:
- 这里是 season-level：没有逐场，所以不需要“分钟加权汇总”那一步
- per-minute 仍然必须做，否则 PCA 会被上场时间规模主导
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from typing import Tuple, Dict, List, Optional
import warnings
warnings.filterwarnings("ignore")


# ============================================================
# 配置参数
# ============================================================
class RookiePerformanceConfig:
    """
    新秀赛季竞技价值模型配置
    """

    # 13 个“可加统计”变量（和你旧版一致的思想）
    # 这里我们优先用 BASE_*（更标准、更稳定），如果没有再 fallback
    RAW_VARS_BASE = [
        "BASE_PTS", "BASE_AST", "BASE_FGM", "BASE_FGA", "BASE_FG3M", "BASE_FG3A",
        "BASE_FTM", "BASE_FTA", "BASE_OREB", "BASE_DREB", "BASE_STL", "BASE_BLK",
        "BASE_PLUS_MINUS"
    ]
    MIN_COL_BASE = "BASE_MIN"

    # PCA 主成分数量
    N_COMPONENTS = 4

    # 主成分语义解释（保留你原来的解释框架，便于论文描述）
    PC_INTERPRETATIONS = {
        "PC1": "得分效率 (Scoring Efficiency)",
        "PC2": "投篮倾向 (Shot Selection)",
        "PC3": "造犯规能力 (Drawing Fouls)",
        "PC4": "内线/防守 (Interior/Defense)",
    }

    # 归一化到 0-100 时的 epsilon，避免除零
    EPS = 1e-9


# ============================================================
# 工具函数
# ============================================================
def _first_existing(candidates: List[str], cols: List[str]) -> Optional[str]:
    """从候选列名里找到第一个存在的"""
    for c in candidates:
        if c in cols:
            return c
    return None


def _safe_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """把列转成数值，无法转换的变 NaN"""
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def minmax_0_100(s: pd.Series, eps: float = 1e-9) -> pd.Series:
    """min-max 到 [0, 100]（与你旧版 V_performance 一致）"""
    mn, mx = s.min(), s.max()
    return 100.0 * (s - mn) / (mx - mn + eps)


# ============================================================
# PCA模型类（rookie-season版本）
# ============================================================
class RookieSeasonPerformanceModel:
    """
    新秀赛季竞技价值评估模型（rookie × season）
    """

    def __init__(self, n_components: int = RookiePerformanceConfig.N_COMPONENTS):
        self.n_components = n_components
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components, random_state=42)

        self.is_fitted = False
        self.feature_names: Optional[List[str]] = None
        self.loadings: Optional[pd.DataFrame] = None
        self.explained_variance_ratio: Optional[np.ndarray] = None

        # 保存每个 raw 变量实际使用的列名（便于debug）
        self.resolved_cols: Dict[str, str] = {}
        self.resolved_min_col: Optional[str] = None

    def _resolve_columns(self, df: pd.DataFrame) -> None:
        """
        解析要用的列名：
        - 优先 BASE_*
        - fallback 到非 BASE 列名（如果存在）
        """
        cols = df.columns.tolist()

        # minutes
        min_col = _first_existing([RookiePerformanceConfig.MIN_COL_BASE, "MIN"], cols)
        if min_col is None:
            raise ValueError("找不到分钟列：需要 BASE_MIN 或 MIN")

        self.resolved_min_col = min_col

        # 13 stats
        resolved = {}
        for base_col in RookiePerformanceConfig.RAW_VARS_BASE:
            if base_col in cols:
                resolved[base_col] = base_col
            else:
                # fallback to non-base name
                fallback = base_col.replace("BASE_", "")
                if fallback in cols:
                    resolved[base_col] = fallback
                else:
                    raise ValueError(f"缺少必须的统计列：{base_col} 或 {fallback}")

        self.resolved_cols = resolved

    def _prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[str], pd.DataFrame]:
        """
        构造 per-minute 特征矩阵
        返回：
        - X (ndarray)
        - feature_names (list)
        - df_feat (含 per-minute 列的 df)
        """
        if self.resolved_min_col is None or not self.resolved_cols:
            self._resolve_columns(df)

        df_feat = df.copy()

        # 转数值
        all_needed = list(self.resolved_cols.values()) + [self.resolved_min_col]
        df_feat = _safe_numeric(df_feat, all_needed)

        # 有效 minutes
        df_feat = df_feat[df_feat[self.resolved_min_col].notna() & (df_feat[self.resolved_min_col] > 0)].copy()

        # per-minute columns
        pm_cols = []
        for base_key, real_col in self.resolved_cols.items():
            # base_key like BASE_PTS -> pts_pm
            pm_name = base_key.replace("BASE_", "").lower() + "_pm"
            df_feat[pm_name] = df_feat[real_col] / df_feat[self.resolved_min_col]
            pm_cols.append(pm_name)

        # 缺失处理：用中位数填补（保持 PCA 可运行）
        for c in pm_cols:
            med = df_feat[c].median()
            df_feat[c] = df_feat[c].fillna(med)

        X = df_feat[pm_cols].values
        return X, pm_cols, df_feat

    def fit(self, df_rookie_season: pd.DataFrame) -> "RookieSeasonPerformanceModel":
        """
        训练 PCA 模型（在 rookie-season 样本上）
        """
        X, feature_names, df_feat = self._prepare_features(df_rookie_season)

        self.feature_names = feature_names

        # 标准化
        X_scaled = self.scaler.fit_transform(X)

        # PCA 拟合
        self.pca.fit(X_scaled)

        self.explained_variance_ratio = self.pca.explained_variance_ratio_

        # 载荷矩阵
        self.loadings = pd.DataFrame(
            self.pca.components_.T,
            columns=[f"PC{i+1}" for i in range(self.n_components)],
            index=self.feature_names
        )

        self.is_fitted = True
        print(f"[Rookie PCA训练] 完成，累计解释方差: {self.explained_variance_ratio.sum()*100:.1f}%")
        return self

    def transform(self, df_rookie_season: pd.DataFrame) -> pd.DataFrame:
        """
        计算 PC 得分 + Perf_Score_raw（方差加权）
        并生成 V_performance（0-100）
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用 fit()")

        X, pm_cols, df_feat = self._prepare_features(df_rookie_season)

        # 标准化 & PCA投影
        X_scaled = self.scaler.transform(X)
        pc_scores = self.pca.transform(X_scaled)

        # 写入 PC1..PCk
        for i in range(self.n_components):
            df_feat[f"PC{i+1}"] = pc_scores[:, i]

        # Perf_Score_raw: 方差加权（对齐你旧版）
        df_feat["Perf_Score_raw"] = 0.0
        for i in range(self.n_components):
            df_feat["Perf_Score_raw"] += self.explained_variance_ratio[i] * df_feat[f"PC{i+1}"]

        # V_performance: min-max -> 0-100（对齐你旧版）
        df_feat["V_performance"] = minmax_0_100(df_feat["Perf_Score_raw"], eps=RookiePerformanceConfig.EPS)

        return df_feat

    def fit_transform(self, df_rookie_season: pd.DataFrame) -> pd.DataFrame:
        """训练并转换"""
        self.fit(df_rookie_season)
        return self.transform(df_rookie_season)

    def get_loadings(self) -> pd.DataFrame:
        if self.loadings is None:
            raise ValueError("模型尚未训练")
        return self.loadings

    def get_variance_explained(self) -> Dict[str, float]:
        if self.explained_variance_ratio is None:
            raise ValueError("模型尚未训练")
        return {f"PC{i+1}": float(r) for i, r in enumerate(self.explained_variance_ratio)}

    def print_interpretation(self, top_k: int = 4) -> None:
        """打印主成分解释（与旧版一致的风格）"""
        if self.loadings is None or self.explained_variance_ratio is None:
            raise ValueError("模型尚未训练")

        print("\n" + "=" * 60)
        print("Rookie Season 主成分分析结果解读")
        print("=" * 60)

        for i in range(self.n_components):
            pc_name = f"PC{i+1}"
            var_pct = self.explained_variance_ratio[i] * 100
            interp = RookiePerformanceConfig.PC_INTERPRETATIONS.get(pc_name, "未定义")

            print(f"\n{pc_name} (解释方差: {var_pct:.1f}%): {interp}")

            # top loadings by abs
            load_sorted = self.loadings[pc_name].abs().sort_values(ascending=False)
            top_vars = load_sorted.head(top_k).index.tolist()
            print(f"  主要变量: {', '.join(top_vars)}")


# ============================================================
# 一键函数：计算 rookie-season 的 V_performance
# ============================================================
def calculate_rookie_season_v_performance(
    input_csv: str,
    output_csv: str = "rookie_season_v_performance.csv",
    n_components: int = RookiePerformanceConfig.N_COMPONENTS,
    normalize_within_season: bool = False
) -> Tuple[pd.DataFrame, RookieSeasonPerformanceModel]:
    """
    读取 nba_drafted_rookies_2022_2025_full.csv
    输出每个新秀每个赛季的 V_performance（0-100）

    normalize_within_season:
      - False: 全样本（2022-2025全部rookie-season）一起 min-max（默认，对齐你旧版“全联盟/全样本”）
      - True : 每个 SEASON 内部单独 min-max（更公平做赛季内比较）
    """
    print("=" * 60)
    print("开始计算 Rookie Season V_performance (PCA)")
    print("=" * 60)

    df = pd.read_csv(input_csv)

    model = RookieSeasonPerformanceModel(n_components=n_components)
    df_out = model.fit_transform(df)

    # 可选：赛季内归一化（如果你更想做 season 内 ranking）
    if normalize_within_season and "SEASON" in df_out.columns:
        df_out["V_performance"] = df_out.groupby("SEASON")["Perf_Score_raw"].transform(
            lambda s: minmax_0_100(s, eps=RookiePerformanceConfig.EPS)
        )

    # 打印解释
    model.print_interpretation()

    # 输出字段：尽量保留关键 ID + PCA 结果
    keep_cols = []
    for c in [
        "SEASON", "DRAFT_CLASS", "PLAYER_ID", "PLAYER_NAME",
        "TEAM_ID", "TEAM_ABBREVIATION", "ROSTER_TEAM_ABBREVIATION",
        "DRAFT_YEAR", "DRAFT_ROUND", "DRAFT_NUMBER",
        "POSITION", "AGE", "BASE_AGE"
    ]:
        if c in df_out.columns:
            keep_cols.append(c)

    # minutes
    min_col = model.resolved_min_col
    if min_col and min_col in df_out.columns:
        keep_cols.append(min_col)

    # per-minute inputs
    pm_cols = model.feature_names if model.feature_names else []
    keep_cols += pm_cols

    # PCs + scores
    keep_cols += [f"PC{i}" for i in range(1, n_components + 1)]
    keep_cols += ["Perf_Score_raw", "V_performance"]

    df_save = df_out[keep_cols].copy()
    df_save.to_csv(output_csv, index=False)

    print(f"\n[Rookie Season Performance] 已保存: {output_csv}")
    print("Rows:", len(df_save))
    print("PCA explained variance ratio:", model.explained_variance_ratio)

    return df_save, model


# ============================================================
# CLI / main
# ============================================================
if __name__ == "__main__":
    # 你只要把路径改成你的文件位置即可
    INPUT = "/Users/ASKSA/PycharmProjects/2026MCM/task2_new/real data/nba_drafted_rookies_2022_2025_full.csv"
    OUTPUT = "rookie_season_v_performance.csv"

    df_result, model = calculate_rookie_season_v_performance(
        input_csv=INPUT,
        output_csv=OUTPUT,
        n_components=4,
        normalize_within_season=False  # 想做赛季内比较就改 True
    )

    print("\nTop 10 rookie-season by V_performance:")
    show_cols = [c for c in ["SEASON", "PLAYER_NAME", "TEAM_ABBREVIATION", "DRAFT_NUMBER", "V_performance"] if c in df_result.columns]
    print(df_result.sort_values("V_performance", ascending=False)[show_cols].head(10).to_string(index=False))
