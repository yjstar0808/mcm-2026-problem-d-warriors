"""
================================================================================
NBA 2023-2024 赛季全联盟球员数据获取与PCA分析 - 完整版
NBA 2023-24 Season All Players Data Fetcher & PCA Analysis
================================================================================

功能说明:
---------
1. 方案A: 通过 nba_api 直接获取数据
2. 方案B: 从 Basketball-Reference 或 Kaggle 下载CSV后分析
3. PCA主成分分析进行降维
4. 对所有球员进行综合评分

使用方法:
---------
方案A (直接获取):
    pip install nba_api pandas numpy scikit-learn matplotlib
    python nba_player_pca_analysis.py --mode api

方案B (使用CSV):
    1. 从 https://www.basketball-reference.com/leagues/NBA_2024_totals.html 下载Totals数据
    2. 从 https://www.basketball-reference.com/leagues/NBA_2024_per_game.html 下载PerGame数据
    python nba_player_pca_analysis.py --mode csv --totals totals.csv --pergame pergame.csv

数据来源:
---------
- NBA官方API: https://stats.nba.com
- Basketball-Reference: https://www.basketball-reference.com/leagues/NBA_2024_totals.html
- Kaggle: https://www.kaggle.com/datasets/vivovinco/2023-2024-nba-player-stats

输出文件:
---------
1. nba_2023_24_all_players_raw.csv - 所有球员原始统计数据
2. nba_2023_24_all_players_pca.csv - PCA分析后的球员评分
3. player_score_distribution.png - 评分分布图
4. top30_players.png - Top 30球员条形图
5. pca_scatter.png - PCA散点图

================================================================================
"""

import pandas as pd
import numpy as np
import time
import os
import argparse
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 机器学习库
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 可视化
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')


# ==============================================================================
# 方案A: 通过NBA API获取数据
# ==============================================================================

class NBAAPIFetcher:
    """
    通过NBA官方API获取球员数据
    """
    
    def __init__(self, season='2023-24'):
        self.season = season
        
    def fetch_data(self):
        """
        从NBA API获取数据
        需要安装: pip install nba_api
        """
        try:
            from nba_api.stats.endpoints import leaguedashplayerstats
        except ImportError:
            print("请安装 nba_api: pip install nba_api")
            return None, None
        
        print(f"\n从NBA API获取 {self.season} 赛季数据...")
        
        # 获取Totals数据
        print("  获取Totals数据...")
        time.sleep(1.5)
        totals = leaguedashplayerstats.LeagueDashPlayerStats(
            season=self.season,
            season_type_all_star='Regular Season',
            per_mode_detailed='Totals'
        )
        df_totals = totals.get_data_frames()[0]
        print(f"    ✓ 获取到 {len(df_totals)} 名球员")
        
        # 获取PerGame数据
        print("  获取PerGame数据...")
        time.sleep(1.5)
        pergame = leaguedashplayerstats.LeagueDashPlayerStats(
            season=self.season,
            season_type_all_star='Regular Season',
            per_mode_detailed='PerGame'
        )
        df_pergame = pergame.get_data_frames()[0]
        print(f"    ✓ 获取到 {len(df_pergame)} 名球员")
        
        return df_totals, df_pergame


# ==============================================================================
# 方案B: 从CSV文件加载数据
# ==============================================================================

class CSVLoader:
    """
    从下载的CSV文件加载数据
    
    支持的数据源:
    1. Basketball-Reference (推荐)
    2. Kaggle datasets
    """
    
    @staticmethod
    def load_basketball_reference(totals_path, pergame_path):
        """
        加载Basketball-Reference下载的CSV
        
        下载方法:
        1. 访问 https://www.basketball-reference.com/leagues/NBA_2024_totals.html
        2. 点击 "Share & Export" -> "Get table as CSV"
        3. 保存为 totals.csv
        4. 同样方法获取 per_game.csv
        """
        print("\n从Basketball-Reference CSV加载数据...")
        
        # 加载Totals
        df_totals = pd.read_csv(totals_path)
        # Basketball-Reference的列名映射
        br_totals_mapping = {
            'Player': 'PLAYER_NAME',
            'Pos': 'POSITION',
            'Age': 'AGE',
            'Tm': 'TEAM_ABBREVIATION',
            'G': 'GP',
            'GS': 'GS',
            'MP': 'MIN',
            'FG': 'FGM',
            'FGA': 'FGA',
            'FG%': 'FG_PCT',
            '3P': 'FG3M',
            '3PA': 'FG3A',
            '3P%': 'FG3_PCT',
            '2P': 'FG2M',
            '2PA': 'FG2A',
            '2P%': 'FG2_PCT',
            'eFG%': 'EFG_PCT',
            'FT': 'FTM',
            'FTA': 'FTA',
            'FT%': 'FT_PCT',
            'ORB': 'OREB',
            'DRB': 'DREB',
            'TRB': 'REB',
            'AST': 'AST',
            'STL': 'STL',
            'BLK': 'BLK',
            'TOV': 'TOV',
            'PF': 'PF',
            'PTS': 'PTS'
        }
        df_totals = df_totals.rename(columns=br_totals_mapping)
        print(f"  ✓ Totals: {len(df_totals)} 名球员")
        
        # 加载PerGame
        df_pergame = pd.read_csv(pergame_path)
        df_pergame = df_pergame.rename(columns=br_totals_mapping)
        print(f"  ✓ PerGame: {len(df_pergame)} 名球员")
        
        return df_totals, df_pergame
    
    @staticmethod
    def load_kaggle(kaggle_path):
        """
        加载Kaggle数据集
        
        数据源: https://www.kaggle.com/datasets/vivovinco/2023-2024-nba-player-stats
        """
        print("\n从Kaggle CSV加载数据...")
        df = pd.read_csv(kaggle_path, encoding='utf-8')
        
        # Kaggle数据可能已经包含了所有需要的列
        print(f"  ✓ 加载 {len(df)} 名球员")
        print(f"  列名: {df.columns.tolist()}")
        
        return df


# ==============================================================================
# 数据处理与合并
# ==============================================================================

class DataProcessor:
    """
    数据处理器
    
    将原始数据转换为统一格式
    """
    
    def __init__(self):
        self.required_vars = [
            'MIN_TOTAL', 'MIN_AVG', 'PTS_TOTAL', 'PTS_AVG',
            'AST_TOTAL', 'AST_AVG', 'FGM_TOTAL', 'FGM_AVG',
            'FGA_TOTAL', 'FGA_AVG', 'FG3M_TOTAL', 'FG3M_AVG',
            'FG3A_TOTAL', 'FG3A_AVG', 'FTM_TOTAL', 'FTM_AVG',
            'FTA_TOTAL', 'FTA_AVG', 'OREB_TOTAL', 'OREB_AVG',
            'DREB_TOTAL', 'DREB_AVG', 'REB_TOTAL', 'REB_AVG',
            'STL_TOTAL', 'STL_AVG', 'BLK_TOTAL', 'BLK_AVG',
            'PF_TOTAL', 'PF_AVG', 'PLUS_MINUS_TOTAL', 'PLUS_MINUS_AVG',
            'FG_PCT', 'FG3_PCT', 'FT_PCT'
        ]
    
    def process_nba_api_data(self, df_totals, df_pergame):
        """处理NBA API数据"""
        
        # 定义列名映射
        totals_rename = {
            'MIN': 'MIN_TOTAL', 'PTS': 'PTS_TOTAL', 'AST': 'AST_TOTAL',
            'FGM': 'FGM_TOTAL', 'FGA': 'FGA_TOTAL', 'FG3M': 'FG3M_TOTAL',
            'FG3A': 'FG3A_TOTAL', 'FTM': 'FTM_TOTAL', 'FTA': 'FTA_TOTAL',
            'OREB': 'OREB_TOTAL', 'DREB': 'DREB_TOTAL', 'REB': 'REB_TOTAL',
            'STL': 'STL_TOTAL', 'BLK': 'BLK_TOTAL', 'TOV': 'TOV_TOTAL',
            'PF': 'PF_TOTAL', 'PLUS_MINUS': 'PLUS_MINUS_TOTAL'
        }
        
        pergame_rename = {
            'MIN': 'MIN_AVG', 'PTS': 'PTS_AVG', 'AST': 'AST_AVG',
            'FGM': 'FGM_AVG', 'FGA': 'FGA_AVG', 'FG3M': 'FG3M_AVG',
            'FG3A': 'FG3A_AVG', 'FTM': 'FTM_AVG', 'FTA': 'FTA_AVG',
            'OREB': 'OREB_AVG', 'DREB': 'DREB_AVG', 'REB': 'REB_AVG',
            'STL': 'STL_AVG', 'BLK': 'BLK_AVG', 'TOV': 'TOV_AVG',
            'PF': 'PF_AVG', 'PLUS_MINUS': 'PLUS_MINUS_AVG'
        }
        
        # 选择需要的列
        id_cols = ['PLAYER_ID', 'PLAYER_NAME', 'TEAM_ID', 'TEAM_ABBREVIATION', 'AGE', 'GP']
        pct_cols = ['FG_PCT', 'FG3_PCT', 'FT_PCT']
        
        # 处理Totals
        df_t = df_totals[id_cols + list(totals_rename.keys()) + pct_cols].copy()
        df_t = df_t.rename(columns=totals_rename)
        
        # 处理PerGame
        df_p = df_pergame[['PLAYER_ID'] + list(pergame_rename.keys())].copy()
        df_p = df_p.rename(columns=pergame_rename)
        
        # 合并
        df = df_t.merge(df_p, on='PLAYER_ID', how='left')
        
        return df
    
    def process_basketball_reference_data(self, df_totals, df_pergame):
        """处理Basketball-Reference数据"""
        
        # 重命名Totals列
        df_t = df_totals.copy()
        for col in ['MIN', 'PTS', 'AST', 'FGM', 'FGA', 'FG3M', 'FG3A', 
                    'FTM', 'FTA', 'OREB', 'DREB', 'REB', 'STL', 'BLK', 'PF']:
            if col in df_t.columns:
                df_t[f'{col}_TOTAL'] = df_t[col]
        
        # 重命名PerGame列
        df_p = df_pergame.copy()
        for col in ['MIN', 'PTS', 'AST', 'FGM', 'FGA', 'FG3M', 'FG3A', 
                    'FTM', 'FTA', 'OREB', 'DREB', 'REB', 'STL', 'BLK', 'PF']:
            if col in df_p.columns:
                df_p[f'{col}_AVG'] = df_p[col]
        
        # 合并（基于球员名和球队）
        merge_cols = ['PLAYER_NAME', 'TEAM_ABBREVIATION']
        df = df_t.merge(
            df_p[[c for c in df_p.columns if '_AVG' in c or c in merge_cols]],
            on=merge_cols,
            how='left'
        )
        
        # 处理PLUS_MINUS（Basketball-Reference可能没有）
        if 'PLUS_MINUS_TOTAL' not in df.columns:
            df['PLUS_MINUS_TOTAL'] = 0
            df['PLUS_MINUS_AVG'] = 0
        
        return df
    
    def validate_and_clean(self, df):
        """验证和清洗数据"""
        
        print("\n数据验证与清洗...")
        
        # 检查必需变量
        print("  变量检查:")
        missing = []
        for var in self.required_vars:
            if var in df.columns:
                print(f"    ✓ {var}")
            else:
                print(f"    ✗ {var} (缺失)")
                missing.append(var)
        
        # 填充缺失值
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(0)
        
        # 处理异常值
        # 命中率应该在0-1之间
        for pct_col in ['FG_PCT', 'FG3_PCT', 'FT_PCT']:
            if pct_col in df.columns:
                df[pct_col] = df[pct_col].clip(0, 1)
        
        # 数据统计
        print(f"\n  数据概览:")
        print(f"    球员总数: {len(df)}")
        if 'TEAM_ABBREVIATION' in df.columns:
            print(f"    球队数量: {df['TEAM_ABBREVIATION'].nunique()}")
        if 'GP' in df.columns:
            print(f"    平均出场: {df['GP'].mean():.1f} 场")
        
        return df


# ==============================================================================
# PCA分析器
# ==============================================================================

class PlayerPCAAnalyzer:
    """
    球员PCA分析器
    
    使用主成分分析对球员进行降维和综合评分
    """
    
    def __init__(self, n_components=5):
        """
        Parameters:
        -----------
        n_components : int
            保留的主成分数量
        """
        self.n_components = n_components
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components)
        self.feature_names = None
        self.loadings = None
        self.explained_variance = None
    
    def prepare_features(self, df):
        """
        准备PCA输入特征
        
        选择场均数据进行分析（消除出场时间差异）
        """
        # PCA使用的变量（场均统计 + 命中率）
        pca_vars = [
            'PTS_AVG',       # 场均得分
            'AST_AVG',       # 场均助攻
            'REB_AVG',       # 场均篮板
            'STL_AVG',       # 场均抢断
            'BLK_AVG',       # 场均盖帽
            'FGM_AVG',       # 场均投篮命中
            'FG3M_AVG',      # 场均三分命中
            'FTM_AVG',       # 场均罚球命中
            'OREB_AVG',      # 场均进攻篮板
            'DREB_AVG',      # 场均防守篮板
            'FG_PCT',        # 投篮命中率
            'FG3_PCT',       # 三分命中率
            'FT_PCT',        # 罚球命中率
        ]
        
        # 如果有PLUS_MINUS，也加入
        if 'PLUS_MINUS_AVG' in df.columns:
            pca_vars.append('PLUS_MINUS_AVG')
        
        # 检查可用变量
        available_vars = [v for v in pca_vars if v in df.columns]
        self.feature_names = available_vars
        
        print(f"\nPCA输入变量 ({len(available_vars)} 个):")
        for v in available_vars:
            print(f"  • {v}")
        
        # 处理缺失值
        X = df[available_vars].fillna(0).values
        
        return X, available_vars
    
    def fit_transform(self, df):
        """
        拟合PCA模型并转换数据
        
        Parameters:
        -----------
        df : DataFrame
            球员数据（需已筛选有效球员）
            
        Returns:
        --------
        DataFrame
            添加了PCA得分的数据
        """
        print("\n" + "="*70)
        print("PCA主成分分析")
        print("="*70)
        
        # 准备特征
        X, feature_names = self.prepare_features(df)
        
        # 标准化
        print("\n标准化数据...")
        X_scaled = self.scaler.fit_transform(X)
        
        # PCA拟合
        print("执行PCA降维...")
        pc_scores = self.pca.fit_transform(X_scaled)
        
        # 保存结果
        self.explained_variance = self.pca.explained_variance_ratio_
        self.loadings = pd.DataFrame(
            self.pca.components_.T,
            columns=[f'PC{i+1}' for i in range(self.n_components)],
            index=feature_names
        )
        
        # 打印方差解释
        print(f"\n方差解释率:")
        cumsum = 0
        for i, var in enumerate(self.explained_variance):
            cumsum += var
            print(f"  PC{i+1}: {var*100:.1f}% (累计: {cumsum*100:.1f}%)")
        
        # 解释主成分
        self._interpret_components()
        
        # 添加主成分得分
        df_result = df.copy()
        for i in range(self.n_components):
            df_result[f'PC{i+1}'] = pc_scores[:, i]
        
        # 计算综合得分（方差加权）
        df_result['V_perf_raw'] = sum(
            self.explained_variance[i] * df_result[f'PC{i+1}']
            for i in range(self.n_components)
        )
        
        # 标准化到0-100
        min_v = df_result['V_perf_raw'].min()
        max_v = df_result['V_perf_raw'].max()
        df_result['V_performance'] = 100 * (df_result['V_perf_raw'] - min_v) / (max_v - min_v)
        
        # 按V_performance排序
        df_result = df_result.sort_values('V_performance', ascending=False).reset_index(drop=True)
        
        print(f"\n✓ PCA分析完成，计算了 {len(df_result)} 名球员的综合评分")
        
        return df_result
    
    def _interpret_components(self):
        """解释主成分含义"""
        print(f"\n主成分解释:")
        
        for i in range(min(self.n_components, 5)):
            pc_name = f'PC{i+1}'
            loadings = self.loadings[pc_name]
            
            # 找出载荷最高的变量
            top_positive = loadings.nlargest(3)
            top_negative = loadings.nsmallest(2)
            
            print(f"\n  {pc_name} ({self.explained_variance[i]*100:.1f}%):")
            print(f"    正相关: {', '.join([f'{k}({v:.2f})' for k,v in top_positive.items()])}")
            if top_negative.min() < -0.2:
                print(f"    负相关: {', '.join([f'{k}({v:.2f})' for k,v in top_negative.items() if v < -0.2])}")
    
    def classify_player_type(self, df):
        """根据主成分得分分类球员类型"""
        
        def classify(row):
            v_perf = row['V_performance']
            pc1 = row.get('PC1', 0)
            pc2 = row.get('PC2', 0)
            
            if v_perf >= 80:
                return "超级巨星"
            elif v_perf >= 65:
                return "全明星级"
            elif v_perf >= 50:
                return "优质首发"
            elif v_perf >= 35:
                return "轮换球员"
            elif v_perf >= 20:
                return "替补球员"
            else:
                return "边缘球员"
        
        df['Player_Type'] = df.apply(classify, axis=1)
        return df
    
    def get_loadings(self):
        """获取载荷矩阵"""
        return self.loadings


# ==============================================================================
# 可视化
# ==============================================================================

class Visualizer:
    """可视化工具"""
    
    @staticmethod
    def generate_all(df, output_dir='.'):
        """生成所有可视化图表"""
        
        print("\n生成可视化图表...")
        
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 1. 评分分布直方图
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.hist(df['V_performance'], bins=50, color='steelblue', alpha=0.7, edgecolor='black')
        ax.axvline(df['V_performance'].mean(), color='red', linestyle='--', 
                   label=f'Mean: {df["V_performance"].mean():.1f}')
        ax.axvline(df['V_performance'].median(), color='green', linestyle='--',
                   label=f'Median: {df["V_performance"].median():.1f}')
        ax.set_xlabel('V_performance Score', fontsize=12)
        ax.set_ylabel('Number of Players', fontsize=12)
        ax.set_title('NBA 2023-24 Player Performance Score Distribution', fontsize=14)
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'player_score_distribution.png'), dpi=150)
        plt.close()
        print(f"  ✓ player_score_distribution.png")
        
        # 2. Top 30 球员条形图
        fig, ax = plt.subplots(figsize=(14, 10))
        top30 = df.nlargest(30, 'V_performance')
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, 30))
        bars = ax.barh(range(30), top30['V_performance'].values, color=colors)
        ax.set_yticks(range(30))
        ax.set_yticklabels(top30['PLAYER_NAME'].values)
        ax.invert_yaxis()
        ax.set_xlabel('V_performance Score', fontsize=12)
        ax.set_title('NBA 2023-24 Top 30 Players by Performance Score', fontsize=14)
        
        for i, (bar, val) in enumerate(zip(bars, top30['V_performance'].values)):
            ax.text(val + 0.5, i, f'{val:.1f}', va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'top30_players.png'), dpi=150)
        plt.close()
        print(f"  ✓ top30_players.png")
        
        # 3. PC1 vs PC2 散点图
        if 'PC1' in df.columns and 'PC2' in df.columns:
            fig, ax = plt.subplots(figsize=(12, 10))
            scatter = ax.scatter(
                df['PC1'], df['PC2'],
                c=df['V_performance'],
                cmap='RdYlGn',
                s=50, alpha=0.6
            )
            
            # 标注Top 15
            top15 = df.nlargest(15, 'V_performance')
            for _, row in top15.iterrows():
                ax.annotate(
                    row['PLAYER_NAME'].split()[-1] if ' ' in str(row['PLAYER_NAME']) else row['PLAYER_NAME'],
                    (row['PC1'], row['PC2']),
                    fontsize=8, alpha=0.8
                )
            
            ax.axhline(0, color='gray', linestyle='--', alpha=0.3)
            ax.axvline(0, color='gray', linestyle='--', alpha=0.3)
            ax.set_xlabel('PC1 (Offensive Production)', fontsize=12)
            ax.set_ylabel('PC2 (Efficiency/Role)', fontsize=12)
            ax.set_title('NBA 2023-24 Players: PCA Space', fontsize=14)
            plt.colorbar(scatter, label='V_performance')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'pca_scatter.png'), dpi=150)
            plt.close()
            print(f"  ✓ pca_scatter.png")
        
        # 4. 球员类型分布
        if 'Player_Type' in df.columns:
            fig, ax = plt.subplots(figsize=(10, 6))
            type_counts = df['Player_Type'].value_counts()
            colors = plt.cm.Set3(np.linspace(0, 1, len(type_counts)))
            ax.bar(type_counts.index, type_counts.values, color=colors)
            ax.set_xlabel('Player Type', fontsize=12)
            ax.set_ylabel('Number of Players', fontsize=12)
            ax.set_title('NBA 2023-24 Player Type Distribution', fontsize=14)
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'player_type_distribution.png'), dpi=150)
            plt.close()
            print(f"  ✓ player_type_distribution.png")


# ==============================================================================
# 主程序
# ==============================================================================

def main():
    """主函数"""
    
    parser = argparse.ArgumentParser(description='NBA球员PCA分析')
    parser.add_argument('--mode', type=str, default='api', choices=['api', 'csv', 'demo'],
                        help='数据获取模式: api/csv/demo')
    parser.add_argument('--totals', type=str, help='Totals CSV文件路径')
    parser.add_argument('--pergame', type=str, help='PerGame CSV文件路径')
    parser.add_argument('--output', type=str, default='.', help='输出目录')
    parser.add_argument('--min_games', type=int, default=10, help='最小出场数')
    parser.add_argument('--min_minutes', type=int, default=100, help='最小总上场时间')
    
    args = parser.parse_args()
    
    print("""
    ╔════════════════════════════════════════════════════════════════════╗
    ║   NBA 2023-2024 赛季全联盟球员数据PCA分析                          ║
    ╠════════════════════════════════════════════════════════════════════╣
    ║   功能:                                                            ║
    ║   1. 获取/加载所有NBA球员的赛季统计数据                            ║
    ║   2. 包含TOTAL和AVG两种形式的所有变量                              ║
    ║   3. PCA主成分分析降维                                             ║
    ║   4. 综合评分 V_performance (0-100)                                ║
    ╚════════════════════════════════════════════════════════════════════╝
    """)
    
    os.makedirs(args.output, exist_ok=True)
    
    # ========================================
    # 第一步: 获取/加载数据
    # ========================================
    
    df_totals = None
    df_pergame = None
    
    if args.mode == 'api':
        print("\n模式: NBA API")
        fetcher = NBAAPIFetcher(season='2023-24')
        df_totals, df_pergame = fetcher.fetch_data()
        
    elif args.mode == 'csv':
        print("\n模式: CSV文件")
        if not args.totals or not args.pergame:
            print("错误: 请提供 --totals 和 --pergame 参数")
            print("示例: python nba_player_pca_analysis.py --mode csv --totals totals.csv --pergame pergame.csv")
            return
        df_totals, df_pergame = CSVLoader.load_basketball_reference(args.totals, args.pergame)
        
    elif args.mode == 'demo':
        print("\n模式: 演示模式 (使用模拟数据)")
        # 创建模拟数据用于测试
        np.random.seed(42)
        n = 500
        df_totals = pd.DataFrame({
            'PLAYER_NAME': [f'Player_{i}' for i in range(n)],
            'TEAM_ABBREVIATION': np.random.choice(['LAL', 'GSW', 'BOS', 'MIA', 'PHX', 'DEN', 'MIL', 'PHI'], n),
            'AGE': np.random.randint(19, 38, n),
            'GP': np.random.randint(10, 82, n),
            'MIN': np.random.uniform(100, 2800, n),
            'PTS': np.random.uniform(50, 2000, n),
            'AST': np.random.uniform(10, 600, n),
            'REB': np.random.uniform(30, 800, n),
            'FGM': np.random.uniform(20, 700, n),
            'FGA': np.random.uniform(50, 1500, n),
            'FG3M': np.random.uniform(0, 250, n),
            'FG3A': np.random.uniform(0, 700, n),
            'FTM': np.random.uniform(10, 500, n),
            'FTA': np.random.uniform(15, 600, n),
            'OREB': np.random.uniform(5, 200, n),
            'DREB': np.random.uniform(20, 600, n),
            'STL': np.random.uniform(5, 150, n),
            'BLK': np.random.uniform(2, 150, n),
            'PF': np.random.uniform(20, 250, n),
        })
        df_totals['FG_PCT'] = df_totals['FGM'] / df_totals['FGA']
        df_totals['FG3_PCT'] = df_totals['FG3M'] / df_totals['FG3A'].replace(0, 1)
        df_totals['FT_PCT'] = df_totals['FTM'] / df_totals['FTA'].replace(0, 1)
        
        # 创建场均数据
        df_pergame = df_totals.copy()
        for col in ['MIN', 'PTS', 'AST', 'REB', 'FGM', 'FGA', 'FG3M', 'FG3A', 'FTM', 'FTA', 'OREB', 'DREB', 'STL', 'BLK', 'PF']:
            df_pergame[col] = df_totals[col] / df_totals['GP']
        
        print(f"  ✓ 生成 {n} 名模拟球员数据")
    
    if df_totals is None:
        print("\n错误: 无法获取数据")
        return
    
    # ========================================
    # 第二步: 数据处理
    # ========================================
    
    processor = DataProcessor()
    
    if args.mode == 'api':
        df = processor.process_nba_api_data(df_totals, df_pergame)
    elif args.mode == 'csv':
        df = processor.process_basketball_reference_data(df_totals, df_pergame)
    else:  # demo
        # 演示模式直接使用
        df = df_totals.copy()
        for col in ['MIN', 'PTS', 'AST', 'REB', 'FGM', 'FGA', 'FG3M', 'FG3A', 'FTM', 'FTA', 'OREB', 'DREB', 'STL', 'BLK', 'PF']:
            if col in df.columns:
                df[f'{col}_TOTAL'] = df[col]
                df[f'{col}_AVG'] = df[col] / df['GP']
    
    df = processor.validate_and_clean(df)
    
    # 保存原始数据
    raw_file = os.path.join(args.output, 'nba_2023_24_all_players_raw.csv')
    df.to_csv(raw_file, index=False, encoding='utf-8-sig')
    print(f"\n保存原始数据: {raw_file}")
    
    # ========================================
    # 第三步: 筛选有效球员
    # ========================================
    
    print(f"\n筛选有效球员 (GP >= {args.min_games}, MIN_TOTAL >= {args.min_minutes})...")
    
    min_total_col = 'MIN_TOTAL' if 'MIN_TOTAL' in df.columns else 'MIN'
    df_filtered = df[
        (df['GP'] >= args.min_games) & 
        (df[min_total_col] >= args.min_minutes)
    ].copy()
    
    print(f"  筛选后: {len(df_filtered)} 名球员 (原始: {len(df)})")
    
    # ========================================
    # 第四步: PCA分析
    # ========================================
    
    analyzer = PlayerPCAAnalyzer(n_components=5)
    df_pca = analyzer.fit_transform(df_filtered)
    df_pca = analyzer.classify_player_type(df_pca)
    
    # 保存PCA结果
    pca_file = os.path.join(args.output, 'nba_2023_24_all_players_pca.csv')
    df_pca.to_csv(pca_file, index=False, encoding='utf-8-sig')
    print(f"\n保存PCA结果: {pca_file}")
    
    # ========================================
    # 第五步: 可视化
    # ========================================
    
    try:
        Visualizer.generate_all(df_pca, args.output)
    except Exception as e:
        print(f"\n可视化生成失败: {e}")
    
    # ========================================
    # 最终输出
    # ========================================
    
    print("\n" + "="*70)
    print("  分析完成!")
    print("="*70)
    
    # Top 20球员
    print(f"\n🏀 球员综合评分 Top 20:")
    display_cols = ['PLAYER_NAME', 'TEAM_ABBREVIATION', 'GP', 'PTS_AVG', 
                    'AST_AVG', 'REB_AVG', 'V_performance', 'Player_Type']
    display_cols = [c for c in display_cols if c in df_pca.columns]
    print(df_pca[display_cols].head(20).to_string(index=False))
    
    # 载荷矩阵
    print(f"\n📈 PCA载荷矩阵:")
    print(analyzer.get_loadings().round(3).to_string())
    
    # 输出文件
    print(f"\n📁 生成的文件:")
    print(f"   1. nba_2023_24_all_players_raw.csv - 原始数据")
    print(f"   2. nba_2023_24_all_players_pca.csv - PCA评分结果")
    print(f"   3. player_score_distribution.png - 评分分布图")
    print(f"   4. top30_players.png - Top 30球员图")
    print(f"   5. pca_scatter.png - PCA散点图")
    
    return df_pca


if __name__ == "__main__":
    result = main()
