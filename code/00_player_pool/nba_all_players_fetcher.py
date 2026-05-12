"""
================================================================================
NBA 2023-2024 赛季全联盟球员数据获取与PCA分析
NBA 2023-24 Season All Players Data Fetcher & PCA Analysis
================================================================================

功能说明:
---------
1. 获取2023-2024赛季NBA所有球员的赛季汇总统计数据
2. 包含所有要求的变量（MIN, PTS, AST, FGM等的TOTAL和AVG）
3. 使用PCA主成分分析进行降维
4. 对所有球员进行综合评分

使用方法:
---------
1. 安装依赖: pip install nba_api pandas numpy scikit-learn matplotlib
2. 运行脚本: python nba_all_players_fetcher.py

输出文件:
---------
1. nba_2023_24_all_players_raw.csv - 所有球员原始统计数据
2. nba_2023_24_all_players_pca.csv - PCA分析后的球员评分

================================================================================
"""

import pandas as pd
import numpy as np
import time
import os
from datetime import datetime

try:
    from nba_api.stats.static import teams, players
    from nba_api.stats.endpoints import (
        leaguedashplayerstats,
        commonallplayers,
        playerindex
    )
except ImportError:
    print("请先安装 nba_api: pip install nba_api")
    print("运行: pip install nba_api pandas numpy scikit-learn matplotlib")
    exit(1)

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


class NBAAllPlayersFetcher:
    """
    NBA全联盟球员数据获取器
    
    获取2023-24赛季所有球员的完整统计数据
    """
    
    def __init__(self, season='2023-24'):
        """
        初始化数据获取器
        
        Parameters:
        -----------
        season : str
            赛季 (格式: '2023-24')
        """
        self.season = season
        
        print(f"\n{'='*70}")
        print(f"  NBA {season} 赛季全联盟球员数据获取器")
        print(f"{'='*70}")
        
    def _safe_api_call(self, func, *args, max_retries=3, delay=1.5, **kwargs):
        """
        安全的API调用（带重试机制）
        """
        for attempt in range(max_retries):
            try:
                time.sleep(delay)  # API限速
                result = func(*args, **kwargs)
                return result
            except Exception as e:
                print(f"    API调用失败 (尝试 {attempt+1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(delay * (attempt + 2))
                else:
                    raise e
    
    def get_all_players_stats(self, season_type='Regular Season', per_mode='Totals'):
        """
        获取所有球员的赛季统计数据
        
        Parameters:
        -----------
        season_type : str
            'Regular Season' 或 'Playoffs'
        per_mode : str
            'Totals' (总计) 或 'PerGame' (场均)
            
        Returns:
        --------
        DataFrame
            所有球员的统计数据
        """
        print(f"\n获取 {season_type} - {per_mode} 数据...")
        
        try:
            # 使用 leaguedashplayerstats 获取所有球员数据
            player_stats = self._safe_api_call(
                leaguedashplayerstats.LeagueDashPlayerStats,
                season=self.season,
                season_type_all_star=season_type,
                per_mode_detailed=per_mode,
                measure_type_detailed_defense='Base'
            )
            
            df = player_stats.get_data_frames()[0]
            print(f"  ✓ 获取到 {len(df)} 名球员的数据")
            return df
            
        except Exception as e:
            print(f"  ✗ 获取数据失败: {e}")
            return pd.DataFrame()
    
    def fetch_complete_data(self):
        """
        获取完整的球员数据（总计+场均）
        
        Returns:
        --------
        DataFrame
            包含所有要求变量的完整数据
        """
        print("\n" + "="*70)
        print("开始获取完整数据...")
        print("="*70)
        
        # 1. 获取总计数据
        df_totals = self.get_all_players_stats(per_mode='Totals')
        
        # 2. 获取场均数据
        df_pergame = self.get_all_players_stats(per_mode='PerGame')
        
        if df_totals.empty or df_pergame.empty:
            print("错误: 无法获取数据")
            return pd.DataFrame()
        
        # 3. 合并数据
        print("\n合并总计和场均数据...")
        
        # 重命名列以区分
        totals_cols = {
            'MIN': 'MIN_TOTAL',
            'PTS': 'PTS_TOTAL',
            'AST': 'AST_TOTAL',
            'FGM': 'FGM_TOTAL',
            'FGA': 'FGA_TOTAL',
            'FG3M': 'FG3M_TOTAL',
            'FG3A': 'FG3A_TOTAL',
            'FTM': 'FTM_TOTAL',
            'FTA': 'FTA_TOTAL',
            'OREB': 'OREB_TOTAL',
            'DREB': 'DREB_TOTAL',
            'REB': 'REB_TOTAL',
            'STL': 'STL_TOTAL',
            'BLK': 'BLK_TOTAL',
            'TOV': 'TOV_TOTAL',
            'PF': 'PF_TOTAL',
            'PLUS_MINUS': 'PLUS_MINUS_TOTAL'
        }
        
        pergame_cols = {
            'MIN': 'MIN_AVG',
            'PTS': 'PTS_AVG',
            'AST': 'AST_AVG',
            'FGM': 'FGM_AVG',
            'FGA': 'FGA_AVG',
            'FG3M': 'FG3M_AVG',
            'FG3A': 'FG3A_AVG',
            'FTM': 'FTM_AVG',
            'FTA': 'FTA_AVG',
            'OREB': 'OREB_AVG',
            'DREB': 'DREB_AVG',
            'REB': 'REB_AVG',
            'STL': 'STL_AVG',
            'BLK': 'BLK_AVG',
            'TOV': 'TOV_AVG',
            'PF': 'PF_AVG',
            'PLUS_MINUS': 'PLUS_MINUS_AVG'
        }
        
        # 选择需要的列并重命名
        df_totals_selected = df_totals[['PLAYER_ID', 'PLAYER_NAME', 'TEAM_ID', 'TEAM_ABBREVIATION', 
                                         'AGE', 'GP', 'W', 'L', 'W_PCT'] + 
                                        list(totals_cols.keys()) + 
                                        ['FG_PCT', 'FG3_PCT', 'FT_PCT']].copy()
        
        # 重命名总计列
        df_totals_selected = df_totals_selected.rename(columns=totals_cols)
        
        # 从场均数据中提取需要的列
        pergame_needed = ['PLAYER_ID'] + list(pergame_cols.keys())
        df_pergame_selected = df_pergame[pergame_needed].copy()
        df_pergame_selected = df_pergame_selected.rename(columns=pergame_cols)
        
        # 合并
        df_merged = df_totals_selected.merge(df_pergame_selected, on='PLAYER_ID', how='left')
        
        print(f"  ✓ 合并完成，共 {len(df_merged)} 名球员")
        
        return df_merged
    
    def clean_and_validate(self, df):
        """
        清洗和验证数据
        """
        print("\n" + "="*70)
        print("数据清洗与验证...")
        print("="*70)
        
        # 检查必需的列
        required_cols = [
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
        
        print("\n变量完整性检查:")
        missing_cols = []
        for col in required_cols:
            if col in df.columns:
                print(f"  ✓ {col}")
            else:
                print(f"  ✗ {col} (缺失)")
                missing_cols.append(col)
        
        if missing_cols:
            print(f"\n警告: 缺失 {len(missing_cols)} 个变量")
        
        # 填充缺失值
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(0)
        
        # 数据概览
        print(f"\n数据概览:")
        print(f"  总球员数: {len(df)}")
        print(f"  总球队数: {df['TEAM_ABBREVIATION'].nunique()}")
        print(f"  平均出场数: {df['GP'].mean():.1f}")
        
        return df
    
    def run(self, output_dir='.', min_games=10, min_minutes=100):
        """
        运行完整的数据获取流程
        
        Parameters:
        -----------
        output_dir : str
            输出目录
        min_games : int
            最小出场数筛选
        min_minutes : int
            最小总上场时间筛选
            
        Returns:
        --------
        DataFrame
            完整的球员数据
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # 获取数据
        df = self.fetch_complete_data()
        
        if df.empty:
            print("\n错误: 未能获取任何数据")
            return None
        
        # 清洗数据
        df = self.clean_and_validate(df)
        
        # 保存原始数据（所有球员）
        raw_file = os.path.join(output_dir, 'nba_2023_24_all_players_raw.csv')
        df.to_csv(raw_file, index=False, encoding='utf-8-sig')
        print(f"\n保存原始数据: {raw_file}")
        print(f"  共 {len(df)} 名球员")
        
        # 筛选有效球员用于PCA
        print(f"\n筛选有效球员 (GP >= {min_games}, MIN_TOTAL >= {min_minutes})...")
        df_filtered = df[(df['GP'] >= min_games) & (df['MIN_TOTAL'] >= min_minutes)].copy()
        print(f"  筛选后: {len(df_filtered)} 名球员")
        
        # 保存筛选后的数据
        filtered_file = os.path.join(output_dir, 'nba_2023_24_players_filtered.csv')
        df_filtered.to_csv(filtered_file, index=False, encoding='utf-8-sig')
        print(f"保存筛选数据: {filtered_file}")
        
        # 打印摘要
        self._print_summary(df, df_filtered)
        
        return df, df_filtered
    
    def _print_summary(self, df_all, df_filtered):
        """打印数据摘要"""
        print("\n" + "="*70)
        print("  数据获取完成!")
        print("="*70)
        
        print(f"\n📊 数据统计:")
        print(f"   全部球员: {len(df_all)} 人")
        print(f"   有效球员: {len(df_filtered)} 人 (用于PCA分析)")
        print(f"   球队数量: {df_all['TEAM_ABBREVIATION'].nunique()} 支")
        
        print(f"\n🏀 得分王 Top 10:")
        top_scorers = df_filtered.nlargest(10, 'PTS_AVG')[
            ['PLAYER_NAME', 'TEAM_ABBREVIATION', 'GP', 'MIN_AVG', 'PTS_AVG', 'AST_AVG', 'REB_AVG']
        ]
        print(top_scorers.to_string(index=False))


class PlayerPCAAnalyzer:
    """
    球员PCA分析器
    
    使用主成分分析对球员进行综合评分
    """
    
    def __init__(self, n_components=5):
        """
        初始化PCA分析器
        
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
        
    def prepare_features(self, df):
        """
        准备PCA输入特征
        
        使用场均数据（per-minute形式更公平）
        """
        # 选择用于PCA的变量（场均统计）
        # 排除命中率（已经是比率）和负面指标
        pca_vars = [
            'PTS_AVG',      # 得分
            'AST_AVG',      # 助攻
            'REB_AVG',      # 篮板
            'STL_AVG',      # 抢断
            'BLK_AVG',      # 盖帽
            'FGM_AVG',      # 投篮命中
            'FG3M_AVG',     # 三分命中
            'FTM_AVG',      # 罚球命中
            'OREB_AVG',     # 进攻篮板
            'DREB_AVG',     # 防守篮板
            'PLUS_MINUS_AVG', # 正负值
            'FG_PCT',       # 投篮命中率
            'FG3_PCT',      # 三分命中率
        ]
        
        # 检查变量是否存在
        available_vars = [v for v in pca_vars if v in df.columns]
        self.feature_names = available_vars
        
        print(f"\nPCA输入变量 ({len(available_vars)} 个):")
        for v in available_vars:
            print(f"  • {v}")
        
        return df[available_vars].values, available_vars
    
    def fit_transform(self, df):
        """
        拟合PCA模型并转换数据
        
        Parameters:
        -----------
        df : DataFrame
            球员数据
            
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
        
        # 保存载荷矩阵
        self.loadings = pd.DataFrame(
            self.pca.components_.T,
            columns=[f'PC{i+1}' for i in range(self.n_components)],
            index=feature_names
        )
        
        # 打印方差解释
        print(f"\n方差解释率:")
        cumsum = 0
        for i, var in enumerate(self.pca.explained_variance_ratio_):
            cumsum += var
            print(f"  PC{i+1}: {var*100:.1f}% (累计: {cumsum*100:.1f}%)")
        
        # 打印主成分解释
        self._interpret_components()
        
        # 添加主成分得分到数据
        df_result = df.copy()
        for i in range(self.n_components):
            df_result[f'PC{i+1}'] = pc_scores[:, i]
        
        # 计算综合得分（方差加权）
        df_result['V_performance_raw'] = sum(
            self.pca.explained_variance_ratio_[i] * df_result[f'PC{i+1}']
            for i in range(self.n_components)
        )
        
        # 标准化到0-100
        min_v = df_result['V_performance_raw'].min()
        max_v = df_result['V_performance_raw'].max()
        df_result['V_performance'] = 100 * (df_result['V_performance_raw'] - min_v) / (max_v - min_v)
        
        # 按V_performance排序
        df_result = df_result.sort_values('V_performance', ascending=False)
        
        print(f"\n✓ PCA分析完成，计算了 {len(df_result)} 名球员的综合评分")
        
        return df_result
    
    def _interpret_components(self):
        """解释主成分含义"""
        print(f"\n主成分解释 (载荷 > 0.3):")
        
        interpretations = {
            'PC1': '综合进攻能力',
            'PC2': '效率/投篮选择',
            'PC3': '内线能力',
            'PC4': '防守贡献',
            'PC5': '三分能力'
        }
        
        for i in range(min(self.n_components, 5)):
            pc_name = f'PC{i+1}'
            loadings = self.loadings[pc_name].abs().sort_values(ascending=False)
            top_vars = loadings[loadings > 0.3].index.tolist()[:4]
            
            interp = interpretations.get(pc_name, '未定义')
            print(f"\n  {pc_name} ({self.pca.explained_variance_ratio_[i]*100:.1f}%): {interp}")
            print(f"    主要变量: {', '.join(top_vars)}")
    
    def get_loadings(self):
        """获取载荷矩阵"""
        return self.loadings
    
    def classify_player_type(self, df):
        """
        根据主成分得分分类球员类型
        """
        def classify(row):
            pc1, pc2, pc3 = row['PC1'], row['PC2'], row.get('PC3', 0)
            
            if pc1 > 1.5:
                return "超级巨星"
            elif pc1 > 0.8:
                return "全明星级"
            elif pc1 > 0.3 and pc3 > 0.5:
                return "内线蓝领"
            elif pc1 > 0.3 and pc2 > 0.3:
                return "效率射手"
            elif pc1 > 0:
                return "轮换球员"
            else:
                return "边缘球员"
        
        df['Player_Type'] = df.apply(classify, axis=1)
        return df


def generate_visualizations(df, output_dir='.'):
    """
    生成可视化图表
    """
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 1. 球员评分分布
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.hist(df['V_performance'], bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax.axvline(df['V_performance'].mean(), color='red', linestyle='--', label=f'Mean: {df["V_performance"].mean():.1f}')
    ax.axvline(df['V_performance'].median(), color='green', linestyle='--', label=f'Median: {df["V_performance"].median():.1f}')
    ax.set_xlabel('V_performance Score', fontsize=12)
    ax.set_ylabel('Number of Players', fontsize=12)
    ax.set_title('NBA 2023-24 Player Performance Score Distribution', fontsize=14)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'player_score_distribution.png'), dpi=150)
    plt.close()
    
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
    
    # 3. PC1 vs PC2 散点图
    fig, ax = plt.subplots(figsize=(12, 10))
    scatter = ax.scatter(
        df['PC1'], df['PC2'],
        c=df['V_performance'],
        cmap='RdYlGn',
        s=50,
        alpha=0.6
    )
    
    # 标注Top 15球员
    top15 = df.nlargest(15, 'V_performance')
    for _, row in top15.iterrows():
        ax.annotate(
            row['PLAYER_NAME'].split()[-1],
            (row['PC1'], row['PC2']),
            fontsize=8,
            alpha=0.8
        )
    
    ax.axhline(0, color='gray', linestyle='--', alpha=0.3)
    ax.axvline(0, color='gray', linestyle='--', alpha=0.3)
    ax.set_xlabel('PC1 (Offensive Production)', fontsize=12)
    ax.set_ylabel('PC2 (Efficiency)', fontsize=12)
    ax.set_title('NBA 2023-24 Players: PC1 vs PC2', fontsize=14)
    plt.colorbar(scatter, label='V_performance')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'pca_scatter.png'), dpi=150)
    plt.close()
    
    print(f"\n✓ 可视化图表已保存到 {output_dir}/")


def main():
    """主函数"""
    
    print("""
    ╔════════════════════════════════════════════════════════════════════╗
    ║   NBA 2023-2024 赛季全联盟球员数据获取与PCA分析                    ║
    ║                                                                    ║
    ║   功能:                                                            ║
    ║   1. 获取所有NBA球员的赛季统计数据                                 ║
    ║   2. 包含TOTAL和AVG两种形式的所有变量                              ║
    ║   3. PCA主成分分析降维                                             ║
    ║   4. 综合评分 V_performance (0-100)                                ║
    ╚════════════════════════════════════════════════════════════════════╝
    """)
    
    output_dir = '.'
    
    # ========================================
    # 第一步: 获取数据
    # ========================================
    fetcher = NBAAllPlayersFetcher(season='2023-24')
    df_all, df_filtered = fetcher.run(
        output_dir=output_dir,
        min_games=10,      # 至少出场10场
        min_minutes=100    # 至少100分钟总上场时间
    )
    
    if df_filtered is None or df_filtered.empty:
        print("\n错误: 数据获取失败")
        return
    
    # ========================================
    # 第二步: PCA分析
    # ========================================
    print("\n" + "="*70)
    print("开始PCA分析...")
    print("="*70)
    
    analyzer = PlayerPCAAnalyzer(n_components=5)
    df_pca = analyzer.fit_transform(df_filtered)
    
    # 分类球员类型
    df_pca = analyzer.classify_player_type(df_pca)
    
    # 保存PCA结果
    pca_file = os.path.join(output_dir, 'nba_2023_24_all_players_pca.csv')
    
    # 选择输出列
    output_cols = [
        'PLAYER_ID', 'PLAYER_NAME', 'TEAM_ABBREVIATION', 'AGE', 'GP',
        'MIN_TOTAL', 'MIN_AVG', 'PTS_TOTAL', 'PTS_AVG',
        'AST_TOTAL', 'AST_AVG', 'REB_TOTAL', 'REB_AVG',
        'STL_TOTAL', 'STL_AVG', 'BLK_TOTAL', 'BLK_AVG',
        'FG_PCT', 'FG3_PCT', 'FT_PCT',
        'PLUS_MINUS_TOTAL', 'PLUS_MINUS_AVG',
        'PC1', 'PC2', 'PC3', 'PC4', 'PC5',
        'V_performance', 'Player_Type'
    ]
    output_cols = [c for c in output_cols if c in df_pca.columns]
    
    df_pca[output_cols].to_csv(pca_file, index=False, encoding='utf-8-sig')
    print(f"\n保存PCA结果: {pca_file}")
    
    # ========================================
    # 第三步: 生成可视化
    # ========================================
    try:
        generate_visualizations(df_pca, output_dir)
    except Exception as e:
        print(f"\n可视化生成失败: {e}")
    
    # ========================================
    # 最终摘要
    # ========================================
    print("\n" + "="*70)
    print("  分析完成!")
    print("="*70)
    
    print(f"\n📊 球员评分 Top 20:")
    display_cols = ['PLAYER_NAME', 'TEAM_ABBREVIATION', 'GP', 'PTS_AVG', 
                    'AST_AVG', 'REB_AVG', 'V_performance', 'Player_Type']
    display_cols = [c for c in display_cols if c in df_pca.columns]
    print(df_pca[display_cols].head(20).to_string(index=False))
    
    print(f"\n📁 生成的文件:")
    print(f"   1. nba_2023_24_all_players_raw.csv - 原始数据 ({len(df_all)} 球员)")
    print(f"   2. nba_2023_24_players_filtered.csv - 筛选后数据 ({len(df_filtered)} 球员)")
    print(f"   3. nba_2023_24_all_players_pca.csv - PCA评分结果")
    print(f"   4. player_score_distribution.png - 评分分布图")
    print(f"   5. top30_players.png - Top 30球员图")
    print(f"   6. pca_scatter.png - PCA散点图")
    
    # 载荷矩阵
    print(f"\n📈 PCA载荷矩阵:")
    print(analyzer.get_loadings().round(3).to_string())
    
    return df_pca


if __name__ == "__main__":
    result = main()
