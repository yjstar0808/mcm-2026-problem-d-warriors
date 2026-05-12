"""
生成Word文档：系统架构说明和模块梳理
"""

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from datetime import datetime


def create_documentation():
    """创建完整的Word文档"""
    
    doc = Document()
    
    # 设置默认字体
    style = doc.styles['Normal']
    style.font.name = 'Arial'
    style.font.size = Pt(11)
    
    # 标题
    title = doc.add_heading('Task 2B: 伤病应对决策模型', 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    subtitle = doc.add_paragraph('基于PPO强化学习的交易成本优化系统')
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.runs[0].font.size = Pt(14)
    subtitle.runs[0].font.italic = True
    
    # 元信息
    info = doc.add_paragraph(f'生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    info.runs[0].font.size = Pt(10)
    info.runs[0].font.color.rgb = RGBColor(128, 128, 128)
    
    doc.add_page_break()
    
    # ========== 第一部分：系统概述 ==========
    doc.add_heading('一、系统概述', 1)
    
    doc.add_heading('1.1 研究问题', 2)
    p = doc.add_paragraph(
        '本系统解决ICM Problem D中的伤病应对问题：当关键球员（Stephen Curry）在赛季中期受伤时，'
        '球队管理层如何在预算约束下，通过交易引进替代球员，最大化球队的综合价值Q。'
    )
    
    doc.add_heading('1.2 核心创新', 2)
    innovations = [
        '动态Win_Rate建模：通过Team Performance预测胜率变化',
        'PPO强化学习：优化连续的交易成本决策空间',
        '统一Q函数框架：平衡短期利润与长期价值',
        '完整的伤病影响分析：从球员→团队表现→胜率→估值的因果链'
    ]
    for item in innovations:
        doc.add_paragraph(item, style='List Bullet')
    
    doc.add_heading('1.3 关键参数', 2)
    params_table = doc.add_table(rows=9, cols=3)
    params_table.style = 'Light Grid Accent 1'
    
    # 表头
    hdr_cells = params_table.rows[0].cells
    hdr_cells[0].text = '参数'
    hdr_cells[1].text = '符号/值'
    hdr_cells[2].text = '说明'
    
    # 数据
    params_data = [
        ('伤病节点', 'G = 41', '赛季半程'),
        ('伤前胜率', 'WR_before = 0.585', '控制变量'),
        ('受伤球员', 'Stephen Curry', 'V_performance = 48.87'),
        ('最大交易成本', 'max_cost = $30M', '预算约束'),
        ('利润权重', 'α = 0.5', 'Q函数参数'),
        ('估值权重', 'β = 0.5', 'α + β = 1'),
        ('Win Rate截距', 'β₀ = 0.30', '回归参数'),
        ('Win Rate斜率', 'β₁ = 0.006', 'Team Perf系数')
    ]
    
    for i, (param, value, desc) in enumerate(params_data, start=1):
        row_cells = params_table.rows[i].cells
        row_cells[0].text = param
        row_cells[1].text = value
        row_cells[2].text = desc
    
    doc.add_page_break()
    
    # ========== 第二部分：系统架构 ==========
    doc.add_heading('二、系统架构', 1)
    
    doc.add_heading('2.1 模块组成', 2)
    p = doc.add_paragraph('系统采用模块化设计，包含5个核心模块：')
    
    modules = [
        ('数据加载模块', 'data/data_loader.py', '加载球员、薪资、财务数据'),
        ('Team Performance模型', 'models/team_performance.py', '计算球队整体表现'),
        ('Win Rate预测模型', 'models/win_rate.py', '基于Team Perf预测胜率'),
        ('Q函数计算器', 'models/q_function.py', '计算球队综合价值目标函数'),
        ('PPO强化学习智能体', 'agents/ppo_agent.py', '优化交易决策')
    ]
    
    for name, path, desc in modules:
        p = doc.add_paragraph()
        p.add_run(f'{name} ').bold = True
        p.add_run(f'({path})\n')
        p.add_run(desc).italic = True
    
    doc.add_heading('2.2 数据流向', 2)
    doc.add_paragraph('系统的数据处理流程如下：')
    
    flow_steps = [
        '原始数据 → 数据加载器 → 球员阵容 + 权重',
        '球员阵容 → Team Performance模型 → 伤前/伤后表现',
        'Team Performance → Win Rate模型 → 赛季胜率预测',
        '胜率 + 成本 → Q函数 → 综合价值评分',
        'Q函数 → PPO智能体 → 最优交易成本'
    ]
    
    for i, step in enumerate(flow_steps, start=1):
        p = doc.add_paragraph()
        p.add_run(f'步骤{i}: ').bold = True
        p.add_run(step)
    
    doc.add_heading('2.3 目录结构', 2)
    
    structure_code = """injury_task_model/
├── data/
│   └── data_loader.py          # 数据加载模块
├── models/
│   ├── team_performance.py     # Team Performance模型
│   ├── win_rate.py              # Win Rate预测模型
│   └── q_function.py            # Q函数计算器
├── agents/
│   ├── ppo_agent.py             # PPO智能体
│   └── trade_environment.py     # 交易决策环境
├── utils/
│   └── visualization.py         # 可视化工具
├── results/                     # 输出结果
│   ├── summary_table.csv
│   ├── results.json
│   └── *.png (图表)
└── main.py                      # 主程序"""
    
    p = doc.add_paragraph(structure_code)
    p.style = 'Normal'
    run = p.runs[0]
    run.font.name = 'Courier New'
    run.font.size = Pt(9)
    
    doc.add_page_break()
    
    # ========== 第三部分：核心模型详解 ==========
    doc.add_heading('三、核心模型详解', 1)
    
    doc.add_heading('3.1 Team Performance模型', 2)
    doc.add_paragraph('计算公式：')
    formula = doc.add_paragraph('Team_Performance = Σᵢ wᵢ × Vᵢ × (Minsᵢ / 240)')
    formula.runs[0].font.name = 'Cambria Math'
    formula.runs[0].font.size = Pt(12)
    
    doc.add_paragraph('参数说明：')
    params = [
        'wᵢ: 球员权重 (核心1.5/首发1.0/轮换0.7/替补0.4)',
        'Vᵢ: 球员V_performance评分 (PCA综合评分)',
        'Minsᵢ: 球员场均上场时间',
        '240: 单场比赛总时间 (48分钟 × 5人)'
    ]
    for param in params:
        doc.add_paragraph(param, style='List Bullet')
    
    doc.add_paragraph('\n关键功能：')
    functions = [
        'calculate_team_performance(): 计算球队整体表现',
        'redistribute_minutes(): 重新分配受伤球员的上场时间',
        'analyze_injury_impact(): 分析伤病对Team Perf的影响',
        'simulate_trade_impact(): 模拟交易引进新球员的效果'
    ]
    for func in functions:
        p = doc.add_paragraph()
        p.add_run(func.split('(')[0]).font.name = 'Courier New'
        p.add_run(func.split('(')[1] if '(' in func else '')
    
    doc.add_heading('3.2 Win Rate预测模型', 2)
    doc.add_paragraph('预测公式：')
    formula = doc.add_paragraph('Win_Rate = β₀ + β₁ × Team_Performance')
    formula.runs[0].font.name = 'Cambria Math'
    formula.runs[0].font.size = Pt(12)
    
    doc.add_paragraph('赛季胜率加权：')
    formula2 = doc.add_paragraph('Win_Rate_season = (G × WR_before + (82-G) × WR_remaining) / 82')
    formula2.runs[0].font.name = 'Cambria Math'
    formula2.runs[0].font.size = Pt(11)
    
    doc.add_paragraph('\n简化假设：')
    doc.add_paragraph('β₀ = 0.30 (基准截距)', style='List Bullet')
    doc.add_paragraph('β₁ = 0.006 (Team Performance系数)', style='List Bullet')
    
    doc.add_heading('3.3 Q函数计算器', 2)
    doc.add_paragraph('目标函数：')
    formula = doc.add_paragraph('Q = α × Net_Profit + β × Team_Value')
    formula.runs[0].font.name = 'Cambria Math'
    formula.runs[0].font.size = Pt(12)
    
    doc.add_paragraph('子模型：')
    sub_models = [
        'Net_Profit = Revenue - Cost - ΔCost - Luxury_Tax',
        'Team_Value = f(Win_Rate, Revenue, Market, Brand)',
        'Luxury_Tax = 累进税率 (1.5x - 4.75x)'
    ]
    for model in sub_models:
        doc.add_paragraph(model, style='List Bullet')
    
    doc.add_heading('3.4 PPO强化学习智能体', 2)
    
    doc.add_paragraph('状态空间 (State):')
    states = [
        's₁: win_rate_before (伤前胜率)',
        's₂: team_perf_after (伤后Team Performance)',
        's₃: current_salary (当前薪资)',
        's₄: games_before_injury (伤病节点)'
    ]
    for state in states:
        doc.add_paragraph(state, style='List Bullet')
    
    doc.add_paragraph('\n动作空间 (Action):')
    doc.add_paragraph('ΔCost ∈ [0, $30M] (连续)', style='List Bullet')
    
    doc.add_paragraph('\n奖励函数 (Reward):')
    doc.add_paragraph('Reward = Q(Win_Rate_with_trade, ΔCost)', style='List Bullet')
    
    doc.add_paragraph('\n网络结构：')
    networks = [
        'Policy Network: State(4) → Hidden(64) → Hidden(64) → (Mean, Log_Std)',
        'Value Network: State(4) → Hidden(64) → Hidden(64) → Value(1)'
    ]
    for net in networks:
        p = doc.add_paragraph()
        run = p.add_run(net)
        run.font.name = 'Courier New'
        run.font.size = Pt(9)
    
    doc.add_page_break()
    
    # ========== 第四部分：使用方法 ==========
    doc.add_heading('四、使用方法', 1)
    
    doc.add_heading('4.1 快速开始', 2)
    
    step1 = doc.add_paragraph()
    step1.add_run('步骤1: 安装依赖\n').bold = True
    code1 = """pip install numpy pandas matplotlib seaborn python-docx openpyxl"""
    p = doc.add_paragraph(code1)
    p.style = 'Normal'
    p.runs[0].font.name = 'Courier New'
    p.runs[0].font.size = Pt(9)
    
    step2 = doc.add_paragraph()
    step2.add_run('步骤2: 运行主程序\n').bold = True
    code2 = """cd /home/claude/injury_task_model
python main.py"""
    p = doc.add_paragraph(code2)
    p.style = 'Normal'
    p.runs[0].font.name = 'Courier New'
    p.runs[0].font.size = Pt(9)
    
    step3 = doc.add_paragraph()
    step3.add_run('步骤3: 查看结果\n').bold = True
    doc.add_paragraph('结果保存在 results/ 目录：')
    results = [
        'summary_table.csv: 结果摘要表',
        'results.json: 详细JSON数据',
        '*.png: 可视化图表'
    ]
    for result in results:
        doc.add_paragraph(result, style='List Bullet')
    
    doc.add_heading('4.2 自定义参数', 2)
    
    custom_code = """from main import InjuryAnalysisPipeline
from data.data_loader import GoldenStateDataLoader

# 加载数据
loader = GoldenStateDataLoader(...)

# 创建分析流程（自定义参数）
pipeline = InjuryAnalysisPipeline(
    data_loader=loader,
    injured_player_name='Stephen Curry',
    games_before_injury=41,
    win_rate_before=0.585,
    alpha=0.5,  # 利润权重
    beta=0.5,   # 估值权重
    max_cost=30.0
)

# 运行分析
results = pipeline.run_full_analysis(
    train_ppo=True,
    n_episodes=200
)"""
    
    p = doc.add_paragraph(custom_code)
    p.style = 'Normal'
    p.runs[0].font.name = 'Courier New'
    p.runs[0].font.size = Pt(8)
    
    doc.add_page_break()
    
    # ========== 第五部分：分析结果 ==========
    doc.add_heading('五、Curry伤病分析结果', 1)
    
    doc.add_heading('5.1 关键发现', 2)
    findings = [
        'Curry缺阵导致Team Performance下降13.71%（43.73 → 37.74）',
        '预计损失约2.4场胜利（48.0胜 → 45.6胜）',
        '不交易时全赛季胜率降至0.556（基准0.585）',
        '网格搜索显示：在当前参数下，最优策略是不交易',
        '敏感性分析：当α=0.3（重视长期价值）时，最优交易成本为$14.69M'
    ]
    
    for finding in findings:
        doc.add_paragraph(finding, style='List Bullet')
    
    doc.add_heading('5.2 决策建议', 2)
    
    recommendations = [
        ('短期利润导向 (α=0.7)', '不交易，节省成本'),
        ('平衡型 (α=0.5)', '不交易，损失可控'),
        ('长期价值导向 (α=0.3)', '交易$14.69M，引进V=78的球员')
    ]
    
    for scenario, action in recommendations:
        p = doc.add_paragraph()
        p.add_run(scenario).bold = True
        p.add_run(f': {action}')
    
    doc.add_heading('5.3 模型局限与扩展', 2)
    
    doc.add_paragraph('局限性：')
    limitations = [
        'Team Performance到Win_Rate的转换关系需要更多历史数据校准',
        '未考虑球员化学反应和战术适配',
        '交易市场的即时可用性假设过于简化',
        'PPO网络由于缺乏自动微分库，使用简化的数值梯度'
    ]
    for lim in limitations:
        doc.add_paragraph(lim, style='List Bullet')
    
    doc.add_paragraph('\n扩展方向：')
    extensions = [
        '引入更精细的比赛模拟（考虑对手强度、主客场等）',
        '考虑伤病球员恢复的概率',
        '多期动态规划，考虑季后赛资格的影响',
        '使用PyTorch实现完整的PPO（需要网络支持）'
    ]
    for ext in extensions:
        doc.add_paragraph(ext, style='List Bullet')
    
    doc.add_page_break()
    
    # ========== 第六部分：技术细节 ==========
    doc.add_heading('六、技术细节', 1)
    
    doc.add_heading('6.1 数据来源', 2)
    data_sources = [
        ('球员PCA评分', 'nba_2023_24_all_players_pca.csv', '466名球员'),
        ('球员薪资', 'espn_nba_salaries_2023_24.csv', '包含所有NBA球队'),
        ('Forbes财务数据', 'gsw_forbes_2016_2025_with_costs__1_.xlsx', '2016-2025年勇士队')
    ]
    
    for name, file, desc in data_sources:
        p = doc.add_paragraph()
        p.add_run(f'{name}: ').bold = True
        p.add_run(f'{file} ({desc})')
    
    doc.add_heading('6.2 计算复杂度', 2)
    
    complexity_table = doc.add_table(rows=5, cols=3)
    complexity_table.style = 'Light Grid Accent 1'
    
    hdr_cells = complexity_table.rows[0].cells
    hdr_cells[0].text = '模块'
    hdr_cells[1].text = '时间复杂度'
    hdr_cells[2].text = '说明'
    
    complexity_data = [
        ('Team Performance', 'O(n)', 'n=球员数量'),
        ('Win Rate预测', 'O(1)', '线性回归'),
        ('Q函数计算', 'O(1)', '直接计算'),
        ('网格搜索', 'O(m)', 'm=采样点数')
    ]
    
    for i, (module, complexity, note) in enumerate(complexity_data, start=1):
        row_cells = complexity_table.rows[i].cells
        row_cells[0].text = module
        row_cells[1].text = complexity
        row_cells[2].text = note
    
    doc.add_heading('6.3 PPO算法参数', 2)
    
    ppo_params = [
        ('gamma (γ)', '0.99', '折扣因子'),
        ('clip_epsilon (ε)', '0.2', 'PPO裁剪参数'),
        ('policy_lr', '0.001', '策略网络学习率'),
        ('value_lr', '0.003', '价值网络学习率'),
        ('hidden_sizes', '[64, 64]', '隐藏层维度')
    ]
    
    for param, value, desc in ppo_params:
        p = doc.add_paragraph()
        run1 = p.add_run(param)
        run1.font.name = 'Courier New'
        p.add_run(f' = {value} ({desc})')
    
    doc.add_page_break()
    
    # ========== 附录 ==========
    doc.add_heading('附录：关键代码片段', 1)
    
    doc.add_heading('A.1 Team Performance计算', 2)
    code_team_perf = """def calculate_team_performance(self, roster, weights):
    team_perf = 0.0
    for player in roster:
        name = player['name']
        v = player['v_performance']
        mins = player['minutes_avg']
        w = weights.get(name, 0.4)
        
        contribution = w * v * (mins / 240.0)
        team_perf += contribution
    
    return team_perf"""
    
    p = doc.add_paragraph(code_team_perf)
    p.runs[0].font.name = 'Courier New'
    p.runs[0].font.size = Pt(8)
    
    doc.add_heading('A.2 Win Rate预测', 2)
    code_win_rate = """def predict_season_win_rate(self, games_before, win_rate_before, 
                            team_perf_after, total_games=82):
    games_remaining = total_games - games_before
    win_rate_remaining = 0.30 + 0.006 * team_perf_after
    
    win_rate_season = (
        games_before * win_rate_before +
        games_remaining * win_rate_remaining
    ) / total_games
    
    return win_rate_season"""
    
    p = doc.add_paragraph(code_win_rate)
    p.runs[0].font.name = 'Courier New'
    p.runs[0].font.size = Pt(8)
    
    doc.add_heading('A.3 Q函数计算', 2)
    code_q = """def calculate_q_value(self, net_profit, team_value):
    return self.alpha * net_profit + self.beta * team_value"""
    
    p = doc.add_paragraph(code_q)
    p.runs[0].font.name = 'Courier New'
    p.runs[0].font.size = Pt(8)
    
    # 页脚
    doc.add_page_break()
    footer = doc.add_paragraph()
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run('--- 文档结束 ---')
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(128, 128, 128)
    
    # 保存文档
    output_path = '/mnt/user-data/outputs/Task2B_系统架构说明文档.docx'
    doc.save(output_path)
    
    print(f"✓ Word文档已生成: {output_path}")
    return output_path


if __name__ == "__main__":
    create_documentation()
