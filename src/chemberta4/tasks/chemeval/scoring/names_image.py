"""ChemEval multimodal (image) split -- file_path -> metrics / paper abbreviation.

Sources
  * Metrics : official repo USTC-StarTeam/ChemEval, Multimodel/3_code_evaluate/
              (1Extract.py routes a file to an evaluator folder by its name; 2Evaluate.py runs
              classification / regression / sider / molecule_design_{S,F,I} / reagent_selection /
              jiping (LLM-rated "Before_rating")).
  * Abbrev. : ChemEval paper (ICLR 2026), Table 5 / Table 9 / Appendix A.
  * Verified: against lunasImageAnswer_multimodal__2_.jsonl (1240 rows, 54 files).

METRICS_USED lists the primary reported metric first, then extra metrics the official
scripts also compute. LLM_JUDGED_FILES are scored by an LLM judge (jiping.py):
  - "LLM Score"  = mean of 1-5 ratings / 5 * 100
  - "Accuracy" for 填空 / 识别 files (FBTask, MFR, CRER) = share of items the LLM judged correct.

Caveats
  1. 极性_20.json holds 40 rows: 20 polarity CLASSIFICATION rows (img_name PC_*, rows 240-259)
     and 20 polarity REGRESSION rows (img_name PR_*, rows 260-279). Use resolve_image_task().
  2. The HF file names differ from the original names the official router keys on (e.g. it
     looks for "图问答", "分子式识别", "2D分子图识别"), so the official 1Extract.py would not
     route these HF names; the mapping here follows the evaluator each task was designed for.
  3. The two SELFIES files (S2S, 40 rows) are not in the paper's Table 5/9 (1200 rows); the
     jsonl has 1240.
  4. '单步合成路径推荐_test_original.json' contains "original", which the official
     1Extract.py main loop skips.
"""

# file_path -> metrics evaluated (primary first); None = row-level, see IMAGE_ROW_OVERRIDES
IMAGE_FILE_METRICS = {
    '选择题_31.json': ['Accuracy'],
    '填空题_28.json': ['Accuracy'],
    '统计图问答_30.json': ['LLM Score'],
    '简答题-24.json': ['LLM Score'],
    '计算题_30.json': ['LLM Score'],
    '4.合成路径解析.json': ['F1'],
    'BBBP_20.json': ['Accuracy'],
    'ClinTox_20.json': ['Accuracy'],
    'HIV_20.json': ['Accuracy'],
    'SIDER_20.json': ['Accuracy'],
    '极性_20.json': None,
    'ESOL_20.json': ['NRMSE', 'RMSE', 'RAE', 'R2', 'Valid Output Ratio'],
    'HOMO_20.json': ['NRMSE', 'RMSE', 'RAE', 'R2', 'Valid Output Ratio'],
    'Lipo_20.json': ['NRMSE', 'RMSE', 'RAE', 'R2', 'Valid Output Ratio'],
    'LUMO_20.json': ['NRMSE', 'RMSE', 'RAE', 'R2', 'Valid Output Ratio'],
    '沸点_20.json': ['NRMSE', 'RMSE', 'RAE', 'R2', 'Valid Output Ratio'],
    '熔点_20.json': ['NRMSE', 'RMSE', 'RAE', 'R2', 'Valid Output Ratio'],
    '反应底物推荐_20.json': ['F1'],
    '单步合成路径推荐_test_original.json': ['LLM Score'],
    '多步合成路径推荐_20.json': ['LLM Score'],
    '合成难度评估_20.json': ['NRMSE', 'RMSE', 'RAE', 'R2', 'Valid Output Ratio'],
    '配体推荐_20.json': ['F1'],
    '试剂推荐_20.json': ['F1'],
    '溶剂推荐_20.json': ['F1'],
    '催化剂推荐_20.json': ['F1'],
    '反应温度推荐_20.json': ['NRMSE', 'RMSE', 'RAE', 'R2', 'Valid Output Ratio'],
    '反应时间推荐_20.json': ['NRMSE', 'RMSE', 'RAE', 'R2', 'Valid Output Ratio'],
    '反应产物预测_20.json': ['F1'],
    '产物产率预测_20.json': ['Accuracy'],
    '反应中间体推导_20.json': ['LLM Score'],
    '质谱图_25.jsonl': ['LLM Score'],
    '化学多模态图表解析_30.jsonl': ['LLM Score'],
    '状态图_25.jsonl': ['LLM Score'],
    '势能图_25.jsonl': ['LLM Score'],
    '红外光谱_20.jsonl': ['LLM Score'],
    '拉曼光谱_20.jsonl': ['LLM Score'],
    '紫外可见吸收光谱_20.jsonl': ['LLM Score'],
    'XRD图（衍射谱图）_20.jsonl': ['LLM Score'],
    '动力学行为图_20.jsonl': ['LLM Score'],
    '化学分子式_30.jsonl': ['Accuracy'],
    '化学反应_30.jsonl': ['Accuracy'],
    '2D分子识别_60.jsonl': ['Tanimoto', 'Valid Output Ratio'],
    'IUPAC转分子式_23.jsonl': ['L2', 'L1', 'Cosine'],
    'SMILES转分子式_23.jsonl': ['L2', 'L1', 'Cosine'],
    'IUPACE转SMILES_23.jsonl': ['Tanimoto', 'Valid Output Ratio'],
    'SMILES转IUPAC_23.jsonl': ['Exact Match', 'BLEU', 'Tanimoto', 'Edit Distance'],
    'SMILES转SELFIES_23.jsonl': ['Tanimoto', 'Valid Output Ratio'],
    'SELFIES转SMILES_23.jsonl': ['Tanimoto', 'Valid Output Ratio'],
    '1.基于红外光谱描述分子的物理化学性质.jsonl': ['LLM Score'],
    '2.基于拉曼光谱描述分子的物理化学性质.jsonl': ['LLM Score'],
    '3.基于紫外可见光谱描述分子的物理化学性质.jsonl': ['LLM Score'],
    '4.基于衍射谱图描述分子的物理化学性质.jsonl': ['LLM Score'],
    '5.基于质谱图描述分子的物理化学性质.jsonl': ['LLM Score'],
    '6.基于核磁图谱描述分子的物理化学性质.jsonl': ['LLM Score'],
}

# file_path -> paper abbreviation; None = row-level, see IMAGE_ROW_OVERRIDES
IMAGE_FILE_PAPER_ABBR = {
    '选择题_31.json': 'MCTask',
    '填空题_28.json': 'FBTask',
    '统计图问答_30.json': 'SCQA',
    '简答题-24.json': 'SATask',
    '计算题_30.json': 'CalcTask',
    '4.合成路径解析.json': 'PathA',
    'BBBP_20.json': 'MolPC',
    'ClinTox_20.json': 'MolPC',
    'HIV_20.json': 'MolPC',
    'SIDER_20.json': 'MolPC',
    '极性_20.json': None,
    'ESOL_20.json': 'MolPR',
    'HOMO_20.json': 'MolPR',
    'Lipo_20.json': 'MolPR',
    'LUMO_20.json': 'MolPR',
    '沸点_20.json': 'MolPR',
    '熔点_20.json': 'MolPR',
    '反应底物推荐_20.json': 'SubRec',
    '单步合成路径推荐_test_original.json': 'PathRec',
    '多步合成路径推荐_20.json': 'PathRec',
    '合成难度评估_20.json': 'SynDE',
    '配体推荐_20.json': 'LRec',
    '试剂推荐_20.json': 'RRec',
    '溶剂推荐_20.json': 'SolvRec',
    '催化剂推荐_20.json': 'CatRec',
    '反应温度推荐_20.json': 'TempRec',
    '反应时间推荐_20.json': 'TimeRec',
    '反应产物预测_20.json': 'PPred',
    '产物产率预测_20.json': 'YPred',
    '反应中间体推导_20.json': 'IMDer',
    '质谱图_25.jsonl': 'MSQA',
    '化学多模态图表解析_30.jsonl': 'STQA',
    '状态图_25.jsonl': 'RPDQA',
    '势能图_25.jsonl': 'TPESQA',
    '红外光谱_20.jsonl': 'IRSQA',
    '拉曼光谱_20.jsonl': 'RSQA',
    '紫外可见吸收光谱_20.jsonl': 'UVSQA',
    'XRD图（衍射谱图）_20.jsonl': 'DPQA',
    '动力学行为图_20.jsonl': 'KBCQA',
    '化学分子式_30.jsonl': 'MFR',
    '化学反应_30.jsonl': 'CRER',
    '2D分子识别_60.jsonl': '2DMolR',
    'IUPAC转分子式_23.jsonl': 'IUPAC2MF',
    'SMILES转分子式_23.jsonl': 'SMILES2MF',
    'IUPACE转SMILES_23.jsonl': 'IUPAC2SMILES',
    'SMILES转IUPAC_23.jsonl': 'SMILES2IUPAC',
    'SMILES转SELFIES_23.jsonl': 'S2S',
    'SELFIES转SMILES_23.jsonl': 'S2S',
    '1.基于红外光谱描述分子的物理化学性质.jsonl': 'IRS2PC',
    '2.基于拉曼光谱描述分子的物理化学性质.jsonl': 'RS2PC',
    '3.基于紫外可见光谱描述分子的物理化学性质.jsonl': 'UV2PC',
    '4.基于衍射谱图描述分子的物理化学性质.jsonl': 'DP2PC',
    '5.基于质谱图描述分子的物理化学性质.jsonl': 'MS2PC',
    '6.基于核磁图谱描述分子的物理化学性质.jsonl': 'NMR2PC',
}

# Files scored by an LLM judge
LLM_JUDGED_FILES = ['1.基于红外光谱描述分子的物理化学性质.jsonl',
 '2.基于拉曼光谱描述分子的物理化学性质.jsonl',
 '3.基于紫外可见光谱描述分子的物理化学性质.jsonl',
 '4.基于衍射谱图描述分子的物理化学性质.jsonl',
 '5.基于质谱图描述分子的物理化学性质.jsonl',
 '6.基于核磁图谱描述分子的物理化学性质.jsonl',
 'XRD图（衍射谱图）_20.jsonl',
 '动力学行为图_20.jsonl',
 '势能图_25.jsonl',
 '化学多模态图表解析_30.jsonl',
 '单步合成路径推荐_test_original.json',
 '反应中间体推导_20.json',
 '填空题_28.json',
 '多步合成路径推荐_20.json',
 '拉曼光谱_20.jsonl',
 '状态图_25.jsonl',
 '简答题-24.json',
 '紫外可见吸收光谱_20.jsonl',
 '红外光谱_20.jsonl',
 '统计图问答_30.json',
 '计算题_30.json',
 '质谱图_25.jsonl']

# Row-level split for the one file that mixes two tasks (rows measured on lunasImageAnswer_multimodal__2_.jsonl, 0-indexed)
IMAGE_ROW_OVERRIDES = {
    '极性_20.json': {
        'PC_': {'paper_abbr': 'MolPC', 'metrics': ['Accuracy'], 'rows': (240, 259)},   # polarity classification (Yes/No)
        'PR_': {'paper_abbr': 'MolPR', 'metrics': ['NRMSE', 'RMSE', 'RAE', 'R2', 'Valid Output Ratio'], 'rows': (260, 279)},   # polarity regression (ET30 value)
    },
}


# file_path -> (evaluator folder, judge template)
#
# The official multimodal pipeline sends EVERY raw answer through GPT-4o first
# (1_prompt_chem/2抽取答案/0-套prompt.py). For code-scored tasks the judge only *extracts* the
# answer (template_sm / template_F / template_fenlei / ...); for the rest it *scores* it.
# The parsed judge reply then goes through 3_code_evaluate/1Extract.py + 2Evaluate.py, where
# the evaluator folder decides the metric. The template choice follows the substring checks of
# 0-套prompt.py applied to the original file names; the folder follows 1Extract.py.
IMAGE_ROUTE = {
    '选择题_31.json': ('classification', 'template_choice'),
    '填空题_28.json': ('Before_rating', 'template_fillblank'),
    '统计图问答_30.json': ('Before_rating', 'template_score'),
    '简答题-24.json': ('Before_rating', 'template_score'),
    '计算题_30.json': ('Before_rating', 'template_calculate'),
    '4.合成路径解析.json': ('reagent_selection', 'template_hecheng'),
    'BBBP_20.json': ('classification', 'template_fenlei'),
    'ClinTox_20.json': ('classification', 'template_fenlei'),
    'HIV_20.json': ('classification', 'template_fenlei'),
    'SIDER_20.json': ('sider', 'template_SIDER'),
    '极性_20.json': None,   # PC_ rows -> classification, PR_ rows -> regression (see IMAGE_ROW_ROUTE)
    'ESOL_20.json': ('regression', 'template_huigui'),
    'HOMO_20.json': ('regression', 'template_huigui'),
    'Lipo_20.json': ('regression', 'template_huigui'),
    'LUMO_20.json': ('regression', 'template_huigui'),
    '沸点_20.json': ('regression', 'template_huigui'),
    '熔点_20.json': ('regression', 'template_huigui'),
    '反应底物推荐_20.json': ('reagent_selection', 'template_dw'),
    '单步合成路径推荐_test_original.json': ('Before_rating', 'template_danbulujing'),
    '多步合成路径推荐_20.json': ('Before_rating', 'template_duobulujing'),
    '合成难度评估_20.json': ('regression', 'template_huigui'),
    '配体推荐_20.json': ('reagent_selection', 'template_pt'),
    '试剂推荐_20.json': ('reagent_selection', 'template_sj'),
    '溶剂推荐_20.json': ('reagent_selection', 'template_rj'),
    '催化剂推荐_20.json': ('reagent_selection', 'template_chj'),
    '反应温度推荐_20.json': ('regression', 'template_huigui'),
    '反应时间推荐_20.json': ('regression', 'template_huigui'),
    '反应产物预测_20.json': ('reagent_selection', 'template_cw'),
    '产物产率预测_20.json': ('classification', 'template_fenlei'),
    '反应中间体推导_20.json': ('Before_rating', 'template_fanyingzhongjianti'),
    '质谱图_25.jsonl': ('Before_rating', 'template_score'),
    '化学多模态图表解析_30.jsonl': ('Before_rating', 'template_score'),
    '状态图_25.jsonl': ('Before_rating', 'template_score'),
    '势能图_25.jsonl': ('Before_rating', 'template_score'),
    '红外光谱_20.jsonl': ('Before_rating', 'template_score'),
    '拉曼光谱_20.jsonl': ('Before_rating', 'template_score'),
    '紫外可见吸收光谱_20.jsonl': ('Before_rating', 'template_score'),
    'XRD图（衍射谱图）_20.jsonl': ('Before_rating', 'template_score'),
    '动力学行为图_20.jsonl': ('Before_rating', 'template_score'),
    '化学分子式_30.jsonl': ('Before_rating', 'template_fzssb'),
    '化学反应_30.jsonl': ('Before_rating', 'template_fcssb'),
    '2D分子识别_60.jsonl': ('molecule_design_S', 'template_sm'),
    'IUPAC转分子式_23.jsonl': ('molecule_design_F', 'template_F'),
    'SMILES转分子式_23.jsonl': ('molecule_design_F', 'template_F'),
    'IUPACE转SMILES_23.jsonl': ('molecule_design_S', 'template_sm'),
    'SMILES转IUPAC_23.jsonl': ('molecule_design_I', 'template_I'),
    'SMILES转SELFIES_23.jsonl': ('molecule_design_S', 'template_se'),
    'SELFIES转SMILES_23.jsonl': ('molecule_design_S', 'template_sm'),
    '1.基于红外光谱描述分子的物理化学性质.jsonl': ('Before_rating', 'template_xingzhi'),
    '2.基于拉曼光谱描述分子的物理化学性质.jsonl': ('Before_rating', 'template_xingzhi'),
    '3.基于紫外可见光谱描述分子的物理化学性质.jsonl': ('Before_rating', 'template_xingzhi'),
    '4.基于衍射谱图描述分子的物理化学性质.jsonl': ('Before_rating', 'template_xingzhi'),
    '5.基于质谱图描述分子的物理化学性质.jsonl': ('Before_rating', 'template_xingzhi'),
    '6.基于核磁图谱描述分子的物理化学性质.jsonl': ('Before_rating', 'template_xingzhi'),
}

IMAGE_ROW_ROUTE = {
    '极性_20.json': {
        'PC_': ('classification', 'template_fenlei'),
        'PR_': ('regression', 'template_huigui'),
    },
}

# How 3_code_evaluate/jiping.py scores a Before_rating file
#   'fillblank'   : mean of the judge's 0-1 score            (FBTask "Accuracy")
#   'recognition' : share of rows the judge marked "正确"     (MFR / CRER "Accuracy")
#   'score'       : sum(1-5 score) / (5 * n)                 ("LLM Score")
JIPING_MODE = {
    '填空题_28.json': 'fillblank',
    '化学分子式_30.jsonl': 'recognition',
    '化学反应_30.jsonl': 'recognition',
}


def resolve_image_route(file_path, img_name=None):
    """Return (evaluator folder, judge template) for a multimodal row."""
    if file_path in IMAGE_ROW_ROUTE:
        for prefix, route in IMAGE_ROW_ROUTE[file_path].items():
            if (img_name or "").startswith(prefix):
                return route
        raise KeyError((file_path, img_name))
    return IMAGE_ROUTE[file_path]


def resolve_image_task(file_path, img_name=None):
    """Return (paper_abbr, metrics). Only 极性_20.json needs img_name (decided by its PC_/PR_ prefix)."""
    if file_path in IMAGE_ROW_OVERRIDES:
        if img_name is None:
            raise ValueError("img_name is required to resolve %r" % file_path)
        for prefix, v in IMAGE_ROW_OVERRIDES[file_path].items():
            if img_name.startswith(prefix):
                return v['paper_abbr'], v['metrics']
        raise KeyError((file_path, img_name))
    return IMAGE_FILE_PAPER_ABBR[file_path], IMAGE_FILE_METRICS[file_path]