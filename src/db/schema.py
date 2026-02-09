"""
Database Schema for Two-Phase PT vs IT Analysis

Phase 1: 低维全量扫描 (1273题 × 2模型)
- 行为层数据: gold, pred, probs, entropy
- 全层 logit lens 轨迹 (34层 × 标量)
- 全层/全头 DLA 标量 (34层 × 16头)
- 存储量级: ~几十 MB

Phase 2: 定点高维采集 (100题子集)
- 选中层的 residual stream
- 因果干预结果 (ablation, patching)
"""

PHASE1_SCHEMA = """
-- ============================================================
-- PHASE 1: 低维全量扫描
-- ============================================================

-- 元数据
CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT
);

-- 样本行为层数据 (必须)
CREATE TABLE IF NOT EXISTS samples (
    idx INTEGER PRIMARY KEY,
    question_hash TEXT,           -- 用于 PT/IT 配对
    gold TEXT,                    -- 正确答案 A/B/C/D
    pred TEXT,                    -- 预测答案 (generation-based)
    is_correct INTEGER,           -- 0/1
    p_gold REAL,                  -- P(正确答案) from generated Final Answer token
    p_pred REAL,                  -- P(预测答案) from generated Final Answer token
    margin REAL,                  -- p_pred - p_runner_up (if available)
    entropy REAL,                 -- 选项概率分布熵 (if available)
    -- scoring-only baseline (no generation)
    score_pred TEXT,              -- 评分式预测答案
    score_p_gold REAL,            -- 评分式 P(正确答案)
    score_p_pred REAL,            -- 评分式 P(预测答案)
    score_margin REAL,            -- 评分式 margin
    score_entropy REAL,           -- 评分式 entropy
    response_text TEXT,           -- 可选: 截断的响应
    prompt_len INTEGER,
    response_len INTEGER
);

-- 全层 Logit Lens 轨迹 (每层一个标量)
CREATE TABLE IF NOT EXISTS logit_lens_trajectory (
    sample_idx INTEGER,
    layer INTEGER,
    logit_gold REAL,              -- logit(gold) at last token
    logit_pred REAL,              -- logit(pred)
    margin REAL,                  -- logit_pred - logit_runner_up
    p_gold REAL,                  -- softmax prob of gold
    rank_gold INTEGER,            -- rank of gold in vocab
    top1_token TEXT,              -- argmax token
    top1_prob REAL,
    PRIMARY KEY (sample_idx, layer)
);

-- Direct Logit Attribution (每层每头一个标量)
CREATE TABLE IF NOT EXISTS dla_head_scores (
    sample_idx INTEGER,
    layer INTEGER,
    head INTEGER,
    dla_gold REAL,                -- head 对 gold logit 的贡献
    dla_pred REAL,                -- head 对 pred logit 的贡献
    dla_margin REAL,              -- dla_pred - dla_runner_up
    PRIMARY KEY (sample_idx, layer, head)
);

-- MLP DLA (每层)
CREATE TABLE IF NOT EXISTS dla_mlp_scores (
    sample_idx INTEGER,
    layer INTEGER,
    dla_gold REAL,
    dla_pred REAL,
    dla_margin REAL,
    PRIMARY KEY (sample_idx, layer)
);

-- 选项概率 (用于 calibration 分析)
CREATE TABLE IF NOT EXISTS option_probs (
    sample_idx INTEGER PRIMARY KEY,
    p_A REAL,
    p_B REAL,
    p_C REAL,
    p_D REAL
);

-- 索引
CREATE INDEX IF NOT EXISTS idx_samples_correct ON samples(is_correct);
CREATE INDEX IF NOT EXISTS idx_samples_margin ON samples(margin);
CREATE INDEX IF NOT EXISTS idx_logit_lens_layer ON logit_lens_trajectory(layer);
CREATE INDEX IF NOT EXISTS idx_dla_head_layer ON dla_head_scores(layer, head);
"""

PHASE2_SCHEMA = """
-- ============================================================
-- PHASE 2: 定点高维采集 + 因果验证
-- ============================================================

-- 样本选择记录
CREATE TABLE IF NOT EXISTS selected_samples (
    sample_idx INTEGER PRIMARY KEY,
    category TEXT,                -- 'HCE', 'high_conf_correct', 'boundary'
    p_pred REAL,
    is_correct INTEGER,
    selection_reason TEXT
);

-- 因果干预结果 (核心)
CREATE TABLE IF NOT EXISTS interventions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_idx INTEGER,
    intervention_type TEXT,       -- 'zero_ablate', 'patch_pt_to_it', 'patch_it_to_pt'
    target_type TEXT,             -- 'head', 'mlp', 'resid'
    layer INTEGER,
    head INTEGER,                 -- NULL if MLP
    
    -- 效应指标
    baseline_p_gold REAL,
    post_p_gold REAL,
    delta_p_gold REAL,
    
    baseline_p_pred REAL,
    post_p_pred REAL,
    delta_p_pred REAL,
    
    flipped INTEGER,              -- 预测是否翻转 0/1
    flip_direction TEXT,          -- 'correct_to_wrong', 'wrong_to_correct', NULL
    
    UNIQUE(sample_idx, intervention_type, target_type, layer, head)
);

-- 高维激活存储 (仅选中层/头)
CREATE TABLE IF NOT EXISTS activations (
    sample_idx INTEGER,
    layer INTEGER,
    component TEXT,               -- 'resid_pre', 'resid_post', 'mlp_out', 'attn_out'
    data BLOB,                    -- 压缩的 numpy array
    shape TEXT,                   -- JSON
    PRIMARY KEY (sample_idx, layer, component)
);

-- Attention patterns (仅选中层)
CREATE TABLE IF NOT EXISTS attention_patterns (
    sample_idx INTEGER,
    layer INTEGER,
    data BLOB,                    -- 压缩 [heads, seq, seq]
    shape TEXT,
    PRIMARY KEY (sample_idx, layer)
);

-- Circuit 候选
CREATE TABLE IF NOT EXISTS circuit_candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    layer INTEGER,
    head INTEGER,                 -- NULL if MLP
    component_type TEXT,          -- 'head', 'mlp'
    role TEXT,                    -- 'writer', 'suppressor', 'booster'
    
    -- 选择依据
    mean_dla_diff REAL,           -- |DLA_IT - DLA_PT| 在 HCE 子集的均值
    correlation_hce REAL,         -- DLA 与 HCE 的相关性
    rank INTEGER,
    
    -- 因果验证结果
    causal_effect_mean REAL,
    causal_effect_std REAL,
    flip_rate REAL
);

-- 索引
CREATE INDEX IF NOT EXISTS idx_interventions_sample ON interventions(sample_idx);
CREATE INDEX IF NOT EXISTS idx_interventions_layer ON interventions(layer, head);
CREATE INDEX IF NOT EXISTS idx_selected_category ON selected_samples(category);
"""


def get_phase1_schema():
    return PHASE1_SCHEMA


def get_phase2_schema():
    return PHASE2_SCHEMA
