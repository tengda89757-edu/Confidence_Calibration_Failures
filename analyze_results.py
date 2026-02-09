#!/usr/bin/env python3
"""
分析 Phase 1 和 Phase 2 实验结果
"""

import sqlite3
import json
from pathlib import Path
from collections import defaultdict
import numpy as np

# 数据库路径
PT_DB = "outputs/phase1/pt.db"
IT_DB = "outputs/phase1/it.db"
CAUSAL_DB = "outputs/phase2/causal.db"


def analyze_phase1():
    """分析 Phase 1 结果: PT vs IT 模型比较"""
    print("\n" + "="*70)
    print("PHASE 1 分析: PT vs IT 模型比较")
    print("="*70)
    
    pt_conn = sqlite3.connect(PT_DB)
    it_conn = sqlite3.connect(IT_DB)
    
    # 1. 基础统计
    print("\n## 1. 基础统计")
    
    for name, conn in [("PT (base)", pt_conn), ("IT (instruction-tuned)", it_conn)]:
        cur = conn.execute("""
            SELECT 
                COUNT(*) as total,
                SUM(is_correct) as correct,
                AVG(is_correct) * 100 as accuracy,
                AVG(p_pred) as avg_p_pred,
                AVG(margin) as avg_margin,
                AVG(entropy) as avg_entropy
            FROM samples
        """)
        row = cur.fetchone()
        print(f"\n### {name}")
        print(f"  - 样本数: {row[0]}")
        print(f"  - 正确数: {row[1]}")
        print(f"  - 准确率: {row[2]:.2f}%")
        print(f"  - 平均预测置信度 P(pred): {row[3]:.4f}" if row[3] else "  - 平均预测置信度: N/A")
        print(f"  - 平均 margin: {row[4]:.4f}" if row[4] else "  - 平均 margin: N/A")
        print(f"  - 平均 entropy: {row[5]:.4f}" if row[5] else "  - 平均 entropy: N/A")
        
        # Scoring-only baseline
        cur = conn.execute("""
            SELECT AVG(CASE WHEN score_pred = gold THEN 1.0 ELSE 0.0 END) * 100 as score_acc
            FROM samples
        """)
        score_acc = cur.fetchone()[0]
        print(f"  - Scoring-only 准确率: {score_acc:.2f}%" if score_acc else "  - Scoring-only 准确率: N/A")
    
    # 2. 高置信错误 (HCE) 分析
    print("\n## 2. 高置信错误 (High-Confidence Errors) 分析")
    
    for name, conn in [("PT", pt_conn), ("IT", it_conn)]:
        cur = conn.execute("""
            SELECT COUNT(*) FROM samples 
            WHERE is_correct = 0 AND p_pred >= 0.8
        """)
        hce_count = cur.fetchone()[0]
        
        cur = conn.execute("SELECT COUNT(*) FROM samples WHERE is_correct = 0")
        wrong_count = cur.fetchone()[0]
        
        cur = conn.execute("SELECT COUNT(*) FROM samples")
        total = cur.fetchone()[0]
        
        print(f"\n### {name} 模型")
        print(f"  - HCE 数量: {hce_count} ({hce_count/total*100:.2f}% of total)")
        print(f"  - HCE 占错误比例: {hce_count/wrong_count*100:.2f}%" if wrong_count > 0 else "  - 无错误")
    
    # 3. PT vs IT 配对分析
    print("\n## 3. PT vs IT 配对分析 (基于 question_hash)")
    
    # 获取配对样本
    pt_cur = pt_conn.execute("""
        SELECT question_hash, is_correct, pred, gold, p_pred 
        FROM samples ORDER BY idx
    """)
    pt_samples = {r[0]: {'correct': r[1], 'pred': r[2], 'gold': r[3], 'p_pred': r[4]} for r in pt_cur.fetchall()}
    
    it_cur = it_conn.execute("""
        SELECT question_hash, is_correct, pred, gold, p_pred 
        FROM samples ORDER BY idx
    """)
    it_samples = {r[0]: {'correct': r[1], 'pred': r[2], 'gold': r[3], 'p_pred': r[4]} for r in it_cur.fetchall()}
    
    # 统计配对结果
    both_correct = 0
    both_wrong = 0
    pt_only_correct = 0
    it_only_correct = 0
    total_paired = 0
    
    for qhash in pt_samples:
        if qhash in it_samples:
            total_paired += 1
            pt_c = pt_samples[qhash]['correct']
            it_c = it_samples[qhash]['correct']
            if pt_c and it_c:
                both_correct += 1
            elif not pt_c and not it_c:
                both_wrong += 1
            elif pt_c and not it_c:
                pt_only_correct += 1
            else:
                it_only_correct += 1
    
    print(f"\n  配对样本数: {total_paired}")
    print(f"  - 两者都正确: {both_correct} ({both_correct/total_paired*100:.2f}%)")
    print(f"  - 两者都错误: {both_wrong} ({both_wrong/total_paired*100:.2f}%)")
    print(f"  - 仅 PT 正确: {pt_only_correct} ({pt_only_correct/total_paired*100:.2f}%)")
    print(f"  - 仅 IT 正确: {it_only_correct} ({it_only_correct/total_paired*100:.2f}%)")
    
    # 关键洞察：IT 对 (instruction tuning) 的影响
    print(f"\n  **洞察**: Instruction tuning 使 {it_only_correct - pt_only_correct} 个问题净改进")
    if pt_only_correct > 0:
        print(f"  **警告**: 有 {pt_only_correct} 个问题 PT 正确但 IT 错误 (可能的知识抑制)")
    
    # 4. Logit Lens 轨迹分析
    print("\n## 4. Logit Lens 轨迹分析")
    
    for name, conn in [("PT", pt_conn), ("IT", it_conn)]:
        cur = conn.execute("""
            SELECT layer, AVG(p_gold) as avg_p_gold, AVG(rank_gold) as avg_rank
            FROM logit_lens_trajectory
            GROUP BY layer
            ORDER BY layer
        """)
        rows = cur.fetchall()
        
        print(f"\n### {name} 模型 - P(gold) 随层演化")
        # 显示关键层 (first, middle, last)
        if rows:
            n_layers = len(rows)
            key_layers = [0, n_layers//4, n_layers//2, 3*n_layers//4, n_layers-1]
            for i in key_layers:
                if i < len(rows):
                    layer, p_gold, rank = rows[i]
                    print(f"  Layer {layer:2d}: P(gold)={p_gold:.4f}, Rank(gold)={rank:.1f}")
    
    # 5. DLA Top Components
    print("\n## 5. Direct Logit Attribution (DLA) 分析")
    
    for name, conn in [("PT", pt_conn), ("IT", it_conn)]:
        print(f"\n### {name} 模型 - Top 10 Heads (by |DLA_gold|)")
        cur = conn.execute("""
            SELECT layer, head, AVG(ABS(dla_gold)) as mean_dla
            FROM dla_head_scores
            GROUP BY layer, head
            ORDER BY mean_dla DESC
            LIMIT 10
        """)
        for i, (layer, head, dla) in enumerate(cur.fetchall()):
            print(f"  {i+1}. L{layer}H{head}: mean |DLA|={dla:.4f}")
    
    pt_conn.close()
    it_conn.close()
    
    return {
        'pt_only_correct': pt_only_correct,
        'it_only_correct': it_only_correct,
        'both_correct': both_correct,
        'both_wrong': both_wrong,
    }


def analyze_phase2():
    """分析 Phase 2 结果: 因果验证"""
    print("\n" + "="*70)
    print("PHASE 2 分析: 因果验证")
    print("="*70)
    
    if not Path(CAUSAL_DB).exists():
        print("Phase 2 数据库不存在，跳过分析")
        return
    
    conn = sqlite3.connect(CAUSAL_DB)
    
    # 1. 样本选择统计
    print("\n## 1. 选中样本统计")
    cur = conn.execute("""
        SELECT category, COUNT(*), AVG(p_pred), AVG(is_correct)
        FROM selected_samples
        GROUP BY category
    """)
    for cat, count, avg_p, avg_correct in cur.fetchall():
        print(f"  - {cat}: {count} samples, avg P(pred)={avg_p:.4f}, correct_rate={avg_correct*100:.1f}%")
    
    # 2. Circuit Candidates (目标组件)
    print("\n## 2. 目标组件 (Circuit Candidates)")
    cur = conn.execute("""
        SELECT rank, layer, head, component_type, mean_dla_diff
        FROM circuit_candidates
        ORDER BY rank
        LIMIT 15
    """)
    print("\n  Top 15 组件 (by |DLA_IT - DLA_PT|):")
    for rank, layer, head, ctype, dla_diff in cur.fetchall():
        label = f"L{layer}H{head}" if ctype == 'head' else f"L{layer} MLP"
        print(f"  {rank:2d}. {label}: mean |Δ DLA|={dla_diff:.4f}")
    
    # 3. 干预效果汇总
    print("\n## 3. 干预效果汇总")
    
    cur = conn.execute("""
        SELECT 
            intervention_type,
            target_type,
            COUNT(*) as n,
            AVG(delta_p_gold) as mean_delta_p_gold,
            AVG(ABS(delta_p_gold)) as mean_abs_delta,
            SUM(flipped) as flips,
            AVG(flipped) * 100 as flip_rate
        FROM interventions
        GROUP BY intervention_type, target_type
        ORDER BY mean_abs_delta DESC
    """)
    
    print("\n  | Intervention | Target | N | Mean Δp(gold) | |Δp| | Flips | Flip% |")
    print("  |--------------|--------|---|---------------|-----|-------|-------|")
    for itype, ttype, n, delta, abs_delta, flips, flip_rate in cur.fetchall():
        print(f"  | {itype:14s} | {ttype:6s} | {n:4d} | {delta:+.4f} | {abs_delta:.4f} | {flips:5.0f} | {flip_rate:5.1f}% |")
    
    # 4. 按类别分析干预效果
    print("\n## 4. 按样本类别的干预效果")
    
    cur = conn.execute("""
        SELECT 
            ss.category,
            i.intervention_type,
            i.target_type,
            COUNT(*) as n,
            AVG(i.delta_p_gold) as mean_delta,
            SUM(i.flipped) as flips,
            AVG(i.flipped) * 100 as flip_rate
        FROM interventions i
        JOIN selected_samples ss ON i.sample_idx = ss.sample_idx
        GROUP BY ss.category, i.intervention_type, i.target_type
        ORDER BY ss.category, mean_delta
    """)
    
    current_cat = None
    for cat, itype, ttype, n, delta, flips, flip_rate in cur.fetchall():
        if cat != current_cat:
            print(f"\n### {cat}")
            current_cat = cat
        label = f"{itype} on {ttype}"
        print(f"  - {label:30s}: Δp(gold)={delta:+.4f}, flip_rate={flip_rate:.1f}%")
    
    # 5. 关键发现：翻转方向分析
    print("\n## 5. 翻转方向分析")
    
    cur = conn.execute("""
        SELECT 
            intervention_type,
            target_type,
            flip_direction,
            COUNT(*) as n
        FROM interventions
        WHERE flipped = 1
        GROUP BY intervention_type, target_type, flip_direction
        ORDER BY n DESC
    """)
    
    print("\n  | Intervention | Target | Direction | Count |")
    print("  |--------------|--------|-----------|-------|")
    for itype, ttype, direction, n in cur.fetchall():
        print(f"  | {itype:14s} | {ttype:6s} | {direction or 'N/A':17s} | {n:5d} |")
    
    # 6. 最有影响力的组件
    print("\n## 6. 最有影响力的组件 (by flip count)")
    
    cur = conn.execute("""
        SELECT 
            layer, head, target_type,
            SUM(flipped) as total_flips,
            AVG(delta_p_gold) as mean_delta,
            COUNT(*) as interventions
        FROM interventions
        WHERE intervention_type LIKE 'zero_ablate%'
        GROUP BY layer, head, target_type
        HAVING total_flips > 0
        ORDER BY total_flips DESC
        LIMIT 10
    """)
    
    print("\n  Top 10 组件 (Zero Ablation):")
    for layer, head, ttype, flips, delta, n in cur.fetchall():
        label = f"L{layer}H{head}" if ttype == 'head' else f"L{layer} {ttype.upper()}"
        print(f"  - {label:15s}: {flips:3.0f} flips / {n} interventions, mean Δp(gold)={delta:+.4f}")
    
    # 7. Patching 效果
    print("\n## 7. Activation Patching 效果")
    
    print("\n### PT → IT Patching (在 IT 模型上用 PT 激活)")
    cur = conn.execute("""
        SELECT 
            target_type,
            AVG(delta_p_gold) as mean_delta,
            SUM(flipped) as flips,
            SUM(CASE WHEN flip_direction = 'wrong_to_correct' THEN 1 ELSE 0 END) as to_correct,
            SUM(CASE WHEN flip_direction = 'correct_to_wrong' THEN 1 ELSE 0 END) as to_wrong,
            COUNT(*) as n
        FROM interventions
        WHERE intervention_type = 'patch_pt_to_it'
        GROUP BY target_type
    """)
    for ttype, delta, flips, to_correct, to_wrong, n in cur.fetchall():
        print(f"  - {ttype:6s}: Δp(gold)={delta:+.4f}, {flips:.0f} flips ({to_correct:.0f}→correct, {to_wrong:.0f}→wrong)")
    
    print("\n### IT → PT Patching (在 PT 模型上用 IT 激活)")
    cur = conn.execute("""
        SELECT 
            target_type,
            AVG(delta_p_gold) as mean_delta,
            SUM(flipped) as flips,
            SUM(CASE WHEN flip_direction = 'wrong_to_correct' THEN 1 ELSE 0 END) as to_correct,
            SUM(CASE WHEN flip_direction = 'correct_to_wrong' THEN 1 ELSE 0 END) as to_wrong,
            COUNT(*) as n
        FROM interventions
        WHERE intervention_type = 'patch_it_to_pt'
        GROUP BY target_type
    """)
    for ttype, delta, flips, to_correct, to_wrong, n in cur.fetchall():
        print(f"  - {ttype:6s}: Δp(gold)={delta:+.4f}, {flips:.0f} flips ({to_correct:.0f}→correct, {to_wrong:.0f}→wrong)")
    
    conn.close()


def main():
    print("="*70)
    print("MedGemma Circuit Analysis - 结果分析报告")
    print("="*70)
    
    phase1_results = analyze_phase1()
    analyze_phase2()
    
    print("\n" + "="*70)
    print("分析完成")
    print("="*70)


if __name__ == "__main__":
    main()
