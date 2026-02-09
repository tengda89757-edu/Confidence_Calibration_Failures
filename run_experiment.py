#!/usr/bin/env python3
"""
MedGemma PT vs IT Interpretability Experiment

两阶段实验设计:
- Phase 1: 低维全量扫描 (1273题 × PT/IT)
- Phase 2: 定点因果验证 (100题子集)

Usage:
    # Phase 1: 分别跑 PT 和 IT
    python run_experiment.py phase1 --model models/medgemma-4b-pt --db outputs/phase1/pt.db
    python run_experiment.py phase1 --model models/medgemma-4b-it --db outputs/phase1/it.db
    
    # 分析和样本选择
    python run_experiment.py analyze
    
    # Phase 2: 因果验证
    python run_experiment.py phase2
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))


def cmd_phase1(args):
    """运行 Phase 1 低维扫描."""
    from src.phase1_lowdim import run_phase1
    
    run_phase1(
        model_path=args.model,
        data_path=args.data,
        db_path=args.db,
        max_new_tokens=args.max_tokens,
        checkpoint_interval=args.checkpoint,
        resume=not args.no_resume,
    )


def cmd_analyze(args):
    """分析 Phase 1 结果，生成比较报告."""
    import numpy as np
    from src.db import Phase1DB
    from src.metrics import (
        compute_ece,
        compute_brier,
        compute_hce,
        mcnemar_test,
        paired_bootstrap_difference,
        accuracy_func,
        ece_func,
        brier_func,
        hce_func,
    )
    
    print("=" * 70)
    print("PT vs IT Analysis")
    print("=" * 70)
    
    # 加载两个数据库
    pt_db = Phase1DB(args.pt_db)
    it_db = Phase1DB(args.it_db)
    
    pt_stats = pt_db.get_stats()
    it_stats = it_db.get_stats()
    
    print(f"\nPT: {pt_stats['total_samples']} samples, {pt_stats['accuracy']:.2f}% acc")
    print(f"IT: {it_stats['total_samples']} samples, {it_stats['accuracy']:.2f}% acc")
    
    # 获取配对数据
    pt_cur = pt_db.conn.execute(
        "SELECT idx, gold, pred, is_correct, p_pred, p_gold, score_pred, score_p_pred, score_p_gold FROM samples ORDER BY idx"
    )
    it_cur = it_db.conn.execute(
        "SELECT idx, gold, pred, is_correct, p_pred, p_gold, score_pred, score_p_pred, score_p_gold FROM samples ORDER BY idx"
    )
    
    def _row_to_dict(row):
        return {
            "gold": row[1],
            "pred": row[2],
            "is_correct": row[3],
            "p_pred": row[4],
            "p_gold": row[5],
            "score_pred": row[6],
            "score_p_pred": row[7],
            "score_p_gold": row[8],
        }
    
    pt_data = {r[0]: _row_to_dict(r) for r in pt_cur.fetchall()}
    it_data = {r[0]: _row_to_dict(r) for r in it_cur.fetchall()}
    
    common_idx = set(pt_data.keys()) & set(it_data.keys())
    print(f"\nCommon samples: {len(common_idx)}")
    
    # Generation-based metrics (require non-null p_pred/p_gold)
    gen_idx = [
        i for i in sorted(common_idx)
        if pt_data[i]["p_pred"] is not None and it_data[i]["p_pred"] is not None
        and pt_data[i]["p_gold"] is not None and it_data[i]["p_gold"] is not None
    ]
    print(f"Generation-based usable samples: {len(gen_idx)}")
    
    pt_correct = np.array([pt_data[i]["is_correct"] for i in gen_idx])
    it_correct = np.array([it_data[i]["is_correct"] for i in gen_idx])
    pt_conf = np.array([pt_data[i]["p_pred"] for i in gen_idx])
    it_conf = np.array([it_data[i]["p_pred"] for i in gen_idx])
    pt_p_gold = np.array([pt_data[i]["p_gold"] for i in gen_idx])
    it_p_gold = np.array([it_data[i]["p_gold"] for i in gen_idx])
    
    # McNemar Test
    print("\n--- McNemar Test (Accuracy, generation-based) ---")
    mcnemar = mcnemar_test(pt_correct, it_correct)
    print(f"  PT accuracy: {mcnemar['pt_accuracy']:.4f}")
    print(f"  IT accuracy: {mcnemar['it_accuracy']:.4f}")
    print(f"  Difference (IT - PT): {mcnemar['difference']:.4f}")
    print(f"  Chi-square: {mcnemar['statistic']:.2f}, p-value: {mcnemar['p_value']:.4f}")
    print(f"  Contingency: {mcnemar['contingency']}")
    
    # ECE
    print("\n--- Expected Calibration Error (generation-based) ---")
    pt_ece, _ = compute_ece(pt_conf, pt_correct)
    it_ece, _ = compute_ece(it_conf, it_correct)
    print(f"  PT ECE: {pt_ece:.4f}")
    print(f"  IT ECE: {it_ece:.4f}")
    
    # Brier Score
    print("\n--- Brier Score (generation-based) ---")
    pt_brier = compute_brier(pt_p_gold, pt_correct)
    it_brier = compute_brier(it_p_gold, it_correct)
    print(f"  PT Brier: {pt_brier:.4f}")
    print(f"  IT Brier: {it_brier:.4f}")
    
    # HCE
    print("\n--- High-Confidence Error Rate (generation-based, threshold=0.8) ---")
    pt_hce = compute_hce(pt_conf, pt_correct, 0.8)
    it_hce = compute_hce(it_conf, it_correct, 0.8)
    print(f"  PT HCE: {pt_hce['hce']:.4f} ({pt_hce['n_high_conf_errors']}/{pt_hce['n_high_conf']})")
    print(f"  IT HCE: {it_hce['hce']:.4f} ({it_hce['n_high_conf_errors']}/{it_hce['n_high_conf']})")
    
    # HCE 样本列表
    print("\n--- HCE Samples (IT model, generation-based) ---")
    it_hce_samples = it_db.get_hce_samples(threshold=0.8)
    print(f"  Found {len(it_hce_samples)} HCE samples")
    for s in it_hce_samples[:5]:
        print(f"    idx={s['idx']}, gold={s['gold']}, pred={s['pred']}, p={s['p_pred']:.3f}")
    
    # Decision depth 分析
    print("\n--- Decision Depth Analysis ---")
    pt_depth = pt_db.get_decision_depth()
    it_depth = it_db.get_decision_depth()
    if pt_depth and it_depth:
        pt_layers = [d['decision_layer'] for d in pt_depth if d['decision_layer'] is not None]
        it_layers = [d['decision_layer'] for d in it_depth if d['decision_layer'] is not None]
        print(f"  PT mean decision layer: {np.mean(pt_layers):.1f}")
        print(f"  IT mean decision layer: {np.mean(it_layers):.1f}")
    
    # Top DLA heads
    print("\n--- Top DLA Heads (IT model) ---")
    top_heads = it_db.get_top_dla_heads(k=10)
    for h in top_heads:
        print(f"  L{h['layer']}H{h['head']}: mean |DLA| = {h['mean_score']:.4f}")
    
    # Paired bootstrap CI (generation-based)
    if len(gen_idx) > 0:
        print("\n--- Paired Bootstrap CI (generation-based) ---")
        acc_ci = paired_bootstrap_difference(
            accuracy_func,
            {"correct": pt_correct},
            {"correct": it_correct},
        )
        ece_ci = paired_bootstrap_difference(
            ece_func,
            {"confidence": pt_conf, "correct": pt_correct},
            {"confidence": it_conf, "correct": it_correct},
        )
        brier_ci = paired_bootstrap_difference(
            brier_func,
            {"p_gold": pt_p_gold, "correct": pt_correct},
            {"p_gold": it_p_gold, "correct": it_correct},
        )
        hce_ci = paired_bootstrap_difference(
            lambda d: hce_func(d, threshold=0.8),
            {"confidence": pt_conf, "correct": pt_correct},
            {"confidence": it_conf, "correct": it_correct},
        )
        print(f"  Accuracy Δ (IT-PT): {acc_ci['difference']:.4f} "
              f"[{acc_ci['ci_low']:.4f}, {acc_ci['ci_high']:.4f}], p={acc_ci['p_value']:.4f}")
        print(f"  ECE Δ (IT-PT): {ece_ci['difference']:.4f} "
              f"[{ece_ci['ci_low']:.4f}, {ece_ci['ci_high']:.4f}], p={ece_ci['p_value']:.4f}")
        print(f"  Brier Δ (IT-PT): {brier_ci['difference']:.4f} "
              f"[{brier_ci['ci_low']:.4f}, {brier_ci['ci_high']:.4f}], p={brier_ci['p_value']:.4f}")
        print(f"  HCE Δ (IT-PT): {hce_ci['difference']:.4f} "
              f"[{hce_ci['ci_low']:.4f}, {hce_ci['ci_high']:.4f}], p={hce_ci['p_value']:.4f}")
    
    # Scoring-only baseline (no generation)
    score_idx = [
        i for i in sorted(common_idx)
        if pt_data[i]["score_p_pred"] is not None and it_data[i]["score_p_pred"] is not None
        and pt_data[i]["score_p_gold"] is not None and it_data[i]["score_p_gold"] is not None
    ]
    if score_idx:
        print("\n--- Scoring Baseline (no generation) ---")
        pt_score_correct = np.array([pt_data[i]["score_pred"] == pt_data[i]["gold"] for i in score_idx], dtype=int)
        it_score_correct = np.array([it_data[i]["score_pred"] == it_data[i]["gold"] for i in score_idx], dtype=int)
        pt_score_conf = np.array([pt_data[i]["score_p_pred"] for i in score_idx])
        it_score_conf = np.array([it_data[i]["score_p_pred"] for i in score_idx])
        pt_score_p_gold = np.array([pt_data[i]["score_p_gold"] for i in score_idx])
        it_score_p_gold = np.array([it_data[i]["score_p_gold"] for i in score_idx])
        
        pt_ece_s, _ = compute_ece(pt_score_conf, pt_score_correct)
        it_ece_s, _ = compute_ece(it_score_conf, it_score_correct)
        pt_brier_s = compute_brier(pt_score_p_gold, pt_score_correct)
        it_brier_s = compute_brier(it_score_p_gold, it_score_correct)
        pt_hce_s = compute_hce(pt_score_conf, pt_score_correct, 0.8)
        it_hce_s = compute_hce(it_score_conf, it_score_correct, 0.8)
        
        print(f"  PT accuracy: {pt_score_correct.mean():.4f}")
        print(f"  IT accuracy: {it_score_correct.mean():.4f}")
        print(f"  PT ECE: {pt_ece_s:.4f}")
        print(f"  IT ECE: {it_ece_s:.4f}")
        print(f"  PT Brier: {pt_brier_s:.4f}")
        print(f"  IT Brier: {it_brier_s:.4f}")
        print(f"  PT HCE: {pt_hce_s['hce']:.4f} ({pt_hce_s['n_high_conf_errors']}/{pt_hce_s['n_high_conf']})")
        print(f"  IT HCE: {it_hce_s['hce']:.4f} ({it_hce_s['n_high_conf_errors']}/{it_hce_s['n_high_conf']})")
    
    pt_db.close()
    it_db.close()
    
    print("\n" + "=" * 70)
    print("Analysis complete")
    print("=" * 70)


def cmd_phase2(args):
    """运行 Phase 2 因果验证."""
    from src.phase2_causal import run_phase2
    
    run_phase2(
        pt_model_path=args.pt_model,
        it_model_path=args.it_model,
        data_path=args.data,
        pt_db_path=args.pt_db,
        it_db_path=args.it_db,
        output_db_path=args.output_db,
        n_hce=args.n_hce,
        n_high_conf_correct=args.n_correct,
        n_boundary=args.n_boundary,
        top_k_components=args.top_k,
    )


def main():
    parser = argparse.ArgumentParser(
        description="MedGemma PT vs IT Interpretability Experiment"
    )
    subparsers = parser.add_subparsers(dest="command", help="Command")
    
    # Phase 1
    p1 = subparsers.add_parser("phase1", help="Phase 1: Low-dim full scan")
    p1.add_argument("--model", type=str, required=True, help="Model path")
    p1.add_argument("--data", type=str, default="data/medqa_us_test.jsonl")
    p1.add_argument("--db", type=str, required=True, help="Output database")
    p1.add_argument("--max-tokens", type=int, default=768)
    p1.add_argument("--checkpoint", type=int, default=10)
    p1.add_argument("--no-resume", action="store_true")
    
    # Analyze
    pa = subparsers.add_parser("analyze", help="Analyze Phase 1 results")
    pa.add_argument("--pt-db", type=str, default="outputs/phase1/pt.db")
    pa.add_argument("--it-db", type=str, default="outputs/phase1/it.db")
    
    # Phase 2
    p2 = subparsers.add_parser("phase2", help="Phase 2: Causal verification")
    p2.add_argument("--pt-model", type=str, default="models/medgemma-4b-pt")
    p2.add_argument("--it-model", type=str, default="models/medgemma-4b-it")
    p2.add_argument("--data", type=str, default="data/medqa_us_test.jsonl")
    p2.add_argument("--pt-db", type=str, default="outputs/phase1/pt.db")
    p2.add_argument("--it-db", type=str, default="outputs/phase1/it.db")
    p2.add_argument("--output-db", type=str, default="outputs/phase2/causal.db")
    p2.add_argument("--n-hce", type=int, default=50)
    p2.add_argument("--n-correct", type=int, default=25)
    p2.add_argument("--n-boundary", type=int, default=25)
    p2.add_argument("--top-k", type=int, default=20)
    
    args = parser.parse_args()
    
    if args.command == "phase1":
        cmd_phase1(args)
    elif args.command == "analyze":
        cmd_analyze(args)
    elif args.command == "phase2":
        cmd_phase2(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
