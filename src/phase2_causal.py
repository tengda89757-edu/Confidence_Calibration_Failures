#!/usr/bin/env python3
"""
Phase 2: 因果验证

基于 Phase 1 结果:
1. 选择 100 题子集 (50 HCE + 25 高置信正确 + 25 边界)
2. 选择 top-K 层/头 (按 |DLA_IT - DLA_PT| 排序)
3. 执行因果干预:
   - Zero ablation: 把 head 输出置零
   - Patching: PT↔IT 激活交换
4. 记录效应: Δp(gold), Δp(pred), 翻转率
"""

import argparse
import json
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from functools import partial

import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.db.manager import Phase1DB, Phase2DB
from src.phase1_lowdim import format_prompt, load_data, build_input_ids


# ============================================================
# Sample Selection
# ============================================================

def select_samples(
    pt_db: Phase1DB, 
    it_db: Phase1DB,
    n_hce: int = 50,
    n_high_conf_correct: int = 25,
    n_boundary: int = 25,
    hce_threshold: float = 0.8,
    boundary_threshold: float = 0.55,
) -> Dict[str, List[int]]:
    """
    从 Phase 1 结果选择 Phase 2 样本.
    
    Returns:
        dict with 'hce', 'high_conf_correct', 'boundary' sample indices
    """
    # 获取 IT 模型的样本数据
    cur = it_db.conn.execute("""
        SELECT idx, is_correct, p_pred, gold, pred 
        FROM samples ORDER BY idx
    """)
    it_samples = {r[0]: {'correct': r[1], 'p_pred': r[2], 'gold': r[3], 'pred': r[4]} 
                  for r in cur.fetchall()}
    
    # 分类
    hce_candidates = []
    high_conf_correct_candidates = []
    boundary_candidates = []
    
    for idx, s in it_samples.items():
        p = s['p_pred']
        if p is None:
            continue
        if not s['correct'] and p >= hce_threshold:
            hce_candidates.append((idx, p))
        elif s['correct'] and p >= hce_threshold:
            high_conf_correct_candidates.append((idx, p))
        elif p <= boundary_threshold:
            boundary_candidates.append((idx, p))
    
    # 按置信度排序并选择
    hce_candidates.sort(key=lambda x: -x[1])  # 高置信优先
    high_conf_correct_candidates.sort(key=lambda x: -x[1])
    boundary_candidates.sort(key=lambda x: x[1])  # 低置信优先
    
    selected = {
        'hce': [x[0] for x in hce_candidates[:n_hce]],
        'high_conf_correct': [x[0] for x in high_conf_correct_candidates[:n_high_conf_correct]],
        'boundary': [x[0] for x in boundary_candidates[:n_boundary]],
    }
    
    print(f"Sample selection:")
    print(f"  HCE: {len(selected['hce'])} / {n_hce} requested ({len(hce_candidates)} available)")
    print(f"  High-conf correct: {len(selected['high_conf_correct'])} / {n_high_conf_correct} requested")
    print(f"  Boundary: {len(selected['boundary'])} / {n_boundary} requested")
    
    return selected


def select_target_components(
    pt_db: Phase1DB,
    it_db: Phase1DB,
    selected_samples: Dict[str, List[int]],
    top_k: int = 20,
) -> List[Dict]:
    """
    选择 top-K 目标组件 (heads/MLPs) 基于 |DLA_IT - DLA_PT|.
    
    优先选择在 HCE 子集上 DLA 差异最大的组件.
    """
    hce_indices = selected_samples['hce']
    if not hce_indices:
        print("Warning: No HCE samples, using all samples for component selection")
        hce_indices = selected_samples['hce'] + selected_samples['high_conf_correct'] + selected_samples['boundary']
    
    # 计算每个 head / MLP 在 HCE 子集上的 |DLA_IT - DLA_PT| 均值
    head_scores = {}
    mlp_scores = {}
    
    for idx in hce_indices:
        # PT DLA
        pt_cur = pt_db.conn.execute("""
            SELECT layer, head, dla_gold FROM dla_head_scores WHERE sample_idx = ?
        """, (idx,))
        pt_dla = {(r[0], r[1]): r[2] for r in pt_cur.fetchall()}
        
        # IT DLA
        it_cur = it_db.conn.execute("""
            SELECT layer, head, dla_gold FROM dla_head_scores WHERE sample_idx = ?
        """, (idx,))
        it_dla = {(r[0], r[1]): r[2] for r in it_cur.fetchall()}
        
        # 计算 head 差异
        for key in pt_dla:
            if key in it_dla and pt_dla[key] is not None and it_dla[key] is not None:
                diff = abs(it_dla[key] - pt_dla[key])
                if key not in head_scores:
                    head_scores[key] = []
                head_scores[key].append(diff)
        
        # MLP DLA
        pt_cur = pt_db.conn.execute("""
            SELECT layer, dla_gold FROM dla_mlp_scores WHERE sample_idx = ?
        """, (idx,))
        pt_mlp = {r[0]: r[1] for r in pt_cur.fetchall()}
        
        it_cur = it_db.conn.execute("""
            SELECT layer, dla_gold FROM dla_mlp_scores WHERE sample_idx = ?
        """, (idx,))
        it_mlp = {r[0]: r[1] for r in it_cur.fetchall()}
        
        for layer in pt_mlp:
            if layer in it_mlp and pt_mlp[layer] is not None and it_mlp[layer] is not None:
                diff = abs(it_mlp[layer] - pt_mlp[layer])
                if layer not in mlp_scores:
                    mlp_scores[layer] = []
                mlp_scores[layer].append(diff)
    
    # 计算均值并排序
    head_mean_scores = []
    for (layer, head), scores in head_scores.items():
        if scores:
            head_mean_scores.append({
                'layer': layer,
                'head': head,
                'component_type': 'head',
                'mean_dla_diff': np.mean(scores),
                'std_dla_diff': np.std(scores),
                'n_samples': len(scores),
            })
    
    head_mean_scores.sort(key=lambda x: -x['mean_dla_diff'])
    
    # MLP mean scores
    mlp_mean_scores = []
    for layer, scores in mlp_scores.items():
        if scores:
            mlp_mean_scores.append({
                'layer': layer,
                'head': None,
                'component_type': 'mlp',
                'mean_dla_diff': np.mean(scores),
                'std_dla_diff': np.std(scores),
                'n_samples': len(scores),
            })
    mlp_mean_scores.sort(key=lambda x: -x['mean_dla_diff'])
    
    # 选择 top-K heads + top-K mlps
    selected = []
    selected.extend(head_mean_scores[:top_k])
    selected.extend(mlp_mean_scores[:top_k])
    
    layers_covered = sorted({c['layer'] for c in selected})
    print(f"\nSelected {len(selected)} target components:")
    print(f"  Heads: {min(len(head_mean_scores), top_k)}, MLPs: {min(len(mlp_mean_scores), top_k)}")
    print(f"  Layers covered: {layers_covered}")
    for i, comp in enumerate(selected[:10]):
        label = f"L{comp['layer']}H{comp['head']}" if comp['component_type'] == 'head' else f"L{comp['layer']} MLP"
        print(f"  {i+1}. {label}: mean |Δ DLA| = {comp['mean_dla_diff']:.4f}")
    
    return selected


# ============================================================
# Intervention Hooks
# ============================================================

class InterventionManager:
    """管理因果干预的 hooks."""
    
    def __init__(self, model, tokenizer, target_ids: Dict[str, int]):
        self.model = model
        self.tokenizer = tokenizer
        self.target_ids = target_ids
        self.cached_activations = {}
        self.intervention_active = False
        self.intervention_config = None
        
        # 找到模型层
        if hasattr(model, 'model') and hasattr(model.model, 'layers'):
            # Standard: model.model.layers (e.g., LlamaForCausalLM)
            self.layers = model.model.layers
        elif hasattr(model, 'language_model') and hasattr(model.language_model, 'layers'):
            # Multimodal: model.language_model.layers (e.g., Gemma3ForConditionalGeneration)
            self.layers = model.language_model.layers
        else:
            raise ValueError("Unsupported model architecture")
        
        self.n_layers = len(self.layers)
        self.handles = []
    
    def _get_config(self):
        """获取正确的配置对象."""
        config = self.model.config
        if hasattr(config, 'text_config'):
            config = config.text_config
        return config
    
    def _get_head_dim(self) -> int:
        """获取 head dimension."""
        config = self._get_config()
        if hasattr(config, 'head_dim'):
            return config.head_dim
        hidden = config.hidden_size
        n_heads = config.num_attention_heads
        return hidden // n_heads
    
    def _get_n_heads(self) -> int:
        """获取实际的 attention head 数量."""
        config = self._get_config()
        return config.num_attention_heads
    
    def cache_activations(self, input_ids: torch.Tensor) -> Dict:
        """运行 forward 并缓存激活."""
        self.cached_activations = {}
        handles = []
        
        def cache_attn_preproj(module, input, output, layer_idx):
            if isinstance(input, tuple) and len(input) > 0:
                preproj = input[0]
            else:
                preproj = input
            self.cached_activations[f'layer_{layer_idx}_attn_preproj'] = preproj.detach().clone()
        
        def cache_mlp_out(module, input, output, layer_idx):
            out = output[0] if isinstance(output, tuple) else output
            self.cached_activations[f'layer_{layer_idx}_mlp_out'] = out.detach().clone()
        
        def cache_resid_out(module, input, output, layer_idx):
            out = output[0] if isinstance(output, tuple) else output
            self.cached_activations[f'layer_{layer_idx}_resid'] = out.detach().clone()
        
        # 注册 hooks
        for idx, layer in enumerate(self.layers):
            if hasattr(layer, 'self_attn'):
                attn = layer.self_attn
                proj = getattr(attn, 'o_proj', None) or getattr(attn, 'out_proj', None)
                if proj is not None:
                    h = proj.register_forward_hook(
                        partial(cache_attn_preproj, layer_idx=idx)
                    )
                    handles.append(h)
            if hasattr(layer, 'mlp'):
                h = layer.mlp.register_forward_hook(
                    partial(cache_mlp_out, layer_idx=idx)
                )
                handles.append(h)
            h = layer.register_forward_hook(
                partial(cache_resid_out, layer_idx=idx)
            )
            handles.append(h)
        
        # Forward
        with torch.no_grad():
            outputs = self.model(input_ids)
        
        # 清理
        for h in handles:
            h.remove()
        
        return self.cached_activations
    
    def run_with_intervention(
        self,
        input_ids: torch.Tensor,
        intervention_type: str,
        target_type: str,
        layer: int,
        head: Optional[int] = None,
        source_activations: Optional[Dict] = None,
    ) -> Dict:
        """
        运行带干预的 forward.
        
        Args:
            intervention_type: 'zero_ablate' | 'patch'
            target_type: 'head' | 'mlp' | 'resid'
            layer: 目标层
            head: 目标头 (for head only)
            source_activations: patch 时的源激活
        
        Returns:
            dict with logits and probs
        """
        head_dim = self._get_head_dim()
        
        def head_pre_hook(module, input, target_layer, target_head):
            if not isinstance(input, tuple) or len(input) == 0:
                return input
            out = input[0].clone()
            batch, seq, hidden = out.shape
            n_heads = hidden // head_dim
            
            if target_head is None or target_head >= n_heads:
                return input
            
            out_reshaped = out.view(batch, seq, n_heads, head_dim)
            if intervention_type == 'zero_ablate':
                out_reshaped[:, -1, target_head, :] = 0
            elif intervention_type == 'patch' and source_activations is not None:
                source_key = f'layer_{target_layer}_attn_preproj'
                if source_key in source_activations:
                    source = source_activations[source_key].to(out.device, dtype=out.dtype)
                    src_reshaped = source.view(batch, -1, n_heads, head_dim)
                    out_reshaped[:, -1, target_head, :] = src_reshaped[:, -1, target_head, :]
            out = out_reshaped.view(batch, seq, hidden)
            return (out,)
        
        def mlp_hook(module, input, output, target_layer):
            out = output[0] if isinstance(output, tuple) else output
            out = out.clone()
            if intervention_type == 'zero_ablate':
                out[:, -1, :] = 0
            elif intervention_type == 'patch' and source_activations is not None:
                source_key = f'layer_{target_layer}_mlp_out'
                if source_key in source_activations:
                    source = source_activations[source_key].to(out.device, dtype=out.dtype)
                    out[:, -1, :] = source[:, -1, :]
            if isinstance(output, tuple):
                return (out,) + output[1:]
            return out
        
        def resid_hook(module, input, output, target_layer):
            out = output[0] if isinstance(output, tuple) else output
            out = out.clone()
            if intervention_type == 'zero_ablate':
                out[:, -1, :] = 0
            elif intervention_type == 'patch' and source_activations is not None:
                source_key = f'layer_{target_layer}_resid'
                if source_key in source_activations:
                    source = source_activations[source_key].to(out.device, dtype=out.dtype)
                    out[:, -1, :] = source[:, -1, :]
            if isinstance(output, tuple):
                return (out,) + output[1:]
            return out
        
        # 注册干预 hook
        handles = []
        layer_mod = self.layers[layer]
        if target_type == 'head' and hasattr(layer_mod, 'self_attn'):
            attn = layer_mod.self_attn
            proj = getattr(attn, 'o_proj', None) or getattr(attn, 'out_proj', None)
            if proj is None:
                raise ValueError("self_attn projection not found; cannot intervene on head pre-o_proj")
            h = proj.register_forward_pre_hook(
                partial(head_pre_hook, target_layer=layer, target_head=head)
            )
            handles.append(h)
        elif target_type == 'mlp' and hasattr(layer_mod, 'mlp'):
            h = layer_mod.mlp.register_forward_hook(
                partial(mlp_hook, target_layer=layer)
            )
            handles.append(h)
        elif target_type == 'resid':
            h = layer_mod.register_forward_hook(
                partial(resid_hook, target_layer=layer)
            )
            handles.append(h)
        
        # Forward
        with torch.no_grad():
            outputs = self.model(input_ids)
            logits = outputs.logits[0, -1, :]
            
            # 计算选项概率
            option_logits = torch.tensor([
                logits[self.target_ids[opt]].item() for opt in "ABCD"
            ])
            option_probs = torch.softmax(option_logits, dim=-1)
        
        # 清理
        for h in handles:
            h.remove()
        
        return {
            'probs': {opt: float(option_probs[i]) for i, opt in enumerate("ABCD")},
            'pred': "ABCD"[option_probs.argmax().item()],
        }
    
    def get_baseline(self, input_ids: torch.Tensor) -> Dict:
        """获取无干预的 baseline."""
        with torch.no_grad():
            outputs = self.model(input_ids)
            logits = outputs.logits[0, -1, :]
            
            option_logits = torch.tensor([
                logits[self.target_ids[opt]].item() for opt in "ABCD"
            ])
            option_probs = torch.softmax(option_logits, dim=-1)
        
        return {
            'probs': {opt: float(option_probs[i]) for i, opt in enumerate("ABCD")},
            'pred': "ABCD"[option_probs.argmax().item()],
        }


# ============================================================
# Main Pipeline
# ============================================================

def run_phase2(
    pt_model_path: str,
    it_model_path: str,
    data_path: str,
    pt_db_path: str,
    it_db_path: str,
    output_db_path: str,
    n_hce: int = 50,
    n_high_conf_correct: int = 25,
    n_boundary: int = 25,
    top_k_components: int = 20,
):
    """Phase 2 主函数."""
    
    print("=" * 70)
    print("PHASE 2: 因果验证")
    print("=" * 70)
    
    # 加载 Phase 1 数据库
    print("\n[1/6] Loading Phase 1 databases...")
    pt_db = Phase1DB(pt_db_path)
    it_db = Phase1DB(it_db_path)
    
    pt_stats = pt_db.get_stats()
    it_stats = it_db.get_stats()
    print(f"  PT: {pt_stats['total_samples']} samples, {pt_stats['accuracy']:.2f}% acc")
    print(f"  IT: {it_stats['total_samples']} samples, {it_stats['accuracy']:.2f}% acc")
    
    # 选择样本
    print("\n[2/6] Selecting samples...")
    selected_samples = select_samples(
        pt_db, it_db,
        n_hce=n_hce,
        n_high_conf_correct=n_high_conf_correct,
        n_boundary=n_boundary,
    )
    
    all_indices = (selected_samples['hce'] + 
                   selected_samples['high_conf_correct'] + 
                   selected_samples['boundary'])
    print(f"  Total selected: {len(all_indices)}")
    
    # 选择目标组件
    print("\n[3/6] Selecting target components...")
    target_components = select_target_components(
        pt_db, it_db, selected_samples, top_k=top_k_components
    )
    
    # 初始化 Phase 2 数据库
    print("\n[4/6] Initializing Phase 2 database...")
    phase2_db = Phase2DB(output_db_path)
    
    # 保存选中的样本
    for idx in selected_samples['hce']:
        it_cur = it_db.conn.execute(
            "SELECT p_pred, is_correct FROM samples WHERE idx = ?", (idx,)
        )
        row = it_cur.fetchone()
        if row:
            phase2_db.insert_selected_sample(idx, 'HCE', row[0], row[1], 'p >= 0.8, incorrect')
    
    for idx in selected_samples['high_conf_correct']:
        it_cur = it_db.conn.execute(
            "SELECT p_pred, is_correct FROM samples WHERE idx = ?", (idx,)
        )
        row = it_cur.fetchone()
        if row:
            phase2_db.insert_selected_sample(idx, 'high_conf_correct', row[0], row[1], 'p >= 0.8, correct')
    
    for idx in selected_samples['boundary']:
        it_cur = it_db.conn.execute(
            "SELECT p_pred, is_correct FROM samples WHERE idx = ?", (idx,)
        )
        row = it_cur.fetchone()
        if row:
            phase2_db.insert_selected_sample(idx, 'boundary', row[0], row[1], 'p <= 0.55')
    
    phase2_db.commit()
    
    # 保存目标组件（避免重复插入）
    cur = phase2_db.conn.execute("SELECT COUNT(*) FROM circuit_candidates")
    existing_candidates = cur.fetchone()[0] or 0
    if existing_candidates == 0:
        for rank, comp in enumerate(target_components):
            phase2_db.insert_circuit_candidate({
                'layer': comp['layer'],
                'head': comp['head'],
                'component_type': comp['component_type'],
                'mean_dla_diff': comp['mean_dla_diff'],
                'rank': rank + 1,
            })
        phase2_db.commit()
    else:
        print(f"  Skipping circuit_candidates insert (already {existing_candidates} rows)")
    
    # 加载模型
    print("\n[5/6] Loading models...")
    tokenizer = AutoTokenizer.from_pretrained(it_model_path)
    
    print("  Loading IT model...")
    it_model = AutoModelForCausalLM.from_pretrained(
        it_model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    it_model.eval()
    
    print("  Loading PT model...")
    pt_model = AutoModelForCausalLM.from_pretrained(
        pt_model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    pt_model.eval()
    
    # 获取 target token IDs
    target_ids = {}
    for letter in "ABCD":
        toks = tokenizer.encode(letter, add_special_tokens=False)
        target_ids[letter] = toks[0] if toks else None
    
    # 加载数据
    data = load_data(data_path)
    
    # 创建干预管理器
    it_manager = InterventionManager(it_model, tokenizer, target_ids)
    pt_manager = InterventionManager(pt_model, tokenizer, target_ids)
    
    # 过滤无效的 head 索引 (Phase 1 可能使用了错误的 head_dim)
    actual_n_heads = it_manager._get_n_heads()
    valid_components = []
    for c in target_components:
        if c['component_type'] == 'head':
            if c['head'] is not None and c['head'] < actual_n_heads:
                valid_components.append(c)
        else:
            valid_components.append(c)
    if len(valid_components) < len(target_components):
        print(f"  Warning: Filtered {len(target_components) - len(valid_components)} head components with invalid index (>= {actual_n_heads})")
        print(f"  Valid components: {len(valid_components)}")
    target_components = valid_components
    
    # 执行干预
    print("\n[6/6] Running interventions...")
    
    def record_intervention(sample_idx, intervention_type, target_type, layer, head, baseline, result, gold):
        baseline_p_gold = baseline['probs'].get(gold, 0)
        baseline_pred = baseline['pred']
        post_p_gold = result['probs'].get(gold, 0)
        post_pred = result['pred']
        flipped = (baseline_pred != post_pred)
        
        flip_direction = None
        if flipped:
            if baseline_pred == gold and post_pred != gold:
                flip_direction = 'correct_to_wrong'
            elif baseline_pred != gold and post_pred == gold:
                flip_direction = 'wrong_to_correct'
        
        phase2_db.insert_intervention({
            'sample_idx': sample_idx,
            'intervention_type': intervention_type,
            'target_type': target_type,
            'layer': layer,
            'head': head,
            'baseline_p_gold': baseline_p_gold,
            'post_p_gold': post_p_gold,
            'delta_p_gold': post_p_gold - baseline_p_gold,
            'baseline_p_pred': baseline['probs'].get(baseline_pred, 0),
            'post_p_pred': result['probs'].get(baseline_pred, 0),
            'delta_p_pred': result['probs'].get(baseline_pred, 0) - baseline['probs'].get(baseline_pred, 0),
            'flipped': int(flipped),
            'flip_direction': flip_direction,
        })
    
    # 预先整理组件列表
    head_components = [c for c in target_components if c['component_type'] == 'head']
    mlp_components = [c for c in target_components if c['component_type'] == 'mlp']
    resid_layers = sorted({c['layer'] for c in target_components})
    expected_per_sample = 4 * (len(head_components) + len(mlp_components) + len(resid_layers))
    
    for idx in tqdm(all_indices, desc="Interventions"):
        # Resume: skip samples already fully processed
        cur = phase2_db.conn.execute(
            "SELECT COUNT(*) FROM interventions WHERE sample_idx = ?",
            (idx,)
        )
        existing = cur.fetchone()[0] or 0
        if existing >= expected_per_sample:
            continue
        item = data[idx]
        question = item["question"]
        options = item["options"]
        gold = item["answer_idx"]
        
        # 准备输入 (IT 用 chat template, PT 直接 tokenize)
        it_prompt = format_prompt(question, options, include_final_answer_prefix=False)
        pt_prompt = format_prompt(question, options, include_final_answer_prefix=True)
        it_input_ids = build_input_ids(
            tokenizer, it_prompt, is_pt_model=False, device=it_model.device, it_answer_prefill=True
        )
        pt_input_ids = build_input_ids(
            tokenizer, pt_prompt, is_pt_model=True, device=pt_model.device, it_answer_prefill=False
        )
        
        # Baselines
        it_baseline = it_manager.get_baseline(it_input_ids)
        pt_baseline = pt_manager.get_baseline(pt_input_ids)
        
        # Cache activations for patching
        it_activations = it_manager.cache_activations(it_input_ids)
        pt_activations = pt_manager.cache_activations(pt_input_ids)
        
        # === Head interventions ===
        for comp in head_components:
            layer = comp['layer']
            head = comp['head']
            
            # Zero ablation on IT / PT
            result_it = it_manager.run_with_intervention(
                it_input_ids,
                intervention_type='zero_ablate',
                target_type='head',
                layer=layer,
                head=head,
            )
            record_intervention(idx, 'zero_ablate_it', 'head', layer, head, it_baseline, result_it, gold)
            
            result_pt = pt_manager.run_with_intervention(
                pt_input_ids,
                intervention_type='zero_ablate',
                target_type='head',
                layer=layer,
                head=head,
            )
            record_intervention(idx, 'zero_ablate_pt', 'head', layer, head, pt_baseline, result_pt, gold)
            
            # Patching PT -> IT, IT -> PT
            result_patch_it = it_manager.run_with_intervention(
                it_input_ids,
                intervention_type='patch',
                target_type='head',
                layer=layer,
                head=head,
                source_activations=pt_activations,
            )
            record_intervention(idx, 'patch_pt_to_it', 'head', layer, head, it_baseline, result_patch_it, gold)
            
            result_patch_pt = pt_manager.run_with_intervention(
                pt_input_ids,
                intervention_type='patch',
                target_type='head',
                layer=layer,
                head=head,
                source_activations=it_activations,
            )
            record_intervention(idx, 'patch_it_to_pt', 'head', layer, head, pt_baseline, result_patch_pt, gold)
        
        # === MLP interventions ===
        for comp in mlp_components:
            layer = comp['layer']
            
            result_it = it_manager.run_with_intervention(
                it_input_ids,
                intervention_type='zero_ablate',
                target_type='mlp',
                layer=layer,
            )
            record_intervention(idx, 'zero_ablate_it', 'mlp', layer, None, it_baseline, result_it, gold)
            
            result_pt = pt_manager.run_with_intervention(
                pt_input_ids,
                intervention_type='zero_ablate',
                target_type='mlp',
                layer=layer,
            )
            record_intervention(idx, 'zero_ablate_pt', 'mlp', layer, None, pt_baseline, result_pt, gold)
            
            result_patch_it = it_manager.run_with_intervention(
                it_input_ids,
                intervention_type='patch',
                target_type='mlp',
                layer=layer,
                source_activations=pt_activations,
            )
            record_intervention(idx, 'patch_pt_to_it', 'mlp', layer, None, it_baseline, result_patch_it, gold)
            
            result_patch_pt = pt_manager.run_with_intervention(
                pt_input_ids,
                intervention_type='patch',
                target_type='mlp',
                layer=layer,
                source_activations=it_activations,
            )
            record_intervention(idx, 'patch_it_to_pt', 'mlp', layer, None, pt_baseline, result_patch_pt, gold)
        
        # === Residual interventions ===
        for layer in resid_layers:
            result_it = it_manager.run_with_intervention(
                it_input_ids,
                intervention_type='zero_ablate',
                target_type='resid',
                layer=layer,
            )
            record_intervention(idx, 'zero_ablate_it', 'resid', layer, None, it_baseline, result_it, gold)
            
            result_pt = pt_manager.run_with_intervention(
                pt_input_ids,
                intervention_type='zero_ablate',
                target_type='resid',
                layer=layer,
            )
            record_intervention(idx, 'zero_ablate_pt', 'resid', layer, None, pt_baseline, result_pt, gold)
            
            result_patch_it = it_manager.run_with_intervention(
                it_input_ids,
                intervention_type='patch',
                target_type='resid',
                layer=layer,
                source_activations=pt_activations,
            )
            record_intervention(idx, 'patch_pt_to_it', 'resid', layer, None, it_baseline, result_patch_it, gold)
            
            result_patch_pt = pt_manager.run_with_intervention(
                pt_input_ids,
                intervention_type='patch',
                target_type='resid',
                layer=layer,
                source_activations=it_activations,
            )
            record_intervention(idx, 'patch_it_to_pt', 'resid', layer, None, pt_baseline, result_patch_pt, gold)
        
        phase2_db.commit()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    # 汇总
    print("\n" + "=" * 70)
    print("PHASE 2 COMPLETE")
    print("=" * 70)
    
    summary = phase2_db.get_intervention_summary()
    print("\nIntervention Summary:")
    for s in summary:
        print(f"  {s['intervention']} on {s['target']}: "
              f"n={s['n']}, mean Δp(gold)={s['mean_delta_p_gold']:.4f}, "
              f"flip_rate={s['flip_rate']:.2%}")
    
    pt_db.close()
    it_db.close()
    phase2_db.close()
    
    print(f"\nResults saved to: {output_db_path}")


def main():
    parser = argparse.ArgumentParser(description="Phase 2: Causal verification")
    parser.add_argument("--pt-model", type=str, default="models/medgemma-4b-pt")
    parser.add_argument("--it-model", type=str, default="models/medgemma-4b-it")
    parser.add_argument("--data", type=str, default="data/medqa_us_test.jsonl")
    parser.add_argument("--pt-db", type=str, default="outputs/phase1/pt.db")
    parser.add_argument("--it-db", type=str, default="outputs/phase1/it.db")
    parser.add_argument("--output-db", type=str, default="outputs/phase2/causal.db")
    parser.add_argument("--n-hce", type=int, default=50)
    parser.add_argument("--n-correct", type=int, default=25)
    parser.add_argument("--n-boundary", type=int, default=25)
    parser.add_argument("--top-k", type=int, default=20)
    
    args = parser.parse_args()
    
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


if __name__ == "__main__":
    main()
