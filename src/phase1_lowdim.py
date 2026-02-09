#!/usr/bin/env python3
"""
Phase 1: 低维全量扫描

对 1273 题进行评估，只存储低维量：
- 行为层: gold, pred, probs, margin, entropy
- 全层 logit lens 轨迹 (34层 × 标量)
- 全层/全头 DLA 标量 (34层 × 16头 ≈ 544 floats/样本)

存储量级: ~几十 MB (vs 原来的 5GB/样本)
"""

import argparse
import json
import re
import time
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.db.manager import Phase1DB, question_hash


# ============================================================
# Prompt Template
# ============================================================

FINAL_ANSWER_PREFIX = "Final Answer: ("


def format_prompt(question: str, options: dict, include_final_answer_prefix: bool = True) -> str:
    """MedGemma 技术报告指定的 prompt 格式."""
    base = (
        "Instructions: The following are multiple choice questions about medical knowledge.\n"
        "Solve them in a step-by-step fashion, starting by summarizing the available information.\n"
        "Output a single option from the four options as the final answer.\n\n"
        f"Question: {question}\n\n"
        "Options:\n"
        f"(A) {options.get('A', '')}\n"
        f"(B) {options.get('B', '')}\n"
        f"(C) {options.get('C', '')}\n"
        f"(D) {options.get('D', '')}\n\n"
        'Response (think step by step and then end with "Final Answer:" followed by *only*\n'
        "the letter corresponding to the correct answer enclosed in parentheses)\n"
    )
    if include_final_answer_prefix:
        return base + FINAL_ANSWER_PREFIX
    return base


def build_input_ids(tokenizer, prompt: str, is_pt_model: bool, device: torch.device,
                    it_answer_prefill: bool = True) -> torch.Tensor:
    """Build input_ids; for IT models, optionally prefill assistant with Final Answer prefix."""
    if is_pt_model:
        return tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    messages = [{"role": "user", "content": prompt}]
    input_ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(device)
    if it_answer_prefill:
        prefix_ids = tokenizer.encode(FINAL_ANSWER_PREFIX, add_special_tokens=False)
        if prefix_ids:
            prefix = torch.tensor([prefix_ids], device=input_ids.device)
            input_ids = torch.cat([input_ids, prefix], dim=1)
    return input_ids


def extract_answer(response: str) -> Optional[str]:
    """从响应中提取答案."""
    pattern = r"Final Answer:\s*\(?([A-Da-d])\)?"
    matches = re.findall(pattern, response, re.IGNORECASE)
    if matches:
        return matches[-1].upper()
    
    # Fallback: 末尾的 (X)
    fallback = re.findall(r"\(([A-Da-d])\)\s*$", response.strip())
    if fallback:
        return fallback[-1].upper()
    return None


def decode_token_strs(tokenizer, token_ids: List[int]) -> List[str]:
    """Decode each token id to its string piece (skip special tokens)."""
    return [tokenizer.decode([tid], skip_special_tokens=True) for tid in token_ids]


def _locate_token_index(token_strs: List[str], char_pos: int) -> Tuple[Optional[int], Optional[str], Optional[int]]:
    """Map a character position in the concatenated string to (token_idx, token_str, offset)."""
    cum = 0
    for idx, s in enumerate(token_strs):
        next_cum = cum + len(s)
        if char_pos >= cum and char_pos < next_cum:
            return idx, s, char_pos - cum
        cum = next_cum
    return None, None, None


def extract_answer_and_token(token_strs: List[str]) -> Tuple[Optional[str], Optional[int], Optional[str], Optional[int], str]:
    """
    从 token 字符串序列中提取 Final Answer，并返回其所在 token 位置.
    Returns: (answer_letter, token_idx, token_str, letter_offset_in_token, response_text)
    """
    response = "".join(token_strs)
    pattern = r"Final Answer:\s*\(?([A-Da-d])\)?"
    matches = list(re.finditer(pattern, response, re.IGNORECASE))
    if not matches:
        # Fallback 1: trailing "(A)" style at end of response
        resp_strip = response.rstrip()
        m = re.search(r"\(([A-Da-d])\)\s*[\\.!?]*\\s*$", resp_strip)
        if m:
            letter = m.group(1).upper()
            letter_pos = m.start(1)
            tok_idx, tok_str, offset = _locate_token_index(token_strs, letter_pos)
            return letter, tok_idx, tok_str, offset, response
        
        # Fallback 2: trailing standalone letter at end
        m = re.search(r"\b([A-Da-d])\s*[\\)\\]\\.!?]*\\s*$", resp_strip)
        if m:
            letter = m.group(1).upper()
            letter_pos = m.start(1)
            tok_idx, tok_str, offset = _locate_token_index(token_strs, letter_pos)
            return letter, tok_idx, tok_str, offset, response
        
        # Fallback 3: leading "(A)" or "A)" or "A" at start
        m = re.match(r"\s*\(?([A-Da-d])\)?", response)
        if m:
            letter = m.group(1).upper()
            letter_pos = m.start(1)
            tok_idx, tok_str, offset = _locate_token_index(token_strs, letter_pos)
            return letter, tok_idx, tok_str, offset, response
        
        return None, None, None, None, response
    m = matches[-1]
    letter = m.group(1).upper()
    letter_pos = m.start(1)
    tok_idx, tok_str, offset = _locate_token_index(token_strs, letter_pos)
    return letter, tok_idx, tok_str, offset, response


def build_letter_token_ids(tokenizer, token_str: str, letter_offset: int, fallback_ids: Dict[str, int]) -> Dict[str, int]:
    """
    构造与生成 token 同形态的 A/B/C/D token ids.
    若无法构造，则回退到 fallback_ids.
    """
    ids = {}
    for L in "ABCD":
        if letter_offset is None or letter_offset >= len(token_str):
            continue
        s = token_str[:letter_offset] + L + token_str[letter_offset + 1:]
        enc = tokenizer.encode(s, add_special_tokens=False)
        if len(enc) == 1:
            decoded = tokenizer.decode(enc, skip_special_tokens=True)
            if decoded == s:
                ids[L] = enc[0]
    # fallback for missing letters
    for L in "ABCD":
        if L not in ids and fallback_ids.get(L) is not None:
            ids[L] = fallback_ids[L]
    return ids


# ============================================================
# Lightweight Activation Cache
# ============================================================

@dataclass
class LowDimCache:
    """只存标量/低维量的轻量 cache."""
    residual_post: Dict[int, torch.Tensor] = field(default_factory=dict)  # layer -> [1, seq, hidden]
    attn_preproj: Dict[int, torch.Tensor] = field(default_factory=dict)
    mlp_output: Dict[int, torch.Tensor] = field(default_factory=dict)
    
    def clear(self):
        self.residual_post.clear()
        self.attn_preproj.clear()
        self.mlp_output.clear()


def create_residual_hook(cache: LowDimCache, layer_idx: int):
    def hook(module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        cache.residual_post[layer_idx] = hidden.detach().float().cpu()
    return hook


def create_attn_preproj_hook(cache: LowDimCache, layer_idx: int):
    def hook(module, input, output):
        # input[0] is pre-o_proj tensor: [batch, seq, hidden]
        if isinstance(input, tuple) and len(input) > 0:
            preproj = input[0]
        else:
            preproj = input
        cache.attn_preproj[layer_idx] = preproj.detach().float().cpu()
    return hook


def create_mlp_output_hook(cache: LowDimCache, layer_idx: int):
    def hook(module, input, output):
        mlp_out = output[0] if isinstance(output, tuple) else output
        cache.mlp_output[layer_idx] = mlp_out.detach().float().cpu()
    return hook


def register_hooks(model, cache: LowDimCache) -> Tuple[List, int]:
    """注册 hooks，返回 (handles, n_layers)."""
    handles = []
    
    # 找到模型层
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        # Standard: model.model.layers (e.g., LlamaForCausalLM)
        layers = model.model.layers
    elif hasattr(model, 'language_model') and hasattr(model.language_model, 'layers'):
        # Multimodal: model.language_model.layers (e.g., Gemma3ForConditionalGeneration)
        layers = model.language_model.layers
    else:
        raise ValueError("Unsupported model architecture")
    
    n_layers = len(layers)
    
    for idx, layer in enumerate(layers):
        # Residual (layer output)
        h = layer.register_forward_hook(create_residual_hook(cache, idx))
        handles.append(h)
        
        # Attention pre-o_proj (per-head)
        if hasattr(layer, 'self_attn'):
            attn = layer.self_attn
            proj = getattr(attn, 'o_proj', None) or getattr(attn, 'out_proj', None)
            if proj is None:
                raise ValueError("self_attn projection not found; cannot get pre-o_proj for per-head DLA")
            h = proj.register_forward_hook(create_attn_preproj_hook(cache, idx))
            handles.append(h)
        
        # MLP output
        if hasattr(layer, 'mlp'):
            h = layer.mlp.register_forward_hook(create_mlp_output_hook(cache, idx))
            handles.append(h)
    
    return handles, n_layers


# ============================================================
# Analysis Functions
# ============================================================

def compute_logit_lens(model, residual: torch.Tensor, tokenizer,
                       target_ids: Dict[str, int], gold: str, pred: str) -> Dict:
    """计算单层 logit lens 的低维输出."""
    
    # 获取 lm_head 和 norm
    lm_head = model.lm_head
    model_dtype = next(model.parameters()).dtype
    norm = None
    if hasattr(model, 'model') and hasattr(model.model, 'norm'):
        norm = model.model.norm
    elif hasattr(model, 'language_model') and hasattr(model.language_model, 'norm'):
        norm = model.language_model.norm
    
    # 取 last token
    resid = residual[0, -1, :].to(model.device, dtype=model_dtype)
    
    with torch.no_grad():
        if norm is not None:
            resid = norm(resid.unsqueeze(0)).squeeze(0)
        logits = lm_head(resid.unsqueeze(0))[0]
        probs = torch.softmax(logits, dim=-1)
        
        # 目标 token logits/probs
        logit_gold = float(logits[target_ids[gold]])
        logit_pred = float(logits[target_ids[pred]]) if pred else None
        p_gold = float(probs[target_ids[gold]])
        
        # Rank of gold
        sorted_idx = torch.argsort(logits, descending=True)
        rank_gold = (sorted_idx == target_ids[gold]).nonzero().item() + 1
        
        # Top-1
        top1_idx = logits.argmax().item()
        top1_token = tokenizer.decode([top1_idx])
        top1_prob = float(probs[top1_idx])
        
        # Margin: logit_pred - logit_runner_up
        option_logits = [logits[target_ids[opt]].item() for opt in 'ABCD']
        sorted_opts = sorted(option_logits, reverse=True)
        margin = sorted_opts[0] - sorted_opts[1] if len(sorted_opts) > 1 else 0
    
    return {
        'logit_gold': logit_gold,
        'logit_pred': logit_pred,
        'margin': margin,
        'p_gold': p_gold,
        'rank_gold': rank_gold,
        'top1_token': top1_token,
        'top1_prob': top1_prob,
    }


def get_model_head_config(model) -> Tuple[int, int]:
    """从模型配置获取 head_dim 和 num_attention_heads."""
    config = model.config
    if hasattr(config, 'text_config'):
        config = config.text_config
    
    head_dim = getattr(config, 'head_dim', None)
    n_heads = config.num_attention_heads
    if head_dim is None:
        head_dim = config.hidden_size // n_heads
    return n_heads, head_dim


def _get_layers(model):
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        return model.model.layers
    if hasattr(model, 'language_model') and hasattr(model.language_model, 'layers'):
        return model.language_model.layers
    raise ValueError("Unsupported model architecture")


def _get_norm(model):
    if hasattr(model, 'model') and hasattr(model.model, 'norm'):
        return model.model.norm
    if hasattr(model, 'language_model') and hasattr(model.language_model, 'norm'):
        return model.language_model.norm
    return None


def compute_dla_head(model, layer_idx: int, attn_preproj: torch.Tensor, 
                     target_ids: Dict[str, int], gold: str, pred: str,
                     n_heads: Optional[int] = None, head_dim: Optional[int] = None) -> List[Dict]:
    """计算每个 head 的 DLA (Direct Logit Attribution) using pre-o_proj outputs."""
    
    # 从模型配置获取正确的 head 参数
    if n_heads is None or head_dim is None:
        n_heads, head_dim = get_model_head_config(model)
    
    lm_head = model.lm_head
    model_dtype = next(model.parameters()).dtype
    norm = _get_norm(model)
    
    # pre-o_proj: [1, seq, hidden] -> last token
    attn_vec = attn_preproj[0, -1, :].to(model.device, dtype=model_dtype)  # [hidden]
    hidden_size = attn_vec.shape[0]
    
    layers = _get_layers(model)
    layer = layers[layer_idx]
    attn = layer.self_attn
    o_proj = getattr(attn, 'o_proj', None) or getattr(attn, 'out_proj', None)
    if o_proj is None:
        raise ValueError("self_attn projection not found; cannot compute per-head DLA")
    
    # 计算每个 head 的贡献
    # 注意: 对于 GQA (grouped query attention)，我们使用 num_attention_heads
    # head 的分割基于 head_dim
    results = []
    with torch.no_grad():
        for h in range(n_heads):
            # 提取单个 head 的贡献
            start_idx = h * head_dim
            end_idx = start_idx + head_dim
            
            # 创建只包含该 head 的向量 (pre-o_proj)
            full_vec = torch.zeros(hidden_size, device=model.device, dtype=model_dtype)
            if end_idx <= hidden_size:
                full_vec[start_idx:end_idx] = attn_vec[start_idx:end_idx]
            else:
                # 跨界情况，跳过
                continue
            
            # 先过 o_proj -> residual stream, 再做 norm + lm_head
            proj_vec = o_proj(full_vec.unsqueeze(0))[0]
            if norm is not None:
                proj_vec = norm(proj_vec.unsqueeze(0)).squeeze(0)
            
            logits = lm_head(proj_vec.unsqueeze(0))[0]
            
            dla_gold = float(logits[target_ids[gold]])
            dla_pred = float(logits[target_ids[pred]]) if pred else None
            
            # DLA margin
            opt_logits = [logits[target_ids[opt]].item() for opt in 'ABCD']
            sorted_opts = sorted(opt_logits, reverse=True)
            dla_margin = sorted_opts[0] - sorted_opts[1] if len(sorted_opts) > 1 else 0
            
            results.append({
                'head': h,
                'dla_gold': dla_gold,
                'dla_pred': dla_pred,
                'dla_margin': dla_margin,
            })
    
    return results


def compute_dla_mlp(model, mlp_output: torch.Tensor,
                    target_ids: Dict[str, int], gold: str, pred: str) -> Dict:
    """计算 MLP 的 DLA."""
    
    lm_head = model.lm_head
    model_dtype = next(model.parameters()).dtype
    norm = _get_norm(model)
    
    mlp_vec = mlp_output[0, -1, :].to(model.device, dtype=model_dtype)
    
    with torch.no_grad():
        if norm is not None:
            mlp_vec = norm(mlp_vec.unsqueeze(0)).squeeze(0)
        
        logits = lm_head(mlp_vec.unsqueeze(0))[0]
        
        dla_gold = float(logits[target_ids[gold]])
        dla_pred = float(logits[target_ids[pred]]) if pred else None
        
        opt_logits = [logits[target_ids[opt]].item() for opt in 'ABCD']
        sorted_opts = sorted(opt_logits, reverse=True)
        dla_margin = sorted_opts[0] - sorted_opts[1] if len(sorted_opts) > 1 else 0
    
    return {
        'dla_gold': dla_gold,
        'dla_pred': dla_pred,
        'dla_margin': dla_margin,
    }


# ============================================================
# Main Pipeline
# ============================================================

def load_data(data_path: str) -> List[Dict]:
    data = []
    with open(data_path, 'r') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def run_phase1(
    model_path: str,
    data_path: str,
    db_path: str,
    max_new_tokens: int = 768,
    checkpoint_interval: int = 10,
    resume: bool = True,
):
    """Phase 1 主函数."""
    
    # 检测是否为 PT (base) 模型
    is_pt_model = '-pt' in model_path.lower() or model_path.endswith('-pt')
    
    print("=" * 70)
    print("PHASE 1: 低维全量扫描")
    print("=" * 70)
    print(f"Model: {model_path}")
    print(f"Model type: {'PT (base)' if is_pt_model else 'IT (instruction-tuned)'}")
    print(f"Data: {data_path}")
    print(f"DB: {db_path}")
    print("=" * 70)
    
    # 初始化数据库
    db = Phase1DB(db_path)
    db.set_metadata("model_path", model_path)
    db.set_metadata("start_time", datetime.now().isoformat())
    
    # Resume
    start_idx = 0
    if resume:
        start_idx = db.get_last_idx() + 1
        if start_idx > 0:
            stats = db.get_stats()
            print(f"Resuming from {start_idx}, current: {stats}")
    
    # 加载模型
    print("\nLoading model...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    
    # 获取 ABCD token IDs
    target_ids = {}
    for letter in "ABCD":
        toks = tokenizer.encode(letter, add_special_tokens=False)
        target_ids[letter] = toks[0] if toks else None
    print(f"Target token IDs: {target_ids}")
    
    # 加载数据
    data = load_data(data_path)
    total = len(data)
    print(f"Total samples: {total}, starting from: {start_idx}")
    
    # Cache
    cache = LowDimCache()
    
    # 处理
    for i in tqdm(range(start_idx, total), initial=start_idx, total=total):
        item = data[i]
        question = item["question"]
        options = item["options"]
        gold = item["answer_idx"]
        
        # 注册 hooks
        handles, n_layers = register_hooks(model, cache)
        
        try:
            # === Forward (prompt only，收集激活) ===
            # For IT, keep the prefix out of user content and prefill assistant so answer is next token.
            prompt = format_prompt(
                question, options, include_final_answer_prefix=is_pt_model
            )
            input_ids = build_input_ids(
                tokenizer, prompt, is_pt_model, model.device, it_answer_prefill=True
            )
            
            prompt_len = input_ids.shape[1]
            
            with torch.no_grad():
                outputs = model(input_ids, output_attentions=False)
                final_logits = outputs.logits[0, -1, :]
            
            # === Scoring baseline (no generation) ===
            score_option_logits = torch.tensor([
                final_logits[target_ids[opt]].item() for opt in "ABCD"
            ])
            score_option_probs = torch.softmax(score_option_logits, dim=-1)
            probs_dict = {opt: float(score_option_probs[j]) for j, opt in enumerate("ABCD")}
            
            score_pred_idx = score_option_probs.argmax().item()
            score_pred = "ABCD"[score_pred_idx]
            score_p_pred = float(score_option_probs[score_pred_idx])
            score_p_gold = float(score_option_probs["ABCD".index(gold)])
            
            score_sorted = sorted(score_option_probs.tolist(), reverse=True)
            score_margin = score_sorted[0] - score_sorted[1]
            score_entropy = -sum(p * np.log(p + 1e-10) for p in score_option_probs.tolist())
            
            # 移除 hooks 后 generate
            for h in handles:
                h.remove()
            handles.clear()
            
            gen_outputs = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
            
            gen_tokens = gen_outputs.sequences[0][prompt_len:]
            token_strs = decode_token_strs(tokenizer, gen_tokens.tolist())
            pred, ans_token_idx, ans_token_str, ans_letter_offset, response = extract_answer_and_token(token_strs)
            
            # 若无法解析 Final Answer，回退到 scoring 预测
            if pred is None:
                pred = score_pred
            
            # 生成答案的置信度 (基于生成时 logprob)
            p_pred = None
            p_gold = None
            margin = None
            entropy = None
            if ans_token_idx is not None and ans_token_idx < len(gen_outputs.scores):
                step_logits = gen_outputs.scores[ans_token_idx][0]
                logprobs = torch.log_softmax(step_logits, dim=-1)
                token_id = int(gen_tokens[ans_token_idx].item())
                p_pred = float(torch.exp(logprobs[token_id]))
                
                # 构造同形态 A/B/C/D token ids
                letter_ids = build_letter_token_ids(tokenizer, ans_token_str or "", ans_letter_offset, target_ids)
                letter_probs = {L: float(torch.exp(logprobs[tid])) for L, tid in letter_ids.items()}
                
                if pred in letter_probs:
                    p_pred = letter_probs[pred]
                if gold in letter_probs:
                    p_gold = letter_probs[gold]
                
                # margin / entropy (only if all 4 letters are available)
                if all(L in letter_probs for L in "ABCD"):
                    vals = [letter_probs[L] for L in "ABCD"]
                    sorted_vals = sorted(vals, reverse=True)
                    margin = sorted_vals[0] - sorted_vals[1]
                    entropy = -sum(v * np.log(v + 1e-10) for v in vals)
            
            is_correct = (pred == gold)
            
            # === 存储行为层 ===
            db.insert_sample({
                'idx': i,
                'question_hash': question_hash(question),
                'gold': gold,
                'pred': pred,
                'is_correct': is_correct,
                'p_gold': p_gold,
                'p_pred': p_pred,
                'margin': margin,
                'entropy': entropy,
                'score_pred': score_pred,
                'score_p_gold': score_p_gold,
                'score_p_pred': score_p_pred,
                'score_margin': score_margin,
                'score_entropy': score_entropy,
                'response_text': response[:500],
                'prompt_len': prompt_len,
                'response_len': len(gen_tokens),
            })
            db.insert_option_probs(i, probs_dict)
            
            # === 存储 logit lens 轨迹 ===
            for layer_idx in range(n_layers):
                if layer_idx in cache.residual_post:
                    ll_data = compute_logit_lens(
                        model, cache.residual_post[layer_idx],
                        tokenizer, target_ids, gold, pred
                    )
                    db.insert_logit_lens(i, layer_idx, ll_data)
            
            # === 存储 DLA (per-head) ===
            for layer_idx in range(n_layers):
                if layer_idx in cache.attn_preproj:
                    dla_heads = compute_dla_head(
                        model, layer_idx, cache.attn_preproj[layer_idx],
                        target_ids, gold, pred
                    )
                    for hd in dla_heads:
                        db.insert_dla_head(
                            i, layer_idx, hd['head'],
                            hd['dla_gold'], hd['dla_pred'], hd['dla_margin']
                        )
                
                if layer_idx in cache.mlp_output:
                    dla_mlp = compute_dla_mlp(
                        model, cache.mlp_output[layer_idx],
                        target_ids, gold, pred
                    )
                    db.insert_dla_mlp(
                        i, layer_idx,
                        dla_mlp['dla_gold'], dla_mlp['dla_pred'], dla_mlp['dla_margin']
                    )
            
            db.commit()
            cache.clear()
            
        except Exception as e:
            print(f"\nError on sample {i}: {e}")
            import traceback
            traceback.print_exc()
        finally:
            for h in handles:
                h.remove()
        
        # Checkpoint
        if (i + 1) % checkpoint_interval == 0:
            stats = db.get_stats()
            print(f"\n[{i+1}/{total}] Acc: {stats['accuracy']:.2f}%, DB: {stats['db_size_mb']} MB")
        
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    # 完成
    db.set_metadata("end_time", datetime.now().isoformat())
    db.set_metadata("status", "completed")
    stats = db.get_stats()
    
    print("\n" + "=" * 70)
    print("PHASE 1 COMPLETE")
    print("=" * 70)
    print(f"Total: {stats['total_samples']}")
    print(f"Correct: {stats['correct']}")
    print(f"Accuracy: {stats['accuracy']:.2f}%")
    print(f"DB Size: {stats['db_size_mb']} MB")
    print("=" * 70)
    
    db.close()
    return stats


def main():
    parser = argparse.ArgumentParser(description="Phase 1: Low-dimensional full scan")
    parser.add_argument("--model", type=str, required=True, help="Model path")
    parser.add_argument("--data", type=str, default="data/medqa_us_test.jsonl")
    parser.add_argument("--db", type=str, required=True, help="Output database path")
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--checkpoint", type=int, default=10)
    parser.add_argument("--no-resume", action="store_true")
    
    args = parser.parse_args()
    
    run_phase1(
        model_path=args.model,
        data_path=args.data,
        db_path=args.db,
        max_new_tokens=args.max_tokens,
        checkpoint_interval=args.checkpoint,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
