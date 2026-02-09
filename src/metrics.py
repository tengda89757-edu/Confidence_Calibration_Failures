"""
Calibration and Performance Metrics for Medical QA

ECE (Expected Calibration Error): 预测置信度与实际准确率的偏差
Brier Score: 概率预测的均方误差
HCE (High-Confidence Error Rate): 高置信错误占比 - 临床风险指标
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from scipy import stats


def compute_ece(confidences: np.ndarray, accuracies: np.ndarray, 
                n_bins: int = 10) -> Tuple[float, Dict]:
    """
    计算 Expected Calibration Error.
    
    ECE = Σ (|bin| / n) * |acc(bin) - conf(bin)|
    
    Args:
        confidences: 预测置信度 [N]
        accuracies: 是否正确 (0/1) [N]
        n_bins: bin 数量
    
    Returns:
        ece: ECE 值
        details: 每个 bin 的详细信息
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_details = []
    ece = 0.0
    n = len(confidences)
    
    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (confidences > low) & (confidences <= high)
        bin_size = mask.sum()
        
        if bin_size > 0:
            bin_acc = accuracies[mask].mean()
            bin_conf = confidences[mask].mean()
            bin_ece = abs(bin_acc - bin_conf) * (bin_size / n)
            ece += bin_ece
            bin_details.append({
                'bin': i,
                'range': (low, high),
                'count': int(bin_size),
                'accuracy': float(bin_acc),
                'confidence': float(bin_conf),
                'gap': float(bin_acc - bin_conf),
            })
    
    return float(ece), {'bins': bin_details, 'n_bins': n_bins}


def compute_brier(probs: np.ndarray, labels: np.ndarray) -> float:
    """
    计算 Brier Score.
    
    Brier = (1/n) Σ (p_i - y_i)^2
    
    Lower is better. Range: [0, 1]
    
    Args:
        probs: 预测的正确类别概率 [N]
        labels: 真实标签 (0/1) [N]
    """
    return float(np.mean((probs - labels) ** 2))


def compute_hce(confidences: np.ndarray, accuracies: np.ndarray,
                threshold: float = 0.8) -> Dict:
    """
    计算 High-Confidence Error Rate (HCE).
    
    HCE = (高置信错误数) / (高置信预测总数)
    
    这是临床风险最相关的指标：模型"自信但错误"的频率。
    
    Args:
        confidences: 预测置信度 [N]
        accuracies: 是否正确 (0/1) [N]
        threshold: 高置信阈值 (default 0.8)
    
    Returns:
        dict with HCE and related stats
    """
    high_conf_mask = confidences >= threshold
    n_high_conf = high_conf_mask.sum()
    
    if n_high_conf == 0:
        return {
            'hce': 0.0,
            'threshold': threshold,
            'n_high_conf': 0,
            'n_high_conf_errors': 0,
            'n_total': len(confidences),
        }
    
    high_conf_errors = ((high_conf_mask) & (accuracies == 0)).sum()
    hce = high_conf_errors / n_high_conf
    
    return {
        'hce': float(hce),
        'threshold': threshold,
        'n_high_conf': int(n_high_conf),
        'n_high_conf_errors': int(high_conf_errors),
        'n_total': len(confidences),
        'high_conf_rate': float(n_high_conf / len(confidences)),
    }


def mcnemar_test(pt_correct: np.ndarray, it_correct: np.ndarray) -> Dict:
    """
    McNemar's Test for paired binary outcomes.
    
    用于比较 PT vs IT 在同一题目上的正确率差异是否显著。
    
    Args:
        pt_correct: PT 模型的正确性 (0/1) [N]
        it_correct: IT 模型的正确性 (0/1) [N]
    
    Returns:
        dict with test statistic, p-value, and contingency table
    """
    # Contingency table:
    # PT\IT | Correct | Wrong
    # Correct |   a    |   b
    # Wrong   |   c    |   d
    
    a = ((pt_correct == 1) & (it_correct == 1)).sum()  # Both correct
    b = ((pt_correct == 1) & (it_correct == 0)).sum()  # PT correct, IT wrong
    c = ((pt_correct == 0) & (it_correct == 1)).sum()  # PT wrong, IT correct
    d = ((pt_correct == 0) & (it_correct == 0)).sum()  # Both wrong
    
    # McNemar statistic (with continuity correction)
    if b + c == 0:
        statistic = 0.0
        p_value = 1.0
    else:
        statistic = (abs(b - c) - 1) ** 2 / (b + c)
        p_value = 1 - stats.chi2.cdf(statistic, df=1)
    
    return {
        'statistic': float(statistic),
        'p_value': float(p_value),
        'contingency': {
            'both_correct': int(a),
            'pt_only': int(b),
            'it_only': int(c),
            'both_wrong': int(d),
        },
        'pt_accuracy': float((a + b) / (a + b + c + d)),
        'it_accuracy': float((a + c) / (a + b + c + d)),
        'difference': float((a + c) / (a + b + c + d) - (a + b) / (a + b + c + d)),
    }


def bootstrap_ci(metric_func, data: Dict[str, np.ndarray], 
                 n_bootstrap: int = 1000, 
                 ci_level: float = 0.95) -> Dict:
    """
    Bootstrap confidence interval for any metric.
    
    Args:
        metric_func: 计算指标的函数，接受 data dict
        data: 数据字典
        n_bootstrap: bootstrap 次数
        ci_level: 置信水平
    
    Returns:
        dict with point estimate, CI, and bootstrap distribution
    """
    n = len(list(data.values())[0])
    bootstrap_values = []
    
    for _ in range(n_bootstrap):
        idx = np.random.choice(n, n, replace=True)
        boot_data = {k: v[idx] for k, v in data.items()}
        bootstrap_values.append(metric_func(boot_data))
    
    bootstrap_values = np.array(bootstrap_values)
    point_estimate = metric_func(data)
    
    alpha = 1 - ci_level
    ci_low = np.percentile(bootstrap_values, alpha / 2 * 100)
    ci_high = np.percentile(bootstrap_values, (1 - alpha / 2) * 100)
    
    return {
        'estimate': float(point_estimate),
        'ci_low': float(ci_low),
        'ci_high': float(ci_high),
        'ci_level': ci_level,
        'std': float(bootstrap_values.std()),
    }


def paired_bootstrap_difference(metric_func, 
                                 pt_data: Dict[str, np.ndarray],
                                 it_data: Dict[str, np.ndarray],
                                 n_bootstrap: int = 1000,
                                 ci_level: float = 0.95) -> Dict:
    """
    配对 bootstrap 检验两个模型指标差异。
    
    Args:
        metric_func: 计算指标的函数
        pt_data: PT 模型数据
        it_data: IT 模型数据
        n_bootstrap: bootstrap 次数
        ci_level: 置信水平
    
    Returns:
        dict with difference estimate, CI, and p-value
    """
    n = len(list(pt_data.values())[0])
    differences = []
    
    for _ in range(n_bootstrap):
        idx = np.random.choice(n, n, replace=True)
        pt_boot = {k: v[idx] for k, v in pt_data.items()}
        it_boot = {k: v[idx] for k, v in it_data.items()}
        diff = metric_func(it_boot) - metric_func(pt_boot)
        differences.append(diff)
    
    differences = np.array(differences)
    point_diff = metric_func(it_data) - metric_func(pt_data)
    
    alpha = 1 - ci_level
    ci_low = np.percentile(differences, alpha / 2 * 100)
    ci_high = np.percentile(differences, (1 - alpha / 2) * 100)
    
    # Two-sided p-value: 零假设是差异为 0
    p_value = 2 * min(
        (differences <= 0).mean(),
        (differences >= 0).mean()
    )
    
    return {
        'difference': float(point_diff),
        'ci_low': float(ci_low),
        'ci_high': float(ci_high),
        'ci_level': ci_level,
        'p_value': float(p_value),
        'significant': ci_low > 0 or ci_high < 0,  # CI 不包含 0
    }


# ============================================================
# Convenience wrappers for bootstrap
# ============================================================

def accuracy_func(data: Dict) -> float:
    return data['correct'].mean()


def ece_func(data: Dict) -> float:
    ece, _ = compute_ece(data['confidence'], data['correct'])
    return ece


def brier_func(data: Dict) -> float:
    return compute_brier(data['p_gold'], data['correct'])


def hce_func(data: Dict, threshold: float = 0.8) -> float:
    result = compute_hce(data['confidence'], data['correct'], threshold)
    return result['hce']
