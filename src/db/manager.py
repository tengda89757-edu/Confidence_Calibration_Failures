"""Database Manager for Phase 1 & Phase 2 Analysis."""

import sqlite3
import json
import zlib
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Any

import numpy as np

from .schema import get_phase1_schema, get_phase2_schema


class Phase1DB:
    """Phase 1 低维全量扫描数据库管理器."""
    
    def __init__(self, db_path: str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()
    
    def _init_schema(self):
        self.conn.executescript(get_phase1_schema())
        self.conn.commit()
        # Backward-compatible schema upgrades for existing DBs
        self._ensure_columns("samples", {
            "score_pred": "TEXT",
            "score_p_gold": "REAL",
            "score_p_pred": "REAL",
            "score_margin": "REAL",
            "score_entropy": "REAL",
        })

    def _ensure_columns(self, table: str, columns: Dict[str, str]):
        existing = {row[1] for row in self.conn.execute(f"PRAGMA table_info({table})")}
        for name, col_type in columns.items():
            if name not in existing:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {col_type}")
        self.conn.commit()
    
    def set_metadata(self, key: str, value: str):
        self.conn.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
            (key, value)
        )
        self.conn.commit()
    
    def get_metadata(self, key: str) -> Optional[str]:
        cur = self.conn.execute("SELECT value FROM metadata WHERE key = ?", (key,))
        row = cur.fetchone()
        return row[0] if row else None
    
    def get_last_idx(self) -> int:
        cur = self.conn.execute("SELECT MAX(idx) FROM samples")
        row = cur.fetchone()
        return row[0] if row[0] is not None else -1
    
    def insert_sample(self, data: Dict[str, Any]):
        """插入样本行为层数据."""
        self.conn.execute("""
            INSERT OR REPLACE INTO samples 
            (idx, question_hash, gold, pred, is_correct, p_gold, p_pred, 
             margin, entropy, score_pred, score_p_gold, score_p_pred, score_margin, score_entropy,
             response_text, prompt_len, response_len)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data['idx'],
            data.get('question_hash'),
            data['gold'],
            data.get('pred'),
            int(data.get('is_correct', 0)),
            data.get('p_gold'),
            data.get('p_pred'),
            data.get('margin'),
            data.get('entropy'),
            data.get('score_pred'),
            data.get('score_p_gold'),
            data.get('score_p_pred'),
            data.get('score_margin'),
            data.get('score_entropy'),
            data.get('response_text', '')[:1000],
            data.get('prompt_len'),
            data.get('response_len'),
        ))
    
    def insert_option_probs(self, idx: int, probs: Dict[str, float]):
        """插入四选项概率."""
        self.conn.execute("""
            INSERT OR REPLACE INTO option_probs (sample_idx, p_A, p_B, p_C, p_D)
            VALUES (?, ?, ?, ?, ?)
        """, (idx, probs.get('A'), probs.get('B'), probs.get('C'), probs.get('D')))
    
    def insert_logit_lens(self, idx: int, layer: int, data: Dict[str, Any]):
        """插入单层 logit lens 数据."""
        self.conn.execute("""
            INSERT OR REPLACE INTO logit_lens_trajectory
            (sample_idx, layer, logit_gold, logit_pred, margin, p_gold, 
             rank_gold, top1_token, top1_prob)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            idx, layer,
            data.get('logit_gold'),
            data.get('logit_pred'),
            data.get('margin'),
            data.get('p_gold'),
            data.get('rank_gold'),
            data.get('top1_token'),
            data.get('top1_prob'),
        ))
    
    def insert_dla_head(self, idx: int, layer: int, head: int, 
                        dla_gold: float, dla_pred: float, dla_margin: float):
        """插入单头 DLA 分数."""
        self.conn.execute("""
            INSERT OR REPLACE INTO dla_head_scores
            (sample_idx, layer, head, dla_gold, dla_pred, dla_margin)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (idx, layer, head, dla_gold, dla_pred, dla_margin))
    
    def insert_dla_mlp(self, idx: int, layer: int,
                       dla_gold: float, dla_pred: float, dla_margin: float):
        """插入 MLP DLA 分数."""
        self.conn.execute("""
            INSERT OR REPLACE INTO dla_mlp_scores
            (sample_idx, layer, dla_gold, dla_pred, dla_margin)
            VALUES (?, ?, ?, ?, ?)
        """, (idx, layer, dla_gold, dla_pred, dla_margin))
    
    def commit(self):
        self.conn.commit()
    
    def close(self):
        self.conn.close()
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息."""
        cur = self.conn.execute("SELECT COUNT(*), SUM(is_correct) FROM samples")
        total, correct = cur.fetchone()
        total = total or 0
        correct = correct or 0
        
        db_size = self.db_path.stat().st_size / (1024 * 1024) if self.db_path.exists() else 0
        
        return {
            "total_samples": total,
            "correct": correct,
            "accuracy": correct / total * 100 if total > 0 else 0,
            "db_size_mb": round(db_size, 2),
        }
    
    # ========== 查询方法 ==========
    
    def get_hce_samples(self, threshold: float = 0.8) -> List[Dict]:
        """获取高置信错误 (HCE) 样本."""
        cur = self.conn.execute("""
            SELECT idx, gold, pred, p_pred, margin
            FROM samples 
            WHERE is_correct = 0 AND p_pred >= ?
            ORDER BY p_pred DESC
        """, (threshold,))
        return [dict(zip(['idx', 'gold', 'pred', 'p_pred', 'margin'], row)) 
                for row in cur.fetchall()]
    
    def get_decision_depth(self) -> List[Dict]:
        """获取每个样本的 decision depth (首次 rank_gold = 1 的层)."""
        cur = self.conn.execute("""
            SELECT sample_idx, MIN(layer) as decision_layer
            FROM logit_lens_trajectory
            WHERE rank_gold = 1
            GROUP BY sample_idx
        """)
        return [{'idx': row[0], 'decision_layer': row[1]} for row in cur.fetchall()]
    
    def get_top_dla_heads(self, k: int = 20, metric: str = 'dla_margin') -> List[Dict]:
        """获取 top-K DLA heads (跨所有样本的平均)."""
        cur = self.conn.execute(f"""
            SELECT layer, head, AVG(ABS({metric})) as mean_score
            FROM dla_head_scores
            GROUP BY layer, head
            ORDER BY mean_score DESC
            LIMIT ?
        """, (k,))
        return [{'layer': row[0], 'head': row[1], 'mean_score': row[2]} 
                for row in cur.fetchall()]


class Phase2DB:
    """Phase 2 因果验证数据库管理器."""
    
    def __init__(self, db_path: str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()
    
    def _init_schema(self):
        self.conn.executescript(get_phase2_schema())
        self.conn.commit()
    
    def insert_selected_sample(self, idx: int, category: str, 
                                p_pred: float, is_correct: int, reason: str = ""):
        self.conn.execute("""
            INSERT OR REPLACE INTO selected_samples
            (sample_idx, category, p_pred, is_correct, selection_reason)
            VALUES (?, ?, ?, ?, ?)
        """, (idx, category, p_pred, is_correct, reason))
        self.conn.commit()
    
    def insert_intervention(self, data: Dict[str, Any]):
        """插入干预结果."""
        self.conn.execute("""
            INSERT OR REPLACE INTO interventions
            (sample_idx, intervention_type, target_type, layer, head,
             baseline_p_gold, post_p_gold, delta_p_gold,
             baseline_p_pred, post_p_pred, delta_p_pred,
             flipped, flip_direction)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data['sample_idx'],
            data['intervention_type'],
            data['target_type'],
            data['layer'],
            data.get('head'),
            data.get('baseline_p_gold'),
            data.get('post_p_gold'),
            data.get('delta_p_gold'),
            data.get('baseline_p_pred'),
            data.get('post_p_pred'),
            data.get('delta_p_pred'),
            int(data.get('flipped', 0)),
            data.get('flip_direction'),
        ))
    
    def insert_activation(self, idx: int, layer: int, component: str, 
                          arr: np.ndarray):
        """插入压缩的高维激活."""
        compressed = zlib.compress(arr.astype(np.float16).tobytes(), level=6)
        self.conn.execute("""
            INSERT OR REPLACE INTO activations
            (sample_idx, layer, component, data, shape)
            VALUES (?, ?, ?, ?, ?)
        """, (idx, layer, component, compressed, json.dumps(list(arr.shape))))
    
    def get_activation(self, idx: int, layer: int, component: str) -> Optional[np.ndarray]:
        """读取激活."""
        cur = self.conn.execute("""
            SELECT data, shape FROM activations
            WHERE sample_idx = ? AND layer = ? AND component = ?
        """, (idx, layer, component))
        row = cur.fetchone()
        if row is None:
            return None
        data, shape = row
        arr = np.frombuffer(zlib.decompress(data), dtype=np.float16)
        return arr.reshape(json.loads(shape))
    
    def insert_circuit_candidate(self, data: Dict[str, Any]):
        """插入 circuit 候选."""
        self.conn.execute("""
            INSERT INTO circuit_candidates
            (layer, head, component_type, role, mean_dla_diff, 
             correlation_hce, rank, causal_effect_mean, causal_effect_std, flip_rate)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data['layer'],
            data.get('head'),
            data['component_type'],
            data.get('role'),
            data.get('mean_dla_diff'),
            data.get('correlation_hce'),
            data.get('rank'),
            data.get('causal_effect_mean'),
            data.get('causal_effect_std'),
            data.get('flip_rate'),
        ))
    
    def commit(self):
        self.conn.commit()
    
    def close(self):
        self.conn.close()
    
    def get_intervention_summary(self) -> Dict[str, Any]:
        """汇总干预效果."""
        cur = self.conn.execute("""
            SELECT intervention_type, target_type, 
                   COUNT(*) as n,
                   AVG(delta_p_gold) as mean_delta,
                   SUM(flipped) as n_flipped
            FROM interventions
            GROUP BY intervention_type, target_type
        """)
        results = []
        for row in cur.fetchall():
            results.append({
                'intervention': row[0],
                'target': row[1],
                'n': row[2],
                'mean_delta_p_gold': row[3],
                'flip_rate': row[4] / row[2] if row[2] > 0 else 0,
            })
        return results


def question_hash(question: str) -> str:
    """生成问题的 hash，用于 PT/IT 配对."""
    return hashlib.md5(question.encode()).hexdigest()[:16]
