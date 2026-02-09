#!/usr/bin/env python3
"""
最小规模端到端测试: Phase 1 + Phase 2

实验设计验证:
- PT vs IT 模型对比
- Prompt 格式符合 MedGemma 技术报告
- Phase 1: 低维全量扫描 (DLA, logit lens)
- Phase 2: 因果验证 (zero ablation, PT→IT patching)
"""

import subprocess
import sys
import shutil
from pathlib import Path

# 配置
TEST_DIR = Path("outputs/test_pipeline")
N_SAMPLES = 3  # 最小测试样本数 (3个例子)

def run_cmd(cmd, desc):
    print(f"\n{'='*60}")
    print(f">>> {desc}")
    print(f"{'='*60}")
    print(f"$ {cmd}\n")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"FAILED: {desc}")
        sys.exit(1)
    return result

def main():
    # 清理测试目录
    if TEST_DIR.exists():
        shutil.rmtree(TEST_DIR)
    TEST_DIR.mkdir(parents=True)
    
    # 创建小数据集
    print("\n[0/4] Creating minimal test dataset...")
    import json
    data_path = Path("data/medqa_us_test.jsonl")
    test_data_path = TEST_DIR / "test_data.jsonl"
    
    with open(data_path) as f:
        lines = [next(f) for _ in range(N_SAMPLES)]
    with open(test_data_path, 'w') as f:
        f.writelines(lines)
    print(f"  Created {test_data_path} with {N_SAMPLES} samples")
    
    # Phase 1: PT model
    run_cmd(
        f"python run_experiment.py phase1 "
        f"--model models/medgemma-4b-pt "
        f"--data {test_data_path} "
        f"--db {TEST_DIR}/pt.db "
        f"--checkpoint 100",
        "Phase 1: PT model"
    )
    
    # Phase 1: IT model
    run_cmd(
        f"python run_experiment.py phase1 "
        f"--model models/medgemma-4b-it "
        f"--data {test_data_path} "
        f"--db {TEST_DIR}/it.db "
        f"--checkpoint 100",
        "Phase 1: IT model"
    )
    
    # Analyze
    run_cmd(
        f"python run_experiment.py analyze "
        f"--pt-db {TEST_DIR}/pt.db "
        f"--it-db {TEST_DIR}/it.db",
        "Analysis: PT vs IT"
    )
    
    # Phase 2
    run_cmd(
        f"python run_experiment.py phase2 "
        f"--pt-model models/medgemma-4b-pt "
        f"--it-model models/medgemma-4b-it "
        f"--data {test_data_path} "
        f"--pt-db {TEST_DIR}/pt.db "
        f"--it-db {TEST_DIR}/it.db "
        f"--output-db {TEST_DIR}/causal.db "
        f"--n-hce 2 --n-correct 1 --n-boundary 1 --top-k 5",
        "Phase 2: Causal verification"
    )
    
    print("\n" + "="*60)
    print("✓ ALL TESTS PASSED!")
    print("="*60)
    print(f"\nOutputs in: {TEST_DIR}/")
    print("  - pt.db: Phase 1 PT results")
    print("  - it.db: Phase 1 IT results") 
    print("  - causal.db: Phase 2 results")

if __name__ == "__main__":
    main()
