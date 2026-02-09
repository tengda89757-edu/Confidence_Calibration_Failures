# Phase 1: PT
  python run_experiment.py phase1 \
    --model models/medgemma-4b-pt \
    --data data/medqa_us_test.jsonl \
    --db outputs/phase1/pt.db \
    --checkpoint 100

  # Phase 1: IT
  python run_experiment.py phase1 \
    --model models/medgemma-4b-it \
    --data data/medqa_us_test.jsonl \
    --db outputs/phase1/it.db \
    --checkpoint 100

  # Analyze
  python run_experiment.py analyze \
    --pt-db outputs/phase1/pt.db \
    --it-db outputs/phase1/it.db

  # 4) Phase 2: Causal (全量样本选择 + top-k=20)
  python run_experiment.py phase2 \
  --pt-model models/medgemma-4b-pt \
  --it-model models/medgemma-4b-it \
  --pt-db outputs/phase1/pt.db \
  --it-db outputs/phase1/it.db \
  --output-db outputs/phase2/causal.db \
  --n-hce 100 \
  --n-correct 50 \
  --n-boundary 50 \
  --top-k 30

  说明

  - Phase 1 自动断点续跑（默认开启）。
  - Phase 2 已支持断点续跑（样本做完就跳过）。
  - 如果要强制从头跑 Phase 1，增加 --no-resume。