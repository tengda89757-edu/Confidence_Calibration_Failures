#!/usr/bin/env python3
"""
Sanity check: ensure answer letter is the first generated token after "Final Answer: (".
"""

import argparse
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.phase1_lowdim import format_prompt, load_data, build_input_ids


def _is_pt_model(model_path: str) -> bool:
    return "-pt" in model_path.lower() or model_path.endswith("-pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="model path")
    parser.add_argument("--data", default="data/test_small.jsonl", help="data jsonl")
    parser.add_argument("--n", type=int, default=5, help="num samples")
    args = parser.parse_args()

    is_pt_model = _is_pt_model(args.model)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    # target ids for A/B/C/D
    target_ids = {}
    for letter in "ABCD":
        toks = tokenizer.encode(letter, add_special_tokens=False)
        target_ids[letter] = toks[0] if toks else None

    data = load_data(args.data)
    n = min(args.n, len(data))

    total = 0
    letter_count = 0
    match_count = 0

    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    print(f"Model: {args.model}")
    print(f"Type: {'PT' if is_pt_model else 'IT'}")
    print(f"Data: {args.data} (n={n})\n")

    for i in range(n):
        item = data[i]
        question = item["question"]
        options = item["options"]

        prompt = format_prompt(
            question, options, include_final_answer_prefix=is_pt_model
        )
        input_ids = build_input_ids(
            tokenizer, prompt, is_pt_model, model.device, it_answer_prefill=True
        )

        with torch.no_grad():
            outputs = model(input_ids)
            logits = outputs.logits[0, -1, :]

        option_logits = torch.tensor([
            logits[target_ids[opt]].item() for opt in "ABCD"
        ])
        option_probs = torch.softmax(option_logits, dim=-1).tolist()
        baseline_pred = "ABCD"[int(torch.argmax(option_logits))]

        gen = model.generate(
            input_ids,
            max_new_tokens=1,
            do_sample=False,
            pad_token_id=pad_id,
            return_dict_in_generate=True,
            output_scores=False,
        )
        gen_token_id = gen.sequences[0, input_ids.shape[1]]
        gen_token_str = tokenizer.decode([int(gen_token_id)], skip_special_tokens=True)

        m = re.search(r"[A-Da-d]", gen_token_str)
        gen_letter = m.group(0).upper() if m else None

        total += 1
        if gen_letter:
            letter_count += 1
        if gen_letter == baseline_pred:
            match_count += 1

        print(f"[{i}] token={repr(gen_token_str)} gen_letter={gen_letter} baseline_pred={baseline_pred} probs={['%.3f'%p for p in option_probs]}")

    print("\nSummary:")
    print(f"  first-token-has-letter: {letter_count}/{total} ({letter_count/total*100:.1f}%)")
    print(f"  first-token-matches-baseline: {match_count}/{total} ({match_count/total*100:.1f}%)")


if __name__ == "__main__":
    main()
