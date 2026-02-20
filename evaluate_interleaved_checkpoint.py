#!/usr/bin/env python3
import argparse
import csv
import json
import os
from typing import Dict, List

import numpy as np
import torch

import train_addition_transformer_interleaved as inter


def save_failures(path: str, failures: List[Dict[str, object]]) -> None:
    if not failures:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["A", "B", "pred_tokens_rev", "pred", "pred_error", "truth"])
        writer.writeheader()
        writer.writerows(failures)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", type=str, required=True)
    p.add_argument("--checkpoint", type=str, default="best_model.pt")
    p.add_argument("--test_size", type=int, default=10000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--seed", type=int, default=424242)
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    config_path = os.path.join(args.run_dir, "config.json")
    with open(config_path) as f:
        cfg = json.load(f)

    device = inter.choose_device(args.device)

    model = inter.TinyGPT(
        vocab_size=inter.VOCAB_SIZE,
        block_size=inter.TRAIN_INPUT_LEN,
        n_layer=int(cfg["n_layer"]),
        d_model=int(cfg["d_model"]),
        n_head=int(cfg["n_head"]),
        d_ff=int(cfg["d_ff"]),
        dropout=float(cfg.get("dropout", 0.0)),
    ).to(device)

    ckpt_path = os.path.join(args.run_dir, args.checkpoint)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    rng = np.random.default_rng(args.seed)
    test_a, test_b = inter.sample_pairs(rng, args.test_size)
    metrics = inter.evaluate_exact_match(model, test_a, test_b, device, args.batch_size)

    out = {
        "run_dir": args.run_dir,
        "checkpoint": args.checkpoint,
        "test_size": args.test_size,
        "seed": args.seed,
        "device": str(device),
        "exact_match": float(metrics["exact_match"]),
        "correct": int(metrics["correct"]),
        "total": int(metrics["total"]),
        "per_digit_acc_lsd_to_msd": metrics["per_digit_acc_lsd_to_msd"],
        "failure_count": int(metrics["total"] - metrics["correct"]),
    }

    with open(os.path.join(args.run_dir, "test10k_metrics.json"), "w") as f:
        json.dump(out, f, indent=2)

    save_failures(os.path.join(args.run_dir, "test10k_failures.csv"), metrics["failure_examples"])

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
