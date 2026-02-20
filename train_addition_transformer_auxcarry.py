#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


DIGIT_TOKENS = [str(i) for i in range(10)]
SPECIAL_TOKENS = ["+", "=", "c0", "c1"]
TOKENS = DIGIT_TOKENS + SPECIAL_TOKENS
TOKEN_TO_ID = {t: i for i, t in enumerate(TOKENS)}
ID_TO_TOKEN = {i: t for t, i in TOKEN_TO_ID.items()}
VOCAB_SIZE = len(TOKENS)

MAX_OPERAND_DIGITS = 10
MAX_SUM_DIGITS = 11
PROMPT_LEN = MAX_OPERAND_DIGITS + 1 + MAX_OPERAND_DIGITS + 1
OUTPUT_LEN = MAX_SUM_DIGITS * 2  # digit_i then carry_i
FULL_LEN = PROMPT_LEN + OUTPUT_LEN
TRAIN_INPUT_LEN = FULL_LEN - 1
LOSS_START_IDX = PROMPT_LEN - 1
MAX_INT = 10_000_000_000

POW10_10 = np.array([10**i for i in range(MAX_OPERAND_DIGITS)], dtype=np.int64)
POW10_11 = np.array([10**i for i in range(MAX_SUM_DIGITS)], dtype=np.int64)
TORCH_POW10_11 = torch.tensor(POW10_11, dtype=torch.long)


@dataclass
class Config:
    run_name: str
    out_dir: str
    seed: int
    device: str
    train_steps: int
    batch_size: int
    eval_interval: int
    val_size: int
    test_size: int
    lr: float
    min_lr: float
    warmup_steps: int
    weight_decay: float
    grad_clip: float
    dropout: float
    n_layer: int
    d_model: int
    n_head: int
    d_ff: int


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def int_to_rev_digits_np(values: np.ndarray, n_digits: int) -> np.ndarray:
    powers = POW10_10 if n_digits == MAX_OPERAND_DIGITS else POW10_11
    return ((values[:, None] // powers[None, :]) % 10).astype(np.int64)


def build_output_with_carry(a_digits: np.ndarray, b_digits: np.ndarray) -> np.ndarray:
    n = a_digits.shape[0]
    out = np.zeros((n, OUTPUT_LEN), dtype=np.int64)
    carry = np.zeros((n,), dtype=np.int64)

    for i in range(MAX_SUM_DIGITS):
        ai = a_digits[:, i] if i < MAX_OPERAND_DIGITS else 0
        bi = b_digits[:, i] if i < MAX_OPERAND_DIGITS else 0
        total = ai + bi + carry
        digit = total % 10
        carry = total // 10

        out[:, 2 * i] = digit
        out[:, 2 * i + 1] = np.where(carry == 1, TOKEN_TO_ID["c1"], TOKEN_TO_ID["c0"])

    return out


def build_full_tokens(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_digits = int_to_rev_digits_np(a, MAX_OPERAND_DIGITS)
    b_digits = int_to_rev_digits_np(b, MAX_OPERAND_DIGITS)
    output = build_output_with_carry(a_digits, b_digits)

    n = a.shape[0]
    full = np.zeros((n, FULL_LEN), dtype=np.int64)
    full[:, :MAX_OPERAND_DIGITS] = a_digits
    full[:, MAX_OPERAND_DIGITS] = TOKEN_TO_ID["+"]
    full[:, MAX_OPERAND_DIGITS + 1 : MAX_OPERAND_DIGITS + 1 + MAX_OPERAND_DIGITS] = b_digits
    full[:, PROMPT_LEN - 1] = TOKEN_TO_ID["="]
    full[:, PROMPT_LEN:] = output
    return full


def preprocess(a: int, b: int) -> List[int]:
    a_digits = [int((a // (10**i)) % 10) for i in range(MAX_OPERAND_DIGITS)]
    b_digits = [int((b // (10**i)) % 10) for i in range(MAX_OPERAND_DIGITS)]
    return a_digits + [TOKEN_TO_ID["+"]] + b_digits + [TOKEN_TO_ID["="]]


def postprocess(output_tokens: List[int]) -> str:
    if len(output_tokens) != OUTPUT_LEN:
        raise ValueError(f"Expected exactly {OUTPUT_LEN} output tokens")

    digits = []
    for i in range(MAX_SUM_DIGITS):
        t = output_tokens[2 * i]
        if t < 0 or t > 9:
            raise ValueError("Digit slot contains non-digit token")
        digits.append(t)

    value = 0
    for i, d in enumerate(digits):
        value += d * (10**i)
    return str(value)


def sample_pairs(rng: np.random.Generator, n: int) -> Tuple[np.ndarray, np.ndarray]:
    a = rng.integers(0, MAX_INT, size=n, dtype=np.int64)
    b = rng.integers(0, MAX_INT, size=n, dtype=np.int64)
    return a, b


def batch_from_pairs(a: np.ndarray, b: np.ndarray, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    full = build_full_tokens(a, b)
    x = torch.from_numpy(full[:, :-1]).long().to(device)
    y = torch.from_numpy(full[:, 1:]).long().to(device)
    mask = torch.zeros((TRAIN_INPUT_LEN,), dtype=torch.float32, device=device)
    mask[LOSS_START_IDX:] = 1.0
    return x, y, mask


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, dropout: float, block_size: int):
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, block_size, block_size), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, t, d_model = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(d_model, dim=-1)

        q = q.view(bsz, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(bsz, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(bsz, t, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(~self.causal_mask[:, :, :t, :t], -1e4)
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)

        y = att @ v
        y = y.transpose(1, 2).contiguous().view(bsz, t, d_model)
        y = self.resid_drop(self.proj(y))
        return y


class Block(nn.Module):
    def __init__(self, d_model: int, n_head: int, d_ff: int, dropout: float, block_size: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, dropout, block_size)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size: int, block_size: int, n_layer: int, d_model: int, n_head: int, d_ff: int, dropout: float):
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(d_model, n_head, d_ff, dropout, block_size) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.token_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        bsz, t = idx.shape
        if t > self.block_size:
            raise ValueError(f"Sequence length {t} exceeds block size {self.block_size}")
        pos = torch.arange(0, t, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(pos)[None, :, :]
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)
        return logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def make_lr_fn(cfg: Config):
    def get_lr(step: int) -> float:
        if step < cfg.warmup_steps:
            return cfg.lr * float(step + 1) / float(max(1, cfg.warmup_steps))
        if step >= cfg.train_steps:
            return cfg.min_lr
        progress = (step - cfg.warmup_steps) / float(max(1, cfg.train_steps - cfg.warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.min_lr + cosine * (cfg.lr - cfg.min_lr)

    return get_lr


def train_step(model: nn.Module, opt: torch.optim.Optimizer, x: torch.Tensor, y: torch.Tensor, loss_mask: torch.Tensor, grad_clip: float) -> float:
    model.train()
    logits = model(x)
    loss_flat = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none")
    loss_matrix = loss_flat.view(x.size(0), x.size(1))
    loss = (loss_matrix * loss_mask[None, :]).sum() / (loss_mask.sum() * x.size(0))

    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    opt.step()
    return float(loss.item())


@torch.no_grad()
def generate_output_tokens(model: nn.Module, prompt_tokens: torch.Tensor) -> torch.Tensor:
    model.eval()
    ctx = prompt_tokens
    outputs: List[torch.Tensor] = []
    for _ in range(OUTPUT_LEN):
        logits = model(ctx)
        nxt = torch.argmax(logits[:, -1, :], dim=-1)
        outputs.append(nxt)
        ctx = torch.cat([ctx, nxt[:, None]], dim=1)
    return torch.stack(outputs, dim=1)


@torch.no_grad()
def evaluate_exact_match(model: nn.Module, a: np.ndarray, b: np.ndarray, device: torch.device, batch_size: int) -> Dict[str, object]:
    total = a.shape[0]
    correct = 0
    per_digit_correct = np.zeros((MAX_SUM_DIGITS,), dtype=np.int64)
    failures = []

    pow10 = TORCH_POW10_11.to(device)

    for i in range(0, total, batch_size):
        aa = a[i : i + batch_size]
        bb = b[i : i + batch_size]
        full = build_full_tokens(aa, bb)
        prompt = torch.from_numpy(full[:, :PROMPT_LEN]).long().to(device)

        pred_out = generate_output_tokens(model, prompt)
        pred_digits = pred_out[:, 0::2]
        digit_valid = (pred_digits >= 0) & (pred_digits <= 9)
        all_valid = digit_valid.all(dim=1)

        pred_vals = (pred_digits.clamp(0, 9).long() * pow10[None, :]).sum(dim=1)
        true_vals = torch.from_numpy((aa + bb).astype(np.int64)).to(device)
        pred_vals = torch.where(all_valid, pred_vals, torch.full_like(pred_vals, -1))

        eq = pred_vals == true_vals
        correct += int(eq.sum().item())

        true_digits = torch.from_numpy(int_to_rev_digits_np(aa + bb, MAX_SUM_DIGITS)).to(device)
        per_digit_correct += (pred_digits == true_digits).sum(dim=0).cpu().numpy().astype(np.int64)

        if len(failures) < 32:
            bad_idx = torch.where(~eq)[0].tolist()
            for bi in bad_idx:
                if len(failures) >= 32:
                    break
                pred_token_list = pred_out[bi].detach().cpu().tolist()
                pred_number = None
                pred_err = None
                try:
                    pred_number = postprocess(pred_token_list)
                except Exception as exc:
                    pred_err = str(exc)
                failures.append(
                    {
                        "A": int(aa[bi]),
                        "B": int(bb[bi]),
                        "pred_tokens": " ".join(ID_TO_TOKEN.get(int(t), "?") for t in pred_token_list),
                        "pred": pred_number,
                        "pred_error": pred_err,
                        "truth": str(int(aa[bi] + bb[bi])),
                    }
                )

    exact = correct / float(total)
    per_digit_acc = (per_digit_correct / float(total)).tolist()
    return {
        "exact_match": exact,
        "total": total,
        "correct": correct,
        "per_digit_acc_lsd_to_msd": per_digit_acc,
        "failure_examples": failures,
    }


def save_csv(path: str, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_curves(log_rows: List[Dict[str, float]], out_path: str) -> None:
    steps = [r["step"] for r in log_rows]
    losses = [r["train_loss"] for r in log_rows]
    val_acc = [r["val_exact_match"] for r in log_rows]

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(steps, losses, marker="o", linewidth=1)
    plt.xlabel("Step")
    plt.ylabel("Train Loss")
    plt.title("Training Loss")
    plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(steps, val_acc, marker="o", linewidth=1)
    plt.xlabel("Step")
    plt.ylabel("Validation Exact-Match")
    plt.title("Validation Exact-Match")
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def run(cfg: Config) -> None:
    set_seed(cfg.seed)
    device = choose_device(cfg.device)
    os.makedirs(cfg.out_dir, exist_ok=True)
    run_dir = os.path.join(cfg.out_dir, cfg.run_name)
    os.makedirs(run_dir, exist_ok=True)

    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    model = TinyGPT(
        vocab_size=VOCAB_SIZE,
        block_size=TRAIN_INPUT_LEN,
        n_layer=cfg.n_layer,
        d_model=cfg.d_model,
        n_head=cfg.n_head,
        d_ff=cfg.d_ff,
        dropout=cfg.dropout,
    ).to(device)

    param_count = count_parameters(model)

    with open(os.path.join(run_dir, "model_info.json"), "w") as f:
        json.dump(
            {
                "vocab_size": VOCAB_SIZE,
                "prompt_len": PROMPT_LEN,
                "output_len": OUTPUT_LEN,
                "context_len": TRAIN_INPUT_LEN,
                "n_layer": cfg.n_layer,
                "d_model": cfg.d_model,
                "n_head": cfg.n_head,
                "d_ff": cfg.d_ff,
                "dropout": cfg.dropout,
                "aux_carry": True,
                "parameters": param_count,
                "device": str(device),
            },
            f,
            indent=2,
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=cfg.weight_decay)
    lr_fn = make_lr_fn(cfg)

    rng_train = np.random.default_rng(cfg.seed + 101)
    rng_val = np.random.default_rng(cfg.seed + 202)
    rng_test = np.random.default_rng(cfg.seed + 303)

    val_a, val_b = sample_pairs(rng_val, cfg.val_size)
    test_a, test_b = sample_pairs(rng_test, cfg.test_size)

    log_rows: List[Dict[str, float]] = []
    best_val = -1.0
    best_step = -1

    start_time = time.time()

    for step in range(1, cfg.train_steps + 1):
        lr = lr_fn(step)
        for g in optimizer.param_groups:
            g["lr"] = lr

        a_batch, b_batch = sample_pairs(rng_train, cfg.batch_size)
        x, y, mask = batch_from_pairs(a_batch, b_batch, device)
        tr_loss = train_step(model, optimizer, x, y, mask, cfg.grad_clip)

        do_eval = (step % cfg.eval_interval == 0) or (step == 1) or (step == cfg.train_steps)
        if do_eval:
            val_metrics = evaluate_exact_match(model, val_a, val_b, device, cfg.batch_size)
            row = {
                "step": step,
                "lr": lr,
                "train_loss": tr_loss,
                "val_exact_match": float(val_metrics["exact_match"]),
            }
            log_rows.append(row)
            print(
                f"step={step:6d} loss={tr_loss:.5f} lr={lr:.6g} val_exact={val_metrics['exact_match']:.5f}",
                flush=True,
            )

            if val_metrics["exact_match"] > best_val:
                best_val = float(val_metrics["exact_match"])
                best_step = step
                torch.save(model.state_dict(), os.path.join(run_dir, "best_model.pt"))

    train_time = time.time() - start_time

    torch.save(model.state_dict(), os.path.join(run_dir, "last_model.pt"))

    if os.path.exists(os.path.join(run_dir, "best_model.pt")):
        model.load_state_dict(torch.load(os.path.join(run_dir, "best_model.pt"), map_location=device))

    val_final = evaluate_exact_match(model, val_a, val_b, device, cfg.batch_size)
    test_metrics = evaluate_exact_match(model, test_a, test_b, device, cfg.batch_size)

    if len(test_metrics["failure_examples"]) > 0:
        save_csv(
            os.path.join(run_dir, "test_failures.csv"),
            test_metrics["failure_examples"],
            ["A", "B", "pred_tokens", "pred", "pred_error", "truth"],
        )

    save_csv(
        os.path.join(run_dir, "train_log.csv"),
        log_rows,
        ["step", "lr", "train_loss", "val_exact_match"],
    )

    plot_curves(log_rows, os.path.join(run_dir, "curves.png"))

    summary = {
        "run_name": cfg.run_name,
        "train_seconds": train_time,
        "examples_seen": int(cfg.train_steps * cfg.batch_size),
        "best_val_exact": best_val,
        "best_step": best_step,
        "val_exact_final": float(val_final["exact_match"]),
        "test_exact": float(test_metrics["exact_match"]),
        "test_correct": int(test_metrics["correct"]),
        "test_total": int(test_metrics["total"]),
        "test_per_digit_acc_lsd_to_msd": test_metrics["per_digit_acc_lsd_to_msd"],
        "parameters": param_count,
        "aux_carry": True,
        "device": str(device),
        "timestamp": int(time.time()),
    }

    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(run_dir, "test_metrics.json"), "w") as f:
        json.dump(test_metrics, f, indent=2)

    print("run complete")
    print(json.dumps(summary, indent=2))


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="Train transformer for 10-digit addition (aux carry targets)")
    p.add_argument("--run_name", type=str, required=True)
    p.add_argument("--out_dir", type=str, default="experiments")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device", type=str, default="auto")

    p.add_argument("--train_steps", type=int, default=8000)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--eval_interval", type=int, default=500)
    p.add_argument("--val_size", type=int, default=5000)
    p.add_argument("--test_size", type=int, default=10000)

    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--min_lr", type=float, default=2e-4)
    p.add_argument("--warmup_steps", type=int, default=300)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--dropout", type=float, default=0.0)

    p.add_argument("--n_layer", type=int, default=2)
    p.add_argument("--d_model", type=int, default=96)
    p.add_argument("--n_head", type=int, default=4)
    p.add_argument("--d_ff", type=int, default=192)

    args = p.parse_args()

    return Config(
        run_name=args.run_name,
        out_dir=args.out_dir,
        seed=args.seed,
        device=args.device,
        train_steps=args.train_steps,
        batch_size=args.batch_size,
        eval_interval=args.eval_interval,
        val_size=args.val_size,
        test_size=args.test_size,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        dropout=args.dropout,
        n_layer=args.n_layer,
        d_model=args.d_model,
        n_head=args.n_head,
        d_ff=args.d_ff,
    )


if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    cfg = parse_args()
    run(cfg)
