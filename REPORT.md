# Smallest Transformer for 10-Digit Addition

## Final result
Best model found: `experiments/exp_int8_1l96dff96`.

- Test set: fresh held-out `10,000` examples (`seed=20260220`), uniform `A,B ~ U[0,10^10-1]`
- Exact-match (full decoded sum string): `100.00%` (`10000/10000`)
- Target (`>=99%`) achieved
- Total parameters: `60,480`

## 1) Model architecture (best checkpoint)
Source: `train_addition_transformer_interleaved.py`

- Layers: `1`
- Hidden dim (`d_model`): `96`
- Attention heads: `4`
- Feedforward dim (`d_ff`): `96`
- Vocabulary size: `11` (digits `0-9`, plus `=`)
- Context length: `31` tokens (training input length)
- Total parameters: `60,480`

Model metadata file: `experiments/exp_int8_1l96dff96/model_info.json`

## 2) Data pipeline
### Input/output format
I used an interleaved least-significant-digit column format:

- Input prompt tokens: `a0 b0 a1 b1 ... a9 b9 =`
- Output tokens (generated autoregressively): `c0 c1 ... c10`
- `a0` is LSD of `A`, `b0` is LSD of `B`, `c0` is LSD of `A+B`

This makes each addition column local in context and reduces attention burden versus placing all digits of `A` then all digits of `B`.

### Deterministic functions
Implemented in `train_addition_transformer_interleaved.py`:

- `preprocess(a, b)`:
  - Extract reversed 10 digits of `A` and `B`
  - Interleave by column
  - Append `=`
- `postprocess(output_tokens)`:
  - Expect 11 digit tokens
  - Convert reversed digits back to integer string

These are purely programmatic and deterministic.

## 3) Training details (best run)
Run folder: `experiments/exp_int8_1l96dff96`

- Optimizer: `AdamW(betas=(0.9, 0.95), weight_decay=0.01)`
- Learning rate: cosine decay from `2e-3` to `2e-4`
- Warmup: `200` steps
- Batch size: `256`
- Train steps: `6000`
- Examples seen: `1,536,000`
- Validation eval: every `500` steps on `2000` held-out examples
- Training time: `651.5s` (~10.9 min, CPU)

## 4) Training curves
Saved for best run at:

- `experiments/exp_int8_1l96dff96/curves.png`
- Raw log: `experiments/exp_int8_1l96dff96/train_log.csv`

Curves include:

- Training loss vs. step
- Validation exact-match vs. step

## 5) Final 10,000-example evaluation
Evaluated best checkpoint with:

- Script: `evaluate_interleaved_checkpoint.py`
- Command output written to: `experiments/exp_int8_1l96dff96/test10k_metrics.json`

Metrics:

- Exact-match: `1.0`
- Correct: `10000`
- Total: `10000`
- Per-digit accuracy (LSD→MSD): all `1.0`
- Failure count: `0`

## 6) Failure cases
Best model had zero failures on the 10k held-out test.

To still provide failure examples for analysis quality, here are 10 failures from an earlier weaker baseline run (`experiments/exp1_2l64d`, non-interleaved format):

1. `5408943663 + 2649806432` -> pred `8058751095`, truth `8058750095`
2. `1600652227 + 7113614943` -> pred `8714266170`, truth `8714267170`
3. `1041049052 + 7075424920` -> pred `8116466972`, truth `8116473972`
4. `5055876181 + 6695686255` -> pred `11751556436`, truth `11751562436`
5. `7941536907 + 5904411870` -> pred `13845951777`, truth `13845948777`
6. `7909661067 + 3796177422` -> pred `11705834489`, truth `11705838489`
7. `6744795817 + 2413334700` -> pred `9158131517`, truth `9158130517`
8. `3174889142 + 5516078953` -> pred `8690967095`, truth `8690968095`
9. `1691773368 + 2819331070` -> pred `4511109438`, truth `4511104438`
10. `7564356065 + 8547513840` -> pred `16111866905`, truth `16111869905`

File: `experiments/exp1_2l64d/test_failures.csv`
