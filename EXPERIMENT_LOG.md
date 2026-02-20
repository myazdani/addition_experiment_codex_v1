# Experiment Log

All work stayed inside `addition_experiment_codex_v1/`.

## Goal
Train from scratch for 10-digit addition, hit `>=99%` held-out exact-match, and minimize parameter count.

## Environment and setup
- Framework: PyTorch from local conda env (`ml`), CPU training
- No web access used
- Random operands sampled uniformly from `[0, 10^10 - 1]`
- Standard autoregressive decoding

## Chronological trials

### 1) Baseline format (reversed A, then '+', reversed B, then '=')
Script: `train_addition_transformer.py`

1. `exp1_2l64d` (`69,888` params), full 6000-step run
- Outcome: failed target
- `best_val_exact=0.1105`, `test_exact=0.094` (2k test)
- Observation: model learned easy positions but failed long carry propagation.

### 2) Curriculum attempts on baseline format
Script: `train_addition_transformer.py` with `--curriculum`

1. `exp2_3l96d_curr` (`228,768` params), stopped at step 1000
- Step 1000: `val_exact=0.0000`
- Issue: curriculum exposed full 10-digit regime too late.

2. `exp2b_3l96d_curr2` (`228,768` params), stopped at step 1000
- Step 500/1000: loss rose above 3, `val_exact=0.0000`
- Issue: aggressive transition destabilized training.

Decision: drop curriculum.

### 3) Auxiliary carry-output attempt
Script: `train_addition_transformer_auxcarry.py`

1. `exp_aux1_2l64d` (`70,720` params), stopped at step 3000
- Step 3000: `val_exact=0.0000`
- Issue: longer target sequence with carry tokens did not improve exact sum accuracy at this size.

Decision: drop aux-carry target.

### 4) Interleaved input-column format
Script: `train_addition_transformer_interleaved.py`

Format: `a0 b0 a1 b1 ... a9 b9 =` -> predict `c0..c10`

1. `exp_int1_2l64d` (`69,760` params), full run
- Success: `best_val_exact=1.0`, `test_exact=1.0` (2k)
- First proof that format change solved carry-chain generalization.

2. `exp_int2_2l56d` (`53,872` params), stopped at step 2000
- Step 2000: `val_exact=0.0000` (underpowered)

3. `exp_int3_2l60d` (`61,560` params), stopped at step 2500
- Step 2500: `val_exact=0.0000`

4. `exp_int4_2l64dff96` (`61,504` params), full run
- Success: `best_val_exact=1.0`, `test_exact=1.0` (2k)
- Reduced params vs `exp_int1_2l64d` by shrinking FFN.

5. `exp_int5_2l64dff80` (`57,376` params), stopped at step 2500
- Step 2500: `val_exact=0.0890`

6. `exp_int6_2l64dff88` (`59,440` params), stopped at step 2000
- Step 2000: `val_exact=0.0000`

7. `exp_int7_2l64dff92` (`60,472` params), stopped at step 2000
- Step 2000: `val_exact=0.1015`

8. `exp_int8_1l96dff96` (`60,480` params), full run
- Success: `best_val_exact=1.0`, `test_exact=1.0` (2k)
- Faster convergence and lower params than `exp_int4_2l64dff96`.

9. `exp_int9_1l96dff80` (`57,392` params), stopped at step 2500
- Step 2500: `val_exact=0.0975`

10. `exp_int10_1l96dff88` (`58,936` params), stopped at step 2000
- Step 2000: `val_exact=0.1035`

11. `exp_int11_1l96dff94` (`60,094` params), stopped at step 1000
- Step 1000: `val_exact=0.0000` with high loss.

Decision: smallest robust successful model among explored configs is `exp_int8_1l96dff96` (`60,480` params).

## Final strict held-out test (10k)
Using `evaluate_interleaved_checkpoint.py` on `experiments/exp_int8_1l96dff96/best_model.pt`:

- Seed: `20260220`
- Test size: `10,000`
- Exact-match: `1.0000`
- Failure count: `0`

Output file: `experiments/exp_int8_1l96dff96/test10k_metrics.json`

## Key reasoning summary
1. Baseline formatting made long carry interactions hard for tiny models.
2. Interleaving operand digits by column dramatically improved learnability and generalization.
3. After format fix, parameter minimization depended mostly on FFN width/depth tradeoff.
4. The best low-parameter stable point found was `1 layer, d_model=96, d_ff=96`.
