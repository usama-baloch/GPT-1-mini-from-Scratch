# GPT-1 (mini) from Scratch

A small GPT-1 style decoder-only transformer written from scratch in PyTorch and trained on the Tiny Shakespeare dataset (~1.1 MB of text). Every part of the model is implemented by hand: token and position embeddings, masked multi-head self-attention, LayerNorm, the feed-forward block and the training loop. It uses a byte-level BPE tokenizer trained on the same text.

This README also covers a hyperparameter study: 11 training runs that brought validation loss from **1.535 to 1.483 nats per character**.

---

## Project structure

| File | What it does |
|---|---|
| `config.py` | All hyperparameters, plus the run name used to name checkpoint and tokenizer files |
| `tokenizer.py` | Trains a byte-level BPE tokenizer on the training text |
| `dataset.py` | Splits text 90/10 into train/validation, tokenizes it, builds `(x, y)` next-token windows |
| `model.py` | The GPT model: embeddings, causal multi-head attention, post-LN residual blocks, tied output head |
| `train.py` | AdamW training loop with warmup + cosine LR decay, gradient clipping, early stopping |
| `validate.py` | Evaluates a checkpoint on the validation set |
| `main.py` | Train → reload best checkpoint → report train/validation loss and gap |
| `test_generate.py` | Generates text from a checkpoint (temperature + top-k sampling) |

## Model architecture

- Token embedding + learned position embedding (weights tied with the output head)
- `N_LAYER` transformer blocks, each: masked multi-head self-attention → residual + LayerNorm → GELU feed-forward (4× width) → residual + LayerNorm (post-LN, as in GPT-1)
- Dropout on embeddings, attention weights and each sublayer output
- Init from N(0, 0.02); output projections scaled by `1/√(2·N_LAYER)` (GPT-2 style)
- AdamW (β = 0.9, 0.95), weight decay only on weight matrices

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch tokenizers

python main.py                                   # train + evaluate (uses config.py)
python validate.py                               # evaluate the saved checkpoint
python test_generate.py "ROMEO:" 200 0.8 40      # prompt, new tokens, temperature, top-k
```

Each run saves `ckpt_<run-name>.pt` and `tokenizer_<run-name>.json`, so runs with different settings don't overwrite each other.

---

## Hyperparameter study

### Method

The search was **staged**: each stage changed one group of settings, and its winner became the starting point for the next stage. A full grid over all settings would have needed hundreds of runs. This approach needed 11.

| Stage | What was tested | Values |
|---|---|---|
| 1 | Dropout | 0.1, 0.2, 0.3 |
| 2 | Vocabulary size | 4000, 2000, 1000, 500 |
| 3 | Model size | 5 vs 6 layers; 256 vs 384 embedding |
| 4 | Optimization | learning rate 1e-3; batch size 32; 8000 steps |

Every run used early stopping (patience = 4 evaluations, one every 250 steps), AdamW with a 200-step warmup and cosine decay to LR/10, and weight decay 0.1. Each run was trained once with the same seed (1337) on an Apple Silicon GPU (MPS).

### How runs were compared

- **Validation loss** is the main score. It's the cross-entropy on the last 10% of the text, which the model never trains on. It's measured over the *whole* validation set using non-overlapping 256-token windows.
- **Nats per character** = validation loss ÷ characters per token. Raw loss **cannot** be compared across vocabulary sizes: a smaller vocab cuts text into smaller, easier-to-guess pieces, so loss per token drops even when the model isn't better. Loss per character measures every run against the same amount of text.
- **Train–validation gap** = validation loss − train loss (both measured with dropout off). It shows how much the model is memorizing training text rather than learning patterns that generalize.
- **Best step** = when validation loss was lowest. An early best step with early stopping means fast overfitting. A best step at the last step means the run was still improving.

### Results

| Stage | Change (vs. previous best) | Params | Best step | Val loss | **Nats / char** | Gap |
|---|---|---|---|---|---|---|
| 1 | vocab 4000, dropout 0.1 *(baseline)* | 5.0M | 1500 | 4.485 | 1.535 | 0.89 |
| 1 | dropout 0.2 | 5.0M | 2250 | 4.509 | 1.544 | 1.13 |
| 1 | dropout 0.3 | 5.0M | 3500 | 4.473 | 1.531 | 1.23 |
| 2 | vocab 2000 | 4.5M | 4500 | 3.968 | 1.527 | 0.83 |
| 2 | vocab 1000 | 4.3M | 5000 | 3.496 | 1.505 | 0.56 |
| 2 | vocab 500 | 4.1M | 5000 | 3.134 | 1.524 | 0.47 |
| 3 | 6 layers | 5.1M | 5000 | 3.466 | 1.492 | 0.62 |
| 3 | 384 embedding, 6 layers, 6 heads | 11.1M | 3250 | 3.483 | 1.499 | 0.97 |
| 4 | learning rate 1e-3 | 5.1M | 3750 | 3.465 | 1.492 | 0.97 |
| 4 | **batch size 32** | **5.1M** | **5000** | **3.445** | **1.483** | **0.86** |
| 4 | 8000 steps | 5.1M | 4500 | 3.462 | 1.491 | 0.75 |

The validation set is small (~38k tokens) and each configuration ran once, so differences under ~0.01 nats/char may be noise.

![Training and validation loss for the best configuration](assets/best_run_loss.svg)

*The training curve is the running average of the training loss logged every 50 steps, with dropout on. The validation curve is evaluated every 250 steps with dropout off.*

---

## How to improve further

In order of expected impact:

1. **More training data.** This is by far the biggest lever. Tiny Shakespeare is ~1 MB, ~300k tokens. Adding the complete works of Shakespeare (~5 MB) or other public-domain plays and poetry from Project Gutenberg would let a larger model and vocabulary pay off instead of overfitting. With 10× more data, re-test vocab 2000–4000 and 384–512 embedding sizes.
2. **Scale the model with the data.** Once there's more data, increase `N_EMB` and `N_LAYER` together and lower dropout (0.1–0.2). Larger models only helped here when overfitting was under control.
3. **Pre-LN blocks + a final LayerNorm.** Moving LayerNorm *before* each sublayer (as in GPT-2) usually makes deeper models train more stably and allows higher learning rates.
4. **Tune the remaining settings.** Weight decay (0.05–0.2), context length (128 vs 512) and warmup length weren't explored. Expect small gains (< 0.01 nats/char) on the current data.
5. **Several seeds per config.** Average 2–3 runs with different seeds before picking a winner, since some differences here are within noise. A larger validation split would also help.
6. **Faster training.** `torch.nn.functional.scaled_dot_product_attention` (fused attention) and mixed precision would make each run faster, which leaves time for more experiments.
7. **Evaluate generation quality.** Loss doesn't capture everything. Compare samples from `test_generate.py` across temperatures (0.7–1.0) and top-k values when choosing the final model.
